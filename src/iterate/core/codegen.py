"""The code-gen contract: how generated code is run and scored.

The agent writes modelling code, never file I/O; a fixed harness loads the data
and writes the predictions. The script receives holdout features and never the
labels. A code candidate is a `Candidate` whose ``changes`` carries ``"code"``.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import dis
import io
import itertools
import json
import math
import re
import sys
from dataclasses import dataclass
from types import CodeType
from typing import TYPE_CHECKING, Any

from iterate.core.scoring import (
    direction,
    named,
    pass_average,
    requires_proba,
    score,
    task_for_metric,
)
from iterate.schemas.experiment import ExperimentResult, Metrics

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

    import pandas as pd

    from iterate.adapters.data.tabular import TabularDataset

# File names exchanged with the runner's working directory.
TRAIN_CSV = "train.csv"
HOLDOUT_CSV = "holdout.csv"
META_JSON = "meta.json"
PREDICTIONS_CSV = "predictions.csv"
# Sibling artifact, deliberately NOT a second column in predictions.csv: that file's
# validator rejects a two-column line as an index-column mistake (`to_csv` without
# index=False), a guard that already caught the single worst failure in 100+ live
# iterations. Widening it to sometimes mean probabilities would blunt it.
PROBABILITIES_CSV = "probabilities.csv"
# What the harness has the model of a finished session write, for the scores that read
# probabilities. Dotted and harness-only: the agent's own file is the one above.
ASKED_PROBABILITIES_CSV = ".iterate-probabilities.csv"
# How long a finished session may be asked for them.
PROBABILITY_SECONDS = 5.0
# The prompt path's deliverable, written by `submit()` at the same moment as the
# predictions it produced. A run's real output is the prompt you can put into
# production, and a notebook cannot tell you which of its cells held the winner.
PROMPT_JSON = "prompt.json"
# One line per `rank()` (the prompt, its name, its sample score and on how many records)
# and per `best()` (the top 2's scores on the rows they were checked on). What the
# session tried, beside what it submitted.
BOARD_JSONL = "board.jsonl"
# Written when the provider left more than one record in five of a session's pass
# unanswered, as many as refuse a submit. Read only when the session ends with no
# predictions, so a full submission still stands, and a floor is never banked in the
# place of prompts that were not answered.
NO_REPLY_TXT = "no_reply.txt"
# Written when the tuning budget, or the provider's own spend limit, stopped a pass. The
# session ends at the next cell, and it is scored only on a submit that was complete
# before the stop, since a floor or the carried code would call the model again.
TUNING_BUDGET_TXT = "tuning_budget.txt"
# Not a file: the key a prompt experiment keeps its answers under, in holdout order.
ANSWERS_JSON = "answers.json"
# The image path's twin of PROMPT_JSON: the recipe (or own-model line) that produced
# the predictions on disk, with their digest.
RECIPE_JSON = "recipe.json"
# The network behind a submitted `fit()`, beside the predictions it made; recipe.json
# carries its digest. Dotted and harness-only: `model.pt` and `best_model.pt` are the
# names an agent's own torch code writes.
NETWORK_PT = ".iterate-network.pt"
# Written by the host before the session starts: the recipe the carried best used, so
# `fit()` in a new session starts where the last one finished.
INCUMBENT_JSON = "incumbent.json"
# Where a session records a module an import could not find. A cell that caught the
# ImportError leaves no traceback, so this file is the only evidence.
MISSING_IMPORTS = ".missing-imports"

# The single function the agent must define; the harness calls it.
ENTRY_POINT = "train_and_predict"

# A prompt cell is one model call per record: minutes, not the seconds of a fit. The
# first live run spent both its sessions hitting the 120 s table limit and never
# submitted. Both limits are written to meta.json too, so rank() and best() stop asking
# before them.
PROMPT_CELL_SECONDS = 600.0
PROMPT_SESSION_SECONDS = 1800.0

# The harness around the LLM's train_and_predict. Loads inputs, calls the
# function, writes predictions. The LLM source is inserted between the two halves.
_PREAMBLE = f"""\
import json
import pandas as pd

with open({META_JSON!r}) as _f:
    _meta = json.load(_f)
_target = _meta["target"]

_train = pd.read_csv({TRAIN_CSV!r})
X_train = _train.drop(columns=[_target])
y_train = _train[_target]
X_holdout = pd.read_csv({HOLDOUT_CSV!r})  # FEATURES ONLY — labels are held back

# ─── agent-provided train_and_predict below ───
"""

_POSTAMBLE = f"""
# ─── harness: run the agent's function and write predictions ───
# A 2-tuple return is the opt-in probability contract: (predictions, probabilities).
# Returning predictions alone stays valid, so every pre-v0.4 function is unaffected.
_out = {ENTRY_POINT}(X_train, y_train, X_holdout)
_preds, _proba = _out if isinstance(_out, tuple) and len(_out) == 2 else (_out, None)
pd.Series(list(_preds)).to_csv({PREDICTIONS_CSV!r}, index=False, header=False)
if _proba is not None:
    pd.DataFrame(_proba).to_csv({PROBABILITIES_CSV!r}, index=False, header=False)
"""

# import-name -> pip distribution name, for the cases where they differ. PROVISIONAL:
# this hand-kept map is a stop-gap. The architecture for resolving + installing the
# agent's imports is TBD (tracked in DECISIONS.md / LIMITATIONS.md) and will be
# revisited; for now an unknown import falls back to its own name and a bad guess
# simply fails the install, surfacing as a captured experiment failure.
_IMPORT_TO_PACKAGE = {
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "PIL": "pillow",
    "bs4": "beautifulsoup4",
    "skimage": "scikit-image",
    "yaml": "pyyaml",
    # On PyPI the bare import name is a different project, or nothing.
    "attr": "attrs",
    "dateutil": "python-dateutil",
    "faiss": "faiss-cpu",
    "fitz": "pymupdf",
    "imblearn": "imbalanced-learn",
    "mpl_toolkits": "matplotlib",
    "open_clip": "open-clip-torch",
    "umap": "umap-learn",
}


def is_code_candidate(changes: dict[str, Any]) -> bool:
    """True if a candidate's ``changes`` carries generated code rather than a spec."""
    return isinstance(changes.get("code"), str) and bool(changes["code"].strip())


def assemble_script(code: str) -> str:
    """Wrap the agent's `train_and_predict` source in the I/O harness."""
    return _PREAMBLE + code.strip() + "\n" + _POSTAMBLE


# Plain text, not an import of iterate: an e2b kernel has no iterate package.
# Appended LAST on sys.meta_path, so it is asked only after every real finder failed,
# and it records a name only when the import came straight from a cell — a library
# probing its own optional dependencies records nothing.
IMPORT_WATCH = f"""\
def _iterate_watch(log):
    import linecache, os, sys
    for found in sys.meta_path:
        if hasattr(found, 'iterate_log'):
            found.iterate_log = log
            return
    machinery = os.path.dirname(__import__('importlib').__file__)
    class MissingImportWatch:
        iterate_log = log
        seen = set()
        def find_spec(self, name, path=None, target=None):
            if name in self.seen or name.partition('.')[0] in sys.stdlib_module_names:
                return None
            frame = sys._getframe(1)
            while frame is not None and (
                frame.f_code.co_filename.startswith(('<frozen', machinery))
            ):
                frame = frame.f_back
            entry = linecache.cache.get(frame.f_code.co_filename) if frame else None
            if entry is None or entry[1] is not None:
                return None
            parent = name.rpartition('.')[0]
            if parent and getattr(sys.modules.get(parent), '__file__', 1) is not None:
                return None
            for later in sys.meta_path[sys.meta_path.index(self) + 1:]:
                try:
                    if later.find_spec(name, path, target) is not None:
                        return None
                except Exception:
                    pass
            self.seen.add(name)
            try:
                with open(self.iterate_log, 'a') as out:
                    out.write(name + chr(10))
            except OSError:
                pass
            return None
    sys.meta_path.append(MissingImportWatch())
_iterate_watch(__import__('os').path.realpath({MISSING_IMPORTS!r}))
del _iterate_watch
"""


def session_preamble() -> str:
    """The trusted first cell of a session: loads ``X_train`` / ``y_train`` /
    ``X_holdout`` (features only) and prints the shapes.

    It also defines a ``finish()`` shim so a model that calls the tool as a
    function does not fail the cell, snapshots the inputs so the harness can
    restore them before every agent cell, and seeds the global RNGs so the
    rendered notebook re-executes to the same score. The thread caps come FIRST,
    before any import loads a BLAS runtime."""
    return (
        "import os\n"
        "for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', "
        "'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):\n"
        "    os.environ.setdefault(_v, '1')\n"
        "import json, random, pandas as pd, numpy as np\n"
        "random.seed(42); np.random.seed(42)\n"
        f"with open({META_JSON!r}) as _f:\n"
        "    _meta = json.load(_f)\n"
        "_target = _meta['target']\n"
        f"_train = pd.read_csv({TRAIN_CSV!r})\n"
        "X_train = _train.drop(columns=[_target])\n"
        "y_train = _train[_target]\n"
        f"X_holdout = pd.read_csv({HOLDOUT_CSV!r})  # FEATURES ONLY — labels held back\n"
        "_pristine_inputs = {'X_train': X_train.copy(), 'y_train': y_train.copy(), "
        "'X_holdout': X_holdout.copy()}\n"
        "def finish(*args, **kwargs):\n"
        "    print('finish is a tool call, not a Python function. This cell still ran; "
        "now invoke the finish tool to end the session.')\n"
        "print('loaded:', X_train.shape, 'train /', X_holdout.shape, 'holdout; target:', _target)\n"
        + IMPORT_WATCH
    )


def prompt_session_preamble(settings_line: str | None = None) -> str:
    """The prompt path's opening cell: the tabular data contract, the fixed training
    sample and its helpers. ``settings_line`` is printed among its first lines, where a
    settings search chose the settings every call sends. ``ask`` runs a prompt over records against the one model
    under test, ``evaluate`` scores with the RUN'S metric, ``rank`` scores a prompt on
    the sample, ``best`` checks the top 2 on a second chunk of the same size and returns
    the one that scores better on the two chunks together, and ``submit`` runs the prompt
    over the holdout and writes predictions and prompt together, so a prompt cannot be
    submitted apart from the predictions it produced. A ranked prompt the check has not
    picked is checked first, and the winner is submitted.
    """
    return (
        "import os\n"
        "for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', "
        "'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):\n"
        "    os.environ.setdefault(_v, '1')\n"
        "import json, random, pandas as pd, numpy as np\n"
        "random.seed(42); np.random.seed(42)\n"
        "from iterate.core.prompting import Prompt\n"
        "from iterate.core.prompt_runtime import make_ask, AskStats, UNPARSEABLE, NO_REPLY, NoReplyError\n"
        "from iterate.core.prompt_runtime import TuningBudgetSpent, ProviderSpendLimit, "
        "PassTooBig, TUNING_RUN_ENV as _TUNING_RUN_ENV\n"
        "from iterate.core.scoring import score as _score, direction as _direction\n"
        "from iterate.core.prompt_runtime import scorer_for as _scorer_for\n"
        "from iterate.core import slices as _slices\n"
        "import re as _re\n"
        f"with open({META_JSON!r}) as _f:\n"
        "    _meta = json.load(_f)\n"
        "_target = _meta['target']\n"
        "_labels = _meta.get('labels')\n"
        "_metric = _meta['metric']\n"
        "TASK = _meta['task']\n"
        f"_train = pd.read_csv({TRAIN_CSV!r})\n"
        "X_train = _train.drop(columns=[_target])\n"
        "y_train = _train[_target]\n"
        f"X_holdout = pd.read_csv({HOLDOUT_CSV!r})  # FEATURES ONLY — answers held back\n"
        "_pristine_inputs = {'X_train': X_train.copy(), 'y_train': y_train.copy(), "
        "'X_holdout': X_holdout.copy()}\n"
        "_columns = list(_meta['features'])\n"
        "_task_kind = _meta.get('task_kind', 'classification')\n"
        "_numeric = tuple(_meta['numeric_range']) if _meta.get('numeric_range') else None\n"
        "_median = _meta.get('median')\n"
        "_workers = int(_meta.get('max_workers') or 8)\n"
        "_ask = make_ask(columns=_columns, labels=_labels, numeric_range=_numeric, "
        "backend=_meta['target_backend'], model=_meta['target_model'], "
        "base_url=_meta.get('target_base_url'), cache_path=_meta.get('cache_path'), "
        "max_workers=_workers, scoped=True, "
        "run=os.environ.get(_TUNING_RUN_ENV), settings=_meta.get('target_settings'))\n"
        # Set at the top of every cell the harness runs; a notebook run by hand has no
        # cell limit, so it stays None there.
        "_cell_limit = _meta.get('cell_timeout')\n"
        "_session_limit = _meta.get('session_seconds')\n"
        "_cell_began = None\n"
        "_session_used = 0.0\n"
        "_monotonic = __import__('time').monotonic\n"
        "_clock = [0.0, 0]\n"
        f"_GOES_ON = {GOES_ON!r}\n"
        "BASELINE_PROMPT = Prompt(**_meta['baseline_prompt'])\n"
        # Three sessions across two live runs died a cell each to NameError on
        # BASEL_PROMPT / BASELINES_PROMPT. The name is long and a 12B fumbles it; a
        # short alias costs one line and removes a recurring wasted turn.
        "BASE = BASELINE_PROMPT\n"
        # Every prompt is ranked on the same seeded, label-balanced cut of the training
        # rows; the rows past the check are never measured, so few-shot comes from there.
        "_sample_kind = _meta.get('sample_kind') or _task_kind\n"
        "_order = _slices.slice_order(y_train.tolist(), kind=_sample_kind)\n"
        "_base_n = _slices.base_size(_order, y_train.tolist(), kind=_sample_kind)\n"
        "_check_n = _slices.check_size(_base_n, len(X_train))\n"
        "SAMPLE, SAMPLE_TRUTH = X_train.iloc[_order[:_base_n]], y_train.iloc[_order[:_base_n]]\n"
        "EXAMPLES, EXAMPLES_TRUTH = X_train.iloc[_order[_check_n:]], "
        "y_train.iloc[_order[_check_n:]]\n"
        "_check = _slices.check_sample(_train.iloc[_order[:_base_n]], _train, target=_target, "
        "kind=_sample_kind)\n"
        "_short = _slices.short_labels(_order, y_train.tolist(), _base_n, kind=_sample_kind)\n"
        f"_BOARD_JSONL = {BOARD_JSONL!r}\n"
        "def _ask_with_stats(prompt, rows, strict=True, after=0, held=0):\n"
        "    frame = rows.to_dict(orient='records') if hasattr(rows, 'to_dict') else list(rows)\n"
        "    stats = AskStats()\n"
        "    began = _monotonic()\n"
        "    try:\n"
        "        more = {'after': after} if after else {}\n"
        "        out = _ask(prompt, frame, stats=stats, strict=strict, **more)\n"
        # Ahead of NoReplyError, which it is: the pass was stopped for money, not left
        # unanswered, and a cell that goes on would only be refused again. A sample too
        # big for what is left made no call and stopped nothing: a smaller one, or the
        # submit, may still be paid for, so the session goes on, and the caller words it.
        "    except TuningBudgetSpent as _spent:\n"
        "        if isinstance(_spent, PassTooBig) and not strict:\n"
        "            raise\n"
        f"        with open({TUNING_BUDGET_TXT!r}, 'w') as _f:\n"
        "            _f.write(str(_spent))\n"
        "        if isinstance(_spent, ProviderSpendLimit):\n"
        "            _next = 'the provider takes no more calls from this account'\n"
        "        elif isinstance(_spent, PassTooBig):\n"
        "            _next = 'the tuning budget cannot pay for a submit of the holdout'\n"
        "        else:\n"
        "            _next = 'no more calls to the model can be made this session'\n"
        "        raise type(_spent)(f'{_spent}; {_next}, so call the finish tool now') from None\n"
        "    except NoReplyError as _missed:\n"
        f"        with open({NO_REPLY_TXT!r}, 'w') as _f:\n"
        "            _f.write(str(_missed))\n"
        "        raise\n"
        # Read only if the session ends with no predictions: then the provider, not the
        # prompt, is why, and no floor is banked in the prompt's place. That holds only past
        # one record in five of the pass, where a submit is refused. A rank asks only the
        # records it holds no answer for, so `held` counts the others, as cached ones count.
        "    if stats.no_reply * 5 > len(frame) + held:\n"
        f"        with open({NO_REPLY_TXT!r}, 'w') as _f:\n"
        "            _f.write(f'the provider did not answer {stats.no_reply} of "
        "{len(frame) + held} records, each asked twice')\n"
        "    if stats.calls:\n"
        "        _clock[0] += _monotonic() - began\n"
        "        _clock[1] += stats.calls\n"
        "    return out, stats\n"
        # A sample is looked at, never scored, so a record missed there does not stop it.
        "def ask(prompt, rows):\n"
        "    try:\n"
        "        out, stats = _ask_with_stats(prompt, rows, strict=False)\n"
        "    except PassTooBig as _big:\n"
        "        _fit = (f'sample at most about {_big.fits:,} records, or submit now' "
        "if _big.fits else 'no sample fits what is left, so submit now or call the "
        "finish tool')\n"
        "        raise PassTooBig(f'{_big}; {_fit}', _big.fits, _big.calls) from None\n"
        "    print('ask:', stats.summary())\n"
        "    return out\n"
        "def evaluate(answers, truth):\n"
        "    raw = truth.tolist() if hasattr(truth, 'tolist') else list(truth)\n"
        # A record the provider never answered is left out, as the host leaves it out.
        "    kept = [i for i, a in enumerate(answers) if str(a) != NO_REPLY]\n"
        "    if len(kept) < len(raw):\n"
        "        print('evaluate: left out', len(raw) - len(kept), "
        "'records the provider never answered; compare prompts on the records both got')\n"
        "    answers, raw = [answers[i] for i in kept], [raw[i] for i in kept]\n"
        "    if _task_kind == 'regression':\n"
        # An unusable answer becomes the training median here too. Scoring it any
        # other way in the session than the host does would let the agent chase a
        # number that is not the one it is judged on.
        "        preds = [_median if str(a) == UNPARSEABLE else float(a) for a in answers]\n"
        "        values = _score('regression', [float(t) for t in raw], preds, include=(_metric,))\n"
        "    else:\n"
        "        values = _score('classification', [str(t) for t in raw], "
        "[str(a) for a in answers], include=(_metric,), open_vocabulary=True)\n"
        "    return values[_metric]\n" + _RANK_HELPERS + "def submit(prompt):\n"
        "    if isinstance(prompt, Prompt) and _pid(prompt) not in _ranked:\n"
        "        print('note: this prompt was never ranked, so nothing compared it with the "
        "other prompts on SAMPLE; rank(prompt) first, then submit(best())')\n"
        # Tony's rule: a ranked prompt is submitted only as the winner of the top-2 check.
        "    elif isinstance(prompt, Prompt) and _won.get('key') != (_top(), _pid(prompt)):\n"
        "        prompt = _check_top(prompt)\n"
        "    answers, _stats = _ask_with_stats(prompt, X_holdout)\n"
        "    print('ask:', _stats.summary())\n"
        f"    pd.Series(answers).to_csv({PREDICTIONS_CSV!r}, index=False, header=False)\n"
        # Fingerprint of what the model answered, so the host can detect a later
        # cell overwriting predictions.csv while prompt.json still sits there.
        "    import hashlib as _hl\n"
        "    _digest = _hl.sha256(chr(10).join(str(a) for a in answers).encode()).hexdigest()\n"
        # Per record, the one call whose reply became its answer, fresh or cached with its
        # tokens: what serving the prompt costs, so retries stay out. The paid sums,
        # retries in and cached answers out, are the pass's tuning spend; the retried sums
        # are what asking these records again pays beyond the served tokens.
        "    _n = _stats.served_records\n"
        "    _tokens = {'tokens_in_per_record': _stats.served_prompt_tokens / _n if _n else None,\n"
        "               'tokens_out_per_record': _stats.served_completion_tokens / _n if _n else None,\n"
        "               'records_measured': _n,\n"
        "               'records_unmetered': _stats.unmetered,\n"
        "               'tokens_paid_in': _stats.prompt_tokens,\n"
        "               'tokens_paid_out': _stats.completion_tokens,\n"
        "               'tokens_retried_in': _stats.retried_prompt_tokens,\n"
        "               'tokens_retried_out': _stats.retried_completion_tokens}\n"
        "    _missed = list(_stats.no_reply_rows)\n"
        f"    with open({PROMPT_JSON!r}, 'w') as _f:\n"
        "        json.dump({**prompt.as_dict(), 'answers_sha256': _digest, **_tokens, "
        "'no_reply_rows': _missed}, _f)\n"
        "    print('submitted', len(answers) - len(_missed), 'answers for the holdout', "
        "(f'and {len(_missed)} records the provider never answered, left out of the score' "
        "if _missed else ''))\n"
        "    return answers\n"
        "def finish(*args, **kwargs):\n"
        "    print('finish is a tool call, not a Python function. This cell still ran; "
        "now invoke the finish tool to end the session.')\n"
        "print('loaded:', X_train.shape, 'train /', X_holdout.shape, 'holdout; answers:', "
        "(_labels if _labels else 'free text'))\n"
        "print('task:', TASK)\n"
        + (f"print({settings_line!r})\n" if settings_line else "")
        + "print(_check.line)\n"
        "for _w in _check.warnings:\n"
        "    print('sample check warning:', _w)\n"
        "if _short:\n"
        "    print('sample check:', len(_short), 'labels have fewer than', _slices.MIN_PER_LABEL, "
        "'records in SAMPLE:', ', '.join(_short[:10]) + (' ...' if len(_short) > 10 else ''))\n"
        "print('SAMPLE:', _base_n, 'training rows every prompt is ranked on; best() checks the "
        "top 2 on', _check_n, 'rows;', (f'EXAMPLES: {len(EXAMPLES)} rows for few-shot examples, "
        "never measured' if len(EXAMPLES) else 'EXAMPLES: none, every training row can be "
        "measured'))\n"
        "if _restored:\n"
        "    print('ranked earlier this session, kept from', _BOARD_JSONL + ':', "
        "', '.join(_restored))\n"
        # A worked example, PRINTED rather than only described in the instructions.
        # The first live prompt run called .split() on a Prompt and then handed one
        # to re.sub: the wording said what the objects were and never showed one
        # being used, and the session died without submitting.
        "print(chr(10).join(" + repr(_WORKED_EXAMPLE) + "))\n" + IMPORT_WATCH
    )


# Shown by the preamble as the session's first output, so the shape of a correct
# cell is on screen before the model writes one.
_WORKED_EXAMPLE = [
    "",
    "HOW TO WORK, copy this shape:",
    "  print(SAMPLE.head(), SAMPLE_TRUTH.value_counts())   # every prompt is ranked on SAMPLE",
    "  rank(BASE)                          # BASE is short for BASELINE_PROMPT",
    "",
    "  answers = ask(BASE, SAMPLE)         # free: rank(BASE) already asked these",
    "  wrong = [(SAMPLE.iloc[i].to_dict(), t, a)",
    "           for i, (t, a) in enumerate(zip(SAMPLE_TRUTH, answers))",
    "           if str(t) != str(a) and a != NO_REPLY]   # NO_REPLY: the provider, not the model",
    "  for row, t, a in wrong[:10]: print(t, '!=', a, '|', row)",
    "",
    "  better = Prompt(system=BASE.system + chr(10) + 'your one change',",
    "                  user_template=BASE.user_template)",
    "  rank(better)                        # one change per variant, each on the same SAMPLE",
    "  submit(best())                      # best of the top 2 on more rows; then the finish tool",
    "",
    "Few-shot examples come from EXAMPLES and EXAMPLES_TRUTH only: those rows are never",
    "measured, so a copied example cannot lift a score.",
    "Call best() once, at the end: it asks the top 2 ranked prompts on more training rows.",
    "A Prompt is an OBJECT, not a string: read .system and .user_template and build",
    "a new one with Prompt(...). String methods on it will raise.",
    "",
]

# rank() scores one prompt on SAMPLE. best() asks the top 2 by that score on the next rows
# of the same order, as many again, and returns the one that scores better on the two
# chunks together; a tie keeps BASE, or the prompt ranked earlier. submit() of a ranked
# prompt runs the same check unless it already picked that prompt for the same top 2. Each
# stops before the cell's time limit and goes on from the answers it has when sent again;
# near the session's end they decide on those.
_RANK_HELPERS = """\
from math import ceil as _ceil
_signed_score = _scorer_for(_metric, _task_kind, median=_median)
_sign = 1.0 if _direction(_metric) == 'maximize' else -1.0
_held = {}
_ranked = {}
_names = {}
_won = {}
_texts = [{str(v).strip() for v in row.values() if isinstance(v, str) and len(v.strip()) >= 12}
          for row in X_train.to_dict(orient='records')]
_rows_with = {}
for _cells in _texts:
    for _v in _cells:
        _rows_with[_v] = _rows_with.get(_v, 0) + 1
_in_holdout = {str(v).strip() for row in X_holdout.to_dict(orient='records')
               for v in row.values() if isinstance(v, str)}
# Only text one measured row holds: a value other rows or the holdout share is a category.
_measured = {v: p for p in _order[:_check_n] for v in sorted(_texts[p])
             if _rows_with[v] == 1 and v not in _in_holdout}
_CUT = {'session': "the session's time is nearly out and the rest is kept for the submit",
        'never': 'the submit after it takes nearly a whole cell'}
def _pid(prompt):
    return (prompt.system, prompt.user_template)
def _name(prompt):
    pid = _pid(prompt)
    if pid not in _names:
        # One past the highest: a restart restores only the names on the board.
        taken = [int(n[1:]) for n in _names.values() if n[1:].isdigit()]
        _names[pid] = 'BASE' if pid == _pid(BASE) else f'v{max(taken, default=0) + 1}'
    return _names[pid]
def _missing(prompt, rows):
    have = _held.get(_pid(prompt), {})
    # A record the provider never answered is asked again, as the answer cache would.
    return [p for p in rows if have.get(p, NO_REPLY) == NO_REPLY]
def _fill(prompt, rows):
    # What the answer cache holds costs no call and no time, so it is held before any
    # time is weighed, after a kernel restart too.
    have = _held.setdefault(_pid(prompt), {})
    todo = _missing(prompt, rows)
    if todo:
        found = _ask(prompt, _pristine_inputs['X_train'].iloc[todo].to_dict(orient='records'),
                     cached_only=True)
        have.update((p, a) for p, a in zip(todo, found) if a != NO_REPLY)
def _answers_on(prompt, rows, after=0):
    held = sum(a != NO_REPLY for a in _held.get(_pid(prompt), {}).values())
    out, stats = _ask_with_stats(prompt, _pristine_inputs['X_train'].iloc[rows],
                                 strict=False, after=after, held=held)
    # A refusal or a reply cut at the cap is the prompt's to fix, so it is said.
    if stats.refusals or stats.cut:
        print('ask:', stats.summary())
    _held.setdefault(_pid(prompt), {}).update(zip(rows, out))
def _held_on(prompt, size):
    have = _held.get(_pid(prompt), {})
    return [have.get(p, NO_REPLY) for p in _order[:size]]
def _paired(*answers):
    size = len(answers[0])
    truth = _pristine_inputs['y_train'].iloc[_order[:size]].tolist()
    kept = [i for i in range(size) if all(a[i] != NO_REPLY for a in answers)]
    if not kept:
        return [float('nan')] * len(answers), 0
    picked = [truth[i] for i in kept]
    scores = [_sign * _signed_score(picked, [a[i] for i in kept]) for a in answers]
    return scores, len(kept)
def _post(**row):
    with open(_BOARD_JSONL, 'a') as _f:
        _f.write(json.dumps({k: None if v != v else v for k, v in row.items()}) + chr(10))
def _rate():
    return _clock[0] / _clock[1] if _clock[1] and _clock[0] > 0 else None
def _unasked(prompts):
    # The most holdout records a submit of one of these would still ask; the cache
    # answers the rest.
    rows = _pristine_inputs['X_holdout'].to_dict(orient='records')
    return max(sum(a == NO_REPLY for a in _ask(p, rows, cached_only=True)) for p in prompts)
def _room(share_cell, prompts, todo, unasked):
    # (fresh calls that fit, the limit that binds), or (None, None) with no limit known.
    if not _cell_limit or _cell_began is None:
        return None, None
    if not _clock[1]:
        return 2 * _workers, 'cell'
    each = _rate()
    if each is None:
        return None, None
    now = _monotonic() - _cell_began
    spare = 0.1 * _cell_limit
    full = _cell_limit - spare
    submit = unasked * each
    # submit(best()) shares best()'s cell; a submit no cell can hold is cut whatever is kept.
    keep = submit if share_cell and submit <= full else 0.0
    if share_cell and full - keep < prompts * each:
        return 0, 'never'
    fits = int((full - now) / each)
    if keep and todo * each > full - now - keep:
        # Only the cell that ends the check keeps the submit, a fresh one taking the
        # overrun in its spare; an earlier cell leaves the last one what it can hold.
        last = int((full - keep) / each)
        if todo > last or now > spare / 2:
            fits = min(fits, todo - last)
    if not _session_limit:
        return max(0, fits), 'cell'
    # The coder starts a cell while the session has time left and lets it run to the cell
    # limit, so only the submit's cells before its last one are kept from the session.
    ahead = max(0, _ceil(submit / full) - 1) * _cell_limit
    left = int((_session_limit - _session_used - now - spare - ahead) / each)
    if left >= min(fits, todo):
        return max(0, fits), 'cell'
    if share_cell:
        # The submit starts in this cell right after the check, not in a fresh one.
        later = max(0, int((_session_limit - _session_used - spare) // _cell_limit))
        left = min(left, int(((later + 1) * full - submit - now) / each))
    return max(0, left), 'session'
def _grow(prompts, target, share_cell=False, submits=()):
    # Every prompt asked on the rows of the order up to target, in order, as far as the
    # time and the budget allow, a record the provider missed once more: the rows all of
    # them reached, and why it stopped short or None. The check (share_cell) admits each
    # pass only beside the rest of it and the submit after it, so it never spends the
    # submit's money.
    for p in prompts:
        _fill(p, _order[:target])
    todo = [(i, q) for i, p in enumerate(_order[:target]) for q in prompts if _missing(q, [p])]
    timed = _cell_limit and _cell_began is not None
    unasked = _unasked([*prompts, *submits]) if todo and (timed or share_cell) else 0
    done = 0
    while done < len(todo):
        fits, why = _room(share_cell, len(prompts), len(todo) - done, unasked)
        step = len(todo) - done if fits is None else min(fits, len(todo) - done)
        if step <= 0:
            return todo[done][0], why
        chunk = todo[done:done + step]
        left = len(todo) - done
        try:
            for q in prompts:
                rows = [_order[i] for i, r in chunk if r is q]
                if rows:
                    left -= len(rows)
                    _answers_on(q, rows, after=left + unasked if share_cell else 0)
        except PassTooBig as _big:
            _big.calls = max(_big.calls or 0, len(todo) - done)
            return todo[done][0], _big
        done += step
    return target, None
def _standing():
    return sorted(_ranked.values(), key=lambda r: (-_sign * r['score'], r['order']))
def _nth(k):
    if 10 <= k % 100 <= 20 or k % 10 > 3:
        return f'{k}th'
    return f'{k}' + ('th', 'st', 'nd', 'rd')[k % 10]
def _keep_rank(prompt, name, score):
    _ranked[_pid(prompt)] = {'prompt': prompt, 'name': name, 'score': score,
                             'order': -1 if name == 'BASE' else int(name[1:])}
def _restore():
    # A kernel restart empties the namespace and not the folder: the ranks come back from
    # the board, so best() still checks the session's own top 2.
    try:
        with open(_BOARD_JSONL) as _f:
            lines = _f.read().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            row = json.loads(line)
            if row.get('kind') != 'rank':
                continue
            prompt = Prompt(system=row['system'], user_template=row['user_template'])
            name = _names.setdefault(_pid(prompt), str(row['name']))
            if row.get('score') is not None:
                _keep_rank(prompt, name, float(row['score']))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return [r['name'] for r in _standing()]
def rank(prompt):
    if not isinstance(prompt, Prompt):
        raise TypeError(f'rank takes a Prompt, not {type(prompt).__name__}: build one with '
                        'Prompt(system=..., user_template=...)')
    text = prompt.system + chr(10) + prompt.user_template
    copied = [m for m in _measured if m in text
              and _re.search(r'(?<!\\w)' + _re.escape(m) + r'(?!\\w)', text)]
    if copied:
        print(f'rank warning: this prompt quotes {len({_measured[m] for m in copied})} measured '
              f'training row(s) word for word, e.g. {copied[0][:60]!r}; take few-shot examples '
              'from EXAMPLES, or its sample score stops predicting the holdout')
    name = _name(prompt)
    size, why = _grow([prompt], _base_n, submits=[r['prompt'] for r in _standing()[:2]])
    if isinstance(why, PassTooBig):
        raise PassTooBig(f'{why}; rank needs about {why.calls:,} calls; submit what you have',
                         why.fits, why.calls) from None
    if why == 'cell':
        print(f'rank: time ran out at {size:,} of {_base_n:,} records for {name}; send the same '
              f'cell {_GOES_ON}')
        raise TimeoutError(f'rank() stopped at {size:,} of {_base_n:,} records, before this '
                           "cell's time limit; send the same cell again")
    answers = _held_on(prompt, _base_n)
    (score,), n = _paired(answers)
    row = {'kind': 'rank', 'name': name, 'system': prompt.system,
           'user_template': prompt.user_template, 'score': score, 'n': n}
    cut = _CUT.get(why)
    if not n:
        print(f'sample score: none for {name}; ' + (
            f'{cut}, so it is not ranked' if cut else
            f'the provider answered none of its {_base_n} records, so it is not ranked'))
        _post(**row)
        return score
    _keep_rank(prompt, name, score)
    standing = [r['name'] for r in _standing()]
    missed = size - n
    gap = f' ({missed} the provider never answered)' if missed else ''
    short = f', not all {_base_n:,}: {cut}' if cut else ''
    print(f'sample score {score:.4f} for {name} on {n} records{gap}{short}; '
          f'{_nth(standing.index(name) + 1)} of {len(standing)} ranked so far')
    _post(**row)
    return score
def _submit_too_long(who):
    each = _rate()
    if not _cell_limit or _cell_began is None or each is None:
        return
    records = len(_pristine_inputs['X_holdout'])
    if records * each > 0.9 * _cell_limit:
        after = 'it' if who == 'best' else 'the check'
        print(f'{who}: the submit after {after} needs about {records * each:,.0f} s for '
              f'{records:,} holdout records at {each:.2f} s a call, more than one cell runs '
              f'({0.9 * _cell_limit:,.0f} s), so that cell will be cut while it submits; send '
              f'the same cell {_GOES_ON}')
def _top():
    return tuple(_pid(r['prompt']) for r in _standing()[:2])
def _picked(record):
    # What the check returned, and for which top 2: a later rank can change the top 2.
    _won['key'] = (_top(), _pid(record['prompt']))
    return record['prompt']
def _submitted(asked, win, *why):
    said = f"{win['name']} is submitted"
    if _pid(asked) != _pid(win['prompt']):
        said += f", not {_ranked[_pid(asked)]['name']}"
    return ', so '.join([*why, said])
def _check_top(asked=None):
    # The top-2 check, for best() and for a submit of a ranked prompt it has not picked.
    who = 'best' if asked is None else 'submit'
    if not _ranked:
        print('best: nothing is ranked yet, so this is BASE')
        return BASE
    if _pid(BASE) not in _ranked:
        try:
            rank(BASE)
        except PassTooBig as _big:
            print(f'{who}: BASE could not be ranked ({_big}), so the top 2 are of the prompts '
                  'ranked')
    top = _standing()[:2]
    if len(top) == 1:
        only = top[0]['name']
        print(f'best: only {only} is ranked, so this is {only}' if asked is None else
              'submit: ' + _submitted(asked, top[0], f'only {only} is ranked'))
        return _picked(top[0])
    keeper, other = sorted(top, key=lambda r: r['order'])
    _submit_too_long(who)
    size, why = _grow([r['prompt'] for r in top], _check_n, share_cell=True)
    if why == 'cell':
        what = '' if asked is None else 'checking the top 2 '
        print(f'{who}: time ran out {what}at {size} records; send the same cell {_GOES_ON}')
        raise TimeoutError(f"{who}() stopped at {size} records, before this cell's time limit; "
                           'send the same cell again')
    stopped = None
    if isinstance(why, PassTooBig):
        stopped = 'tuning budget'
        print(f'{who}: the tuning budget stopped the check at {size} records, so the submit '
              f'keeps what is left ({why})')
    elif why:
        stopped = 'time'
        print(f'{who}: {_CUT[why]}, so the top 2 are compared on the records both have')
    (kept, theirs), n = _paired(_held_on(keeper['prompt'], size), _held_on(other['prompt'], size))
    if not n:
        none = f"no record has an answer from both {keeper['name']} and {other['name']}"
        print(f"best: {none}, so {keeper['name']} stays" if asked is None else
              'submit: ' + _submitted(asked, keeper, none))
        return _picked(keeper)
    ahead = _sign * theirs > _sign * kept
    win, lose = (other, keeper) if ahead else (keeper, other)
    won, lost = (theirs, kept) if ahead else (kept, theirs)
    scores = f"{win['name']} {won:.4f}, {lose['name']} {lost:.4f}"
    tie = [f"a tie keeps {win['name']}"] if won == lost else []
    if asked is None:
        how = tie[0] if tie else f"{win['name']} wins"
        print(f'best: top 2 checked on {n} records: {scores}; {how}')
    else:
        print(f'submit: checked the top 2 first: {scores} on {n} records; '
              + _submitted(asked, win, *tie))
    _post(kind='best', name=win['name'], system=win['prompt'].system,
          user_template=win['prompt'].user_template, score=won, n=n,
          runner_up=lose['name'], runner_up_score=lost, stopped=stopped)
    return _picked(win)
def best():
    return _check_top()
_restored = _restore()
"""


# Prepended to every agent cell: restores the canonical inputs from the pristine
# snapshot taken in the preamble, so in-place mutation of X_train/y_train/X_holdout
# in one cell cannot leak into the next. Guarded so a stray preamble failure (no
# snapshot) degrades to a no-op instead of a NameError on every cell.
RESET_INPUTS = (
    "if '_pristine_inputs' in dir():\n"
    "    X_train = _pristine_inputs['X_train'].copy(); "
    "y_train = _pristine_inputs['y_train'].copy(); "
    "X_holdout = _pristine_inputs['X_holdout'].copy()\n"
)


def prompt_cell_prefix(used: float) -> str:
    """Prepended to every prompt cell: when the cell began and the kernel seconds the
    session has used before it, so rank() and best() stop asking before either limit,
    then the inputs restored."""
    return (
        f"_cell_began = __import__('time').monotonic(); _session_used = {used:.1f}\n" + RESET_INPUTS
    )


# Printed by a rank(), best() or submit that stopped for the cell's time limit with its
# answers cached; the coder lets the same cell run again after it.
GOES_ON = "again to finish, the answers so far are cached"


def fallback_baseline(task: str, *, with_proba: bool = False) -> str:
    """A host-authored floor submission, run when a session ends without a valid
    predictions file. A LINEAR model on purpose: the safety net must train in
    milliseconds under any thread weather. ``with_proba`` also writes
    `probabilities.csv`, or a probability metric would have an unscoreable net."""
    if task == "classification":
        import_line = "from sklearn.linear_model import LogisticRegression\n"
        model = "LogisticRegression(max_iter=1000, random_state=42)"
    else:
        import_line = "from sklearn.linear_model import Ridge\n"
        model = "Ridge(random_state=42)"
    # Probability metrics are classification-only, so a regression floor never needs it.
    proba_line = ""
    if with_proba and task == "classification":
        proba_line = (
            f"pd.DataFrame(_fb_model.predict_proba(_fb_Xh))"
            f".to_csv({PROBABILITIES_CSV!r}, index=False, header=False)\n"
        )
    return (
        "import pandas as pd\n"
        + import_line
        + "_fb_cats = X_train.select_dtypes(exclude='number').columns.tolist()\n"
        "_fb_Xt = pd.get_dummies(X_train, columns=_fb_cats)\n"
        "_fb_Xh = pd.get_dummies(X_holdout, columns=_fb_cats).reindex(columns=_fb_Xt.columns, fill_value=0)\n"
        "_fb_med = _fb_Xt.median()\n"
        "_fb_Xt = _fb_Xt.fillna(_fb_med)\n"
        "_fb_Xh = _fb_Xh.fillna(_fb_med)\n"
        f"_fb_model = {model}.fit(_fb_Xt, y_train)\n"
        f"pd.Series(_fb_model.predict(_fb_Xh)).to_csv({PREDICTIONS_CSV!r}, index=False, header=False)\n"
        + proba_line
        + "print('fallback baseline banked', len(_fb_Xh), 'predictions')\n"
    )


def submission_was_swapped(
    prompt_json: bytes | None, predictions: bytes | None, *, expected: int | None = None
) -> str | None:
    """Why the scored predictions are not the ones `submit()` produced, or None.

    `submit()` records the sha256 of the answers the model gave. If predictions.csv
    no longer matches, a later cell replaced it — a hardcoded rule, a lookup, a
    hand-edited file. That would score, and it would not be prompt engineering.
    The file is read as the scorer reads it, ``expected`` the holdout's size, so the
    answers fingerprinted are the ones scored.

    Absent fingerprint means an older or hand-written submission, which is not
    evidence of anything and passes.
    """
    if not prompt_json or not predictions:
        return None
    try:
        recorded = json.loads(prompt_json).get("answers_sha256")
    except (ValueError, TypeError, AttributeError):
        return None
    if not recorded:
        return None
    import hashlib

    rows = prediction_rows(predictions.decode(errors="replace"), expected=expected)
    actual = hashlib.sha256(chr(10).join(rows).encode()).hexdigest()
    if actual == recorded:
        return None
    return (
        "predictions.csv does not match the answers submit() produced, so the "
        "submitted predictions did not come from the model under test"
    )


def unreported_no_reply(
    prompt_json: bytes | None, predictions: bytes | None, *, expected: int | None = None
) -> str | None:
    """Why predictions.csv marks records as never answered that `submit()` did not
    report, or None. A record marked so is left out of the score, which a cell could
    use to drop the hard ones. ``expected``, the holdout's size, reads the rows as the
    scorer does."""
    from iterate.core.prompt_runtime import NO_REPLY

    rows = prediction_rows((predictions or b"").decode(errors="replace"), expected=expected)
    marked = {i for i, row in enumerate(rows) if row.strip() == NO_REPLY}
    if not marked:
        return None
    try:
        reported = set(json.loads(prompt_json or b"{}").get("no_reply_rows") or [])
    except (ValueError, TypeError, AttributeError):
        reported = set()
    if marked <= reported:
        return None
    return (
        f"predictions.csv marks {len(marked - reported)} records as never answered that "
        "submit() did not report, so they are not the provider's to leave out"
    )


def prompt_fallback_baseline() -> str:
    """The prompt path's floor submission: the baseline prompt's answers for every
    holdout row, read from the answer cache where `baseline()` left them, so the floor
    scores the baseline number. Where any of them is not there (the cache is off, the
    provider never answered a record at baseline or turned its request down, or the
    session is at a pair the baseline prompt was never asked at), the most common
    training answer for every row, and the cell says why.

    Never a model call. The tabular floor learned this the expensive way: it trained
    a gradient-boosted tree until a session died to fit-cell timeouts and the floor
    timed out with it. A floor made of LLM calls has exactly that shape, and it would
    be slowest in precisely the situation that triggers it: a session that already
    spent its budget on calls. A cached answer needs no model, no network and no time,
    and neither does the majority answer, which alone scores exactly 0.0 under f1
    where the positive class is not the majority.

    It writes prompt.json too, so a floored iteration still records what was being
    attempted rather than leaving a submission with no prompt behind it. It holds no
    answers fingerprint, so after a tuning budget stop the floor is not read as a
    finished `submit()` and scored.
    """
    return (
        "import json, pandas as pd\n"
        "try:\n"
        "    _fb_answers = _ask(BASELINE_PROMPT, X_holdout.to_dict(orient='records'), "
        "cached_only=True)\n"
        "    _fb_gap = sum(a == NO_REPLY for a in _fb_answers)\n"
        "    _fb_why = (f'{_fb_gap} of the {len(_fb_answers)} answers the baseline prompt '\n"
        "               'gave are not in the answer cache')\n"
        "except Exception as _fb_err:\n"
        "    _fb_gap = 1\n"
        "    _fb_why = (f'the answer cache could not be read ({type(_fb_err).__name__}: '\n"
        "               f'{_fb_err})')\n"
        "if _fb_gap:\n"
        "    _fb_answer = str(y_train.astype(str).value_counts().index[0])\n"
        "    _fb_answers = [_fb_answer] * len(X_holdout)\n"
        "    _fb_said = (f'fallback banked the majority answer {_fb_answer!r} for '\n"
        "                f'{len(X_holdout)} rows, since {_fb_why}')\n"
        "else:\n"
        "    _fb_said = (f'fallback banked what the baseline prompt answered for '\n"
        "                f'{len(_fb_answers)} holdout rows, from the answer cache, at no '\n"
        "                'model call')\n"
        f"pd.Series(_fb_answers).to_csv({PREDICTIONS_CSV!r}, index=False, header=False)\n"
        f"with open({PROMPT_JSON!r}, 'w') as _f:\n"
        "    json.dump(BASELINE_PROMPT.as_dict(), _f)\n"
        "print(_fb_said)\n"
    )


def vision_session_preamble() -> str:
    """The image session's opening cell: `start()` decodes the images, carves the
    validation fold and returns every name the agent's cells work with.

    No thread caps, unlike the tabular preamble: torch sizes its own pools, and the
    device variables are set inside `start` before torch is first imported.
    """
    return (
        "import json, random, numpy as np, pandas as pd\n"
        "random.seed(42); np.random.seed(42)\n"
        "from iterate.core import vision_session as _vs\n"
        "globals().update(_vs.start('.'))\n"
        f"with open({META_JSON!r}) as _f:\n"
        "    _meta = json.load(_f)\n"
        f"_train = pd.read_csv({TRAIN_CSV!r})\n"
        "X_train = _train.drop(columns=[_meta['target']])\n"
        "y_train = _train[_meta['target']]\n"
        f"X_holdout = pd.read_csv({HOLDOUT_CSV!r})  # FILE NAMES ONLY — labels held back\n"
        "_pristine_inputs = {'X_train': X_train.copy(), 'y_train': y_train.copy(), "
        "'X_holdout': X_holdout.copy()}\n"
        "def finish(*args, **kwargs):\n"
        "    print('finish is a tool call, not a Python function. This cell still ran; "
        "now invoke the finish tool to end the session.')\n" + IMPORT_WATCH
    )


def vision_notebook_setup(started_from: Mapping[str, Any] | None) -> str:
    """The one cell the host adds ahead of a delivered image session, so Run All starts
    where the session did.

    It writes the recipe the session departed from and clears what an earlier Run All
    left in the folder: the session's own state file, which would otherwise carry the
    last re-run's fit, and the submission files, which the keep-best guard reads and
    would hold a second Run All's fit against a first one's. `best_model.pt`, the
    delivered network, is not among them and is never touched.
    """
    from iterate.core.vision_session import SESSION_JSON

    stale = (SESSION_JSON, PREDICTIONS_CSV, PROBABILITIES_CSV, RECIPE_JSON, NETWORK_PT)
    recipe = (
        f"with open({INCUMBENT_JSON!r}, 'w') as _f:\n"
        f"    _f.write({json.dumps(dict(started_from), default=str)!r})\n"
        if started_from
        else ""
    )
    return (
        "# Written by iterate, not by the session: the recipe it started from, and a\n"
        "# clean slate so this Run All behaves like the first one.\n"
        "import os\n"
        + recipe
        + "for _stale in (\n"
        + "".join(f"    {name!r},\n" for name in stale)
        + "):\n"
        "    if os.path.exists(_stale):\n"
        "        os.remove(_stale)\n"
    )


# First statement of every image cell: frees the last cell's device memory and starts
# this cell's fit clock, then restores the three input frames. `__import__` rather than
# a name, so a cell that deleted SESSION or re-bound the helpers still gets them back.
VISION_CELL_PREFIX = (
    "__import__('iterate.core.vision_session').core.vision_session.begin_cell(globals())\n"
    + RESET_INPUTS
)


def vision_worked_example(task: str) -> list[str]:
    """The shape of a correct image cell, printed by `start()` once the task is known.

    Task-aware because the two versions differ at line one: a number to predict has no
    CLASSES to size the head with, and a cross-entropy loss will not train it.
    """
    common = [
        "",
        "HOW TO WORK, one fit per cell:",
        "  f = fit(backbone='resnet18')      # every lever you do not pass stays as it is",
        "  submit(f)                         # the holdout predictions THIS fit made",
        "  g = fit(image_size=128)           # same recipe, new size, same fold",
        "  print(g.val, 'vs', f.val)         # like for like: both scored on VAL_IDX",
        # Never indented by two spaces: the contract test reads the indented blocks as the
        # runnable cells, and a third block would mean a third cell to keep working.
        "fit(layers=[('conv', 32), ('pool',), ('linear', 256)]) trains that network from",
        "zero; fit(head=[('linear', 512), ('dropout', 0.5)]) puts those layers where the",
        "backbone's final layer was. Four names: conv, pool, dropout, linear.",
        "",
        "YOUR OWN MODEL, from any library research names:",
        "  import time, timm, torch",
        "  import torch.nn.functional as F",
        "  NAME = 'efficientnet_b0'",
    ]
    if task == "regression":
        body = [
            "  model = timm.create_model(NAME, pretrained=True, num_classes=1).to(DEVICE)",
            "  centre = float(labels[FIT_IDX].mean()); spread = float(labels[FIT_IDX].std())",
            "  opt = torch.optim.AdamW(model.parameters(), lr=3e-4)",
            "  t0 = time.perf_counter()",
            "  for epoch in range(3):",
            "      model.train()",
            "      for rows in batches(FIT_IDX, 64):",
            "          out = model(as_input(train_px[rows])).reshape(-1)",
            "          loss = F.mse_loss(out, (as_labels(rows) - centre) / spread)",
            "          opt.zero_grad(); loss.backward(); opt.step()",
            "      if seconds_left() < (time.perf_counter() - t0) / (epoch + 1):",
            "          break",
            "  val = predict(model, train_px[VAL_IDX]) * spread + centre",
            "  evaluate(val, model=NAME, image_size=IMAGE_SIZE, epochs=epoch + 1)",
            "  submit_numbers(predict(model, holdout_px) * spread + centre, model=NAME)",
            "",
            "Train on scaled labels, as fit() does, and give evaluate() and",
            "submit_numbers() numbers in the label's own units.",
        ]
    else:
        body = [
            "  model = timm.create_model(NAME, pretrained=True, "
            "num_classes=len(CLASSES)).to(DEVICE)",
            "  cfg = model.pretrained_cfg",
            "  size = cfg['input_size'][-1] if cfg.get('fixed_input_size') else IMAGE_SIZE",
            "  train_at_size, holdout_at_size = pixels(size)",
            "  opt = torch.optim.AdamW(model.parameters(), lr=3e-4)",
            "  t0 = time.perf_counter()",
            "  for epoch in range(3):",
            "      model.train()",
            "      for rows in batches(FIT_IDX, 64):",
            "          loss = F.cross_entropy(model(as_input(train_at_size[rows])), "
            "as_labels(rows))",
            "          opt.zero_grad(); loss.backward(); opt.step()",
            "      if seconds_left() < (time.perf_counter() - t0) / (epoch + 1):",
            "          break",
            "  evaluate(predict(model, train_at_size[VAL_IDX]), model=NAME, image_size=size, "
            "epochs=epoch + 1)",
            "  submit_probabilities(predict(model, holdout_at_size), model=NAME)",
        ]
    return [
        *common,
        *body,
        "",
        "model=NAME is REQUIRED on evaluate, submit_probabilities and submit_numbers:",
        "it is how this run records which model was tried.",
        "predict() reads .logits for you, so a Hugging Face model works as it is.",
        "",
    ]


def vision_fallback_baseline() -> str:
    """The image floor: the most common training class, or the training mean, for every
    holdout image, with class-share probabilities.

    It reads only the three files the host wrote, so it cannot fail on the device, the
    network or a spent fit budget — which is exactly the state a session is in when the
    floor fires.
    """
    return (
        "import json, numpy as np, pandas as pd\n"
        f"with open({META_JSON!r}) as _f:\n"
        "    _fb_meta = json.load(_f)\n"
        f"_fb_y = pd.read_csv({TRAIN_CSV!r})[_fb_meta['target']]\n"
        f"_fb_n = len(pd.read_csv({HOLDOUT_CSV!r}))\n"
        "if _fb_meta['task'] == 'regression':\n"
        "    _fb_pred = [float(_fb_y.astype(float).mean())] * _fb_n\n"
        "else:\n"
        "    _fb_classes = _fb_meta['classes']\n"
        "    _fb_share = _fb_y.astype(str).value_counts(normalize=True)\n"
        "    _fb_p = np.array([_fb_share.get(str(c), 0.0) for c in _fb_classes])\n"
        "    _fb_p = _fb_p / _fb_p.sum()\n"
        "    pd.DataFrame(np.tile(_fb_p, (_fb_n, 1)))"
        f".to_csv({PROBABILITIES_CSV!r}, index=False, header=False)\n"
        "    _fb_pred = [_fb_classes[int(_fb_p.argmax())]] * _fb_n\n"
        f"pd.Series(_fb_pred).to_csv({PREDICTIONS_CSV!r}, index=False, header=False)\n"
        "print('fallback banked', _fb_pred[0], 'for', _fb_n, 'holdout images')\n"
    )


def validate_train_and_predict(code: str) -> str | None:
    """Static check of a generated snippet; returns an error reason or ``None`` if OK.

    Catches the cheap-to-detect mistakes (won't parse, no `train_and_predict`,
    wrong arity) before we ever spend a run on it, so the proposer can re-prompt
    with a precise reason instead of burning an iteration on a doomed script.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"code did not parse: {exc}"
    func = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ENTRY_POINT),
        None,
    )
    if func is None:
        return f"no top-level function named {ENTRY_POINT!r} was defined"
    n_positional = len(func.args.posonlyargs) + len(func.args.args)
    if n_positional < 3 and func.args.vararg is None:
        return f"{ENTRY_POINT} must accept (X_train, y_train, X_holdout)"
    return None


# Pure plumbing / containers — instantiated but not informative about the approach.
_NON_COMPONENT = frozenset(
    {"Pipeline", "ColumnTransformer", "FeatureUnion", "DataFrame", "Series", "ndarray", "array"}
)


def components_used(code: str) -> list[str]:
    """The class-like components a snippet instantiates — preprocessors, encoders,
    feature selectors, the estimator — in source order, deduped.

    A deterministic fingerprint of WHAT an attempt actually did (not just the model
    it named), so the proposer can see prior *preprocessing* and choose something
    genuinely different instead of repeating impute+one-hot every time. Catches
    CapWords classes (e.g. SimpleImputer, OneHotEncoder, StandardScaler,
    TargetEncoder, HistGradientBoostingClassifier); function-style helpers like
    ``pd.get_dummies`` are not captured (a known minor gap).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    calls: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):  # walk is breadth-first, so re-sort by source position
        if isinstance(node, ast.Call):
            name = _called_name(node.func)
            if name and name[0].isupper() and name not in _NON_COMPONENT:
                calls.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), name))
    seen: dict[str, None] = {}  # source-ordered, deduped
    for _, _, name in sorted(calls):
        seen.setdefault(name, None)
    return list(seen)


def _called_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


_INSTALLER = re.compile(
    r"(?<![\w.-])(?:pip[\d.]*|pipx|pipenv|poetry|pdm|rye|pixi|hatch|uvx?|conda|mamba|micromamba"
    r"|ensurepip)(?![\w-])|-m\s*pip\b"
)
_INSTALL_VERB = re.compile(
    r"(?<![\w-])(?:install|add|sync|download|inject|upgrade|update|create|run|--with|-U)(?![\w-])"
)
_INSTALLER_MODULES = frozenset({"pip", "ensurepip"})
_SPAWN_MODULES = frozenset({"subprocess", "pty", "runpy"})
_OS_MODULES = frozenset({"os", "posix", "nt"})
_OS_SPAWNS = frozenset(
    {
        "system",
        "popen",
        "posix_spawn",
        "posix_spawnp",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
    }
)
_MAGICS = frozenset({"run_line_magic", "run_cell_magic"})
_SHELL_CALLS = _MAGICS | {"getoutput", "create_subprocess_exec", "create_subprocess_shell"}
_SPAWN_NAMES = _OS_SPAWNS | _SHELL_CALLS
# Magics that time, capture or configure Python code: their text is judged as a cell.
_CODE_MAGICS = frozenset(
    {"time", "timeit", "capture", "prun", "matplotlib", "load_ext", "autoreload", "config"}
)
_MAGIC_OPTIONS = re.compile(r"^\s*(?:-[A-Za-z]+\s*(?:\d+\s+)?)*")
_LOADERS = frozenset({"import_module", "__import__", "run_module", "find_spec", "load_module"})
_EVALUATORS = frozenset({"exec", "eval", "compile"})


@dataclass(frozen=True)
class InstallerCell:
    """Why a cell counts as an installer. ``query`` is set when it only asks what is
    installed (``!pip list``): still refused, with a pointer at importlib.metadata."""

    evidence: str
    query: bool


def _module_root(name: str | None) -> str:
    return (name or "").split(".", 1)[0]


def _const_str(node: ast.expr) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        return node.value.decode(errors="replace")
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_platform_system(node: ast.Attribute) -> bool:
    return isinstance(node.value, ast.Name) and (node.value.id, node.attr) == ("platform", "system")


def _literal_strings(call: ast.Call) -> list[str] | None:
    """The strings a call's arguments hold when every argument is a plain literal that
    interpolates nothing (IPython expands ``{name}`` and ``$name``), else None."""
    out: list[str] = []
    for arg in (*call.args, *(k.value for k in call.keywords)):
        for node in ast.walk(arg):
            if (text := _text(node)) is not None:
                if "{" in text or "$" in text:
                    return None
                out.append(text)
            elif not isinstance(node, (ast.Constant, ast.List, ast.Tuple, ast.expr_context)):
                return None
    return out


def _parsed(code: str) -> ast.Module | None:
    from IPython.core.inputtransformer2 import TransformerManager

    try:
        return ast.parse(TransformerManager().transform_cell(code))  # type: ignore[no-untyped-call]
    except SyntaxError:
        return None


def runs_installer(code: str) -> InstallerCell | None:
    """Judged on the whole IPython-transformed cell: a process spawner plus an installer
    name in a string it can reach, or any load of pip. A spawner called with plain
    literals reaches only those; any other spawner reaches every string in the cell. A
    name check, not a boundary: an installer name built from pieces, an obfuscated call
    (``vars(os)['system']``, an aliased ``exec``, ctypes) and a script one cell writes
    and the next runs all pass. A cell that does not parse runs nothing, so it is not
    judged."""
    tree = _parsed(code)
    return None if tree is None else _installer_in(tree)


def _installer_in(tree: ast.Module) -> InstallerCell | None:
    strings: list[str] = []
    spawners: list[tuple[str, list[str] | None]] = []
    funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _module_root(alias.name) in _INSTALLER_MODULES:
                    return InstallerCell(f"import {alias.name}", query=False)
                if _module_root(alias.name) in _SPAWN_MODULES:
                    spawners.append((f"import {alias.name}", None))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            root = _module_root(node.module)
            if root in _INSTALLER_MODULES:
                return InstallerCell(f"from {node.module} import", query=False)
            names = {a.name for a in node.names}
            if (
                root in _SPAWN_MODULES
                or (root in _OS_MODULES and "*" in names)
                or (root != "platform" and names & _SPAWN_NAMES)
            ):
                spawners.append((f"from {node.module} import", None))
        elif isinstance(node, ast.Attribute):
            # Uncalled, only a module's own spawn function counts: X_train.system is a column.
            if (
                id(node) not in funcs
                and node.attr in _SPAWN_NAMES
                and isinstance(node.value, ast.Name)
                and node.value.id in _OS_MODULES
            ):
                spawners.append((node.attr, None))
        elif isinstance(node, ast.Name) and node.id in _SPAWN_MODULES:
            spawners.append((node.id, None))
        elif isinstance(node, ast.Call):
            called = _called_name(node.func)
            first = _const_str(node.args[0]) if node.args else None
            if (
                called in _LOADERS
                and first is not None
                and _module_root(first) in _INSTALLER_MODULES
            ):
                return InstallerCell(f"loads {first!r}", query=False)
            if called in _EVALUATORS and first is not None and (inner := runs_installer(first)):
                return InstallerCell(f"{called} of {inner.evidence}", query=inner.query)
            if called == "getattr" and len(node.args) > 1:
                attr = _const_str(node.args[1])
                if attr in _SPAWN_NAMES:
                    spawners.append((f"getattr {attr}", None))
            if called not in _SPAWN_NAMES or (
                isinstance(node.func, ast.Attribute) and _is_platform_system(node.func)
            ):
                continue
            if called in _MAGICS and first in _CODE_MAGICS:
                lines = [_const_str(a) for a in node.args[1:]]
                bodies = [None if t is None else _parsed(_MAGIC_OPTIONS.sub("", t)) for t in lines]
                if all(body is not None for body in bodies):
                    for body in bodies:
                        if body is not None and (inner := _installer_in(body)):
                            return InstallerCell(f"%{first} of {inner.evidence}", inner.query)
                    continue
            spawners.append((str(called), _literal_strings(node)))
        if (text := _text(node)) is not None:
            if _module_root(text) in _SPAWN_MODULES:
                spawners.append((text, None))
            strings.append(text)
    if not spawners:
        return None
    anywhere = next((evidence for evidence, reach in spawners if reach is None), None)
    reached: list[tuple[str, list[str] | None]] = (
        [(anywhere, strings)] if anywhere is not None else spawners
    )
    for evidence, texts in reached:
        for text in texts or ():
            if found := _INSTALLER.search(text):
                query = not any(_INSTALL_VERB.search(t) for t in texts or ())
                return InstallerCell(f"{evidence} with {found.group().strip()!r}", query=query)
    return None


def package_for_import(import_name: str) -> str:
    """The pip distribution name for a top-level import (e.g. 'sklearn'→'scikit-learn'),
    falling back to the import name. Used for install-on-demand of a missing module."""
    return _IMPORT_TO_PACKAGE.get(import_name.split(".", 1)[0], import_name.split(".", 1)[0])


def required_imports(code: str) -> list[str]:
    """The pip distributions a snippet needs: top-level imports, minus the stdlib.

    Deterministic (a plain AST walk, no LLM). Import names are mapped to their
    distribution name via `_IMPORT_TO_PACKAGE` where the two differ; unknown names
    fall back to themselves. Relative imports are ignored. See the note on
    `_IMPORT_TO_PACKAGE`: the resolve-and-install architecture is provisional.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".", 1)[0])
    return sorted(
        {_IMPORT_TO_PACKAGE.get(m, m) for m in modules if m not in sys.stdlib_module_names}
    )


def build_inputs(dataset: TabularDataset) -> dict[str, bytes]:
    """The files handed to the runner: train (with target), holdout FEATURES, meta.

    The holdout target is never written — it stays host-side for scoring, so the
    sealed holdout cannot leak through the sandbox boundary.
    """
    meta = {
        "target": dataset.target,
        "task": task_for_metric_safe(dataset),
        "features": list(dataset.features),
    }
    return {
        TRAIN_CSV: _train_csv(dataset),
        HOLDOUT_CSV: dataset.test_features.to_csv(index=False).encode(),
        META_JSON: json.dumps(meta).encode(),
    }


def _train_csv(dataset: TabularDataset) -> bytes:
    train = dataset.train_features.copy()
    train[dataset.target] = dataset.train_target.to_numpy()
    text: str = train.to_csv(index=False)
    return text.encode()


def kernel_train_frame(dataset: TabularDataset) -> pd.DataFrame:
    """The training rows as a session reads train.csv, target column included: what the
    host draws the sample from and renders records with, so its answers are filed
    under the keys the session's are."""
    import io

    import pandas as pd

    return pd.read_csv(io.BytesIO(_train_csv(dataset)))


def session_labels(train_csv: bytes, target: str) -> list[Any]:
    """The labels as a session reads them from train.csv: numbers again, where a word in
    the holdout made the host hold them as text."""
    import pandas as pd

    labels: list[Any] = (
        pd.read_csv(io.BytesIO(train_csv), usecols=[target])[target].unique().tolist()
    )
    return labels


def kernel_holdout_frame(dataset: TabularDataset) -> pd.DataFrame:
    """The holdout's features as a session reads holdout.csv: what a host pass renders
    them from, so a later submit at the same pair, and a delivered Run All, find its
    answers under the same keys."""
    import io

    import pandas as pd

    return pd.read_csv(io.BytesIO(dataset.test_features.to_csv(index=False).encode()))


def switch_cells(prompt: Mapping[str, Any]) -> list[str]:
    """A switch's notebook after its setup cell: the prompt the loop asked at this pair,
    unchanged, and one submit of it, whose answers the switch left in the cache."""
    return [
        "# The best prompt so far, asked unchanged at this model and settings.\n"
        f"PROMPT = Prompt(system={str(prompt.get('system') or '')!r}, "
        f"user_template={str(prompt.get('user_template') or '')!r})",
        "answers = submit(PROMPT)",
    ]


def task_for_metric_safe(dataset: TabularDataset) -> str:
    """The task as the loader decided it, conveyed to the session through meta.json."""
    return dataset.task


def parse_probabilities(
    probabilities_csv: bytes | None, *, expected: int, labels: int | None = None
) -> list[list[float]]:
    """Parse `probabilities.csv` into rows of floats. Raises ValueError with a
    reason the agent can act on.

    One value per line for binary (the positive class), or one comma-separated
    value per class for multiclass. Shape agreement with the label set is checked
    downstream by `core.scoring`, which owns what each shape means. ``labels``, how
    many the training rows hold, refuses any other shape here, while a session can
    still mend it.
    """
    # `is None` rather than falsy: a zero-byte file exists and "was not found" would
    # send the agent looking for a write bug it doesn't have.
    if probabilities_csv is None:
        raise ValueError(f"{PROBABILITIES_CSV} was not found in the working directory")
    raw = probabilities_csv.decode(errors="replace").strip()
    if not raw:
        raise ValueError(f"{PROBABILITIES_CSV} is empty")
    lines = raw.splitlines()
    if len(lines) != expected:
        raise ValueError(
            f"expected {expected} probability rows (one per holdout row), found {len(lines)}"
        )
    rows: list[list[float]] = []
    for n, line in enumerate(lines, start=1):
        try:
            rows.append([float(part) for part in line.split(",")])
        except ValueError:
            raise ValueError(
                f"{PROBABILITIES_CSV} line {n} is not numeric: {line[:40]!r}. Write raw "
                "probabilities, not labels, with index=False and header=False"
            ) from None
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"{PROBABILITIES_CSV} rows have inconsistent widths: {sorted(widths)}")
    width = len(rows[0])
    if labels is not None and width != labels and not (width == 1 and labels <= 2):
        raise ValueError(
            f"{PROBABILITIES_CSV} has {width} value(s) a line and the target has {labels} labels; "
            "write predict_proba whole, one value per label on every line"
        )
    return rows


# Prints how many lines the cell before it has behind the one at which it failed or was stopped,
# -1 where nobody can tell.
STOOD_AT = (
    "print(next((len(__import__('linecache').getlines(frame.f_code.co_filename)) - line "
    "for frame, line in __import__('traceback').walk_tb(getattr(__import__('sys'), "
    "'last_traceback', None)) if frame.f_globals is globals()), -1))\n"
    "__import__('sys').last_traceback = None"
)
_SUBMITS = frozenset({"submit", "submit_probabilities", "submit_numbers"})
_WRITERS = frozenset({"to_csv", "savetxt", "write_text", "tofile"})
_MOVERS = frozenset({"rename", "replace", "move", "copy", "copyfile"})
_ASKS = frozenset({"predict", "predict_proba"})
_TRAINS = re.compile(r"(?:^|_)(?:fit|train)")
# Methods that change the object they are called on.
_CHANGERS = frozenset(
    {"append", "extend", "fit", "fit_transform", "insert", "partial_fit", "pop", "remove"}
    | {"set_params", "sort", "update"}
)
# The names RESET_INPUTS sets in front of every cell.
_FRAMES = frozenset({"X_train", "y_train", "X_holdout"})


def _calls_in(tree: ast.AST, *, surely: bool = False) -> Iterator[ast.Call]:
    """The calls in a piece of code. ``surely``: none under an ``if``, which may not be made."""
    left = [tree]
    while left:
        node = left.pop()
        if isinstance(node, ast.Call):
            yield node
        if not (surely and isinstance(node, ast.If)):
            left += ast.iter_child_nodes(node)


def names_the_answers(code: str) -> bool:
    """Whether a cell names their file, or submits as a photo and a prompt session do."""
    return PREDICTIONS_CSV in code or any(f"{name}(" in code for name in _SUBMITS)


def writes_the_answers(code: str) -> bool:
    """Whether a cell that ran to its end wrote them for sure, so not under an ``if``."""
    return any(_writes(part, surely=True) for part in _statements(code))


def _writes(part: ast.stmt, *, surely: bool = False) -> bool:
    """Whether a statement writes the answers. One that prints the file's name or reads the
    file does not, nor one that only defines a function."""
    if isinstance(part, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return False
    for call in _calls_in(part, surely=surely):
        name = _called_name(call.func)
        # The submit of a thread pool is a method.
        if name in _SUBMITS and isinstance(call.func, ast.Name):
            return True
        if name in _MOVERS and call.args and PREDICTIONS_CSV in ast.unparse(call.args[-1]):
            return True
        said = (_const_str(each) for each in (*call.args, *(k.value for k in call.keywords)))
        opened = name == "open" and any(how in ("w", "wt", "w+", "a", "x") for how in said)
        if (opened or name in _WRITERS) and PREDICTIONS_CSV in ast.unparse(call):
            return True
    return False


def _placed(code: str) -> list[tuple[ast.stmt, int, int]]:
    """A cell's statements, each with its first and its last line."""
    # IPython takes empty lines off the top of a cell before it counts.
    blank = next((n for n, line in enumerate(code.splitlines()) if line.strip()), 0)
    return [
        (part, blank + part.lineno, blank + (part.end_lineno or part.lineno))
        for part in _statements(code)
    ]


def lines_that_ran(code: str, stood: int) -> tuple[int, int]:
    """How many lines of a cell there are up to the last statement that ran to its end, and up to
    the end of the next one, which did not. ``stood``: the line at which the cell failed or was
    stopped, 0 where nobody can tell, and then both are 0."""
    ends = [last for _, _, last in _placed(code)]
    ran = max((last for last in ends if last < stood), default=0)
    return ran, min((last for last in ends if last >= stood > 0), default=0)


def half_done(code: str, *, training: bool) -> set[str]:
    """The names that a statement can have changed although it did not run to its end: a block
    sets them as it goes. ``training``: it was stopped on a photo run, where what a call was
    handed is a network, trained as far as it had come."""
    parts = _statements(code)
    if training:
        called = {_called_name(call.func) for part in parts for call in _calls_in(part)}
        return _changed_by(parts) | _read_by(parts) - called
    plain = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    return _changed_by(p for p in parts if hasattr(p, "body") and not isinstance(p, plain))


def has_a_loop(code: str) -> bool:
    """Whether a piece of code loops, as a training written by hand does."""
    tree = _parsed(code)
    return tree is not None and any(isinstance(n, ast.For | ast.While) for n in ast.walk(tree))


def lines_to_the_write(code: str, stood: int) -> int:
    """How many lines of a cell there are up to the statement that wrote the answers, its own
    among them. ``stood``: the line at which the cell failed or was stopped, 0 where nobody can
    tell, and then the first statement that writes them is taken. All its lines where none is
    seen to write them."""
    writes = [(first, last) for part, first, last in _placed(code) if _writes(part)]
    begun = [each for each in writes if each[0] <= stood] or writes[:1]
    return begun[-1][1] if begun else len(code.splitlines())


def _statements(code: str) -> list[ast.stmt]:
    tree = _parsed(code)
    return tree.body if tree is not None else []


def _steps(parts: Sequence[ast.stmt]) -> list[dis.Instruction]:
    """What statements do, in the order they do it. None where they do not compile."""
    try:
        return [*dis.get_instructions(compile(ast.Module([*parts], []), "<cell>", "exec"))]
    except (SyntaxError, ValueError):
        return []


def _base(node: ast.expr) -> set[str]:
    """The name in front of ``df.loc[rows, "a"]`` or ``steps["model"].coef_``, if there is one."""
    while isinstance(node, ast.Attribute | ast.Subscript):
        node = node.value
    return {node.id} if isinstance(node, ast.Name) else set()


def _set_by(part: ast.stmt) -> set[str]:
    """The names a statement sets, or a part of what they stand for."""
    made = {str(step.argval) for step in _steps([part]) if step.opname == "STORE_NAME"}
    for node in ast.walk(part):
        if isinstance(node, ast.Attribute | ast.Subscript) and isinstance(node.ctx, ast.Store):
            made |= _base(node)
    return made


def _changed_by(parts: Iterable[ast.stmt]) -> set[str]:
    """The names that stand for something else behind these statements. On a prompt run rank()
    changes what best() gives."""
    made: set[str] = set()
    for part in parts:
        made |= _set_by(part)
        for call in _calls_in(part):
            name = _called_name(call.func)
            if name == "rank":
                made.add("best")
            elif name in _CHANGERS or any(each.arg == "inplace" for each in call.keywords):
                made |= _base(call.func) - {name}
    return made


def changes(code: str) -> set[str]:
    """The names that stand for something else once a cell has run. What it does to the
    session's own frames ends with it."""
    return _changed_by(_statements(code)) - _FRAMES


def _read_inside(code: CodeType) -> set[str]:
    """The names of the session that a function or a class body reads."""
    read: set[str] = set()
    for step in dis.get_instructions(code):
        if step.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            read.add(str(step.argval))
        elif isinstance(step.argval, CodeType):
            read |= _read_inside(step.argval)
    return read


def _read_by(parts: Sequence[ast.stmt]) -> set[str]:
    """The names statements read before they set them themselves."""
    read: set[str] = set()
    made: set[str] = set()
    for step in _steps(parts):
        if step.opname == "STORE_NAME":
            made.add(str(step.argval))
        elif step.opname == "LOAD_NAME":
            read |= {str(step.argval)} - made
        elif isinstance(step.argval, CodeType):
            read |= _read_inside(step.argval) - made
    return read


def reads(code: str) -> set[str]:
    """The names a cell reads before it sets them itself."""
    return _read_by(_statements(code))


def _led_to_the_write(parts: Sequence[ast.stmt]) -> list[ast.stmt]:
    """Of statements that end with the write, those that set what it reads, the last one first."""
    led: list[ast.stmt] = []
    read: set[str] = set()
    for part in reversed(parts):
        if not led or _set_by(part) & read:
            led.append(part)
            read |= _read_by([part])
    return led


def _trains(asked: ast.Call, makers: Collection[str]) -> bool:
    """Whether a call like ``GridSearchCV(...).fit(X, y).predict(X_holdout)``, or one inside it,
    trains the model it asks. ``makers``: the session's own functions that train one."""
    for call in _calls_in(asked):
        if isinstance(call.func, ast.Attribute) and call.func.attr in _ASKS:
            names = [_called_name(made.func) or "" for made in _calls_in(call.func.value)]
            if any(name in makers or _TRAINS.search(name) for name in names):
                return True
    return False


def asks_for_probabilities(
    cells: Sequence[str], wrote: int | None = None
) -> list[tuple[str, bool]]:
    """A cell for each call that can have made the answers of a finished session, the likeliest
    first: the same model asked for the probabilities of the same rows. ``cells``: what the
    session ran, read up to the last statement that writes the answers. ``wrote``: which of them
    wrote them last, where that is known, not one that only could have. Those marked True led
    to that write, and a call comes before one inside it. The rest comes behind them, for the
    way can lead through a cell that failed, which is not among these. No model is trained
    again: where one on the way would be, or could be where no write is seen, the list ends. A
    call that reads a name which stands for something else since the write is not asked."""
    writes = [i for i, code in enumerate(cells) if any(map(_writes, _statements(code)))]
    if wrote is not None:
        writes = [wrote] if wrote in writes else []
    names = [i for i, code in enumerate(cells) if PREDICTIONS_CSV in code]
    last = max(writes or names, default=-1) if wrote is None else wrote
    ran = [_statements(code) for code in cells[: last + 1]]
    behind = set().union(*map(changes, cells[last + 1 :]))
    if writes:
        end = max(n for n, part in enumerate(ran[-1], 1) if _writes(part))
        behind |= _changed_by(ran[-1][end:])
        del ran[-1][end:]
    parts = [part for body in ran for part in body]
    makers = {
        part.name
        for part in parts
        if isinstance(part, ast.FunctionDef)
        and any(_TRAINS.search(_called_name(call.func) or "") for call in _calls_in(part))
    }

    def asked_in(some: Iterable[ast.stmt]) -> Iterator[str]:
        for part in some:
            calls = []
            for node in _calls_in(part):
                if not isinstance(node.func, ast.Attribute) or node.func.attr not in _ASKS:
                    continue
                model = ast.NamedExpr(ast.Name("_asked_of", ast.Store()), node.func.value)
                asked = ast.Attribute(model, "predict_proba", ast.Load())
                call = ast.unparse(ast.Call(asked, node.args, node.keywords))
                ends = (node.end_lineno or 0, node.end_col_offset or 0)
                trains = _trains(node, makers)
                asks_of = _read_by([ast.copy_location(ast.Expr(node), node)])
                if trains or not behind & asks_of:
                    calls.append((*ends, "" if trains else call))
            yield from (call for *_, call in sorted(calls, reverse=True))

    asks = dict.fromkeys(asked_in(_led_to_the_write(parts) if writes else ()), True)
    rest = asked_in(reversed(parts))
    if "" in asks:
        asks = dict.fromkeys(itertools.takewhile(bool, asks), True)
    else:
        for ask in filter(None, rest) if writes else itertools.takewhile(bool, rest):
            asks.setdefault(ask, False)
    # Of a model that learned numbers in place of the labels, the answers tell which column is
    # whose, but not where they leave two labels out: those two can stand the other way round.
    # Rows of a float32 model are too far off 1 for scikit-learn, which then warns on the host.
    asking = [
        f"_asked = __import__('pandas').DataFrame({ask}, dtype=float)\n"
        "if (_asked.idxmax(axis=1).nunique() > _asked.shape[1] - 2\n"
        "        or list(_asked_of.classes_) == sorted(_pristine_inputs['y_train'].unique())):\n"
        "    _asked.div(_asked.sum(axis=1), axis=0)"
        f".to_csv({ASKED_PROBABILITIES_CSV!r}, index=False, header=False)"
        for ask in asks
    ]
    return list(zip(asking, asks.values(), strict=True))


def give_the_answers(
    probabilities_csv: bytes | None,
    predictions_csv: bytes,
    dataset: TabularDataset,
    *,
    own: bool = False,
) -> bool:
    """Whether these probabilities, a column for each label in the labels' own order, say
    exactly the answers handed in: by the likeliest label or, of two, by one cut-off. ``own``:
    the coder wrote them, and of two labels it can write the last one's column alone."""
    import numpy as np

    lines = prediction_rows(predictions_csv.decode(errors="replace"), expected=dataset.n_test)
    labels = np.unique(np.asarray(dataset.train_target)).tolist()
    try:
        answers = read_predictions(lines, dataset.train_target, task="classification")
        rows = np.asarray(parse_probabilities(probabilities_csv, expected=len(answers)))
    except ValueError:
        return False
    if own and rows.shape[1] == 1 and len(labels) == 2:
        rows = np.column_stack([1 - rows, rows])
    if rows.shape[1] != len(labels) or not ((rows >= 0) & (rows <= 1)).all():
        return False
    said = np.array([labels.index(answer) for answer in answers])
    if (rows.argmax(axis=1) == said).all():
        return True
    if len(labels) != 2:
        return False
    called, others = rows[said == 1, 1], rows[said == 0, 1]
    return bool(len(called) and len(others) and called.min() > others.max())


def prediction_rows(text: str, *, expected: int | None = None) -> list[str]:
    """One prediction per row. A file pandas wrote, as every writer in iterate does,
    reads back exactly: a value with a comma, a quote, a line break or a space at
    either end comes back as written, and only the line ends after the last row go.
    A hand-written file of plain lines reads one value a line unless a value opens
    with a double quote. A row left unquoted, commas and all, is one prediction, and
    a file only plain lines give ``expected`` rows is read as plain lines."""
    text = text.rstrip("\r\n")
    try:
        rows = [",".join(row) for row in csv.reader(io.StringIO(text))]
    except csv.Error:
        return text.splitlines()
    if expected is not None and len(rows) != expected:
        lines = text.splitlines()
        if len(lines) == expected:
            return lines
    return rows


def score_predictions(
    dataset: TabularDataset,
    predictions_csv: bytes | None,
    *,
    metric: str,
    experiment_id: str,
    probabilities_csv: bytes | None = None,
    average: str | None = None,
    open_vocabulary: bool = False,
    also: Sequence[str] = (),
) -> ExperimentResult:
    """Score a script's predictions against the held-back holdout labels.

    `open_vocabulary` (the prompt path) takes an answer outside the target's values as
    a wrong one, where a table or a picture run refuses the file. A missing or malformed
    predictions file is a captured failure, never an exception. A bad probability
    file sinks the experiment only when the primary metric needs probabilities.
    """
    if not predictions_csv:
        return _failed(experiment_id, "no predictions file produced")
    raw = predictions_csv.decode(errors="replace")
    if not raw.strip():
        return _failed(experiment_id, "predictions file was empty")
    expected = dataset.n_test
    preds = prediction_rows(raw, expected=expected)
    if len(preds) != expected:
        return _failed(experiment_id, f"expected {expected} predictions, got {len(preds)}")
    truth = dataset.test_target
    artifacts: dict[str, str] = {}
    kept: list[int] | None = None
    if open_vocabulary:
        from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE

        average = pass_average(average, metric, truth)

        # A record the provider never answered is left out of the score, and kept in
        # order so another pass can be compared on the records both got an answer for.
        # That comparison reads a marker exactly, so one a cell wrote with spaces around
        # it is stored without them.
        preds = [p.strip() if p.strip() in (NO_REPLY, UNPARSEABLE) else p for p in preds]
        artifacts[ANSWERS_JSON] = json.dumps(preds)
        kept = [i for i, p in enumerate(preds) if p != NO_REPLY]
        if (expected - len(kept)) * 5 > expected:
            return _failed(
                experiment_id,
                f"the provider did not answer {expected - len(kept)} of {expected} records; "
                "more than one in five is too many to score",
            )
        # As the host does: every record unusable is a broken pass, not a score of 0.
        if all(preds[i] == UNPARSEABLE for i in kept):
            return _failed(experiment_id, "every record came back unusable")
        if len(kept) < expected:
            preds, truth = [preds[i] for i in kept], truth.iloc[kept]
        else:
            kept = None

    needs_proba = requires_proba(metric)
    y_proba: list[list[float]] | list[float] | None = None
    if needs_proba or (probabilities_csv is not None and dataset.same_labels):
        try:
            rows = parse_probabilities(probabilities_csv, expected=expected)
            if kept is not None:
                rows = [rows[i] for i in kept]
            y_proba = [row[0] for row in rows] if len(rows[0]) == 1 else rows
        except ValueError as exc:
            if needs_proba:
                return _failed(experiment_id, f"{metric} needs probabilities: {exc}")
            y_proba = None

    # Coercing + scoring can fail on garbage predictions (wrong dtype, non-numeric
    # values for a numeric target, a label the metric can't handle). That's the
    # agent's code being wrong, not ours — capture it as a failed experiment (and
    # feed the reason back) rather than letting it crash the loop.
    try:
        task = task_for_metric(metric)
        if open_vocabulary:
            y_true, y_pred = as_the_host_scores(preds, truth, dataset, task=task)
        else:
            y_true = truth.to_numpy()
            y_pred = read_predictions(preds, dataset.train_target, task=task)
            artifacts[ANSWERS_JSON] = json.dumps(y_pred)
        values = score(
            task,
            y_true,
            y_pred,
            y_proba=y_proba,
            average=average,
            include=(metric, *also),
            open_vocabulary=open_vocabulary,
        )
    except Exception as exc:
        if y_proba is not None and not needs_proba:
            # A malformed bonus panel must not sink a valid label-metric run.
            try:
                values = score(
                    task_for_metric(metric),
                    y_true,
                    y_pred,
                    average=average,
                    include=(metric, *also),
                    open_vocabulary=open_vocabulary,
                )
            except Exception:
                return _failed(
                    experiment_id, f"could not score predictions ({type(exc).__name__}: {exc})"
                )
        else:
            return _failed(
                experiment_id, f"could not score predictions ({type(exc).__name__}: {exc})"
            )
    from iterate.core.setup import is_free_text

    free_text = open_vocabulary and is_free_text(dataset)
    metrics = Metrics(
        values=named(values, metric, y_true, average, free_text=free_text),
        primary=metric,
        direction=direction(metric),
        n_samples=len(preds),
    )
    return ExperimentResult(experiment_id=experiment_id, metrics=metrics, artifacts=artifacts)


def as_the_host_scores(
    preds: list[str], truth: Any, dataset: TabularDataset, *, task: str
) -> tuple[Any, list[Any]]:
    """A prompt's answers scored as the host scores them: an unusable one is a wrong
    label, or the training median on a number. Cast to the column's type, one would
    fail the whole pass on an integer label. A label is compared exactly, as the
    session's `evaluate` compares it."""
    import pandas as pd

    from iterate.core.prompt_runtime import UNPARSEABLE

    if task == "regression":
        known = pd.to_numeric(dataset.train_target, errors="coerce").dropna()
        floor = float(known.median()) if len(known) else 0.0
        numbers = [floor if p.strip() == UNPARSEABLE else float(p) for p in preds]
        return pd.to_numeric(truth, errors="coerce").to_numpy(), numbers
    return truth.astype(str).to_numpy(), list(preds)


class PredictionsError(ValueError):
    """A line of predictions.csv that is no answer; the message says what to write."""


def read_predictions(preds: list[str], train: Any, *, task: str) -> list[Any]:
    """The lines of predictions.csv in the training column's own type: one of its
    labels, or a finite number. A line that is neither raises, because the nearest
    label would be scored as an answer the model never gave."""
    labels = [] if task == "regression" else train.unique().tolist()
    as_text = {str(v): v for v in labels}
    # True == 1 == 1.0, so a line may write a number or a true/false label any of these ways.
    as_number = {v: v for v in labels if isinstance(v, int | float)}

    def read(line: str) -> Any:
        if line in as_text:
            return as_text[line]
        text = line.strip().lower()
        try:
            number = float({"true": "1", "false": "0"}.get(text, text) if labels else text)
        except ValueError:
            return None
        if labels:
            return as_number.get(number)
        return number if math.isfinite(number) else None

    out = [read(line) for line in preds]
    bad = [i for i, value in enumerate(out) if value is None]
    if bad:
        raise PredictionsError(_unread(preds, bad, sorted(as_text), name=train.name))
    return out


def _unread(preds: list[str], bad: list[int], labels: list[str], *, name: Any) -> str:
    first = preds[bad[0]]
    where = f"line {bad[0] + 1} is {repr(first[:40]) if first.strip() else 'empty'}"
    if not labels:
        return (
            f"{len(bad):,} of {len(preds):,} lines in predictions.csv are not a number: "
            f"{where}. Every line must be one number"
        )
    # A space at an end, or a comma, can be seen only between quotes.
    quoted = first.strip() in labels or any(v != v.strip() or "," in v for v in labels)
    known = ", ".join(map(repr if quoted else str, labels[:10]))
    if len(labels) > 10:
        known += f" and {len(labels) - 10} more"
    with contextlib.suppress(ValueError):
        if 0 < float(first) < 1:
            return (
                f"predictions.csv holds probabilities, not labels: line {bad[0] + 1} is "
                f"{first.strip()}. Write the label itself on every line, one of {known}, as "
                "model.predict gives it; probabilities go in probabilities.csv"
            )
    return (
        f"{len(bad):,} of {len(preds):,} lines in predictions.csv are not a label of "
        f"{str(name)!r}: {where}. Every line must be one of {known}"
    )


def rejected(result: ExperimentResult, reason: str) -> ExperimentResult:
    """A scored try thrown out: no scores, and none of the answers they were read from."""
    kept = {name: text for name, text in result.artifacts.items() if name != ANSWERS_JSON}
    return result.model_copy(update={"error": reason, "metrics": None, "artifacts": kept})


def _failed(experiment_id: str, reason: str) -> ExperimentResult:
    return ExperimentResult(experiment_id=experiment_id, error=f"code-gen contract: {reason}")


__all__ = [
    "ENTRY_POINT",
    "HOLDOUT_CSV",
    "IMPORT_WATCH",
    "INCUMBENT_JSON",
    "META_JSON",
    "MISSING_IMPORTS",
    "NETWORK_PT",
    "PREDICTIONS_CSV",
    "PROBABILITIES_CSV",
    "RECIPE_JSON",
    "TRAIN_CSV",
    "VISION_CELL_PREFIX",
    "InstallerCell",
    "assemble_script",
    "build_inputs",
    "components_used",
    "fallback_baseline",
    "is_code_candidate",
    "package_for_import",
    "parse_probabilities",
    "prediction_rows",
    "rejected",
    "required_imports",
    "runs_installer",
    "score_predictions",
    "session_preamble",
    "validate_train_and_predict",
    "vision_fallback_baseline",
    "vision_notebook_setup",
    "vision_session_preamble",
    "vision_worked_example",
]
