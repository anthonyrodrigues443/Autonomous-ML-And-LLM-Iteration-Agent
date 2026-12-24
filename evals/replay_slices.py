"""The replay before Day 8 ships: B's selection rules against today's scoring and a screen.

Zero model calls. Each recorded prompt session's cells run again in the confined kernel
with an ask that only reads a copy of the answer cache: a miss is an unusable answer,
no model client can be built and no network socket opens. The session's variants are
then ranked by each method on one half of the rows the session measured, and each
method's pick is scored on the other half, over seeded splits.

    python -m evals.replay_slices --out DIR [--splits 400] [--workers 8]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from iterate.core import slices
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from iterate.adapters.compute.kernel import StatefulKernel

    Score = Callable[[Sequence[Any], Sequence[Any]], float]

SPLITS = 400
# 0.5 first: the ranking half holds half the session's rows, so every size is halved
# to keep its ratio to today's sample. 1.0 keeps B's sizes as shipped, cut to the half.
SCALES = (0.5, 1.0)
GATE = 0.01
SCREEN_RECORDS = 25
PROMOTED = 2
MIN_VARIANTS = 3
# Smaller passes are a look at a few rows, not a measure.
MIN_ROWS = 20
# A prompt answered from the cache on fewer rows than this was never measured: its
# cell stopped before the answers landed.
MIN_COVERAGE = 0.5
CELL_SECONDS = 120.0
REPLAY_LOG = "replay_log.jsonl"
ANSWERS_DB = "answers.db"
RESULTS_JSON = "replay_results.json"
SUMMARY_MD = "replay_summary.md"
RULES_JSON = "replay_rules.json"
RULES_MD = "replay_rules.md"
UNDER_TEN = 0.10
RULES = {
    "today": "today: every variant on every row",
    "screen": "screen: 25 records each, the top 2 on the base sample",
    "b": "B: only a 'better' verdict takes the lead",
    "b_point": "B-fixed: B, a call close at the cap to the higher score",
    "balanced": "balanced, higher wins: the base sample only",
    "b_ahead": "extend when ahead: a close call extended only while the variant leads",
    "top2": "top 2 checked: every variant on the base sample, the top 2 on as many rows again",
}

_LOADED = re.compile(r"^loaded: \((\d+), \d+\) train / \((\d+), \d+\) holdout; answers: (.*)$")
_TASK = re.compile(r"^task: (.*)$")


@dataclass(frozen=True)
class Source:
    """One memory db, the cache that answered its prompt runs, and their data."""

    name: str
    memory: Path
    cache: Path
    data: Path
    target: str
    metric: str
    model: str
    # None: the unscoped key every answer before v0.7 was filed under.
    backend: str | None = None
    base_url: str | None = None
    runs: tuple[str, ...] = ()

    def scope(self) -> str:
        if self.backend is None:
            return ""
        from iterate.llm import factory

        return factory.cache_scope(self.backend, self.base_url)


def corpus(evidence: Path, demo: Path, examples: Path) -> list[Source]:
    """The recorded prompt runs: gemma4:12b from August and September, and the Dec 7
    runs (one gemma, three Claude Haiku 5.5)."""
    gemma = "gemma4:12b"
    haiku = "claude-haiku-5-5"
    irony = examples / "tweet_irony" / "data.csv"
    answers = evidence / "prompt-answers.db"
    dec07 = [
        ("dec07-gemma-day7live2", gemma, "ollama", "http://localhost:11434"),
        ("dec07-haiku55-run1", haiku, "anthropic", None),
        ("dec07-haiku55-run2", haiku, "anthropic", None),
        ("dec07-haiku55-run3-fresh-install", haiku, "anthropic", None),
    ]
    return [
        Source(
            "sts_benchmark",
            evidence / "memory.db",
            answers,
            examples / "sts_benchmark" / "data.csv",
            "similarity",
            "pearson",
            gemma,
            runs=("5e1d79",),
        ),
        Source(
            "tweet_irony",
            evidence / "memory.db",
            answers,
            irony,
            "verdict",
            "f1",
            gemma,
            runs=("b97a19", "9d10c0", "b22045"),
        ),
        Source(
            "intent_clinc150",
            evidence / "clinc.db",
            answers,
            examples / "intent_clinc150" / "data.csv",
            "intent",
            "f1_macro",
            gemma,
        ),
        Source(
            "toxicity_jigsaw",
            evidence / "prompt-smoke.db",
            answers,
            examples / "toxicity_jigsaw" / "data.csv",
            "label",
            "f1",
            gemma,
        ),
        Source(
            "tweet_irony (iterate-demo)",
            demo / "memory.db",
            demo / "prompt-answers.db",
            irony,
            "verdict",
            "f1",
            gemma,
        ),
        *(
            Source(
                f"tweet_irony ({folder})",
                evidence / folder / ".iterate" / "memory.db",
                evidence / folder / ".iterate" / "prompt-answers.db",
                irony,
                "verdict",
                "f1",
                model,
                backend=backend,
                base_url=base_url,
            )
            for folder, model, backend, base_url in dec07
        ),
    ]


@dataclass(frozen=True)
class Recorded:
    """One experiment's session as the memory db holds it."""

    source: Source
    run_id: str
    experiment_id: str
    cells: tuple[tuple[str, str], ...]
    train_rows: int
    holdout_rows: int
    labels: tuple[str, ...] | None
    task: str
    cell_errors: int = 0


def recorded_sessions(source: Source) -> tuple[list[Recorded], list[dict[str, str]]]:
    """Every prompt experiment of the source's runs, and the ones that cannot be read."""
    con = sqlite3.connect(f"file:{source.memory}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT run_id, id, experiment_json FROM experiments "
            "WHERE target_name = 'prompt' ORDER BY created_at"
        ).fetchall()
    finally:
        con.close()
    found: list[Recorded] = []
    unread: list[dict[str, str]] = []
    for run_id, experiment_id, payload in rows:
        if source.runs and not str(run_id).startswith(source.runs):
            continue
        cells = (json.loads(payload).get("candidate") or {}).get("changes", {}).get("cells") or []
        loaded = task = None
        for cell in cells:
            if cell.get("source") != "preamble":
                continue
            for line in _stream(cell).splitlines():
                loaded = loaded or _LOADED.match(line)
                task = task or _TASK.match(line)
        if loaded is None or task is None:
            unread.append({"experiment": str(experiment_id), "why": "no preamble output"})
            continue
        listed = loaded.group(3).strip()
        labels = None if listed == "free text" else tuple(ast.literal_eval(listed))
        found.append(
            Recorded(
                source=source,
                run_id=str(run_id),
                experiment_id=str(experiment_id),
                cells=tuple((str(c.get("source")), str(c.get("code") or "")) for c in cells),
                train_rows=int(loaded.group(1)),
                holdout_rows=int(loaded.group(2)),
                labels=labels,
                task=task.group(1),
                cell_errors=sum(1 for c in cells if c.get("source") == "agent" and c.get("error")),
            )
        )
    return found, unread


def _stream(cell: dict[str, Any]) -> str:
    return "".join(
        str(o.get("text", "")) for o in cell.get("outputs") or [] if o.get("type") == "stream"
    )


@dataclass(frozen=True)
class Inputs:
    """What the replay kernel is handed, and the host's copy of the training answers."""

    files: dict[str, bytes]
    truth: tuple[object, ...]
    kind: str
    median: float | None
    baseline: tuple[str, str]


def kernel_inputs(recorded: Recorded) -> Inputs:
    """The session's files rebuilt from its data, as the run's kernel read them."""
    import io

    import pandas as pd

    from iterate.adapters.data.tabular import load_csv, with_smaller_holdout
    from iterate.core import codegen
    from iterate.core.prompting import baseline_prompt
    from iterate.core.scoring import task_for_metric
    from iterate.targets.prompt import median_answer

    source = recorded.source
    kind = task_for_metric(source.metric)
    dataset = load_csv(source.data, source.target, task=kind)
    built = codegen.build_inputs(dataset)
    train = pd.read_csv(io.BytesIO(built[codegen.TRAIN_CSV]))
    if len(train) != recorded.train_rows:
        raise ValueError(
            f"{source.data} gives {len(train)} training rows, the session read "
            f"{recorded.train_rows}"
        )
    holdout = with_smaller_holdout(dataset, recorded.holdout_rows).test_features
    labels = list(recorded.labels) if recorded.labels is not None else None
    median = median_answer(dataset) if kind == "regression" else None
    base = baseline_prompt(recorded.task, labels)
    meta = {
        "target": source.target,
        "task": recorded.task,
        "features": list(dataset.features),
        "labels": labels,
        "metric": source.metric,
        "task_kind": kind,
        "median": median,
        "target_model": source.model,
        "replay_scope": source.scope(),
        "baseline_prompt": base.as_dict(),
    }
    target = train[source.target].tolist()
    truth = tuple(float(t) for t in target) if kind == "regression" else tuple(map(str, target))
    return Inputs(
        files={
            codegen.TRAIN_CSV: built[codegen.TRAIN_CSV],
            codegen.HOLDOUT_CSV: holdout.to_csv(index=False).encode(),
            codegen.META_JSON: json.dumps(meta).encode(),
            ANSWERS_DB: source.cache.read_bytes(),
        },
        truth=truth,
        kind=kind,
        median=median,
        baseline=(base.system, base.user_template),
    )


# The session's names, every model call answered from answers.db alone. A miss is
# UNPARSEABLE; a client, an ask or an internet socket raises and is logged.
KERNEL_PREAMBLE = f"""\
import os, json, random, socket, sqlite3
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import pandas as pd, numpy as np
random.seed(42); np.random.seed(42)
def _replay_note(entry):
    with open({REPLAY_LOG!r}, 'a') as _f:
        _f.write(json.dumps(entry) + chr(10))
def _refused(what):
    def refuse(*args, **kwargs):
        _replay_note({{'refused': what}})
        raise RuntimeError('the replay makes no model calls: ' + what)
    return refuse
if not getattr(socket.socket, '_replay_guarded', False):
    def _no_internet(real):
        def connect(self, address, *rest):
            if self.family in (socket.AF_INET, socket.AF_INET6):
                _refused('a network connection')()
            return real(self, address, *rest)
        return connect
    socket.socket.connect = _no_internet(socket.socket.connect)
    socket.socket.connect_ex = _no_internet(socket.socket.connect_ex)
    socket.socket._replay_guarded = True
import iterate.llm.factory as _replay_factory
import iterate.core.prompt_runtime as _replay_runtime
_replay_factory.build_client = _refused('build_client')
_replay_factory.build_target_client = _refused('build_target_client')
_replay_runtime.make_ask = _refused('make_ask')
_replay_runtime.ask = _refused('ask')
make_ask = _replay_runtime.make_ask
from iterate.core.prompting import Prompt, render as _replay_render
from iterate.core.prompt_runtime import AskStats, UNPARSEABLE, NO_REPLY, NoReplyError
from iterate.core.prompt_runtime import TuningBudgetSpent, ProviderSpendLimit, PassTooBig, TUNING_RUN_ENV as _TUNING_RUN_ENV
from iterate.core.prompt_runtime import _key as _replay_key
from iterate.core.scoring import score as _score
with open('meta.json') as _f:
    _meta = json.load(_f)
_target = _meta['target']
_labels = _meta.get('labels')
_metric = _meta['metric']
TASK = _meta['task']
_train = pd.read_csv('train.csv')
X_train = _train.drop(columns=[_target])
y_train = _train[_target]
X_holdout = pd.read_csv('holdout.csv')
_pristine_inputs = {{'X_train': X_train.copy(), 'y_train': y_train.copy(), 'X_holdout': X_holdout.copy()}}
_columns = list(_meta['features'])
_task_kind = _meta.get('task_kind', 'classification')
_numeric = None
_median = _meta.get('median')
_replay_scope = _meta['replay_scope']
_replay_model = _meta['target_model']
_replay_purpose = 'session'
_replay_db = sqlite3.connect('file:{ANSWERS_DB}?mode=ro&immutable=1', uri=True, check_same_thread=False)
BASELINE_PROMPT = Prompt(**_meta['baseline_prompt'])
BASE = BASELINE_PROMPT
def _replay_where(rows):
    if not isinstance(rows, pd.DataFrame):
        return 'other', None
    index = list(rows.index)
    for name in ('X_train', 'X_holdout'):
        frame = _pristine_inputs[name]
        try:
            if not all(int(i) == i and 0 <= int(i) < len(frame) for i in index):
                continue
            mine = rows[_columns].reset_index(drop=True)
            theirs = frame.loc[index, _columns].reset_index(drop=True)
            if mine.equals(theirs):
                return ('train' if name == 'X_train' else 'holdout'), [int(i) for i in index]
        except Exception:
            continue
    return 'other', None
def _replay_lookup(prompt, frame, stats, rows):
    out, missed = [], []
    for at, row in enumerate(frame):
        key = _replay_key(_replay_scope, _replay_model, prompt, _replay_render(prompt.user_template, row, _columns))
        hit = _replay_db.execute('SELECT value FROM answers WHERE key = ?', (key,)).fetchone()
        if hit is None:
            missed.append(at)
            out.append(UNPARSEABLE)
        else:
            out.append(str(hit[0]))
            stats.cached += 1
        if out[-1] == UNPARSEABLE:
            stats.unparseable += 1
    where, positions = _replay_where(rows)
    _replay_note({{'system': prompt.system, 'user_template': prompt.user_template, 'where': where,
                  'positions': positions, 'answers': out, 'missed': missed, 'purpose': _replay_purpose}})
    return out
def _ask(prompt, frame, stats=None, strict=True):
    frame = frame.to_dict(orient='records') if hasattr(frame, 'to_dict') else list(frame)
    return _replay_lookup(prompt, frame, stats if stats is not None else AskStats(), None)
def _ask_with_stats(prompt, rows, strict=True):
    frame = rows.to_dict(orient='records') if hasattr(rows, 'to_dict') else list(rows)
    stats = AskStats()
    return _replay_lookup(prompt, frame, stats, rows), stats
def ask(prompt, rows):
    out, stats = _ask_with_stats(prompt, rows, strict=False)
    print('ask:', stats.summary())
    return out
def evaluate(answers, truth):
    raw = truth.tolist() if hasattr(truth, 'tolist') else list(truth)
    kept = [i for i, a in enumerate(answers) if str(a) != NO_REPLY]
    answers, raw = [answers[i] for i in kept], [raw[i] for i in kept]
    if _task_kind == 'regression':
        preds = [_median if str(a) == UNPARSEABLE else float(a) for a in answers]
        values = _score('regression', [float(t) for t in raw], preds, include=(_metric,))
    else:
        values = _score('classification', [str(t) for t in raw], [str(a) for a in answers], include=(_metric,), open_vocabulary=True)
    return values[_metric]
def submit(prompt):
    answers, _stats = _ask_with_stats(prompt, X_holdout)
    print('submitted', len(answers), 'answers for the holdout')
    return answers
def finish(*args, **kwargs):
    print('finish is a tool call, not a Python function.')
print('replay:', X_train.shape, 'train /', X_holdout.shape, 'holdout')
"""


@dataclass(frozen=True)
class Asked:
    """One pass the replayed session asked."""

    system: str
    user_template: str
    where: str
    positions: tuple[int, ...] | None
    answers: tuple[str, ...]
    missed: tuple[int, ...]
    purpose: str

    @property
    def prompt(self) -> tuple[str, str]:
        return (self.system, self.user_template)


@dataclass(frozen=True)
class Replayed:
    """The passes of one replayed session, and what the kernel refused."""

    asked: tuple[Asked, ...]
    refused: tuple[str, ...]
    cell_errors: int
    confined: bool


def replay(
    recorded: Recorded,
    inputs: Inputs,
    *,
    kernel_factory: Callable[[], StatefulKernel] | None = None,
) -> Replayed:
    """Run the session's cells in a fresh kernel, then ask BASE over every training
    row the session touched, from the cache only."""
    from iterate.adapters.compute.kernel import LocalKernel
    from iterate.core import codegen

    kernel = kernel_factory() if kernel_factory is not None else LocalKernel()
    kernel.start(inputs.files)
    errors = 0
    preambles = 0
    try:
        started = kernel.run_cell(KERNEL_PREAMBLE, timeout=CELL_SECONDS)
        if not started.ok:
            raise RuntimeError(f"the replay preamble failed: {started.error}")
        for origin, code in recorded.cells:
            if origin == "preamble":
                # A second preamble is a kernel restart mid-session: the namespace went.
                preambles += 1
                if preambles > 1:
                    kernel.run_cell(KERNEL_PREAMBLE, timeout=CELL_SECONDS)
                continue
            if origin != "agent":
                continue
            errors += not kernel.run_cell(codegen.RESET_INPUTS + code, timeout=CELL_SECONDS).ok
        touched = sorted(
            {p for a in _read_log(kernel) if a.where == "train" for p in a.positions or ()}
        )
        if touched:
            kernel.run_cell(
                "_replay_purpose = 'replay'\n"
                f"_ask_with_stats(Prompt(**_meta['baseline_prompt']), "
                f"_pristine_inputs['X_train'].loc[{touched!r}], strict=False)\n",
                timeout=CELL_SECONDS,
            )
        raw = kernel.read_output(REPLAY_LOG) or b""
        confined = bool(getattr(kernel, "confined", False))
    finally:
        kernel.close()
    entries = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    return Replayed(
        asked=tuple(_asked(e) for e in entries if "refused" not in e),
        refused=tuple(str(e["refused"]) for e in entries if "refused" in e),
        cell_errors=errors,
        confined=confined,
    )


def _read_log(kernel: StatefulKernel) -> list[Asked]:
    raw = kernel.read_output(REPLAY_LOG) or b""
    entries = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    return [_asked(e) for e in entries if "refused" not in e]


def _asked(entry: dict[str, Any]) -> Asked:
    positions = entry.get("positions")
    return Asked(
        system=str(entry["system"]),
        user_template=str(entry["user_template"]),
        where=str(entry["where"]),
        positions=tuple(int(p) for p in positions) if positions is not None else None,
        answers=tuple(str(a) for a in entry["answers"]),
        missed=tuple(int(m) for m in entry.get("missed") or ()),
        purpose=str(entry.get("purpose", "session")),
    )


@dataclass(frozen=True)
class Session:
    """A session's variants, each answered on the same training rows."""

    source: str
    dataset: str
    run_id: str
    experiment_id: str
    metric: str
    kind: str
    n_train: int
    loop_records: int
    positions: tuple[int, ...]
    truth: tuple[object, ...]
    # As the cache holds them: close_call sees the answers a session's rank() would.
    answers: tuple[tuple[str, ...], ...]
    coverage: tuple[float, ...]
    base_in_session: bool
    median: float | None
    excluded: int
    recorded: dict[str, int] = field(default_factory=dict)


def session_of(recorded: Recorded, inputs: Inputs, replayed: Replayed) -> Session | str:
    """The session's variants on its measured rows, BASE first, or why there are none.

    A variant is a prompt asked on every measured row and answered from the cache on
    at least MIN_COVERAGE of them. The measured rows are the asked set with the most
    variants, the larger set on a tie.
    """
    mine = [a for a in replayed.asked if a.purpose == "session"]
    train = [a for a in mine if a.where == "train" and a.positions]
    by_prompt: dict[tuple[str, str], dict[int, str]] = {}
    missed: dict[tuple[str, str], set[int]] = {}
    for a in train:
        got = by_prompt.setdefault(a.prompt, {})
        assert a.positions is not None
        for at, (pos, answer) in enumerate(zip(a.positions, a.answers, strict=True)):
            got[pos] = answer
            if at in a.missed:
                missed.setdefault(a.prompt, set()).add(pos)
    sets = {frozenset(a.positions or ()) for a in train if len(a.positions or ()) >= MIN_ROWS}
    if not sets:
        return f"no pass over {MIN_ROWS} or more training rows"

    def measured_on(rows: frozenset[int]) -> list[tuple[str, str]]:
        return [
            p
            for p, got in by_prompt.items()
            if rows <= got.keys() and len(rows - missed.get(p, set())) >= MIN_COVERAGE * len(rows)
        ]

    measured = max(sets, key=lambda rows: (len(measured_on(rows)), len(rows), sorted(rows)))
    variants = measured_on(measured)
    base = inputs.baseline
    base_in_session = base in variants
    if base_in_session:
        variants.remove(base)
    else:
        extra = [a for a in replayed.asked if a.purpose == "replay" and a.prompt == base]
        got = by_prompt.setdefault(base, {})
        for a in extra:
            for at, (pos, answer) in enumerate(zip(a.positions or (), a.answers, strict=True)):
                got.setdefault(pos, answer)
                if at in a.missed:
                    missed.setdefault(base, set()).add(pos)
    variants.insert(0, base)
    positions = tuple(sorted(measured))
    answers = tuple(tuple(by_prompt[p][pos] for pos in positions) for p in variants)
    coverage = tuple(
        1 - len(missed.get(p, set()) & set(positions)) / len(positions) for p in variants
    )
    holdout = [a for a in mine if a.where == "holdout"]
    recorded_calls = {
        "sample_pairs": len({(a.prompt, p) for a in train for p in a.positions or ()}),
        "submit_pairs": len({(a.prompt, i) for a in holdout for i in range(len(a.answers))}),
        "holdout_passes": len(holdout),
        "passes": len(mine),
    }
    if len(variants) < MIN_VARIANTS:
        return f"{len(variants)} variants with BASE, fewer than {MIN_VARIANTS}"
    return Session(
        source=recorded.source.name,
        dataset=recorded.source.data.parent.name,
        run_id=recorded.run_id,
        experiment_id=recorded.experiment_id,
        metric=recorded.source.metric,
        kind=inputs.kind,
        n_train=recorded.train_rows,
        loop_records=recorded.holdout_rows,
        positions=positions,
        truth=tuple(inputs.truth[p] for p in positions),
        answers=answers,
        coverage=coverage,
        base_in_session=base_in_session,
        median=inputs.median,
        excluded=len(by_prompt) - len(variants),
        recorded=recorded_calls,
    )


def sign(metric: str) -> float:
    """-1 for a metric that is minimized: the methods rank on sign x score."""
    from iterate.core.scoring import direction

    return -1.0 if direction(metric) == "minimize" else 1.0


def scorer(metric: str, kind: str, median: float | None = None) -> Score:
    """`score(truth, answers)`, higher is better, as the session's `evaluate` scores.

    f1, f1_macro, accuracy and pearson are counted here with sklearn's and scipy's
    sums, because the bootstrap calls this two thousand times per close call. Any
    other metric goes through iterate's scorer.
    """
    from iterate.core.scoring import split_name

    name, label = split_name(metric)
    if kind == "classification" and name in ("f1", "f1_macro"):
        return lambda truth, answers: _f1(truth, answers, macro=name == "f1_macro", label=label)
    if kind == "classification" and metric == "accuracy":
        return _accuracy
    if kind == "regression" and metric == "pearson":
        return lambda truth, answers: _pearson(truth, _numbers(answers, median))

    flip = sign(metric)

    def slow(truth: Sequence[Any], answers: Sequence[Any]) -> float:
        return flip * iterate_score(metric, kind, truth, answers, median)

    return slow


def iterate_score(
    metric: str,
    kind: str,
    truth: Sequence[Any],
    answers: Sequence[Any],
    median: float | None = None,
) -> float:
    """What the session's `evaluate` returns for these answers."""
    from iterate.core.scoring import score

    if kind == "regression":
        values = score("regression", list(truth), _numbers(answers, median), include=(metric,))
    else:
        values = score(
            "classification",
            [str(t) for t in truth],
            [str(a) for a in answers],
            include=(metric,),
            open_vocabulary=True,
        )
    return float(values[metric])


def _numbers(answers: Sequence[Any], median: float | None) -> list[float]:
    """An unusable answer is the training median, as in `evaluate`."""
    return [float(median or 0.0) if a == UNPARSEABLE else float(a) for a in answers]


def _f1(
    truth: Sequence[Any], answers: Sequence[Any], *, macro: bool, label: str | None = None
) -> float:
    classes = sorted(set(truth))
    if label is not None or (not macro and len(classes) <= 2):
        positive = classes[-1] if label is None else label
        tp = pred = true = 0
        for t, a in zip(truth, answers, strict=True):
            true += t == positive
            pred += a == positive
            tp += t == positive and a == positive
        return 2 * tp / (true + pred) if true + pred else 0.0
    import numpy as np

    tps = dict.fromkeys(classes, 0)
    trues = dict.fromkeys(classes, 0)
    preds = dict.fromkeys(classes, 0)
    for t, a in zip(truth, answers, strict=True):
        trues[t] += 1
        if a in preds:
            preds[a] += 1
            if a == t:
                tps[t] += 1
    each = [2 * tps[c] / (trues[c] + preds[c]) if trues[c] + preds[c] else 0.0 for c in classes]
    return float(np.mean(np.array(each, dtype=float)))


def _accuracy(truth: Sequence[Any], answers: Sequence[Any]) -> float:
    return sum(1 for t, a in zip(truth, answers, strict=True) if t == a) / len(truth)


def _pearson(truth: Sequence[Any], answers: Sequence[Any]) -> float:
    import numpy as np

    x = np.asarray(truth, dtype=float)
    y = np.asarray(answers, dtype=float)
    if y.std() == 0 or x.std() == 0:
        return 0.0
    xm, ym = x - x.mean(), y - y.mean()
    value = float(np.dot(xm, ym) / (np.linalg.norm(xm) * np.linalg.norm(ym)))
    return 0.0 if math.isnan(value) else max(-1.0, min(1.0, value))


@dataclass(frozen=True)
class Sizes:
    """The shipped sizes at one scale: the base sample's floor and the check twice it,
    which B's close calls extend to, and the screen's."""

    base: int
    step: int
    cap: int
    per_label: int
    screen: int

    @classmethod
    def at(cls, scale: float, n_train: int) -> Sizes:
        def up(size: int) -> int:
            return max(1, math.ceil(size * scale))

        floor = slices.base_floor(n_train)
        return cls(
            base=up(floor),
            step=up(slices.STEP),
            cap=up(slices.check_size(floor, n_train)),
            per_label=up(slices.MIN_PER_LABEL),
            screen=up(SCREEN_RECORDS),
        )


def base_size(
    order: Sequence[int],
    target: Sequence[object],
    *,
    kind: str,
    cap: int,
    floor: int,
    per_label: int,
) -> int:
    """`slices.base_size` with its floor and per-label count as arguments."""
    limit = min(cap, len(order))
    if kind != "classification":
        return min(floor, limit)
    totals = Counter(str(target[pos]) for pos in order)
    need = {label: min(per_label, rows) for label, rows in totals.items()}
    seen = dict.fromkeys(need, 0)
    short = sum(1 for wanted in need.values() if wanted)
    size = 0
    for pos in order:
        if not short:
            break
        size += 1
        label = str(target[pos])
        seen[label] += 1
        if seen[label] == need[label]:
            short -= 1
    return min(limit, max(floor, size))


def _rank_score(score: Score, rows: Sequence[int], session: Session, variant: int) -> float:
    value = score([session.truth[i] for i in rows], [session.answers[variant][i] for i in rows])
    return -math.inf if math.isnan(value) else value


def pick_today(session: Session, rows: Sequence[int], score: Score) -> tuple[int, int]:
    """Every variant on every ranking row; the best score wins, BASE on a tie."""
    scores = [_rank_score(score, rows, session, v) for v in range(len(session.answers))]
    return scores.index(max(scores)), len(scores) * len(rows)


@dataclass
class Challenges:
    """What B's close calls did in one split."""

    challenges: int = 0
    close_at_base: int = 0
    extended: int = 0
    steps: int = 0
    verdicts: Counter[str] = field(default_factory=Counter)


def _point_gap(
    session: Session, leader: int, variant: int, rows: Sequence[int], score: Score
) -> float:
    """close_call's point gap with no bootstrap: the variant's score less the leader's."""
    return slices.close_call(
        [session.answers[leader][i] for i in rows],
        [session.answers[variant][i] for i in rows],
        [session.truth[i] for i in rows],
        score,
        skip=(NO_REPLY,),
        draws=0,
    )[1]


def pick_balanced(
    session: Session, order: Sequence[int], base: int, score: Score
) -> tuple[int, int]:
    """Every variant on B's base sample only; a higher score than the leader's takes
    the lead, the leader stays on a tie."""
    rows = order[:base]
    leader = 0
    for variant in range(1, len(session.answers)):
        if _point_gap(session, leader, variant, rows, score) > 0:
            leader = variant
    return leader, len(session.answers) * len(rows)


def pick_b(
    session: Session,
    order: Sequence[int],
    base: int,
    sizes: Sizes,
    score: Score,
    *,
    point_at_cap: bool = False,
    extend_when_ahead: bool = False,
) -> tuple[int, int, Challenges]:
    """BASE leads; each variant in session order is compared with the leader on the
    base sample, a close call extended a step at a time up to the cap, and only a
    clearly better one takes the lead. `point_at_cap` hands a call still close at the
    cap to the higher score instead. `extend_when_ahead` extends a close call only
    while the variant's score is above the leader's, drops it otherwise, and hands a
    call still close at the cap to the higher score."""
    cap = min(len(order), sizes.cap)
    asked = dict.fromkeys(range(len(session.answers)), 0)
    asked[0] = base
    leader = 0
    seen = Challenges()
    for variant in range(1, len(session.answers)):
        size = base
        steps = 0
        while True:
            asked[variant] = max(asked[variant], size)
            asked[leader] = max(asked[leader], size)
            rows = order[:size]
            verdict, point, *_ = slices.close_call(
                [session.answers[leader][i] for i in rows],
                [session.answers[variant][i] for i in rows],
                [session.truth[i] for i in rows],
                score,
                skip=(NO_REPLY,),
            )
            if steps == 0 and verdict == "close":
                seen.close_at_base += 1
            if verdict != "close" or size >= cap or (extend_when_ahead and not point > 0):
                break
            size = min(cap, size + sizes.step)
            steps += 1
        seen.challenges += 1
        seen.extended += steps > 0
        seen.steps += steps
        seen.verdicts[verdict] += 1
        higher = (point_at_cap or extend_when_ahead) and verdict == "close" and point > 0
        if verdict == "better" or higher:
            leader = variant
    return leader, sum(asked.values()), seen


def pick_screen(
    session: Session, order: Sequence[int], base: int, sizes: Sizes, score: Score
) -> tuple[int, int]:
    """Every variant on the first records of B's order; the top two on B's base sample."""
    return pick_top2(session, order, min(len(order), sizes.screen), base, score)


def pick_top2(
    session: Session,
    order: Sequence[int],
    base: int,
    cap: int,
    score: Score,
    *,
    tie_to_base_rank: bool = False,
) -> tuple[int, int]:
    """Every variant, BASE among them, on the first `base` rows of the order; the top 2
    there asked on the rows up to `cap` (the check, twice the base sample), and the higher
    score on all of them wins.

    A tie on the base sample or at the cap goes to the earlier variant, BASE first.
    `tie_to_base_rank` hands a tie at the cap to the higher base-sample score instead.
    """
    sample = order[:base]
    scores = [_rank_score(score, sample, session, v) for v in range(len(session.answers))]
    top = sorted(range(len(scores)), key=lambda v: (-scores[v], v))[:PROMOTED]
    reach = order[: max(base, cap)]
    finals = {v: _rank_score(score, reach, session, v) for v in top}
    first = {v: top.index(v) if tie_to_base_rank else v for v in top}
    pick = max(top, key=lambda v: (finals[v], -first[v]))
    return pick, len(scores) * len(sample) + len(top) * (len(reach) - len(sample))


def judge(session: Session, *, splits: int, scale: float) -> dict[str, Any]:
    """Each method's pick on held-out rows, over seeded half splits of the session's rows."""
    import numpy as np

    score = scorer(session.metric, session.kind, session.median)
    sizes = Sizes.at(scale, session.n_train)
    n = len(session.positions)
    seeds = sorted({*range(splits), slices.DEFAULT_SEED})
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        order = slices.slice_order(list(session.truth), kind=session.kind, seed=seed)
        ranking, held = order[: n // 2], order[n // 2 :]
        local = [session.truth[i] for i in ranking]
        local_order = slices.slice_order(local, kind=session.kind, seed=slices.DEFAULT_SEED)
        b_order = [ranking[j] for j in local_order]
        base = base_size(
            local_order,
            local,
            kind=session.kind,
            cap=len(local_order),
            floor=sizes.base,
            per_label=sizes.per_label,
        )
        cap = slices.check_size(base, len(b_order))
        checked = replace(sizes, cap=cap)
        today, today_calls = pick_today(session, ranking, score)
        b, b_calls, seen = pick_b(session, b_order, base, checked, score)
        b_point, b_point_calls, _ = pick_b(
            session, b_order, base, checked, score, point_at_cap=True
        )
        b_ahead, b_ahead_calls, seen_ahead = pick_b(
            session, b_order, base, checked, score, extend_when_ahead=True
        )
        balanced, balanced_calls = pick_balanced(session, b_order, base, score)
        screen, screen_calls = pick_screen(session, b_order, base, sizes, score)
        top2, top2_calls = pick_top2(session, b_order, base, cap, score)
        top2_by_rank, _ = pick_top2(session, b_order, base, cap, score, tie_to_base_rank=True)
        held_scores = [_rank_score(score, held, session, v) for v in range(len(session.answers))]
        rows.append(
            {
                "seed": seed,
                "held": held_scores,
                "picks": {
                    "today": today,
                    "b": b,
                    "screen": screen,
                    "b_point": b_point,
                    "balanced": balanced,
                    "b_ahead": b_ahead,
                    "top2": top2,
                    "top2_by_rank": top2_by_rank,
                },
                "calls": {
                    "today": today_calls,
                    "b": b_calls,
                    "screen": screen_calls,
                    "b_point": b_point_calls,
                    "balanced": balanced_calls,
                    "b_ahead": b_ahead_calls,
                    "top2": top2_calls,
                },
                "cap": cap,
                "base": base,
                "seen": seen,
                "seen_ahead": seen_ahead,
            }
        )
    counted = [r for r in rows if r["seed"] < splits]
    own = next(r for r in rows if r["seed"] == slices.DEFAULT_SEED)

    def spread(values: Sequence[float], mine: float) -> dict[str, float]:
        return {
            "mean": float(np.mean(values)),
            "p10": float(np.percentile(values, 10)),
            "own": mine,
        }

    flip = sign(session.metric)

    def picked(row: dict[str, Any], method: str) -> float:
        held: list[float] = row["held"]
        at = {"base": 0, "oracle": held.index(max(held))}.get(method)
        return flip * held[row["picks"][method] if at is None else at]

    held_out = {
        method: spread([picked(r, method) for r in counted], picked(own, method))
        for method in (*RULES, "base", "oracle")
    }
    ranking_calls = {
        method: float(np.mean([r["calls"][method] for r in counted])) for method in RULES
    }
    gaps = {m: flip * (held_out[m]["mean"] - held_out["today"]["mean"]) for m in RULES}
    gap = gaps["b"]
    return {
        "scale": scale,
        "sizes": vars(sizes),
        "ranking_rows": n // 2,
        "held_rows": n - n // 2,
        "b_base_rows": float(np.mean([r["base"] for r in counted])),
        "held_out": held_out,
        "same_pick_as_today": {
            m: float(np.mean([r["picks"][m] == r["picks"]["today"] for r in counted]))
            for m in RULES
            if m != "today"
        },
        "ranking_calls_in_replay": ranking_calls,
        "b_extension": _extension([r["seen"] for r in counted]),
        "b_ahead_extension": _extension([r["seen_ahead"] for r in counted]),
        "top2": {
            "cap_rows": float(np.mean([r["cap"] for r in counted])),
            "promoted_share": float(np.mean([r["cap"] > r["base"] for r in counted])),
            "tie_rule_differs_share": float(
                np.mean([r["picks"]["top2"] != r["picks"]["top2_by_rank"] for r in counted])
            ),
            "gap_tie_to_base_rank": flip
            * (
                float(np.mean([picked(r, "top2_by_rank") for r in counted]))
                - held_out["today"]["mean"]
            ),
        },
        "gaps": gaps,
        "gate": {"gap": gap, "pass": gap >= -GATE},
    }


def _extension(seen: Sequence[Challenges]) -> dict[str, Any]:
    """What one rule's close calls did over the counted splits."""
    challenges = sum(s.challenges for s in seen)
    extended = sum(s.extended for s in seen)
    verdicts: Counter[str] = Counter()
    for s in seen:
        verdicts.update(s.verdicts)
    return {
        "challenges_per_session": challenges / len(seen),
        "close_at_base_share": sum(s.close_at_base for s in seen) / challenges
        if challenges
        else 0.0,
        "extended_share": extended / challenges if challenges else 0.0,
        "steps_when_extended": sum(s.steps for s in seen) / extended if extended else 0.0,
        "verdicts": dict(sorted(verdicts.items())),
    }


def full_size(session: Session) -> dict[str, Any]:
    """Each rule at the shipped sizes on the session's own rows: the calls one
    experiment of this shape asks for, and how often B's first look is a close call.

    A close call's verdict at the cap is beyond the rows the cache holds, so under B a
    close call is taken to leave the leader where it is.
    """
    score = scorer(session.metric, session.kind, session.median)
    truth = list(session.truth)
    order = slices.slice_order(truth, kind=session.kind)
    # The run's floor comes from all its training rows; the base is held to the session's.
    base = slices.base_size(
        order, truth, kind=session.kind, floor=slices.base_floor(session.n_train)
    )
    cap = slices.check_size(base, session.n_train)
    rows = order[:base]
    steps_to_cap = math.ceil((cap - base) / slices.STEP) if cap > base else 0
    variants = len(session.answers)
    leader = 0
    close = 0
    extended_leaders: set[int] = set()
    calls_b = variants * base
    verdicts: Counter[str] = Counter()
    for variant in range(1, variants):
        verdict, *_ = slices.close_call(
            [session.answers[leader][i] for i in rows],
            [session.answers[variant][i] for i in rows],
            [session.truth[i] for i in rows],
            score,
            skip=(NO_REPLY,),
        )
        verdicts[verdict] += 1
        if verdict == "close" and steps_to_cap:
            close += 1
            calls_b += cap - base
            if leader not in extended_leaders:
                extended_leaders.add(leader)
                calls_b += cap - base
        if verdict == "better":
            leader = variant
    screen = min(SCREEN_RECORDS, base)
    calls_screen = variants * screen + min(PROMOTED, variants) * (base - screen)
    calls_point, _ = _full_size_rule(session, order, base, cap, score, extend_when_ahead=False)
    calls_ahead, ahead = _full_size_rule(session, order, base, cap, score, extend_when_ahead=True)
    sampled = [_rank_score(score, rows, session, v) for v in range(variants)]
    promoted = sorted(range(variants), key=lambda v: (-sampled[v], v))[:PROMOTED]
    loop = session.loop_records
    return {
        "base_rows": base,
        # Fewer measured rows than a base sample: B's first look is on all of them.
        "rows_short": len(session.positions) < slices.SAMPLE_RECORDS,
        "cap": cap,
        "steps_to_cap": steps_to_cap,
        "challenges": variants - 1,
        "close_at_base_share": close / (variants - 1),
        "b_ahead_extended_share": ahead / (variants - 1),
        "verdicts_at_base": dict(sorted(verdicts.items())),
        "top2_promoted": promoted,
        "calls_per_experiment": {
            "today": variants * len(session.positions) + loop,
            "today_recorded": session.recorded.get("sample_pairs", 0)
            + session.recorded.get("submit_pairs", 0),
            "b": calls_b + loop,
            "screen": calls_screen + loop,
            "b_point": calls_point + loop,
            "balanced": variants * base + loop,
            "b_ahead": calls_ahead + loop,
            "top2": variants * base + len(promoted) * (cap - base) + loop,
        },
    }


def _full_size_rule(
    session: Session,
    order: Sequence[int],
    base: int,
    cap: int,
    score: Score,
    *,
    extend_when_ahead: bool,
) -> tuple[int, int]:
    """B-fixed's or extend-when-ahead's calls before the submit at the shipped sizes,
    and how many challenges were extended.

    An extended call asks the variant and the leader to the cap, the leader once. The
    cache ends before the cap, so the call is settled by the higher score on every row
    it holds up to the cap.
    """
    rows = order[:base]
    reach = order[:cap]
    asked = dict.fromkeys(range(len(session.answers)), base)
    leader = 0
    extended = 0
    for variant in range(1, len(session.answers)):
        verdict, point, *_ = slices.close_call(
            [session.answers[leader][i] for i in rows],
            [session.answers[variant][i] for i in rows],
            [session.truth[i] for i in rows],
            score,
            skip=(NO_REPLY,),
        )
        if verdict == "better":
            leader = variant
            continue
        if verdict != "close" or (extend_when_ahead and not point > 0):
            continue
        if cap > base:
            asked[variant] = asked[leader] = cap
            extended += 1
            point = _point_gap(session, leader, variant, reach, score)
        if point > 0:
            leader = variant
    return sum(asked.values()), extended


def scorer_check(session: Session) -> float:
    """The largest gap between `scorer` and iterate's scorer over the session's variants."""
    fast = scorer(session.metric, session.kind, session.median)
    flip = sign(session.metric)
    worst = 0.0
    for answers in session.answers:
        mine = flip * fast(session.truth, answers)
        theirs = iterate_score(session.metric, session.kind, session.truth, answers, session.median)
        worst = max(worst, abs(mine - theirs))
    return worst


def label_mix(sessions: Iterable[Recorded]) -> list[dict[str, Any]]:
    """Each dataset's label shares over its training rows, once per dataset."""
    import pandas as pd

    out: dict[str, dict[str, Any]] = {}
    for recorded in sessions:
        name = recorded.source.data.parent.name
        if name in out or recorded.labels is None:
            continue
        frame = pd.read_csv(recorded.source.data)
        shares = frame[recorded.source.target].astype(str).value_counts(normalize=True)
        out[name] = {
            "dataset": name,
            "labels": len(shares),
            "smallest": str(shares.idxmin()),
            "smallest_share": round(float(shares.min()), 4),
            "largest_share": round(float(shares.max()), 4),
            "under_ten_percent": [str(k) for k, v in shares.items() if v < UNDER_TEN],
            "even": bool(shares.max() - shares.min() < 0.02),
        }
    return list(out.values())


def run(
    sources: Sequence[Source],
    *,
    splits: int = SPLITS,
    scales: Sequence[float] = SCALES,
    workers: int = 1,
    kernel_factory: Callable[[], StatefulKernel] | None = None,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Replay every session of every source and judge the ones with enough variants."""
    sessions: list[Session] = []
    entries: list[dict[str, Any]] = []
    everything: list[Recorded] = []
    confined: set[bool] = set()
    refused = 0
    for source in sources:
        if not source.memory.exists() or not source.cache.exists():
            entries.append({"source": source.name, "skipped": "memory db or cache not found"})
            continue
        found, unread = recorded_sessions(source)
        entries.extend({"source": source.name, "skipped": u["why"], **u} for u in unread)
        for recorded in found:
            everything.append(recorded)
            entry: dict[str, Any] = {
                "source": source.name,
                "run": recorded.run_id[:6],
                "experiment": recorded.experiment_id[:6],
            }
            try:
                inputs = kernel_inputs(recorded)
                replayed = replay(recorded, inputs, kernel_factory=kernel_factory)
            except (OSError, ValueError, RuntimeError) as exc:
                entries.append(entry | {"skipped": f"{type(exc).__name__}: {exc}"})
                say(f"{source.name} {entry['experiment']}: skipped, {exc}")
                continue
            confined.add(replayed.confined)
            refused += len(replayed.refused)
            entry["cell_errors"] = {
                "replayed": replayed.cell_errors,
                "recorded": recorded.cell_errors,
            }
            entry["refused"] = list(replayed.refused)
            built = session_of(recorded, inputs, replayed)
            if isinstance(built, str):
                entry["skipped"] = built
                say(f"{source.name} {entry['experiment']}: skipped, {built}")
            else:
                sessions.append(built)
                entry |= {
                    "index": len(sessions) - 1,
                    "variants": len(built.answers),
                    "rows": len(built.positions),
                    "base_in_session": built.base_in_session,
                    "coverage": [round(c, 4) for c in built.coverage],
                    "excluded_prompts": built.excluded,
                    "recorded_calls": built.recorded,
                    "scorer_gap": scorer_check(built),
                    "full_size": full_size(built),
                }
                say(
                    f"{source.name} {entry['experiment']}: {len(built.answers)} variants on "
                    f"{len(built.positions)} rows, coverage {min(built.coverage):.0%} at worst"
                )
            entries.append(entry)
    jobs = [(i, scale) for i in range(len(sessions)) for scale in scales]
    judged: dict[tuple[int, float], dict[str, Any]] = {}
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                job: pool.submit(judge, sessions[job[0]], splits=splits, scale=job[1])
                for job in jobs
            }
            for job, future in futures.items():
                judged[job] = future.result()
                say(f"judged {sessions[job[0]].experiment_id[:6]} at scale {job[1]}")
    else:
        for job in jobs:
            judged[job] = judge(sessions[job[0]], splits=splits, scale=job[1])
            say(f"judged {sessions[job[0]].experiment_id[:6]} at scale {job[1]}")
    for entry in entries:
        if "index" in entry:
            entry["by_scale"] = {str(s): judged[entry["index"], s] for s in scales}
    gate = {}
    for scale in scales:
        results = [judged[i, scale] for i in range(len(sessions))]
        failed = [
            e["experiment"]
            for e in entries
            if "index" in e and not e["by_scale"][str(scale)]["gate"]["pass"]
        ]
        gate[str(scale)] = {
            "pass": bool(results) and not failed,
            "sessions": len(results),
            "failed": failed,
            "worst_gap": min((r["gate"]["gap"] for r in results), default=math.nan),
            "point_at_cap": _point_at_cap(results),
            "rules": _rules_gate([e for e in entries if "index" in e], str(scale)),
        }
    mix = label_mix(everything)
    rare = [m for m in mix if m["under_ten_percent"] and not m["even"]]
    return {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "splits": splits,
        "scales": list(scales),
        "primary_scale": scales[0],
        "gate_rule": (f"B's mean held-out score within {GATE} of today's pick, in every session"),
        "gate": gate,
        "kernel_confined": sorted(confined),
        "refused_calls": refused,
        "overall": _overall([e for e in entries if "index" in e]),
        "sessions": entries,
        "label_mix": mix,
        "imbalanced": {
            "found": bool(rare),
            "datasets": [m["dataset"] for m in rare],
        },
    }


def _point_at_cap(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The diagnostic rule against today's pick, by the gate's own measure."""
    gaps = [r["held_out"]["b_point"]["mean"] - r["held_out"]["today"]["mean"] for r in results]
    return {
        "within": sum(1 for g in gaps if g >= -GATE),
        "worst_gap": min(gaps, default=math.nan),
    }


def _rules_gate(entries: Sequence[dict[str, Any]], scale: str) -> dict[str, Any]:
    """Every rule against today's pick by the gate's measure, at one scale."""
    out: dict[str, Any] = {}
    for rule in RULES:
        gaps = {e["experiment"]: e["by_scale"][scale]["gaps"][rule] for e in entries}
        failed = [name for name, gap in gaps.items() if gap < -GATE]
        out[rule] = {
            "pass": bool(gaps) and not failed,
            "failed": failed,
            "within": len(gaps) - len(failed),
            "worst_gap": min(gaps.values(), default=math.nan),
            "mean_gap": sum(gaps.values()) / len(gaps) if gaps else math.nan,
        }
        if rule == "b_ahead" and entries:
            shares = [e["by_scale"][scale]["b_ahead_extension"]["extended_share"] for e in entries]
            out[rule]["extended_share"] = sum(shares) / len(shares)
    return out


def _overall(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Means over the judged sessions, at the shipped sizes."""
    if not entries:
        return {}

    def mean(values: Iterable[float]) -> float:
        listed = list(values)
        return sum(listed) / len(listed)

    calls = [e["full_size"]["calls_per_experiment"] for e in entries]
    return {
        "sessions": len(entries),
        "variants_per_session": mean(e["variants"] for e in entries),
        "calls_per_experiment": {m: mean(c[m] for c in calls) for m in calls[0]},
        "top2_base_once_per_run": mean(top2_base_once(entries)),
        "b_close_at_base_share": mean(e["full_size"]["close_at_base_share"] for e in entries),
        "b_ahead_extended_share": mean(e["full_size"]["b_ahead_extended_share"] for e in entries),
    }


def top2_base_once(entries: Sequence[dict[str, Any]]) -> list[int]:
    """Top 2 checked's calls per experiment when BASE is bought once per run: its base
    sample in the run's first judged experiment, its check rows the first time it is in
    the top 2. The entries are in the order the run made them."""
    sampled: set[tuple[str, str]] = set()
    capped: set[tuple[str, str]] = set()
    out = []
    for e in entries:
        full = e["full_size"]
        run = (e["source"], e["run"])
        calls = int(full["calls_per_experiment"]["top2"])
        if run in sampled:
            calls -= full["base_rows"]
        sampled.add(run)
        if 0 in full["top2_promoted"]:
            if run in capped:
                calls -= full["cap"] - full["base_rows"]
            capped.add(run)
        out.append(calls)
    return out


def rules(results: dict[str, Any]) -> dict[str, Any]:
    """Each rule's gate at every scale and its calls per experiment at the shipped sizes."""
    overall = results["overall"]
    calls = overall.get("calls_per_experiment", {})
    rows = []
    for rule, label in RULES.items():
        row: dict[str, Any] = {
            "rule": rule,
            "label": label,
            "by_scale": {scale: gate["rules"][rule] for scale, gate in results["gate"].items()},
            "calls_per_experiment": calls.get(rule, math.nan),
            "calls_vs_today": calls.get(rule, math.nan) / calls["today"] if calls else math.nan,
        }
        if rule == "b_ahead":
            row["extended_share_shipped_sizes"] = overall.get("b_ahead_extended_share", math.nan)
        if rule == "top2":
            once = overall.get("top2_base_once_per_run", math.nan)
            row["calls_base_once_per_run"] = once
            row["base_once_vs_today"] = once / calls["today"] if calls else math.nan
        rows.append(row)
    judged = [e for e in results["sessions"] if "by_scale" in e]
    room: dict[str, Any] = {}
    ties: dict[str, Any] = {}
    for scale in results["gate"]:
        at = [e["by_scale"][scale] for e in judged]
        # A base sample as large as the ranking half leaves B-fixed, balanced, extend
        # when ahead and top 2 checked ranking on today's rows, with nothing to extend.
        roomy = [j for j in at if j["b_base_rows"] < min(j["ranking_rows"], j["sizes"]["cap"])]
        shares = [j["b_ahead_extension"]["extended_share"] for j in roomy]
        room[scale] = {
            "sessions": len(roomy),
            "b_ahead_extended_share": sum(shares) / len(shares) if shares else math.nan,
        }
        gaps = [j["top2"]["gap_tie_to_base_rank"] for j in at]
        differs = [j["top2"]["tie_rule_differs_share"] for j in at]
        ties[scale] = {
            "differs_share": sum(differs) / len(differs) if differs else math.nan,
            "within": sum(1 for g in gaps if g >= -GATE),
            "worst_gap": min(gaps, default=math.nan),
        }
    return {
        "generated": results["generated"],
        "splits": results["splits"],
        "scales": results["scales"],
        "sessions": overall.get("sessions", 0),
        "gate_rule": f"the rule's mean held-out score within {GATE} of today's pick, "
        "in every session",
        "room": room,
        "top2_tie_to_base_rank": ties,
        "rules": rows,
    }


def rules_table(table: dict[str, Any]) -> str:
    """The rules side by side: one row each, every scale in a cell."""
    scales = [str(s) for s in table["scales"]]
    each = " / ".join(scales)
    lines = [
        f"| rule | gate ({each}) | worst gap ({each}) | mean gap ({each}) "
        f"| sessions within {GATE} ({each}) | calls/experiment |",
        "|---|---|---|---|---|---|",
    ]
    for row in table["rules"]:
        at = [row["by_scale"][s] for s in scales]
        verdicts = " / ".join("pass" if g["pass"] else "FAIL" for g in at)
        worst = " / ".join(format(g["worst_gap"], "+.4f") for g in at)
        mean = " / ".join(format(g["mean_gap"], "+.4f") for g in at)
        within = " / ".join(f"{g['within']} of {table['sessions']}" for g in at)
        lines.append(
            f"| {row['label']} | {verdicts} | {worst} | {mean} | {within} "
            f"| {row['calls_per_experiment']:,.0f} ({row['calls_vs_today']:.2f}x today) |"
        )
    return "\n".join(lines)


def rules_md(table: dict[str, Any]) -> str:
    """The rules table and what sits behind it."""
    lines = [
        "# Day 8a replay: the selection rules side by side",
        "",
        f"Generated {table['generated']}. {table['sessions']} sessions, {table['splits']} seeded "
        f"half splits each, at scales {', '.join(str(s) for s in table['scales'])}. Gate: "
        f"{table['gate_rule']}. Gap: the rule's mean held-out score less today's.",
        "",
        rules_table(table),
        "",
    ]
    for row in table["rules"]:
        failed = "; ".join(
            f"{scale}: {', '.join(g['failed']) or 'none'}" for scale, g in row["by_scale"].items()
        )
        lines.append(f"- {row['label']}. Failed sessions by scale, {failed}.")
        if row["rule"] == "b_ahead":
            shares = ", ".join(
                f"{room['b_ahead_extended_share']:.0%} at {scale} over the "
                f"{room['sessions']} sessions with room"
                if room["sessions"]
                else f"none at {scale}"
                for scale, room in table["room"].items()
            )
            lines.append(
                f"  Challenges extended: {row['extended_share_shipped_sizes']:.0%} at the "
                f"shipped sizes; in the replay {shares}."
            )
        if row["rule"] == "top2":
            ties = "; ".join(
                f"{tie['differs_share']:.1%} of picks at {scale}, {tie['within']} of "
                f"{table['sessions']} sessions within {GATE}, worst {tie['worst_gap']:+.4f}"
                for scale, tie in table["top2_tie_to_base_rank"].items()
            )
            lines += [
                f"  With BASE bought once per run (its answers cached after the run's first "
                f"experiment): {row['calls_base_once_per_run']:,.0f} calls per experiment "
                f"({row['base_once_vs_today']:.2f}x today). Every row of the table pays for "
                "BASE in every experiment.",
                f"  A tie at the cap handed to the higher base-sample score instead of the "
                f"earlier variant: {ties}.",
            ]
    roomy = ", ".join(f"{room['sessions']} at {scale}" for scale, room in table["room"].items())
    lines += [
        "",
        f"Sessions with room, where the base sample is smaller than the ranking half: "
        f"{roomy}. In every other session B-fixed, balanced, extend when ahead and top 2 "
        "checked rank on today's rows with nothing to extend, so they pick what today "
        "picks; B still keeps the leader on a close call.",
        "",
        "Calls per experiment are at the shipped sizes on the session's own rows plus one "
        "submit: the base sample, the steps to the cap for each extended call and once for "
        "the leader. The cache ends before the cap, so under B a close call leaves the "
        "leader in place, and under B-fixed and extend when ahead it goes to the higher "
        "score on every row the cache holds up to the cap, the check's size. Top 2 checked "
        "is every variant on the base sample and the top 2 on as many rows again, so their "
        "base-sample answers are not bought twice.",
    ]
    return "\n".join(lines) + "\n"


def summary(results: dict[str, Any]) -> str:
    """A short read of the results for a person."""
    primary = str(results["primary_scale"])
    lines = [
        "# Day 8a replay: option B against today's scoring",
        "",
        f"Generated {results['generated']}. Zero model calls: every answer came from the "
        f"answer cache, and the kernel refused {results['refused_calls']} attempts to call out.",
        f"{results['splits']} seeded half splits per session. Gate: {results['gate_rule']}.",
        "",
    ]
    for scale, gate in results["gate"].items():
        verdict = "PASS" if gate["pass"] else "FAIL"
        failed = ", ".join(gate["failed"]) or "none"
        point = gate["point_at_cap"]
        lines.append(
            f"- scale {scale}: {verdict} over {gate['sessions']} sessions; worst gap "
            f"{gate['worst_gap']:+.4f}; failed: {failed}. Diagnostic: with a call still "
            f"close at the cap handed to the higher score, {point['within']} of "
            f"{gate['sessions']} sessions are within {GATE} (worst {point['worst_gap']:+.4f})."
        )
    overall = results["overall"]
    if overall:
        calls = overall["calls_per_experiment"]
        lines += [
            "",
            f"Over {overall['sessions']} sessions at the shipped sizes: "
            f"{overall['variants_per_session']:.1f} variants each; B's first look is a close "
            f"call for {overall['b_close_at_base_share']:.0%} of challenges; calls per "
            f"experiment today {calls['today']:.0f} (recorded {calls['today_recorded']:.0f}), "
            f"B {calls['b']:.0f}, screen {calls['screen']:.0f}, top 2 checked "
            f"{calls['top2']:.0f} ({overall['top2_base_once_per_run']:.0f} with BASE bought "
            "once per run).",
            "",
            "## The rules side by side",
            "",
            rules_table(rules(results)),
        ]
    lines += [
        "",
        f"## Held-out score of each pick, scale {primary}",
        "",
        "| session | data | variants | rows | today mean / p10 / own | B mean / p10 / own "
        "| screen mean | B, close at cap to the higher score | B - today | gate "
        "| top 2 checked mean | top 2 - today "
        "| calls today / B / screen / top 2 | B close at base 100 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in results["sessions"]:
        if "by_scale" not in e:
            continue
        r = e["by_scale"][primary]
        h = r["held_out"]
        full = e["full_size"]
        c = full["calls_per_experiment"]

        def three(m: str, held: dict[str, Any] = h) -> str:
            return f"{held[m]['mean']:.3f} / {held[m]['p10']:.3f} / {held[m]['own']:.3f}"

        lines.append(
            f"| {e['experiment']} | {e['source']} | {e['variants']} | {e['rows']} "
            f"| {three('today')} | {three('b')} | {h['screen']['mean']:.3f} "
            f"| {h['b_point']['mean']:.3f} | {r['gate']['gap']:+.4f} "
            f"| {'pass' if r['gate']['pass'] else 'FAIL'} "
            f"| {h['top2']['mean']:.3f} | {r['gaps']['top2']:+.4f} "
            f"| {c['today']:.0f} / {c['b']:.0f} / {c['screen']:.0f} / {c['top2']:.0f} "
            f"| {full['close_at_base_share']:.0%} |"
        )
    skipped = [e for e in results["sessions"] if "skipped" in e]
    if skipped:
        lines += [
            "",
            "Skipped: "
            + "; ".join(f"{e.get('experiment', e['source'])} ({e['skipped']})" for e in skipped),
        ]
    found = results["imbalanced"]
    mix = ", ".join(
        f"{m['dataset']} {m['labels']} labels, smallest {m['smallest_share']:.1%}"
        for m in results["label_mix"]
    )
    lines += [
        "",
        "## A label under 10%",
        "",
        (
            f"Found in {', '.join(found['datasets'])}."
            if found["found"]
            else "None in the corpus: no dataset has a rare label in an uneven mix."
        )
        + f" Label mixes: {mix}.",
        "",
        "## Read with care",
        "",
        "- Every session measured its variants on its own first 100 to 150 training rows, "
        "and only those are in the cache. Half rank, half judge, so the methods rank on 50 "
        "to 75 rows. At scale 0.5 every size is halved to keep its ratio to today's sample; "
        "at 1.0 B's base sample is the whole ranking half.",
        "- B's cap is held to the ranking half, so a close call extends at most to today's "
        "rows. In a run the top 2 are checked on twice the base sample: 200 rows on these "
        "datasets, 240 on toxicity_jigsaw's 1,200 training rows.",
        "- The methods choose among the variants the session wrote. Calls B or the screen "
        "save would buy more variants in a run; the replay does not credit that.",
        "- Calls per experiment are at the shipped sizes on the session's own rows, plus "
        "one submit over the loop slice: today's is every variant on those rows, B is "
        "the base sample plus one step to the cap for each close call (and once for the "
        "leader), the screen is 25 records each and the top 2 on the base sample, top 2 "
        "checked is the base sample each and the top 2 on as many rows again.",
        "- The column that hands a call still close at the cap to the higher score is "
        "B-fixed. The gate line above is B's; the rules table puts each rule to the same "
        "test.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    here = Path(__file__).resolve().parent.parent
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=Path.home() / "iterate-evidence-20260921")
    parser.add_argument(
        "--demo", type=Path, default=Path.home() / "Desktop" / "N2" / "iterate-demo" / ".iterate"
    )
    parser.add_argument("--examples", type=Path, default=here / "examples")
    parser.add_argument("--splits", type=int, default=SPLITS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    results = run(
        corpus(args.evidence, args.demo, args.examples),
        splits=args.splits,
        workers=args.workers,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / RESULTS_JSON).write_text(json.dumps(results, indent=2) + "\n")
    (args.out / SUMMARY_MD).write_text(summary(results))
    table = rules(results)
    (args.out / RULES_JSON).write_text(json.dumps(table, indent=2) + "\n")
    (args.out / RULES_MD).write_text(rules_md(table))
    primary = results["gate"][str(results["primary_scale"])]
    print(f"gate at scale {results['primary_scale']}: {'pass' if primary['pass'] else 'FAIL'}")
    print(f"wrote {args.out / RESULTS_JSON}, {SUMMARY_MD}, {RULES_JSON} and {RULES_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
