"""The deterministic experiment dossier: what a finished session did, with no LLM.

A dossier NEVER invents. Every fact is a line the session printed or a value
computed from the cell records, which is what makes it safe as the Summarizer's
input and fallback. It feeds the Summarizer and the ledger and is deliberately not
rendered into the supervisor's planning prompt.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING, Any

from iterate.core import codegen
from iterate.core.scoring import AVERAGES, REGISTRY, split_name

if TYPE_CHECKING:
    from collections.abc import Callable

# A shape tuple as pandas/numpy prints it: (1234, 15). The single most reliable
# data fact in agent stdout — models print shapes constantly and in one format.
_SHAPE = re.compile(r"\(\s*\d+\s*,\s*\d+\s*\)")
_FLOAT = re.compile(r"-?\d+\.\d+")
_CHECK_LINES = ("best: top 2 checked on ", "submit: checked the top 2 first: ")
# What an image session's helpers print for a fit: its record as JSON, then its score.
_FITTED = re.compile(r'^(?:FIT|MODEL) \{".*\nval .+? = (-?\d+\.\d+)', re.MULTILINE)
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?=\.\d)")
_PERCENT = re.compile(r"(-?\d+\.\d+)\s?%")
# The patterns below read a printed line in lower case.
_SAYS = re.compile(r"val(?!ues?(?![a-z]))|score|best[ _](?:\w+ )?value\W{1,3}(?=-?\d)")
# A score and right behind it the threshold it was reached at: "f1 0.65 (threshold = 0.58)".
# One whose threshold stands in front has it already, and what follows is a second score:
# "at 0.5: 0.56, at best threshold: 0.64".
_ITS_THRESHOLD = re.compile(
    r"((?:(?:\bat|@|threshold)\W*\d?\.\d+|default(?: threshold)?)\W+\d\.\d+)"
    r"|(\d\.\d+)[^\w>]+(?:(?:at|with|best|tuned|optimal) )*threshold\W+\d+\.\d+"
)
# What stands right behind a score and is none: its spread, its change, its threshold by a short
# name, seconds, the log loss beside another score. What ``second`` holds is the same on a log
# scale or a setting, or the score of a model called "log-target" or "lr".
_BEHIND = re.compile(
    r"(\d+\.\d+)(?:"
    r"[\s,;(\[]*(?:\+/-|\+-|\u00b1|std\w*)[\s:=]*\d+\.\d+"
    r"|[\s,;(\[]+(?:(?:change|delta|diff)[\s:=]*)?[+-]\d+\.\d+"
    r"|[\s,;(\[]*(?:@|(?:at|thr(?:esh(?:old)?)?|th|t|cut-?off)\b)[\s:=]*0?\.\d+"
    r"|[\s,;(\[]+(?:in |fit |time )?\d+\.\d+ ?s(?:ec\w*)?\b"
    r"|[\s,;(\[]+log\Wloss\W[^|]*?\d+\.\d+"
    r"|[\s,;(\[]+(?:log\W[^|]*?"
    r"|(?:with )?(?:c|alpha|lr|learning_rate|l2\w*|eta|gamma)[\s:=]*)(?P<second>\d+\.\d+))\)?"
)
_TRAIN = re.compile(r"(?<![a-z])train(?:ing)?(?![a-z])")
_TRAINED = re.compile(rf"{_TRAIN.pattern}(?:(?!val)[^|,;])*?-?\d+\.\d+")
# What stands between the score's name and the score.
_NOT_YET = re.compile(
    r"""
    ^\s*\((?=[^()]*[a-z])[^()]*\)(?=.*\d\.\d)              # "f1 (lr=0.05): 0.61"
    | \d+\.\d+[)\]\s]*(?:[:=]|[-=]>|to\b)\s*(?=-?\d+\.\d)  # "f1 @ 0.3: 0.61", "f1 0.56 -> 0.61"
    | threshold\W*\d+\.\d+(?=.*\d\.\d)                      # "f1 at threshold 0.3 is 0.61"
    | (?:\bat|@)\s*\d+\.\d+\s+(?=-?\d+\.\d)                # "f1 at 0.3 0.61"
    | \[[^][\d]*\d+\.\d+[^][\d]+\d[^][]*(?:\]|$)           # "f1 [0.60 0.62] mean 0.61"
    """,
    re.VERBOSE,
)
# A number near the score's name that is not the score, by the words in front of the name,
# which stands as "|", and those between the two.
_CHANGE = r"(?:change|delta|diff(?:erence)?|gain|importance|improvement|std)"
_NO_SCORE = re.compile(
    rf"""
    {_TRAIN.pattern}
    | {_CHANGE}\s(?:in\s|of\s)?\|                             # "gain in f1: 0.01"
    | \|[\s(_-]*{_CHANGE}(?:\s(?:over|from|vs)\b.*)?[\s:=(]*$  # "f1 gain over the best: 0.01"
    | \bstd[\s:=(]*$                                           # "f1 [0.60 0.62] std 0.01"
    | [|\s(]\+\s*$                                             # "f1 +0.01"
    | \|.*\{{                                                  # "best by f1: {{'c': 0.1}}"
    # "best f1 threshold: 0.35"
    | \|[\s_-]*(?:(?:best|tuned|optimal|optimi[sz]ed|maximi[sz]ing|decision)[\s_-]+)*threshold\W*$
    | threshold\s(?:\(|(?:for|maximi[sz]ing)\s)\|              # "threshold for f1: 0.35"
    """,
    re.VERBOSE,
)
# An older number behind a score: "f1 0.65 (was 0.64)", "f1 0.65 with ratio, baseline f1 0.64",
# "f1 0.65 prior l2=20 0.66". NAME stands for the run's own score.
_WAS = (
    r"(\d\.\d+[^\d(),;|]*)(?:,? ?\(|, | (?=prior))"
    r"(?:baseline|best(?: NAME)? so far|old|prev(?:ious)?|prior|was)(?: best)?"
    r"(?: (?:val\w*|score|NAME))*[ :=]+(?:\w+=\w+ )?-?\d+\.\d+"
)
# Where a line goes on to another number: "mae 180.2 | baseline 181.7", "f1 0.65 vs best 0.66".
_BESIDE = re.compile(r"\s\|\s|\b(?:vs|versus|against|beats?|compared (?:to|with))\b")
# A part that calls its own number the older one: "baseline f1 0.56 | with ratio 0.61".
_OLDER = re.compile(
    r"(?<![a-z])(?:base|baseline|before|carried|current|old|original|plain|prev(?:ious)?|prior|raw"
    r"|unweighted|without)"
    r"(?![a-z]| threshold)|(?<![a-z])default(?![a-z])|(?:\bat|@) ?0\.50*(?!\d)"
)
_ERROR_TYPE = re.compile(r"[\w.]*(?:Error|Exception|Interrupt|Exit|Warning)(?::|$)")
# Words that mark a printed line as an observation about the DATA rather than
# progress chatter. Matched on the line, not the code, so it reflects what the
# session actually learned.
_DATA_WORDS = (
    "shape",
    "loaded",
    "dtype",
    "missing",
    "null",
    "nan",
    "balance",
    "class",
    "unique",
    "cardinality",
    "rows",
    "columns",
    # Added with the free inspect step, whose prompt asks for exactly these: the
    # extractor is what decides which of the printed lines survive into the
    # planning context, so a word the step is told to print has to be a word the
    # extractor recognises.
    "count",
    "distribution",
    "skew",
    "corr",
    "duplicat",
    "constant",
)
# Word-bounded, and `_` counts as a boundary so "val_f1: 0.55" is still a score.
# The substring form of this test discarded "missing values: 11", "value_counts:
# ..." and "interval columns: 4" — the most common EDA output there is — because
# each contains the letters "val".
_RESULT_WORD = re.compile(r"(?<![a-z])(?:val|validation|scores?)(?![a-z])")
_TRAIL = 8
# An error this many times under the holdout's is in another unit, as on the log of a price.
_ANOTHER_UNIT = 20
# A number this many times a best's holdout score, or that many times under it, is not what its
# model scored on the validation rows.
_UNLIKE = 1.5
_DATA_LINE = 1000  # a longer printed line is data, not a score
_MAX_FACTS = 12
_MAX_FAILURES = 6
_LINE_CAP = 160


@dataclass(frozen=True)
class Dossier:
    """One finished experiment, as observed rather than as described."""

    techniques: list[str] = field(default_factory=list)
    data_facts: list[str] = field(default_factory=list)
    val_trail: list[float] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    score: float | None = None
    fallback: bool = False  # the harness's fallback cell handed the answers in, not the session
    cells_run: int = 0
    cells_errored: int = 0
    cells_timed_out: int = 0
    cells_ended: int = 0

    @property
    def clean(self) -> bool:
        """No errored or timed-out cells — the session ran straight through."""
        return not (self.cells_errored or self.cells_timed_out or self.cells_ended)

    def render(self) -> str:
        """A capped text block, for the Summarizer's input and its fallback.

        Not for the planning prompt: see the module docstring on the June
        regression. Callers that want this in front of the supervisor should have a
        same-model before/after measurement to point at.
        """
        lines: list[str] = []
        if self.techniques:
            lines.append("used: " + ", ".join(self.techniques))
        if self.data_facts:
            lines.append("observed: " + " | ".join(self.data_facts))
        if self.val_trail:
            lines.append("validation: " + " -> ".join(f"{v:.4f}" for v in self.val_trail))
        if self.failures:
            lines.append("failed: " + " | ".join(self.failures))
        shape = f"{self.cells_run} cells"
        if self.cells_errored:
            shape += f", {self.cells_errored} errored"
        if self.cells_timed_out:
            shape += f", {self.cells_timed_out} timed out"
        if self.cells_ended:
            shape += f", {self.cells_ended} ended Python"
        lines.append("session: " + shape)
        return "\n".join(lines)


def _cell_dicts(experiment: Any) -> list[dict[str, Any]]:
    cells = experiment.candidate.changes.get("cells")
    if not isinstance(cells, list):
        return []
    return [c for c in cells if isinstance(c, dict)]


# In a try's code behind a statement that did not run to its end.
_HALF_DONE = "# That did not run to its end. What it had made by then is used below."


def as_it_ran(cell: dict[str, Any]) -> dict[str, Any]:
    """A stored cell that failed or was stopped, as the lines of it that count. Any other cell,
    and one without such lines, as it is."""
    if not cell.get("counts"):
        return cell
    code = "\n".join(str(cell["code"]).splitlines()[: cell["counts"]])
    if cell.get("half_done"):
        code += f"\n{_HALF_DONE}"
    return {**cell, "code": code, "error": None, "timed_out": False}


def cells_that_ran(experiment: Any) -> list[dict[str, Any]]:
    """A try's cells that ran to their end, and of any other the lines that count."""
    cells = map(as_it_ran, _cell_dicts(experiment))
    return [cell for cell in cells if not (cell.get("error") or cell.get("timed_out"))]


def code_that_ran(experiment: Any) -> str | None:
    """The code a try's answers rest on, the harness's own fallback cell included. Its whole
    code where it keeps no cell that ran."""
    ran = [
        str(cell["code"])
        for cell in cells_that_ran(experiment)
        if cell.get("source") in ("agent", "fallback") and cell.get("code")
    ]
    code = experiment.candidate.changes.get("code")
    return "\n\n".join(ran) or (code if isinstance(code, str) else None)


def to_build_on(experiment: Any) -> tuple[str | None, str | None]:
    """A best's code for the next try to start from, without the models that lost on the way to
    it, and all that the cell which scored it on the validation rows printed. The whole code where
    the cells do not show for sure which of it counts, and None where a new score could not be
    held against what was printed."""
    whole = code_that_ran(experiment)
    metrics = experiment.result.metrics if experiment.result is not None else None
    if whole is None or metrics is None:
        return whole, None
    ran = [c for c in cells_that_ran(experiment) if c.get("source") in ("agent", "fallback")]
    holdout = metrics.primary_value
    trails = [_val_trail([cell], metrics.primary, holdout) for cell in ran]
    printed = {n: str(ran[n]["stdout"]) for n, scores in enumerate(trails) if scores}
    own, codes = _naming(metrics.primary), [str(cell.get("code") or "") for cell in ran]
    read = {n: _as_scored(said, metrics.primary).lower() for n, said in printed.items()}
    # The cells that name the run's own score go first: "val accuracy" can stand before "val f1".
    by_name = {n: said for n, said in printed.items() if own.search(read[n])}
    cuts = [codegen.cut_to_the_answers(codes, each) for each in (by_name, printed)]
    cut = next((each for each in cuts if each and each[2]), cuts[0] or cuts[1])
    if cut is None:
        return whole, None
    code, at, comparable = cut
    another = None if at in by_name else _ANOTHER_SCORE.search(read[at])
    if another and not _FLOAT.search(read[at][: another.start()]):
        comparable = False  # "val f1: 0.71" where a run is judged by its average precision
    # 0.51 beside a holdout score of 0.88 is a threshold.
    alike = any(holdout > 0 and 1 / _UNLIKE < x / holdout < _UNLIKE for x in trails[at])
    return code, printed[at].strip() if comparable and alike else None


def error_line(error: str) -> str:
    """What went wrong, in one line: the last error's type and its message to the end, or
    the last line when none opens with a type.

    The Coder, the Summarizer and the record of failures all name an error by it, so they
    agree on what "the same failure" is. scikit-learn ends some messages in a list of
    columns, and the last line alone is then a column's name."""
    last = (error or "").rpartition("Traceback (most recent call last)")[2]
    lines = [ln.strip() for ln in last.splitlines() if ln.strip()]
    opens = [i for i, ln in enumerate(lines) if _ERROR_TYPE.match(ln)]
    return " ".join(lines[opens[-1] if opens else -1 :])[:_LINE_CAP]


def data_facts_from_cells(cells: list[dict[str, Any]]) -> list[str]:
    """Lines the session printed that state something about the data.

    Quoted verbatim (trimmed), never rewritten. A line qualifies if it carries a
    shape tuple or names a data property — which keeps ordinary progress chatter
    ("fitting model", "done") out without needing to understand the line.
    """
    facts: list[str] = []
    seen: set[str] = set()
    for cell in cells:
        for raw in (cell.get("stdout") or "").splitlines():
            line = raw.strip()
            if not line or len(line) > _LINE_CAP:
                continue
            low = line.lower()
            if not (_SHAPE.search(line) or any(w in low for w in _DATA_WORDS)):
                continue
            # A validation score is a result, not a data fact; it has its own field.
            if _RESULT_WORD.search(low):
                continue
            if line in seen:
                continue
            seen.add(line)
            facts.append(line)
    return facts[:_MAX_FACTS]


def _short(metric: str) -> str:
    """The score's name without its label and its average: f1 for "f1 of 1" and for f1_macro."""
    name = split_name(metric)[0]
    return next((name.removesuffix(f"_{a}") for a in AVERAGES if name.endswith(f"_{a}")), name)


def _a_column_too(metric: str, cells: list[dict[str, Any]]) -> bool:
    """Whether f1 is a column of the table as well: the session then prints its f0 or f2."""
    letters = _short(metric).rstrip("0123456789")
    if not (number := _short(metric)[len(letters) :]):
        return False
    others = re.compile(rf"(?<![a-z0-9]){letters}(?!{number}(?!\d))\d+(?![a-z0-9])")
    return any(others.search((cell.get("stdout") or "").lower()) for cell in cells)


# Not the area under precision and recall: "PR-AUC", "AUC (PR)".
_ROC = r"(?<!pr[ _-])(?<!recall[ _-])auc(?![ _-]?\(?pr(?![a-z]))|auroc"
# What a session calls a score for short, where its name here is another. Not by one letter alone:
# "p-value 0.31", "r = 0.45".
_FOR_SHORT = {
    "accuracy": "acc",
    "average_precision": r"ap|auprc|(?:pr|precision[ -]recall)[ _-]?auc|auc[ _-]?\(?pr",
    "balanced_accuracy": "bal(?:anced)?[ _-]acc",
    "matthews_corrcoef": "mcc",
    "mean_absolute_error": "mae",
    "mean_absolute_percentage_error": "mape",
    "mean_squared_error": "mse",
    "precision": "prec",
    "recall": "rec",
    "roc_auc": _ROC,
    "roc_auc_ovo": _ROC,
    "roc_auc_ovr": _ROC,
    "root_mean_squared_error": "rmse",
}


# Columns are called so too: acc_x, ap_hi, prec_mm, rec_count.
_OPENS_A_COLUMN = frozenset({"acc", "ap", "mcc", "prec", "rec"})


def _naming(metric: str) -> re.Pattern[str]:
    """The run's own score as a session writes it, in lower case: f1 for f1_macro and for
    "f1 of 1", and "average precision" for average_precision. Not where the word is part of
    another score's name, "balanced accuracy" or "f1_weighted"."""
    name, short = split_name(metric)[0], _short(metric)
    others = [n.partition(short) for n in (*REGISTRY, "precision-recall") if n != name]
    ahead = {before for before, held, _ in others if held and before}
    behind = {after for _, _, after in others if after}
    # "Weighted F1" on two labels is as often the f1 of a model with class weights.
    ahead |= {f"{a[1:]}_" for a in behind if a != "_weighted" or name != short}

    def spelled(words: str, between: str = "[ _-]") -> str:
        return re.escape(words).replace("_", between)

    # "F1 (weighted)" beside "F1 (macro)", but on two labels the f1 of a model with weights.
    opens = r"[ _-]?[(\[]?" if name != short else "[ _-]"
    also = _FOR_SHORT.get(short.removeprefix("neg_"), "(?!)")
    return re.compile(
        "".join(f"(?<!{spelled(word)})" for word in sorted(ahead))
        + rf"(?<![a-z0-9])(?:{spelled(short, '[ _-]?')}|{also})(?![a-z0-9])"
        + "".join(f"(?!{spelled(word, opens)})" for word in sorted(behind))
    )


def _named_score(part: str, own: re.Pattern[str]) -> str | None:
    """The first number behind the name of the run's own score that is the score, not a setting
    or a threshold in between. A line that names it twice gives the last."""
    for name in reversed(list(own.finditer(part))):
        if name.group() in _OPENS_A_COLUMN and part[name.end() :].startswith("_"):
            continue
        ahead = re.split(r"[,;]|\d\.\d", part[: name.start()])[-1]
        behind = _NOT_YET.sub(lambda m: re.sub(r"\d", "n", m.group()), part[name.end() :])
        number = _FLOAT.search(behind)
        if number and not _NO_SCORE.search(f"{ahead}|{behind[: number.start()]}"):
            return number.group()
    return None


def _without_others(part: str, own: re.Pattern[str] | None) -> str:
    """A part of a line without its training scores and those named as another score, where a
    number is left."""
    rest = _TRAINED.sub("", part)
    part = rest if _FLOAT.search(rest) else part
    rest = _named_scores(own).sub(lambda m: "" if m["other"] else m.group(), part) if own else part
    return rest if _FLOAT.search(rest) else part


def _score_in(part: str, own: re.Pattern[str] | None) -> str | None:
    """The score a part of a line gives: its last number where it says "val" or "score", else
    the one behind the name of the run's own. An older number behind it is passed over, and a
    training score where there is another, and so is one that is named as another score."""
    part = _without_others(part, own)
    part = re.sub(_WAS.replace("NAME", own.pattern if own else "(?!)"), r"\1", part)
    if not _SAYS.search(part):
        return _named_score(part, own) if own else None

    def keeps(m: re.Match[str]) -> str:
        second = m["second"] is not None and _alike(m[1], m["second"])
        return m.group() if second or (own and own.search(m.group())) else m[1]

    return next(reversed(_FLOAT.findall(_BEHIND.sub(keeps, part))), None)


def _alike(first: str, second: str) -> bool:
    """Whether the second number can be such a score as the first as well: written to as many
    decimals, and half to double."""
    decimals = len(first.partition(".")[2]) == len(second.partition(".")[2])
    return decimals and abs(float(first)) / 2 <= abs(float(second)) <= abs(float(first)) * 2


# Not by its first letters: "accommodates", "account_age".
_ANOTHER = r"\w*auc|auroc|acc(?:uracy)?(?![a-z])\w*|precision|recall|rmse|mae|r2|f1"
_ANOTHER_SCORE = re.compile(rf"(?<![a-z])(?:{_ANOTHER})(?![a-z])")
_FOR_SHORT_TOO = rf"{_ANOTHER}|ap|auprc|log[ _-]?loss|mape|mcc|mse|prec|rec"
_BY_ITS_LETTER = {"p": "precision", "r": "recall, pearson"}


@functools.lru_cache(maxsize=64)
def _named_scores(own: re.Pattern[str]) -> re.Pattern[str]:
    """The name of the run's own score up to the number behind it, whatever stands between, as in
    "f1 / roc auc: 0.62 / 0.84". Or ``other``: the number right behind another one's, as in
    "recall 0.76", "R2: 0.87" and "precision (class 1) = 0.56"."""
    letters = [x for x, names in _BY_ITS_LETTER.items() if not own.search(names)]
    return re.compile(
        rf"(?:{own.pattern})(?:(?!\d+\.\d).)*(?:\d+\.\d+)?"
        rf"|(?<![a-z0-9])(?:{'|'.join([_FOR_SHORT_TOO, *letters])})"
        r"(?:[ _](?:macro|micro|score|weighted))?(?: ?\([^().]*\))?"
        r"\W{1,3}(?P<other>-?\d+\.\d+)"
    )


@functools.lru_cache(maxsize=64)
def _listed(own: re.Pattern[str]) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """A score's name, and several in a row with numbers in a row behind them."""
    # (?>: with two ways to read each name, a line of thirty takes minutes.
    name = rf"(?>{own.pattern}|(?<![a-z0-9])(?:{_FOR_SHORT_TOO}|p|r)(?![a-z0-9]))"
    next_one, number = r"(?:\s*[/,|&+]\s*|\s+and\s+|\s+)", r"-?\d+\.\d+"
    names, numbers = (rf"({one}(?:{next_one}{one})+)" for one in (name, number))
    return re.compile(name), re.compile(rf"{names}[^\w.-]*{numbers}")


def _each_with_its_number(line: str, own: re.Pattern[str]) -> str:
    """"f1/recall: 0.62 0.68" as "f1 0.62 recall 0.68"."""
    name, rows = _listed(own)

    def pairs(m: re.Match[str]) -> str:
        names, numbers = name.findall(m[1]), _FLOAT.findall(m[2])
        if len(names) != len(numbers):
            return m.group()
        return " ".join(f"{one} {number}" for one, number in zip(names, numbers, strict=True))

    return rows.sub(pairs, line)


# "boosting 0.6327": a model of the try and its score. No setting and no other score.
_A_MODEL = re.compile(
    rf"\s*(?!.*(?<![a-z])(?:best|was|train(?:ing)?|test|thr\w*|loss|{_ANOTHER}|std|delta|change|gain"
    r"|diff)(?![a-z]))[a-z][a-z0-9 _+-]* -?(\d+\.\d+)\s*"
)
# The words beside a line's first score that name no model.
_NO_MODEL = re.compile(
    r"(?<![a-z])(?:val\w*|scores?|mean|cv|macro|micro|weighted|class|label|yes|no|auc)(?![a-z])"
)


def _in_a_row(first: str, parts: list[str]) -> list[float]:
    """The scores of "f1 logistic 0.57 | boosting 0.63 | average 0.62". The first alone, unless
    every part behind it is a name and one number that could be such a score as well."""
    row = [float(first)]
    for part in parts:
        model = _A_MODEL.fullmatch(part)
        if model is None or _OLDER.search(part) or not _alike(first, model[1]):
            return row[:1]
        row.append(float(model[1]))
    return row


def _score_on(
    line: str, own: re.Pattern[str] | None, best: Callable[[list[float]], float] | None = None
) -> str | None:
    """The try's own validation score on a printed line, from the first part that gives one: a
    line often goes on to an older score. A part that names the run's own score goes first. One
    whose number is a training score or a loss gives way to the rest, and so does an older one,
    where the rest gives a number that can be the newer. ``best``: the better of two, which a row
    of the try's own models gives, the first named with a model of its own."""
    line = _ITS_THRESHOLD.sub(r"\1\2", line.lower())
    line = _each_with_its_number(line, own) if own else line
    parts = _BESIDE.split(line)
    scores = [(n, score) for n, part in enumerate(parts) if (score := _score_in(part, own))]
    if not scores:
        said = _SAYS.search(line)
        return _score_in(line[said.start() :] if said else line, own)
    named = next((s for s in scores if own and own.search(parts[s[0]])), None)
    n, score = named or scores[0]
    part, rest = parts[n], " | ".join(parts[n + 1 :])
    another = "loss" in part or ("val" not in part and _TRAIN.search(part))
    if (older := _OLDER.search(part)) or (another and not named):
        newer = _score_on(rest, own, best) or _score_in(f"val {rest}", own) or score
        if older and (_ANOTHER_SCORE.search(_unnamed(rest, own)) or not _alike(score, newer)):
            return score
        return newer
    if best and "|" in line and re.search("[a-z]", _NO_MODEL.sub("", _unnamed(part, own))):
        return str(best(_in_a_row(score, parts[n + 1 :])))
    return score


def _unnamed(part: str, own: re.Pattern[str] | None) -> str:
    """A part of a line without the name of the run's own score."""
    return own.sub("", part) if own else part


# In front of a number that is a setting and no score: "@ 0.3412", "threshold 0.3512".
_SETS = re.compile(r"(?:[@=]|\b(?:at|t|th|thr(?:esh(?:old)?)?|cut-?off))\W*$")
_FIGURES = 4  # a number with fewer can come up twice by chance


def _figures(number: str) -> int:
    return len(re.sub(r"\D", "", number).lstrip("0"))


def _the_new_one(score: str, line: str, own: re.Pattern[str] | None, had: set[str]) -> str:
    """For a score read off a line that the session ``had`` before, the new one in front of it:
    "with ratio 190.05 baseline 186.44". The same one again where it is the run's own score that
    names it, or it alone is called a validation score, as in "alpha 0.4512 val 0.6275", or where
    no number in front of it can be such a score."""
    if _figures(score) < _FIGURES:
        return score
    line = _without_others(line.lower(), own)
    at = max(line.rfind(score), 0)
    for number in reversed([*_FLOAT.finditer(line[:at])]):
        said = number.group()
        front, between = line[: number.start()], line[number.end() : at]
        named = own and own.search(between)
        if named or (_SAYS.search(between) and not _SAYS.search(front)):
            break
        fits = abs(float(score)) / 2 <= abs(float(said)) <= abs(float(score)) * 2
        new = said not in had and _figures(said) >= _FIGURES
        if new and fits and not _SETS.search(front):
            return said
    return score


def _best_of(metric: str) -> Callable[[list[float]], float] | None:
    """max or min, whichever finds the best score, or None where the metric is not known."""
    spec = REGISTRY.get(split_name(metric)[0])
    return None if spec is None else max if spec.direction == "maximize" else min


_R2 = re.compile(r"(?i)(?<![a-z0-9])r(?:\u00b2|\^2|[ -]squared)")


def _as_scored(line: str, metric: str) -> str:
    """A line with its numbers as the run's score counts them: no comma in 58,493.81, and
    where the best there is is 1, 61.2% as 0.612 and no number above 1. Where lower is better
    a percentage is a change or a share of something, never the score."""
    line = _R2.sub("R2", _THOUSANDS.sub(lambda m: m.group().replace(",", ""), line))
    if (best := _best_of(metric)) is None:
        return line
    if best is min and "percentage" not in metric:
        return _PERCENT.sub("", line)
    line = _PERCENT.sub(lambda m: f"{float(m[1]) / 100:.6f}", line)
    return _FLOAT.sub(lambda m: m[0] if float(m[0]) <= 1 else "", line) if best is max else line


# A booster's or scikit-learn's line for one round, "[12]	validation_0-logloss:0.69", and what the
# libraries call the run's score there.
_ROUND = re.compile(r"\[\d+\]\t|\[\d+/\d+\] \d+ tree")
_BY_THE_LIBRARY = {"mae": " l1:", "mse": " l2:", "roc_auc": "auc:"}


def _val_trail(
    cells: list[dict[str, Any]], metric: str = "", holdout: float = 0.0
) -> list[float]:
    """Validation scores the session printed, in order, consecutive repeats dropped.

    An image session's are the ones the harness prints under each fit: its cells print them
    again unrounded, beside numbers that are no score. Elsewhere a line counts when it says
    "val" or "score", or names ``metric``, the run's own score, and gives one score. rank()'s
    "sample score" line and the top-2 check's line, best()'s or submit()'s, give their first
    number, the winner's. Once the top 2 are checked, the winner's
    score on those rows is the trail: the sample scores before it are a screen of many
    prompts, and their best is the one most flattered by luck.

    A number that the session printed before, or that stands written in the cell itself, is an
    older one beside the new: "val with ratio 190.05 baseline 186.44" gives the one in front.

    Of more than eight the last are kept, and the best where it is known which way is better:
    the Critic holds the holdout score against it. ``holdout``: that score, where there is one.
    """
    fitted = [float(v) for cell in cells for v in _FITTED.findall(cell.get("stdout") or "")]
    if fitted:
        return [score for score, _ in groupby(fitted)][-_TRAIL:]
    named = _naming(metric) if metric else None
    best = _best_of(metric)
    least = holdout / _ANOTHER_UNIT if best is min else float("-inf")
    called = _BY_THE_LIBRARY.get(split_name(metric)[0], "\n")  # which stands in no line
    trail: list[float] = []
    checked: list[float] = []
    printed: set[str] = set()
    for cell in cells:
        own = None if named is None or _a_column_too(metric, [cell]) else named
        written = set(_FLOAT.findall(str(cell.get("code") or "")))
        for raw in (cell.get("stdout") or "").splitlines():
            if raw.startswith(("FIT ", "MODEL ", "SUBMITTED ")):
                continue  # an image session's own payloads; the val line beside them scores
            if raw.startswith("[LightGBM]") or len(raw) > _DATA_LINE:
                continue  # its own log, "Start training from score 1124.37", or printed data
            if _ROUND.match(raw) and not (own and own.search(raw.lower())) and called not in raw:
                continue
            if raw.startswith("rank warning:"):
                continue  # its numbers are the quoted training row's
            if raw.startswith(_CHECK_LINES):
                found = _FLOAT.findall(raw)
                won = float(found[0]) if found else None
                if won is not None and (not checked or checked[-1] != won):
                    checked.append(won)
                continue
            if raw.startswith(("best:", "rank:", "submit:")):
                continue  # a stop or a note: its numbers are records, seconds or dollars
            if raw.startswith("sample score"):
                score = next(iter(_FLOAT.findall(raw)), None)
            else:
                line = _as_scored(raw, metric)
                score = _score_on(line, own, best)
                if score is not None and (score in printed or score in written):
                    score = _the_new_one(score, line, own, printed | written)
                printed.update(_FLOAT.findall(line))
            if score is None or float(score) < least:
                continue
            value = float(score)
            if not trail or trail[-1] != value:
                trail.append(value)
    trail = checked or trail
    if best and len(trail) > _TRAIL and (top := best(trail)) not in trail[-_TRAIL:]:
        return [top, *trail[1 - _TRAIL :]]
    return trail[-_TRAIL:]


def build(experiment: Any) -> Dossier:
    """Distil one finished experiment into its observed record. Never raises: a
    malformed or half-written session yields a thinner dossier, not an exception,
    because this is the path that has to work when everything else degraded."""
    cells = _cell_dicts(experiment)
    agent_cells = [c for c in cells if c.get("source") == "agent"]

    code = experiment.candidate.changes.get("code")
    # Of the cells that ran: one that failed names what no answer has.
    ran = codegen.components_used(code_that_ran(experiment) or "")
    techniques = ran or (codegen.components_used(code) if isinstance(code, str) else [])

    failures: list[str] = []
    for cell in agent_cells:
        failed = error_line(cell.get("error") or "")
        if failed and failed not in failures:
            failures.append(failed)

    result = getattr(experiment, "result", None)
    metrics = result.metrics if result is not None and result.succeeded else None
    # What an image session prints about its photos names the score too, so one with no fit
    # to read keeps to the lines that say val or score.
    photos = "levers_moved" in experiment.candidate.changes
    metric = metrics.primary if metrics is not None and not photos else ""
    score = metrics.primary_value if metrics is not None else None

    return Dossier(
        techniques=techniques,
        data_facts=data_facts_from_cells(agent_cells),
        val_trail=_val_trail(agent_cells, metric, score or 0.0),
        failures=failures[:_MAX_FAILURES],
        score=score,
        fallback=metrics is not None and any(c.get("source") == "fallback" for c in cells),
        cells_run=len(agent_cells),
        cells_errored=sum(1 for c in agent_cells if c.get("error")),
        cells_timed_out=sum(1 for c in agent_cells if c.get("timed_out") and not c.get("ended")),
        cells_ended=sum(1 for c in agent_cells if c.get("ended")),
    )


__all__ = ["Dossier", "build", "data_facts_from_cells", "error_line"]
