"""The end-of-run leaderboard: every score of every try, the baseline first, then each
label's f1 where there are three or more. The screen, the csv files, best.json and
prompts.yaml all read the one Board."""

from __future__ import annotations

import csv
import itertools
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from rich import box
from rich.cells import cell_len, set_cell_size
from rich.table import Table
from rich.text import Text

from iterate.core import codegen
from iterate.core.critic import REJECTED
from iterate.core.scoring import (
    AVERAGES,
    direction,
    full_name,
    label_scores,
    requires_proba,
    split_name,
    task_for_metric,
)
from iterate.core.setup import is_free_text
from iterate.deliver import cases

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.evals import Judge
    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import ExperimentResult

BEST = "best"
SCORES_CSV = "leaderboard.csv"
LABELS_CSV = "leaderboard_by_label.csv"

# The order the measured scores stand in; any other comes after, by name.
_ORDER = (
    "f1",
    "precision",
    "recall",
    "accuracy",
    "roc_auc",
    "average_precision",
    "log_loss",
    "brier",
    "rmse",
    "mae",
    "r2",
    "mse",
)
_LABEL_COLUMNS = ("records", "said", "found", "precision", "recall", "f1")
_LABELS_SHOWN = 10
# Under this many records a score is mostly luck, so it is shown and its change is not.
_FEWEST = 30


@dataclass
class Row:
    iter: str
    tried: str
    mark: str = ""
    records: int | None = None
    values: dict[str, float] = field(default_factory=dict)
    by_label: dict[str, dict[str, Any]] = field(default_factory=dict)
    error: str = ""


@dataclass
class Board:
    metric: str
    rows: list[Row]
    # The holdout rows the loop scores; a try can have fewer, where a provider left some out.
    holdout: int | None = None
    files: list[Path] = field(default_factory=list)
    # The winner on the whole holdout, where the loop scored part of it.
    final: Row | None = None
    # Why there are no scores for each label, where a run has none to give.
    no_labels: str = ""
    target: str = ""
    # The label the main score is about, or on two labels the one that sorts last: its
    # scores stand before the other label's.
    label: str | None = None
    # Whether a label is a number or true/false, which says little alone.
    bare: bool = False
    # The scores a try must not lose, which stand beside the main one.
    important: tuple[str, ...] = ()
    # Why each try that broke a bar was thrown out, by iter.
    thrown: dict[str, str] = field(default_factory=dict)
    # How every try did on the groups the run watches.
    cases: cases.Cases | None = None
    # What the user calls the records.
    what: str = "rows"

    @property
    def best(self) -> Row | None:
        return next((r for r in self.rows if r.mark == BEST), None)

    def saved(self) -> dict[str, Any]:
        """What best.json holds beside the score: the best try's scores, and the baseline's."""
        if self.best is None:
            return {}
        return {
            "records": self.best.records,
            **self.saved_row(self.best),
            "baseline": self.saved_row(self.rows[0]),
        }

    def labels(self, *first: Row | None) -> dict[str, dict[str, Any]]:
        """Every label's scores, from the first of these rows that has them and else from
        any: a provider can leave out all of one try's records of a label."""
        out: dict[str, dict[str, Any]] = {}
        for row in (*first, *self.rows):
            for name, scores in row.by_label.items() if row is not None else ():
                out.setdefault(name, scores)
        return out

    def saved_row(self, row: Row, *, labels: bool = True) -> dict[str, Any]:
        """One row's scores as best.json and prompts.yaml hold them. A run with too many
        labels to list lists the same weakest ones on every row."""
        out: dict[str, Any] = {"metrics": _short(row.values)}
        if not labels or not row.by_label:
            return out
        every = self.labels(self.final, self.best)
        names, shown = list(row.by_label), shown_labels(every)
        if len(shown) < len(every):
            names = [name for name in shown if name in row.by_label]
            # The loop's rows can hold fewer of them than the whole holdout does.
            some = f"{len(names)} of " if len(names) < len(shown) else ""
            out["by_label_shows"] = some + _weakest(len(shown), len(every))
        out["by_label"] = {name: _short(row.by_label[name]) for name in names}
        return out


def _short(scores: Mapping[str, Any]) -> dict[str, Any]:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in scores.items()}


def shown_labels(scores: Mapping[str, dict[str, Any]]) -> list[str]:
    """The labels a table lists, weakest first: all of them, or the ten weakest past twelve."""
    order = sorted(scores, key=lambda name: scores[name]["f1"])
    return order[:_LABELS_SHOWN] if len(order) > _LABELS_SHOWN + 2 else order


def _weakest(shown: int, of: int) -> str:
    return f"the {shown} weakest of {of} labels; every label is in {LABELS_CSV}"


def build(
    result: RunResult,
    dataset: TabularDataset | None,
    metric: str,
    *,
    prompt: bool = False,
    tried: Sequence[tuple[str, str]] = (),
) -> Board:
    """``tried`` is each experiment's title and mark as the summary words them. Without
    the dataset the board holds the stored scores and none of the labels'."""
    task = task_for_metric(metric)
    board = Board(metric, [], label=split_name(metric)[1])
    labelled = False
    if dataset is not None:
        board.target, board.holdout = str(dataset.target), dataset.n_test
        board.bare = not any(isinstance(v, str) for v in dataset.test_target.unique())
        if task == "classification":
            labelled = not is_free_text(dataset)
            if labelled:
                board.label = board.label or split_name(full_name("f1", dataset.test_target))[1]
            else:
                board.no_labels = f"{board.target} reads as free text, so no label is scored"
    runs: list[tuple[str, str, str, ExperimentResult | None]] = [
        ("base", "baseline", "", result.baseline)
    ]
    for exp, (title, mark) in zip(result.history, tried, strict=True):
        runs.append((str(exp.iteration), title, mark, exp.result))
    for name, title, mark, scored in runs:
        row = Row(name, title, mark)
        board.rows.append(row)
        if scored is None or scored.metrics is None:
            row.error = (scored.error if scored else "no result") or ""
            continue
        row.records, row.values = scored.metrics.n_samples, dict(scored.metrics.values)
        if labelled and dataset is not None:
            _score_labels(row, scored, dataset, prompt=prompt)
    return board


def add_evals(board: Board, result: RunResult, judge: Judge) -> None:
    """How the run judged its tries: the scores with a bar, why a try was thrown out, and
    every try on the groups."""
    for bar in judge.evals.bars:
        if bar.label and not bar.group:
            name = f"recall of {bar.label}"
            board.important += (name,)
            for row in board.rows:
                if bar.label in row.by_label:
                    row.values.setdefault(name, row.by_label[bar.label]["recall"])
    board.thrown = {
        str(exp.iteration): "; ".join(verdict.why for verdict in judge.broken[exp.id])
        for exp in result.history
        if exp.id in judge.broken and not exp.candidate.changes.get(REJECTED)
    }
    board.what = judge.look.rows
    board.cases = cases.build(result, judge)


def _score_labels(
    row: Row, scored: ExperimentResult, dataset: TabularDataset, *, prompt: bool
) -> None:
    read = _answers(scored, dataset, prompt=prompt)
    if read is None:
        return
    row.by_label = label_scores(*read)
    two = dataset.test_target.nunique() == 2
    for label, scores in row.by_label.items():
        if scores["records"] < _FEWEST:
            scores["too_few"] = True
        if two:
            for name in ("f1", "precision", "recall"):
                row.values.setdefault(f"{name} of {label}", scores[name])


def _answers(
    scored: ExperimentResult, dataset: TabularDataset, *, prompt: bool
) -> tuple[list[Any], list[Any]] | None:
    """(the truth, the kept answers) of the holdout rows, as the score read them."""
    try:
        answers = json.loads(scored.artifacts.get(codegen.ANSWERS_JSON) or "null")
    except ValueError:
        return None
    if not isinstance(answers, list) or len(answers) != dataset.n_test:
        return None
    truth = dataset.test_target
    if not prompt:
        return truth.tolist(), answers
    from iterate.core.prompt_runtime import NO_REPLY

    kept = [i for i, answer in enumerate(answers) if answer != NO_REPLY]
    y, given = codegen.as_the_host_scores(
        [str(answers[i]) for i in kept], truth.iloc[kept], dataset, task="classification"
    )
    return y.tolist(), given


# ── the screen ───────────────────────────────────────────────────────────────


class _Column(NamedTuple):
    role: str
    head: str
    cells: list[str]

    @property
    def size(self) -> int:
        return 2 + max(map(cell_len, [self.role, *self.head.splitlines(), *self.cells]))


def number(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:,.1f}" if abs(value) >= 1000 else f"{value:.4f}"


def _change(value: float | None, base: float | None) -> str:
    if value is None or base is None:
        return ""
    return f"{value - base:+,.1f}" if abs(base) >= 1000 else f"{value - base:+.4f}"


def _place(metric: str, label: str | None) -> tuple[bool, int, str]:
    """Where a score stands. The other label's precision and recall come last, so they are
    the first to go under the table where the screen is narrow."""
    name, whose = split_name(metric)
    last = name in ("precision", "recall") and whose is not None and whose != label
    for average in AVERAGES:
        name = name.removesuffix(f"_{average}")
    return last, _ORDER.index(name) if name in _ORDER else len(_ORDER), metric


def _head(metric: str, short: Mapping[str, str]) -> str:
    """A score's name over two or three short lines."""
    name, label = split_name(metric)
    if len(name) > 9:
        # One break leaves a name of 21 letters too wide beside the tries at 40 columns.
        name = "\n".join(name.rsplit("_", 1 if len(name) < 21 else 2))
    return name if label is None else f"{name}\nof {short[label]}"


def _cut(text: str, most: int) -> str:
    """At most this many columns of a terminal, where some letters take two."""
    text = " ".join(str(text).split())
    return text if cell_len(text) <= most else set_cell_size(text, most - 1).rstrip() + "…"


def apart(labels: Iterable[str], most: int, every: Iterable[str]) -> dict[str, str]:
    """Each label in this many columns, as a name no other label here can be read as, nor
    one of ``every``, the labels a table has no room for, that differs only in its spaces."""
    listed = list(labels)
    whole = {label: " ".join(label.split()) for label in {*listed, *every}}
    same = {text for text, n in Counter(whole.values()).items() if n > 1}
    # Labels that differ only in their spaces, or hold nothing else: 'yes' and 'yes·'.
    whole = {
        k: repr(k).replace(" ", "·") if v in {"", *same} else v
        for k, v in whole.items()
        if k in listed or v in same
    }
    texts, shown = set(whole.values()), {whole[label] for label in listed}
    names = {}
    for label in listed:
        text = whole[label]
        name = _name(text, texts - {text}, most)
        # No name tells it from all of them: then from those in the table.
        names[label] = _name(text, shown - {text}, most) if name == _cut(text, most) else name
    return names


def _name(text: str, others: set[str], most: int) -> str:
    """The start of ``text``. Where another text starts the same, its start and its end from
    the last word that tells it apart, else its start and a later piece."""
    cut = _cut(text, most)
    if cut == text or not any(other.startswith(cut[:-1]) for other in others):
        return cut
    size = {at: cell_len(text[at:]) for at in range(1, len(text))}
    words = [at for at in reversed(size) if text[at - 1] == " "]
    for places, ends in itertools.product((words, list(size)), (True, False)):
        for first in range(most // 3, most - 1):
            start = set_cell_size(text, first).rstrip()
            room = most - 1 - cell_len(start)
            like = [other[len(start) :] for other in others if other.startswith(start)]
            for at in places:
                if at <= len(start) or ends != (size[at] <= room):
                    continue
                piece = text[at:] if ends else set_cell_size(text[at:], room - 1).rstrip()
                if not any(rest.endswith(piece) if ends else piece in rest for rest in like):
                    return f"{start}…{piece}" + ("" if ends else "…")
    return cut


def measured(board: Board) -> tuple[list[str], list[str]]:
    """The other scores the tries have, and those only the baseline has."""
    base = board.rows[0].values
    tries = [row.values for row in board.rows[1:] if row.values]
    names = {name for values in tries or [base] for name in values} - {board.metric}

    def place(name: str) -> tuple[bool, int, str]:
        return _place(name, board.label)

    return sorted(names, key=place), sorted(set(base) - names - {board.metric}, key=place)


# True of a model that gives none and of one a stopped run did not come to ask.
_UNREAD = "there are no probabilities for"


def _without_probabilities(board: Board) -> str:
    """Why some tries have an empty cell where others have a score, "" where none has."""
    read = [name for name in measured(board)[0] if requires_proba(name)]
    tries = [row for row in board.rows[1:] if row.values]
    empty = [row.iter for row in tries if not any(name in row.values for name in read)]
    if not read or not empty:
        return ""
    *some, last = empty
    if not some:
        return f"try {last} has no {', '.join(read)}: {_UNREAD} its answers"
    who = f"tries {', '.join(some)} and {last} have"
    return f"{who} no {', '.join(read)}: {_UNREAD} their answers"


def _columns(board: Board, width: int, *, large: bool = False) -> list[list[_Column]]:
    """The score columns in the units they move in: precision and recall of one label are
    read together, so they stay together where there is room. ``large``: the main score and
    its change as 3.4618e+17, for a screen with no room for the whole number beside the
    names. The others are written so where they have no room in a table of their own."""
    others = measured(board)[0]
    held = [name for name in board.important if name in others]
    names = [board.metric, *held, *(name for name in others if name not in held)]
    picked = [label for _, label in map(split_name, names) if label is not None]
    short = apart(picked, 14, board.labels())
    base = board.rows[0].values.get(board.metric)
    main = [r.values.get(board.metric) for r in board.rows]
    scores = [number(v) for v in main]
    changes = [_change(v, base) for v in main[1:]]
    if large:
        scores = ["" if v is None else f"{v:.4e}" for v in main]
        changes = ["" if v is None or base is None else f"{v - base:+.4e}" for v in main[1:]]
    units = [
        [_Column("main", _head(board.metric, short), [score or "FAILED" for score in scores])],
        [_Column("", "vs base", ["", *changes])],
    ]
    # What stands beside "iter" in a table of its own.
    alone = width - len("iter")
    pairs: dict[str, list[_Column]] = {}
    for i, name in enumerate(names[1:]):
        values = [r.values.get(name) for r in board.rows]
        role = "important" if held and i == 0 else "measured" if i == len(held) else ""
        column = _Column(role, _head(name, short), [number(v) for v in values])
        if column.size > alone:
            column = column._replace(cells=["" if v is None else f"{v:.4e}" for v in values])
        own = name.replace("recall", "precision", 1) if name.startswith("recall") else ""
        if own in pairs and _size([pairs[own], [column]]) <= alone:
            pairs[own].append(column)
        else:
            units.append([column])
            pairs[name] = units[-1]
    return units


def _size(units: list[list[_Column]]) -> int:
    return sum(column.size for unit in units for column in unit)


def _grid() -> Table:
    return Table(box=box.SIMPLE_HEAD, padding=(0, 1, 0, 0), pad_edge=False, show_edge=False)


def _right(table: Table, head: str) -> None:
    table.add_column(Text(head, justify="right"), justify="right", no_wrap=True)


def tables(board: Board, width: int) -> list[Table]:
    """Every score of every try: one table where the screen is wide enough, else the
    scores that do not fit beside the names stand in tables under it, by iter."""
    fewest = len("what was tried")
    longest = max(
        fewest,
        *(cell_len(r.tried) + (cell_len(r.mark) + 4 if r.mark else 0) for r in board.rows),
    )
    units, out = _columns(board, width), list[Table]()
    # The main score and its change stand beside the names at any width. The names start at
    # 24 letters, or at what those two leave, and take the room the other scores do not.
    beside = _size(units[:2])
    if width - 6 - beside < fewest:
        units = min(units, _columns(board, width, large=True), key=lambda some: _size(some[:2]))
        beside = _size(units[:2])
    tried = max(len("tried"), min(longest, 24, width - 6 - beside))
    while units:
        first = not out
        left = width - 6 - (tried + 2 if first else 0)
        shown: list[_Column] = []
        while units and (len(shown) < 1 + first or sum(c.size for c in units[0]) <= left):
            left -= sum(c.size for c in units[0])
            shown += units.pop(0)
        table = _grid()
        table.add_column("iter", justify="right")
        if first:
            tried = min(longest, tried + max(0, left))
            table.add_column("what was tried", width=tried, overflow="fold")
        roles = any(column.role for column in shown)
        tall = max(column.head.count("\n") for column in shown)
        for column in shown:
            # Under the top line, so main and measured stand side by side over names of
            # one line and of three.
            gap = "\n" * (1 + tall - column.head.count("\n"))
            _right(table, f"{column.role}{gap}{column.head}" if roles else column.head)
        for i, row in enumerate(board.rows):
            title = [_title(row, tried)] if first else []
            table.add_row(row.iter, *title, *(_cell(column, i) for column in shown))
        out.append(table)
    return out


def _title(row: Row, room: int) -> Text:
    title = Text(row.tried)
    if row.mark:
        best = row.mark == BEST
        mark = f"← {row.mark}" if best else row.mark
        gap = "  " if cell_len(row.tried) + cell_len(mark) + 2 <= room else "\n"
        title.append(f"{gap}{mark}", "bold green" if best else "dim")
    return title


def _cell(column: _Column, i: int) -> Text:
    text = column.cells[i]
    return Text(text, "red" if text == "FAILED" else "bold" if column.role == "main" else "")


def by_label(board: Board, width: int) -> tuple[Table, str] | None:
    """f1 of each label on every try, weakest first, and a note under it. ``vs base`` is
    the best try's."""
    scored = [row for row in board.rows if row.by_label]
    if not scored:
        return None
    base = scored[0]
    best = board.best if board.best is not None and board.best.by_label else None
    last = board.labels(best)
    shown = shown_labels(last)
    few = {name for name in shown if last[name].get("too_few")}

    def f1(row: Row, name: str) -> float | None:
        return row.by_label.get(name, {}).get("f1")

    # The baseline and the best try always show; the others in order while there is room.
    size = {r.iter: 2 + max(4, *(len(number(f1(r, name))) for name in shown)) for r in scored}
    always = {base.iter, best.iter if best is not None else base.iter}
    counts = {name: f"{last[name]['records']:,}" for name in shown}
    change = best is not None or bool(few)
    room = width - 2 - max(7, *map(len, counts.values()))
    room -= sum(size[name] for name in always) + (2 + len("vs base") if change else 0)
    short = apart(shown, max(5, min(28, room)), last)
    room -= max(5, *map(cell_len, short.values()))
    keep, out = [], []
    for row in scored:
        if row.iter not in always:
            if room < size[row.iter]:
                out.append(row.iter)
                continue
            room -= size[row.iter]
        keep.append(row)

    table = _grid()
    table.add_column("label")
    table.add_column("records", justify="right")
    for row in keep:
        _right(table, f"{BEST}\n{row.iter}" if row is best else row.iter)
    if change:
        _right(table, "vs base" if best is not None else "")
    for name in shown:
        cells = [counts[name], *(number(f1(row, name)) for row in keep)]
        if name in few:
            # The scores are shown; the difference, which one would act on, is not.
            cells.append("too few")
        elif best is not None:
            cells.append(_change(f1(best, name), f1(base, name)))
        table.add_row(Text(short[name]), *cells)

    note = []
    if few:
        note.append(f"too few: under {_FEWEST} records, so a difference there is mostly luck")
    if len(shown) < len(last):
        note.append(_weakest(len(shown), len(last)))
    if out:
        tries, are = ("try", "it is") if len(out) == 1 else ("tries", "they are")
        note.append(f"no room here for {tries} {', '.join(out)}; {are} in {LABELS_CSV}")
    return table, "\n".join(note)


def render(board: Board, width: int) -> list[Any]:
    """The whole summary table block, in the order it prints."""
    base = board.rows[0]
    out: list[Any] = []
    if base.values:
        records = board.holdout or base.records
        rows = f", {records:,} holdout {board.what}" if records else ""
        label = split_name(board.metric)[1]
        about = f" ({board.target} = {label})" if board.bare and label is not None else ""
        better = "lower" if direction(board.metric) == "minimize" else "higher"
        head = f"Run summary{rows}. main: {board.metric}{about}, {better} is better"
        out.append(Text(head, "bold"))
        for table in tables(board, width):
            out += ["", table]
        out.append("")
    out += [Text(f"{name} thrown out: {why}", "dim") for name, why in board.thrown.items()]
    missing = measured(board)[1]
    if missing:
        why = ""
        if all(map(requires_proba, missing)):
            why = f": {_UNREAD} any try's answers"
        out.append(Text(f"only the baseline has {', '.join(missing)}{why}", "dim"))
    if without := _without_probabilities(board):
        out.append(Text(without, "dim"))
    if board.no_labels:
        out.append(Text(board.no_labels, "dim"))
    for row in board.rows:
        if not row.values:
            out.append(Text(f"{row.iter} failed: {_cut(row.error, 160)}", "dim"))
    # Two labels have both f1s in the table above.
    if len(board.labels()) > 2 and (part := by_label(board, width)) is not None:
        table, note = part
        out += [""] if out[-1] != "" else []
        out += [Text("f1 by label, weakest first", "bold"), "", table, ""]
        out += [Text(note, "dim")] if note else []
    if board.cases is not None:
        out += [""] if out[-1] != "" else []
        try:
            out += [*cases.render(board.cases, width), ""]
        except Exception as exc:
            logging.getLogger(__name__).debug("leaderboard: no table of groups", exc_info=True)
            out += [Text(f"the table of the groups could not be shown: {exc}", "dim"), ""]
    if board.files:
        what = {
            SCORES_CSV: "every score of every try",
            cases.GROUPS_CSV: "how each try did on the groups",
        }.get(board.files[0].name, "how every try was judged")
        where = f"{what}: {board.files[0]}"
        if names := [file.name for file in board.files[1:]]:
            beside = " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
            where += f"\nbeside it: {beside}"
        out.append(Text(where, "dim", no_wrap=True, overflow="ignore"))
    return out


def write(board: Board, folder: Path) -> list[Path]:
    """leaderboard.csv, and leaderboard_by_label.csv where there are labels to list."""
    rows = [*board.rows, *([board.final] if board.final is not None else [])]
    names, only_base = measured(board)
    # The whole holdout can hold a label the loop's rows had none of, so its scores differ.
    seen = [name for row in rows for name in row.values]
    metrics = list(dict.fromkeys([board.metric, *names, *only_base, *seen]))
    scores: list[list[Any]] = [["iter", "tried", "mark", "records", *metrics, "error"]]
    labels: list[list[Any]] = [["iter", "label", *_LABEL_COLUMNS, "too_few"]]
    for row in rows:
        values = [row.values.get(name) for name in metrics]
        # Not in ``error``: a try that was thrown out has run and has its scores.
        why = board.thrown.get(row.iter)
        mark = row.mark.replace("thrown out", f"thrown out: {why}") if why else row.mark
        scores.append([row.iter, row.tried, mark, row.records, *values, row.error])
        for name, entry in row.by_label.items():
            few = "yes" if entry.get("too_few") else ""
            labels.append([row.iter, name, *(entry[k] for k in _LABEL_COLUMNS), few])
    out = []
    for file, lines in ((SCORES_CSV, scores), (LABELS_CSV, labels)):
        if len(lines) > 1:
            with (folder / file).open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(lines)
            out.append(folder / file)
    return out
