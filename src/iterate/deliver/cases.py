"""How each try did on the groups the run watches, on a photo run on the classes its first
network got wrong, and what the winner made better and worse."""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from rich import box
from rich.cells import cell_len
from rich.table import Table
from rich.text import Text

from iterate.core import weak_spots
from iterate.core.evals import answered, answers_of, numbers_of
from iterate.core.groups import on_one_line
from iterate.core.weak_spots import FEWEST, Paid

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from iterate.core.evals import Judge
    from iterate.core.orchestrator import RunResult

GROUPS_CSV = "leaderboard_by_group.csv"
# Past this many labels the table shows fewer, and the csv holds them all.
_ALL_LABELS, _LABELS_SHOWN = 12, 10
# The names of the rows wrap down to this wide before a try goes to a table of its own.
_NAMES, _LEAST = 28, 12
_GAP = 3
_OFFER = "Not fine with you? At your next run, type: "


@dataclass(frozen=True)
class Line:
    """One row: every record of a label, or of one watched group. ``counts``, one a try with
    the base first: the records it got right, or how far off it is on a number."""

    label: str
    records: int
    counts: tuple[float, ...]
    # The group's number on the pause's screen, 0 for a whole label or for all rows.
    group: int = 0
    words: str = ""
    bar: bool = False
    # The try whose network got this class wrong more often than the others, 0 for none.
    weak_in: int = 0
    # Whether these are the photos of two classes that network mixed up. The counts are then of
    # those called the other one, and ``words`` names the two.
    pair: bool = False


@dataclass(frozen=True)
class Cases:
    target: str
    # Whether the counts are an error in the target's own unit, not records right.
    numbers: bool
    # "base", then the iteration of each try with kept answers.
    tries: tuple[str, ...]
    best: str | None
    lines: tuple[Line, ...]
    # What the winner made better and worse, in words.
    changed: tuple[str, ...] = ()
    # What the user calls the records.
    rows: str = "rows"


def build(result: RunResult, judge: Judge) -> Cases | None:
    """None where the base's answers or every try's were not kept, and on free text, where a
    label is an answer of the holdout."""
    kept = [("base", answers_of(result.baseline))]
    kept += [(str(e.iteration), answers_of(e.result)) for e in result.history if e.result]
    tries = [(name, said) for name, said in kept if said is not None]
    if len(tries) < 2 or tries[0][0] != "base" or judge.look.free_text:
        return None
    dataset, evals, numbers = judge.dataset, judge.evals, judge.look.numbers
    held, truth = dataset.test_features, np.asarray(dataset.test_target.astype(str), dtype=object)
    barred = {bar.on for bar in evals.bars}
    weak = {x.label for x in judge.wrong.weak} if judge.wrong is not None else set()

    def off(said: np.ndarray, rows: np.ndarray) -> float:
        """How far off it is on average, on the records it has an answer for."""
        its = rows & answered(said)
        away = np.abs(numbers_of(said[its], dataset) - truth[its].astype(float))
        return float(away.mean()) if its.any() else math.nan

    # A record that the provider left out of the base's pass or the winner's is no mistake of it.
    # One that another try lacks changes nothing of what is said of these two.
    won = None if result.best is None else str(result.best.iteration)
    whole = answered(*(said for name, said in tries if name in ("base", won)))
    gaps = [(name, int((whole & ~answered(said)).sum())) for name, said in tries]
    left = [f"{n:,} {judge.look.rows} in try {name}" for name, n in gaps if n]

    def line(rows: np.ndarray, label: str, number: int = 0) -> Line:
        rows = rows & whole
        if numbers:
            counts = [off(said, rows) for _, said in tries]
        else:
            counts = [float((said == truth)[rows].sum()) for _, said in tries]
        group = evals.groups[number - 1] if number else None
        words = group.shown if group is not None else ""
        on = group.on if group is not None else ("", label)
        weak_in = judge.wrong_in if label in weak and group is None else 0
        return Line(label, int(rows.sum()), tuple(counts), number, words, on in barred, weak_in)

    def of_both(one: str, other: str) -> Line:
        a, b = truth == one, truth == other
        mixed = [(a & (said == other)) | (b & (said == one)) for _, said in tries]
        counts = tuple(float(taken.sum()) for taken in mixed)
        words = on_one_line(f"mixed up: {one} and {other}")
        return Line("", int((a | b).sum()), counts, words=words, pair=True)

    out, inside = [], {}
    for label in [""] if numbers else judge.look.labels:
        part = np.ones(len(held), dtype=bool) if numbers else truth == label
        if not (part & whole).any():
            continue
        out.append(line(part, label))
        for number, group in enumerate(evals.groups, 1):
            if group.label == label:
                inside[number] = judge.look.rule(group.rule).mask(held) & part
                out.append(line(inside[number], label, number))
    mixed = () if judge.wrong is None else judge.wrong.mixed
    out += [pair for x in mixed if (pair := of_both(x.one, x.other)).records]
    best = str(result.best.iteration) if result.best is not None else None
    names = tuple(name for name, _ in tries)
    changed: list[str] = []
    if result.best is not None and best in names and not numbers:
        old, new = tries[0][1], tries[names.index(best)][1]
        paid = judge.paid(old, new)
        fell = {p.label for p in paid if p.fell}
        both = answered(old, new)
        each = [
            _paid(n, evals.groups[n - 1].label, old[i & both], new[i & both])
            for n, i in inside.items()
        ]
        # A group can lose what the rest of its label makes up for.
        alone = [p for p in each if p.fell and p.label not in fell]
        called = _told_apart(p.label for p in paid)
        paid_as = [replace(p, label=called[p.label]) for p in paid]
        changed = weak_spots.paid_lines(paid_as, judge.look.target)
        changed += [
            f"Worse: {p.before - p.after:,} fewer of the {p.records:,} in group {p.number}."
            for p in alone
        ]
        lost = alone or any(p.fell or (p.few and p.after < p.before) for p in paid)
        if changed and not lost:
            changed[-1] += " Nothing got clearly worse."
        stop = judge.to_stop([*paid, *alone], new)
        if stop is not None and judge.stops(stop, result.best):
            changed.append(f"{_OFFER}{stop}")
    if left:
        there = "the average there leaves them out" if numbers else "there they count as not right"
        changed.insert(0, f"No answer came for {', '.join(left)}: {there}.")
    look = judge.look
    return Cases(look.target, numbers, names, best, tuple(out), tuple(changed), look.rows)


def _paid(number: int, label: str, old: np.ndarray, new: np.ndarray) -> Paid:
    """What the winner found of a watched group beside the base, counted as a bar there does."""
    had, has = old == label, new == label
    won, lost = int((has & ~had).sum()), int((had & ~has).sum())
    spread = math.sqrt(max(1.0, won + lost - (won - lost) ** 2 / max(1, len(had))))
    before, after = int(had.sum()), int(has.sum())
    return Paid(label, len(had), before, after, (won - lost) / spread, number=number)


def _told_apart(labels: Iterable[str]) -> dict[str, str]:
    """The labels as the leaderboard above the table names them, none of them cut."""
    from iterate.deliver import leaderboard

    each = list(labels)
    return leaderboard.apart(each, sys.maxsize, each)


class _Column(NamedTuple):
    # Where it stands among the others: the rows, the base, each try, the change.
    at: float
    head: str
    cells: list[str]

    @property
    def size(self) -> int:
        return _GAP + max(map(cell_len, [self.head, *self.cells]))


def render(cases: Cases, width: int) -> list[Any]:
    """Every try on every row. The tries that do not fit beside the names stand in tables
    under it, so no number is ever cut."""
    lines = _shown(cases)
    called = _told_apart(line.label for line in cases.lines if not line.pair)
    short = [_short(cases, line, called.get(line.label, "")) for line in lines]
    names = [_name(line, name) for line, name in zip(lines, short, strict=True)]
    head = "off by, on average" if cases.numbers else f"{cases.rows} each try got right"
    columns = _columns(cases, lines)
    # The names wrap before a try goes to the next table, and wrap more before the winner does.
    longest = max(map(cell_len, [head, *("".join(name) for name in names)]))
    wide = max(min(longest, _NAMES), min(longest, width - sum(c.size for c in columns)))
    kept = sum(c.size for c in columns[: 2 if cases.best is None else 4])
    wide = max(min(wide, width - kept), _LEAST)
    many = _fitting(columns, width - wide)
    out: list[Any] = [_table(head, names, columns[:many], wide)]
    base, rest = columns[1], columns[many:]
    longest = min(_NAMES, max(map(cell_len, short)))
    while rest:
        if rest[0].at == math.inf:
            # The best try stands in the table before, and another one comes beside its change.
            rest = [rest[0]._replace(head="best vs base"), *rest[1:]]
        beside = base not in rest and _LEAST + base.size + rest[0].size <= width
        room = width - base.size if beside else width
        wide = max(min(longest, room - rest[0].size), _LEAST)
        many = _fitting(rest, room - wide)
        shown = [base, *rest[:many]] if beside else rest[:many]
        out += ["", _table("", [("", name) for name in short], shown, wide)]
        rest = rest[many:]
    if len(lines) < len(cases.lines):
        every, some = (len(_whole(which)) for which in (cases.lines, lines))
        first = "those with a bar or a group"
        if cases.rows != "rows":
            weak = next((line.weak_in for line in cases.lines if line.weak_in), 0)
            first = "those with a bar" + (f" and those weak in try {weak}" if weak else "")
        note = f"{some} of {every} labels: {first}, then the ones the base"
        out.append(Text(f"{note} finds least of. All are in {GROUPS_CSV}", "dim"))
    if cases.changed:
        out.append("")
    for line in cases.changed:
        # The words to type stay in one piece: the terminal wraps them.
        whole = line.startswith(_OFFER)
        out.append(Text(line, no_wrap=whole, overflow="ignore" if whole else None))
    return out


def _columns(cases: Cases, lines: Sequence[Line]) -> list[_Column]:
    """In the order a narrow screen lets go of them, the last one first."""
    tries = [
        _Column(i, f"try {name}" if i else name, [_count(cases, x.counts[i]) for x in lines])
        for i, name in enumerate(cases.tries)
    ]
    first = [_Column(-1, cases.rows, [f"{line.records:,}" for line in lines]), tries.pop(0)]
    if cases.best in cases.tries:
        at = cases.tries.index(cases.best)
        best = tries.pop(at - 1)
        first.append(best._replace(head=f"{best.head}, best"))
        first.append(_Column(math.inf, "vs base", [_change(cases, line, at) for line in lines]))
    return [*first, *tries]


def _fitting(columns: Sequence[_Column], room: int) -> int:
    """How many of them fit, one at least."""
    many = 0
    for column in columns:
        room -= column.size
        if room < 0:
            break
        many += 1
    return max(1, many)


def _whole(lines: Iterable[Line]) -> list[Line]:
    """Those of them that hold every record of a label, or all rows."""
    return [line for line in lines if not (line.group or line.pair)]


def _shown(cases: Cases) -> list[Line]:
    whole = _whole(cases.lines)
    if len(whole) <= _ALL_LABELS:
        return list(cases.lines)
    marked = {line.label for line in cases.lines if line.group or line.bar or line.weak_in}
    order = sorted(whole, key=lambda x: (x.label not in marked, x.counts[0] / x.records))
    keep = {line.label for line in order[:_LABELS_SHOWN]}
    return [line for line in cases.lines if line.label in keep or line.pair]


def _name(line: Line, short: str) -> tuple[str, str]:
    """What stands before the words, which wrap beside it, and the words."""
    lead, words = (f"  {line.group}  ", line.words) if line.group else ("", short)
    marks = ["bar"] if line.bar else []
    marks += [f"weak in try {line.weak_in}"] if line.weak_in else []
    return lead, f"{words}  ({', '.join(marks)})" if marks else words


def _short(cases: Cases, line: Line, label: str) -> str:
    if line.pair:
        return line.words
    if line.group:
        return f"  group {line.group}"
    return f"all {cases.rows}" if cases.numbers else f"{cases.target} = {label}"


def _count(cases: Cases, count: float) -> str:
    return f"{count:,.0f}" if not cases.numbers or count >= 100 else f"{count:.4g}"


def _change(cases: Cases, line: Line, at: int) -> str:
    if line.pair:
        # Fewer is better here, and more in every other row.
        return ""
    start, count = line.counts[0], line.counts[at]
    if not cases.numbers:
        return "too few" if line.records < FEWEST else f"{count - start:+,.0f}"
    change = 0.0 if math.isclose(start, count) else count - start
    # Whole where both numbers beside it are, unless it would then read as 0.
    whole = abs(change) >= (1 if min(start, count) >= 100 else 100)
    return f"{change:+,.0f}" if whole else f"{change:+.3g}"


def _table(
    head: str, names: Sequence[tuple[str, str]], columns: Sequence[_Column], wide: int
) -> Table:
    table = Table(box=box.SIMPLE_HEAD, padding=(0, _GAP - 1, 0, 0), pad_edge=False, show_edge=False)
    table.add_column(head, width=wide, overflow="fold")
    columns = sorted(columns, key=lambda column: column.at)
    for column in columns:
        table.add_column(column.head, justify="right", no_wrap=True)
    for i, (lead, words) in enumerate(names):
        name: Table | Text = Text(words)
        if lead:
            name = Table.grid(padding=0)
            name.add_column(width=cell_len(lead))
            name.add_column(overflow="fold")
            name.add_row(lead, Text(words))
        table.add_row(name, *(column.cells[i] for column in columns))
    return table


def write(cases: Cases, folder: Path) -> Path:
    """Every row of the table for every try, one line each, every label among them."""
    counted = "off_by" if cases.numbers else "right"
    rows: list[list[Any]] = [["iter", "label", "group", "where", "records", counted, "bar"]]
    of_classes = cases.rows != "rows" and not cases.numbers
    rows[0] += ["weak_in_try", "mixed_up"] * of_classes
    for at, name in enumerate(cases.tries):
        for line in cases.lines:
            count = line.counts[at] if cases.numbers else int(line.counts[at])
            bar = "yes" if line.bar else ""
            right, mixed = ("", count) if line.pair else (count, "")
            rows.append([name, line.label, line.group or "", line.words, line.records, right, bar])
            rows[-1] += [line.weak_in or "", mixed] * of_classes
    with (folder / GROUPS_CSV).open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    return folder / GROUPS_CSV
