"""How each try did on the groups the run watches, and what the winner made better and
worse."""

from __future__ import annotations

import csv
import math
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from rich import box
from rich.cells import cell_len
from rich.table import Table
from rich.text import Text

from iterate.core import weak_spots
from iterate.core.evals import answers_of
from iterate.core.weak_spots import FEWEST

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from iterate.core.evals import Judge
    from iterate.core.orchestrator import RunResult

GROUPS_CSV = "leaderboard_by_group.csv"
# Past this many labels the table shows fewer, and the csv holds them all.
_ALL_LABELS, _LABELS_SHOWN = 12, 10
# The names of the rows wrap down to this wide before a try goes to a table of its own.
_NAMES, _LEAST = 28, 12
_GAP = 3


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

    def line(rows: np.ndarray, label: str, number: int = 0) -> Line:
        if numbers:
            true = truth[rows].astype(float)
            counts = [float(np.abs(said[rows].astype(float) - true).mean()) for _, said in tries]
        else:
            counts = [float((said == truth)[rows].sum()) for _, said in tries]
        group = evals.groups[number - 1] if number else None
        words = group.words or group.rule if group is not None else ""
        on = group.on if group is not None else ("", label)
        return Line(label, int(rows.sum()), tuple(counts), number, words, on in barred)

    out = []
    for label in [""] if numbers else judge.look.labels:
        part = np.ones(len(held), dtype=bool) if numbers else truth == label
        if not part.any():
            continue
        out.append(line(part, label))
        for number, group in enumerate(evals.groups, 1):
            if group.label == label:
                inside = judge.look.rule(group.rule).mask(held)
                out.append(line(inside & part, label, number))
    best = str(result.best.iteration) if result.best is not None else None
    names = tuple(name for name, _ in tries)
    changed: list[str] = []
    if best in names and not numbers:
        paid = judge.paid(tries[0][1], tries[names.index(best)][1])
        changed = weak_spots.paid_lines(paid, judge.look.target)
        if changed and not any(p.fell or (p.few and p.after < p.before) for p in paid):
            changed[-1] += " Nothing got clearly worse."
        if (stop := judge.to_stop(paid, tries[names.index(best)][1])) is not None:
            changed.append(f"Not fine with you? At your next run, type: {stop}")
    return Cases(judge.look.target, numbers, names, best, tuple(out), tuple(changed))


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
    names, short = [_name(cases, x) for x in lines], [_short(cases, x) for x in lines]
    head = "off by, on average" if cases.numbers else "rows each try got right"
    columns = _columns(cases, lines)
    # The names wrap before a try goes to the next table, and wrap more before the winner does.
    longest = max(map(cell_len, [head, *names]))
    wide = max(min(longest, _NAMES), min(longest, width - sum(c.size for c in columns)))
    kept = sum(c.size for c in columns[: 2 if cases.best is None else 4])
    wide = max(min(wide, width - kept), _LEAST)
    many = _fitting(columns, width - wide)
    out: list[Any] = [_table(head, names, columns[:many], wide)]
    base, rest = columns[1], columns[many:]
    wide = min(_NAMES, max(map(cell_len, short)))
    while rest:
        many = _fitting(rest, width - wide - base.size)
        out += ["", _table("", short, [*([base] if base not in rest else []), *rest[:many]], wide)]
        rest = rest[many:]
    if len(lines) < len(cases.lines):
        every, some = (sum(not line.group for line in which) for which in (cases.lines, lines))
        note = f"{some} of {every} labels: those with a bar or a group, then the ones the base"
        out.append(Text(f"{note} finds least of. All are in {GROUPS_CSV}", "dim"))
    if cases.changed:
        out += ["", *map(Text, cases.changed)]
    return out


def _columns(cases: Cases, lines: Sequence[Line]) -> list[_Column]:
    """In the order a narrow screen lets go of them, the last one first."""
    tries = [
        _Column(i, f"try {name}" if i else name, [_count(cases, x, x.counts[i]) for x in lines])
        for i, name in enumerate(cases.tries)
    ]
    first = [_Column(-1, "rows", [f"{line.records:,}" for line in lines]), tries.pop(0)]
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


def _shown(cases: Cases) -> list[Line]:
    whole = [line for line in cases.lines if not line.group]
    if len(whole) <= _ALL_LABELS:
        return list(cases.lines)
    marked = {line.label for line in cases.lines if line.group or line.bar}
    order = sorted(whole, key=lambda x: (x.label not in marked, x.counts[0] / x.records))
    keep = {line.label for line in order[:_LABELS_SHOWN]}
    return [line for line in cases.lines if line.label in keep]


def _name(cases: Cases, line: Line) -> str:
    name = f"  {line.group}  {line.words}" if line.group else _short(cases, line)
    return f"{name}  (bar)" if line.bar else name


def _short(cases: Cases, line: Line) -> str:
    if line.group:
        return f"  group {line.group}"
    return "all rows" if cases.numbers else f"{cases.target} = {line.label}"


def _whole(cases: Cases, line: Line) -> bool:
    return not cases.numbers or max(map(abs, line.counts)) >= 100


def _count(cases: Cases, line: Line, count: float) -> str:
    return f"{count:,.0f}" if _whole(cases, line) else f"{count:.4g}"


def _change(cases: Cases, line: Line, at: int) -> str:
    change = line.counts[at] - line.counts[0]
    if not cases.numbers and line.records < FEWEST:
        return "too few"
    return f"{change:+,.0f}" if _whole(cases, line) else f"{change:+.3g}"


def _table(head: str, names: Sequence[str], columns: Sequence[_Column], wide: int) -> Table:
    table = Table(box=box.SIMPLE_HEAD, padding=(0, _GAP - 1, 0, 0), pad_edge=False, show_edge=False)
    table.add_column(head, width=wide, overflow="fold")
    columns = sorted(columns, key=lambda column: column.at)
    for column in columns:
        table.add_column(column.head, justify="right", no_wrap=True)
    for i, name in enumerate(names):
        table.add_row(Text(_wrapped(name, wide)), *(column.cells[i] for column in columns))
    return table


def _wrapped(name: str, wide: int) -> str:
    """A long group goes on under its own words, not under its number."""
    if cell_len(name) <= wide:
        return name
    lead = len(name) - len(name.lstrip()) + 3 if name.startswith(" ") else 0
    head, rest = name[:lead], name[lead:]
    under = f"\n{' ' * lead}"
    return head + under.join(textwrap.wrap(rest, max(6, wide - lead), break_on_hyphens=False))


def write(cases: Cases, folder: Path) -> Path:
    """Every row of the table for every try, one line each, every label among them."""
    counted = "off_by" if cases.numbers else "right"
    rows: list[list[Any]] = [["iter", "label", "group", "where", "records", counted, "bar"]]
    for at, name in enumerate(cases.tries):
        for line in cases.lines:
            count = line.counts[at] if cases.numbers else int(line.counts[at])
            bar = "yes" if line.bar else ""
            rows.append([name, line.label, line.group or "", line.words, line.records, count, bar])
    with (folder / GROUPS_CSV).open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    return folder / GROUPS_CSV
