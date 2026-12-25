"""How each try did on the groups the run watches, and who paid for the winner."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from rich import box
from rich.table import Table
from rich.text import Text

from iterate.core import groups, weak_spots
from iterate.core.evals import FEWEST, answers_of, label_order

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.core.evals import Judge
    from iterate.core.orchestrator import RunResult

GROUPS_CSV = "leaderboard_by_group.csv"


@dataclass(frozen=True)
class Line:
    """One row: every record of a label, or of one watched group. ``counts``, one a try, the
    start first: the records it got right, or how far off it is on a number."""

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
    # Whether the counts are records right, or an error in the target's own unit.
    labels: bool
    tries: tuple[str, ...]
    best: str | None
    lines: tuple[Line, ...]
    paid: tuple[str, ...] = ()


def build(result: RunResult, judge: Judge) -> Cases | None:
    """None where fewer than two of the run's answers were kept."""
    kept = [("base", answers_of(result.baseline))]
    kept += [(str(e.iteration), answers_of(e.result)) for e in result.history if e.result]
    tries = [(name, said) for name, said in kept if said is not None]
    if len(tries) < 2:
        return None
    dataset, evals = judge.dataset, judge.evals
    best = str(result.best.iteration) if result.best is not None else None
    labels, held = dataset.task == "classification", dataset.test_features
    truth = dataset.test_target.astype(str).to_numpy()
    barred = {(bar.group, bar.label) for bar in evals.bars}

    def line(rows: np.ndarray, label: str, number: int = 0, rule: str = "") -> Line:
        if labels:
            counts = [float((said == truth)[rows].sum()) for _, said in tries]
        else:
            true = truth[rows].astype(float)
            counts = [float(np.abs(said[rows].astype(float) - true).mean()) for _, said in tries]
        words = judge.words.get((rule, label), rule)
        held_to = (rule, label) in barred
        return Line(label, int(rows.sum()), tuple(counts), number, words, held_to)

    out = []
    everyone = np.ones(len(held), dtype=bool)
    seen = set(truth)
    for label in [x for x in label_order(dataset) if x in seen] if labels else [""]:
        part = truth == label if labels else everyone
        out.append(line(part, label))
        for number, (rule, about) in enumerate(evals.groups, 1):
            if about == label:
                inside = groups.read(rule, dataset.train_features).mask(held)
                out.append(line(inside & part, label, number, rule))
    names = tuple(name for name, _ in tries)
    paid: tuple[str, ...] = ()
    if best in names and labels:
        found = judge.paid(tries[0][1], tries[names.index(best)][1])
        target = str(dataset.target)
        paid = tuple(weak_spots.paid_lines(found, target, f"Try {best}", "the start"))
        if paid and (stop := weak_spots.to_stop_it(found, target, held=barred)) is not None:
            paid += (stop,)
    return Cases(str(dataset.target), labels, names, best, tuple(out), paid)


def render(cases: Cases) -> list[Any]:
    """The table of groups, every try a column, and the lines on who paid."""
    table = Table(box=box.SIMPLE_HEAD, padding=(0, 1, 0, 0), pad_edge=False, show_edge=False)
    table.add_column("records right" if cases.labels else "off by, on average")
    table.add_column("records", justify="right")
    for name in cases.tries:
        table.add_column(f"{name}\nbest" if name == cases.best else name, justify="right")
    at = cases.tries.index(cases.best) if cases.best in cases.tries else None
    if at is not None:
        table.add_column("vs base", justify="right")
    for line in cases.lines:
        head = "all rows" if not cases.labels else f"{cases.target} = {line.label}"
        if line.group:
            head = f"  {line.group}  {line.words}"
        size = max((abs(c) for c in line.counts), default=0.0)
        whole = cases.labels or size >= 100
        cells = [f"{c:,.0f}" if whole else f"{c:.4g}" for c in line.counts]
        if at is not None:
            change = line.counts[at] - line.counts[0]
            few = cases.labels and line.records < FEWEST
            cells.append("too few" if few else f"{change:+,.0f}" if whole else f"{change:+.3g}")
        head += "  (bar)" if line.bar else ""
        table.add_row(Text(head), f"{line.records:,}", *cells)
    out: list[Any] = ["", Text("How each try did on the groups watched", "bold"), "", table, ""]
    return out + [Text(line) for line in cases.paid]


def write(cases: Cases, folder: Path) -> Path:
    """Every row of the table for every try, one line each."""
    counted = "right" if cases.labels else "off_by"
    rows: list[list[Any]] = [["iter", "label", "group", "where", "records", counted, "bar"]]
    for at, name in enumerate(cases.tries):
        for line in cases.lines:
            number = int(line.counts[at]) if cases.labels else line.counts[at]
            bar = "yes" if line.bar else ""
            rows.append([name, line.label, line.group or "", line.words, line.records, number, bar])
    with (folder / GROUPS_CSV).open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    return folder / GROUPS_CSV
