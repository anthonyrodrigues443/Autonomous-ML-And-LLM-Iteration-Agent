"""The table of groups at the end of a run: how many rows of each kind every try got right, on
the screen and in leaderboard_by_group.csv, and what the winner made better and worse."""

from __future__ import annotations

import csv
import dataclasses
import functools
import io
import itertools
import random
import re
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.table import Table
from rich.text import Text

from iterate.adapters.data.tabular import dataset_from_frames
from iterate.core import codegen, groups
from iterate.core.evals import STAMP, Bar, Evals, Group, Judge, Look, by_code, read_reply
from iterate.core.orchestrator import RunResult
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE
from iterate.core.weak_spots import Spot
from iterate.deliver import cases
from iterate.deliver.cases import Cases, Line
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult
from tests.unit.evals_fixtures import (
    album,
    asked,
    churn,
    frame,
    judged,
    moved,
    passed,
    sides,
    table,
    tried,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import numpy as np

    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit

_NOT_WORSE = "Nothing got clearly worse."
_YEAR = 'plan == "year"'
# What a run on ``table()`` judges its tries by, spelled out here: which groups the base's trees
# lead to differs between the versions of scikit-learn.
_EVALS = Evals(
    "f1 of yes",
    (Bar("yes"),),
    (Group(_YEAR, "yes", "plan is year"), Group(_YEAR, "no", "plan is year")),
)


# ─── a finished run, its table and its screen ────────────────────────────────


def _finished(start: Experiment, *tries: Experiment, best: Experiment | None = None) -> RunResult:
    """A run whose base gave the answers of ``start``."""
    assert start.result is not None
    return RunResult(
        baseline=start.result,
        history=list(tries),
        best=best,
        stopped_because="max_iterations",
        run_id="r",
    )


def _built(result: RunResult, evals: Evals, seen: Look) -> Cases:
    found = cases.build(result, judged(evals, seen, result.baseline))
    assert found is not None
    return found


def _won(before: Sequence[Any], after: Sequence[Any], evals: Evals, seen: Look) -> Cases:
    """Of a run whose base says ``before`` and whose one try, the winner, says ``after``."""
    start, winner = (tried(seen.dataset, said, evals.main) for said in (before, after))
    return _built(_finished(start, winner, best=winner), evals, seen)


def _printed(parts: Sequence[Any], width: int) -> list[str]:
    """The screen, printed as the end of a run prints it."""
    out = io.StringIO()
    screen = Console(file=out, width=width, force_terminal=False)
    for part in parts:
        screen.print(part, soft_wrap=isinstance(part, Text) and part.no_wrap)
    return [line.rstrip() for line in out.getvalue().splitlines()]


class _Row(NamedTuple):
    """One row: its name, a text for each line it stands on, and its cells by their heads."""

    name: list[str]
    cells: dict[str, str]


_CELL = re.compile(r"\S+(?: \S+)*")


def _tables(parts: Sequence[Any], width: int) -> list[list[_Row]]:
    """The rows of each table on a screen this wide. A cell belongs to the head that ends
    where it ends, so a number that is cut short or moved belongs to none."""
    out = []
    for part in (part for part in parts if isinstance(part, Table)):
        # A filler after each wide letter, so a place in a line is a screen column.
        lines = [
            "".join(letter.ljust(cell_len(letter), "\0") for letter in line)
            for line in _printed([part], width)
        ]
        rule = next(i for i, line in enumerate(lines) if not line.strip("─"))
        heads = {
            cell.end(): cell.group()
            for line in lines[:rule]
            for cell in _CELL.finditer(line)
            if cell.start()
        }
        rows: list[_Row] = []
        for line in lines[rule + 1 :]:
            cells = [cell for cell in _CELL.finditer(line) if cell.end() in heads]
            name = (line[: cells[0].start()] if cells else line).rstrip().replace("\0", "")
            if cells:
                rows.append(_Row([name], {heads[c.end()]: c.group() for c in cells}))
            else:
                rows[-1].name.append(name)
        out.append(rows)
    return out


def _names(rows: Sequence[_Row]) -> list[str]:
    return [" ".join(" ".join(row.name).split()) for row in rows]


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ─── answers ─────────────────────────────────────────────────────────────────


def _noisy(truth: Sequence[Any], seed: int, share: float = 0.3) -> list[Any]:
    """The truth with this share of the answers drawn from another row."""
    draw = random.Random(seed)
    return [draw.choice(truth) if draw.random() < share else answer for answer in truth]


def _numbers(size: float) -> TabularDataset:
    """``frame`` with a number of about this size to predict, the same one on many rows."""
    both = (
        side.assign(y=size * (side["x"].round() + 0.5)) for side in (frame(90), frame(300, seed=1))
    )
    return dataset_from_frames(*both, "y")


@functools.cache
def _seen() -> Look:
    """``table()``, and what the base misses of its training rows in the groups of ``_EVALS``."""
    dataset = table()
    year = groups.read(_YEAR, dataset.train_features)
    spots = (
        Spot(year, "yes", "plan is year", 146, 63, here=0.88, elsewhere=0.08, clear=14.8),
        Spot(year, "no", "plan is year", 371, 168, here=0.19, elsewhere=0.01, clear=9.2),
    )
    return Look(dataset, spots=spots)


# A label, how many more and how many fewer of its rows are right, and the plan these have.
_Move = tuple[str, int, int, str | None]


def _after(said: Sequence[Any], moves: Sequence[_Move]) -> np.ndarray:
    """These answers to ``table()`` after each of the moves."""
    dataset = _seen().dataset
    plans = dataset.test_features["plan"]
    for label, won, lost, plan in moves:
        where = None if plan is None else (plans == plan).to_numpy()
        said = moved(said, dataset.test_target, label, won=won, lost=lost, where=where)
    return said


def _base() -> np.ndarray:
    """103 of the 182 yes right, 14 of 63 on a year's plan, and 390 of the 418 no, 140 of 168
    on a year's plan."""
    missed = [("yes", 0, 49, "year"), ("yes", 0, 30, "month"), ("no", 0, 28, "year")]
    return _after(_seen().dataset.test_target, missed)


# ─── the numbers ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["labels", "a number over 100", "a number under 1"])
def test_the_table_of_groups_counts_right(kind: str, tmp_path: Path) -> None:
    numbers = kind != "labels"
    # A row's name on the screen, what the csv says of it, and which rows of the holdout it is.
    rows: dict[str, tuple[tuple[str, ...], Callable[[str, Any], bool]]]
    if numbers:
        dataset = _numbers(1000.5 if kind == "a number over 100" else 0.01)
        bars = (Bar("", _YEAR, by="you", words="plan is year"),)
        evals = Evals("mae", bars, (Group(_YEAR, "", "plan is year"),))
        rows = {
            "all rows": (("", "", "", ""), lambda plan, y: True),
            "1 plan is year (bar)": (
                ("", "1", "plan is year", "yes"),
                lambda plan, y: plan == "year",
            ),
        }
    else:
        dataset = table()
        bars = (Bar("yes"), Bar("no", _YEAR, by="you", words="plan is year"))
        evals = dataclasses.replace(_EVALS, bars=bars)
        rows = {
            "y = yes (bar)": (("yes", "", "", "yes"), lambda plan, y: y == "yes"),
            "1 plan is year": (
                ("yes", "1", "plan is year", ""),
                lambda plan, y: y == "yes" and plan == "year",
            ),
            "y = no": (("no", "", "", ""), lambda plan, y: y == "no"),
            "2 plan is year (bar)": (
                ("no", "2", "plan is year", "yes"),
                lambda plan, y: y == "no" and plan == "year",
            ),
        }
    truth = dataset.test_target.tolist()
    answers = {"base": _noisy(truth, 0, 0.6), **{str(i): _noisy(truth, i) for i in (1, 2, 3)}}
    start, *tries = (
        tried(dataset, said, evals.main, iteration=i) for i, said in enumerate(answers.values())
    )
    failed = Experiment(
        candidate=Candidate(description="a try", changes={"code": "..."}, rationale="r"),
        target="t",
        hypothesis="h",
        iteration=4,
        status="failed",
        result=ExperimentResult(experiment_id="e", error="the kernel died"),
    )

    found = _built(_finished(start, *tries, failed, best=tries[1]), evals, Look(dataset))

    def counted(name: str, its: Callable[[str, Any], bool]) -> tuple[int, float]:
        """How many rows, and how many of them a try got right, or how far off it is."""
        many, total = 0, 0.0
        plans = dataset.test_features["plan"].tolist()
        for plan, y, said in zip(plans, truth, answers[name], strict=True):
            if its(plan, y):
                many += 1
                total += abs(said - y) if numbers else said == y
        return many, total / many if numbers else total

    parts = cases.render(found, 100)
    head = "off by, on average" if numbers else "rows each try got right"
    assert _printed(parts, 100)[0].startswith(f"{head}   ")
    (screen,) = _tables(parts, 100)
    assert _names(screen) == list(rows)
    for row, (_, its) in zip(screen, rows.values(), strict=True):
        many, counts = zip(*(counted(name, its) for name in answers), strict=True)
        each = [*counts, counts[2] - counts[0]]
        heads = ["rows", "base", "try 1", "try 2, best", "try 3", "vs base"]
        assert list(row.cells) == heads
        assert row.cells.pop("rows") == str(many[0])
        if kind == "a number under 1":
            shown = [float(cell) for cell in row.cells.values()]
            assert shown == pytest.approx(each, rel=0.005)
        else:
            *cells, change = row.cells.values()
            assert cells == [f"{count:,.0f}" for count in counts]
            assert float(change.replace(",", "")) == pytest.approx(each[-1], abs=0.5)
            assert change.startswith("-" if each[-1] < 0 else "+")

    what = "off_by" if numbers else "right"
    for line, (name, (told, its)) in zip(
        _csv(cases.write(found, tmp_path)), itertools.product(answers, rows.values()), strict=True
    ):
        many, count = counted(name, its)
        assert float(line.pop(what)) == pytest.approx(count)
        fields = zip(("label", "group", "where", "bar"), told, strict=True)
        assert line == {"iter": name, "records": str(many), **dict(fields)}
    if numbers:
        assert found.changed == ()


def test_a_small_number_keeps_its_figures_beside_a_try_that_is_far_off() -> None:
    dataset = _numbers(0.01)
    truth = dataset.test_target
    start, far, near = (
        tried(dataset, truth + off, "mae", iteration=i) for i, off in enumerate((0.259, 1e6, 0.131))
    )

    found = _built(_finished(start, far, near, best=near), Evals("mae"), Look(dataset))

    ((row,),) = _tables(cases.render(found, 100), 100)
    shown = {head: cell.replace(",", "") for head, cell in row.cells.items()}
    assert float(shown["base"]) == pytest.approx(0.259)
    assert float(shown["try 2, best"]) == pytest.approx(0.131)
    assert float(shown["vs base"]) == pytest.approx(-0.128)
    assert float(shown["try 1"]) == pytest.approx(1e6)


@pytest.mark.parametrize(
    ("base", "best", "cells"),
    [
        pytest.param(221.3, 172.1, ("221", "172", "-49"), id="whole beside whole"),
        pytest.param(221.3, 221.1, ("221", "221", "-0.2"), id="a small step on a large number"),
        pytest.param(95.2, 140.64, ("95.2", "141", "+45.4"), id="one under 100"),
        pytest.param(0.5, 2500.5, ("0.5", "2,500", "+2,500"), id="far from small"),
        pytest.param(0.0, 0.00001, ("0", "1e-05", "+1e-05"), id="tiny"),
        pytest.param(0.1 + 0.2, 0.3, ("0.3", "0.3", "+0"), id="the same but for the last bit"),
        pytest.param(172.0, 172.0, ("172", "172", "+0"), id="the same"),
    ],
)
def test_no_change_of_a_number_reads_as_nothing(
    base: float, best: float, cells: tuple[str, ...]
) -> None:
    found = Cases("y", True, ("base", "1"), "1", (Line("", 300, (base, best)),))

    ((row,),) = _tables(cases.render(found, 100), 100)

    assert tuple(row.cells.values()) == ("300", *cells)


# How many rows of churn's holdout the base gets wrong, by label, and then by whether the
# contract is for a year or more, OnlineSecurity is not No, and the tenure is over 10.
_MISSED = {"1": (36, 55, 25, 22, 1, 22, 2, 20), "0": (54, 43, 3, 6, 0, 1, 1, 0)}


def test_the_end_of_a_churn_run_reads_as_planned() -> None:
    dataset = churn()
    held, truth = dataset.test_features, dataset.test_target
    long = (held["Contract"] != "Month-to-month").to_numpy()
    safe = (held["OnlineSecurity"] != "No").to_numpy()
    stayed = (held["tenure"] > 10).to_numpy()
    start = truth
    for label, missed in _MISSED.items():
        cells = itertools.product((False, True), repeat=3)
        for lost, (a, b, c) in zip(missed, cells, strict=True):
            where = (long == a) & (safe == b) & (stayed == c)
            start = moved(start, truth, label, lost=lost, where=where)
    first = moved(start, truth, "1", lost=3, where=safe & ~stayed)
    first = moved(first, truth, "1", lost=1, where=stayed & ~safe)
    first = moved(first, truth, "0", lost=4, where=~long)
    first = moved(first, truth, "0", won=1, where=long)
    second = start
    for won, where in (
        (4, long & ~safe & stayed),
        (14, safe & ~long & ~stayed),
        (34, stayed & ~long & ~safe),
        (28, ~(long | safe | stayed)),
    ):
        second = moved(second, truth, "1", won=won, where=where)
    second = moved(second, truth, "0", lost=114, where=~long)
    second = moved(second, truth, "0", lost=17, where=long)
    watched = (
        Group('Contract in ["One year", "Two year"]', "1", "Contract is One year or Two year"),
        Group('OnlineSecurity != "No"', "1", "OnlineSecurity is No internet service or Yes"),
        Group("tenure > 10", "1", "tenure over 10"),
        Group('Contract == "Month-to-month"', "0", "Contract is Month-to-month"),
    )
    base, *tries = (
        tried(dataset, said, "f1 of 1", iteration=i)
        for i, said in enumerate((start, first, second))
    )
    rules = [groups.read(group.rule, dataset.train_features) for group in watched]
    spots = tuple(
        Spot(rule, group.label, group.words, 200, 100, here=0.5, elsewhere=0.1, clear=9.0)
        for rule, group in zip(rules, watched, strict=True)
    )

    found = _built(
        _finished(base, *tries, best=tries[1]),
        Evals("f1 of 1", (Bar("1"),), watched),
        Look(dataset, spots=spots),
    )

    parts = cases.render(found, 100)
    (rows,) = _tables(parts, 100)
    assert _printed(parts, 100)[0].startswith("rows each try got right   ")
    assert [(" ".join(row.name), *row.cells.values()) for row in rows] == [
        ("Churn = 1  (bar)", "374", "191", "187", "271", "+80"),
        ("  1  Contract is One year or Two year", "45", "0", "0", "4", "+4"),
        ("  2  OnlineSecurity is No internet service or Yes", "86", "17", "14", "31", "+14"),
        ("  3  tenure over 10", "171", "52", "51", "90", "+38"),
        ("Churn = 0", "1,035", "927", "924", "796", "-131"),
        ("  4  Contract is Month-to-month", "444", "338", "334", "224", "-114"),
    ]
    assert _printed(parts, 100)[-4:] == [
        "",
        "Better: 80 more of the 374 with Churn = 1.",
        "Worse: 131 fewer of the 1,035 with Churn = 0. 114 of them are in group 4.",
        "Not fine with you? At your next run, type: Churn = 0 where Contract is Month-to-month must"
        " not get worse",
    ]


# ─── its shape on any screen ─────────────────────────────────────────────────


def _ten_tries() -> Cases:
    """Two labels and four groups, and ten tries with the seventh the best."""
    draw = random.Random(0)

    def line(label: str, words: str = "", group: int = 0, *, bar: bool = False) -> Line:
        records = draw.randint(1000, 40_000)
        counts = tuple(float(draw.randint(100, records)) for _ in range(11))
        return Line(label, records, counts, group, words, bar)

    # Each of its letters takes two columns.
    gone = "解約済みのお客様"
    lines = (
        line(gone, bar=True),
        line(gone, "Contract is One year or Two year", 1),
        line(gone, "TechSupport is No internet service or Yes", 2, bar=True),
        line(gone, "tenure over 10", 3),
        line("no"),
        line("no", "PaymentMethod is Electronic check, Mailed check or Credit card", 4),
    )
    return Cases("契約", False, ("base", *map(str, range(1, 11))), "7", lines)


@pytest.mark.parametrize("width", [60, 80, 100, 200])
def test_ten_tries_at_eighty_columns(width: int) -> None:
    found = _ten_tries()

    parts = cases.render(found, width)

    assert max(map(cell_len, _printed(parts, 500))) <= width
    first, *under = _tables(parts, width)
    assert _names(first) == [
        "契約 = 解約済みのお客様 (bar)",
        "1 Contract is One year or Two year",
        "2 TechSupport is No internet service or Yes (bar)",
        "3 tenure over 10",
        "契約 = no",
        "4 PaymentMethod is Electronic check, Mailed check or Credit card",
    ]
    wrapped = [row.name for row in first if len(row.name) > 1]
    assert bool(wrapped) == bool(under) == (width < 200)
    for name in wrapped:
        if name[0].startswith("  "):
            assert all(re.match(r" {5}\S", more) for more in name[1:])
    for rows in under:
        short = ["契約 = 解約済みのお客様", "group 1", "group 2", "group 3", "契約 = no", "group 4"]
        assert _names(rows) == short

    assert {"rows", "base", "try 7, best", "vs base"} <= {*first[0].cells}
    tries = [f"try {i}" + ", best" * (i == 7) for i in range(1, 11)]
    shown = []
    for rows in (first, *under):
        heads = list(rows[0].cells)
        assert "base" in heads
        shown += [head for head in heads if head != "base"]
        for row, line in zip(rows, found.lines, strict=True):
            counts = dict(zip(["base", *tries], line.counts, strict=True))
            cells = {head: f"{count:,.0f}" for head, count in counts.items()}
            cells |= {"rows": f"{line.records:,}"}
            cells |= {"vs base": f"{counts['try 7, best'] - counts['base']:+,.0f}"}
            assert row.cells == {head: cells[head] for head in heads}
    assert sorted(shown) == sorted(["rows", *tries, "vs base"])


# At 84 the name has fewer letters than its column has room for, but takes more room.
@pytest.mark.parametrize("width", [70, 84])
def test_a_group_in_wide_letters_wraps_under_its_own_words(width: int) -> None:
    words = "お支払い方法 is クレジットカード, 銀行振込 or 電子小切手"
    lines = (Line("no", 1035, (927.0, 796.0)), Line("no", 444, (338.0, 224.0), 1, words))

    parts = cases.render(Cases("契約", False, ("base", "1"), "1", lines), width)

    ((_, group),) = _tables(parts, width)
    assert _names([group]) == [f"1 {words}"]
    assert len(group.name) > 1
    assert all(re.match(r" {5}\S", more) for more in group.name[1:])


@pytest.mark.parametrize("width", [40, 50])
def test_a_screen_with_no_room_for_a_name_cuts_neither_a_letter_nor_a_digit(width: int) -> None:
    found = _ten_tries()

    parts = cases.render(found, width)

    assert max(map(cell_len, _printed(parts, 500))) <= width
    first, *under = _tables(parts, width)
    letters = [["".join("".join(row.name).split()) for row in rows] for rows in (first, *under)]
    assert letters[0] == [
        *("契約=解約済みのお客様(bar)", "1ContractisOneyearorTwoyear"),
        *("2TechSupportisNointernetserviceorYes(bar)", "3tenureover10", "契約=no"),
        "4PaymentMethodisElectroniccheck,MailedcheckorCreditcard",
    ]
    short = ["契約=解約済みのお客様", "group1", "group2", "group3", "契約=no", "group4"]
    assert letters[1:] == [short] * len(under)
    shown = [cell for rows in (first, *under) for row in rows for cell in row.cells.values()]
    for line in found.lines:
        assert {f"{count:,.0f}" for count in (line.records, *line.counts)} <= {*shown}


def test_two_numbers_too_long_for_one_line_stand_in_tables_of_their_own() -> None:
    line = Line("", 300, (1658891263.0, 1416612.0, 1580660307.0))

    parts = cases.render(Cases("y", True, ("base", "1", "2"), "2", (line,)), 40)

    assert max(map(cell_len, _printed(parts, 500))) <= 40
    assert [row.cells for (row,) in _tables(parts, 40)] == [
        {"rows": "300", "base": "1,658,891,263"},
        {"try 2, best": "1,580,660,307"},
        {"try 1": "1,416,612", "best vs base": "-78,230,956"},
    ]


def test_two_labels_that_differ_at_the_end_are_both_whole() -> None:
    long = "a customer who left within the first year of the contract"
    lines = tuple(Line(f"{long} {i}", 90, (40.0, 60.0)) for i in ("early", "late"))

    (rows,) = _tables(cases.render(Cases("y", False, ("base", "1"), "1", lines), 60), 60)

    assert _names(rows) == [f"y = {long} early", f"y = {long} late"]


def test_the_words_of_a_group_print_as_they_are() -> None:
    lines = (Line("no", 90, (40.0, 60.0)), Line("no", 40, (9.0, 8.0), 1, "tone is [/id] or [b]"))

    (rows,) = _tables(cases.render(Cases("y", False, ("base", "1"), "1", lines), 100), 100)

    assert _names(rows) == ["y = no", "1 tone is [/id] or [b]"]


@pytest.mark.parametrize("count", [12, 13, 40])
def test_forty_labels_show_ten(count: int, tmp_path: Path) -> None:
    labels = [f"kind {i:02}" for i in range(count)]
    barred, grouped = labels[3], labels[7]
    draw = random.Random(1)
    records = {label: draw.randint(40, 200) for label in labels}
    missed = {label: draw.randint(1, records[label]) for label in labels}
    # The base finds all of these two, so only their bar and their group can bring them in.
    missed |= {barred: 0, grouped: 0}
    dataset = sides(
        labels * 5,
        [label for label in labels for _ in range(records[label])],
        plan=lambda rows: ["year" if i % 2 else "month" for i in range(rows)],
    )
    truth = dataset.test_target
    said = truth
    for label in labels:
        said = moved(said, truth, label, lost=missed[label])
    evals = Evals("accuracy", (Bar(barred, by="you"),), (Group(_YEAR, grouped, "plan is year"),))
    start, only = (tried(dataset, answers, "accuracy") for answers in (said, truth))

    found = _built(_finished(start, only), evals, Look(dataset))

    others = [label for label in labels if label not in (barred, grouped)]
    worst = sorted(others, key=lambda label: missed[label] / records[label], reverse=True)[:8]
    shown = labels if count == 12 else sorted([barred, grouped, *worst])
    names = [f"y = {label}" + " (bar)" * (label == barred) for label in shown]
    names.insert(shown.index(grouped) + 1, "1 plan is year")
    parts = cases.render(found, 200)
    (rows,) = _tables(parts, 200)
    assert _names(rows) == names
    note = (
        f"10 of {count} labels: those with a bar or a group, then the ones the base finds least "
        "of. All are in leaderboard_by_group.csv"
    )
    assert [line for line in _printed(parts, 200) if "labels" in line] == [note] * (count > 12)
    whole = [line for line in _csv(cases.write(found, tmp_path)) if not line["group"]]
    assert [(line["iter"], line["label"]) for line in whole] == [
        (name, label) for name in ("base", "1") for label in labels
    ]


# ─── a photo run, and what a provider left out ───────────────────────────────


@pytest.mark.parametrize(
    ("classes", "head", "name"),
    [
        ({"crack": 120, "sound": 880}, "photos each try got right", "label = crack (bar)"),
        ({n / 4: 20 for n in range(30)}, "off by, on average", "all photos"),
    ],
    ids=["classes", "a number"],
)
def test_the_table_of_a_photo_run_counts_photos(
    classes: dict[Any, int], head: str, name: str
) -> None:
    seen = album("walls", classes)
    truth = [str(label) for label in seen.dataset.test_target]
    start, winner = passed([*truth[1:], truth[0]]), passed(truth, 0.9)
    found = _built(_finished(start, winner, best=winner), by_code(seen), seen)
    parts = cases.render(found, 100)
    lines = [" ".join(line.split()) for line in _printed(parts, 100)]
    assert lines[0] == f"{head} photos base try 1, best vs base"
    assert any(line.startswith(f"{name} ") for line in lines)
    assert not any(re.search(r"\brows?\b", line) for line in lines)


def test_a_rating_with_no_number_is_the_training_median_and_one_never_given_is_left_out() -> None:
    """The first could not be read as a number, and cost the run this table."""
    seen = asked("rate this review", {n / 4: 20 for n in range(30)})
    truth = seen.dataset.test_target.astype(float).to_list()
    middle = float(seen.dataset.train_target.median())
    start = passed([str(x + 1) for x in truth])
    winner = passed([UNPARSEABLE, NO_REPLY, *map(str, truth[2:])], 0.9)
    found = _built(_finished(start, winner, best=winner), by_code(seen), seen)
    (line,) = found.lines
    assert line.counts == pytest.approx((1.0, abs(truth[0] - middle) / (len(truth) - 1)))
    nothing = passed([NO_REPLY] * len(truth), 0.1)
    (line,) = _built(_finished(start, nothing), by_code(seen), seen).lines
    assert str(line.counts[1]) == "nan"


def test_a_record_with_no_answer_is_no_loss_of_the_winner() -> None:
    """The base finds 14 "yes" on a year's plan, and the winner's pass got no reply on them."""
    start, truth = _base(), _seen().dataset.test_target
    after = _after(start, [("yes", 30, 0, "month")])
    year = (_seen().dataset.test_features["plan"] == "year").to_numpy()
    its = (start == "yes") & (truth == "yes").to_numpy() & year
    assert its.sum() == 14
    after[its] = NO_REPLY
    winner = passed(after, 0.9)
    found = _built(_finished(passed(start), winner, best=winner), _EVALS, _seen())
    assert [line for line in found.changed if "Worse" in line] == []
    assert found.changed[0].endswith(_NOT_WORSE)
    # Nor is it a mistake in the table: each row counts what every pass has an answer for.
    counted = {(x.label, x.group): (x.records, *x.counts) for x in found.lines}
    assert counted["yes", 0] == (182 - 14, 103 - 14, 103 - 14 + 30)
    assert counted["yes", 1] == (63 - 14, 0, 0)
    assert counted["no", 0] == (418, 390, 390)


def test_records_that_a_losing_try_lacks_change_nothing_of_the_winner() -> None:
    start = _base()
    winner = passed(_after(start, [("yes", 30, 0, "month")]), 0.9)
    lacks = start.copy()
    lacks[:40] = NO_REPLY
    lost = passed(lacks, 0.5).model_copy(update={"iteration": 2})
    whole = _built(_finished(passed(start), winner, best=winner), _EVALS, _seen())
    again = _built(_finished(passed(start), winner, lost, best=winner), _EVALS, _seen())
    assert [(x.records, *x.counts) for x in whole.lines] == [
        (x.records, *x.counts[:2]) for x in again.lines
    ]
    assert again.changed == (
        "No answer came for 40 rows in try 2: there they count as not right.",
        *whole.changed,
    )


def test_an_average_over_fewer_rows_says_so_where_a_number_is_predicted() -> None:
    dataset = _numbers(0.01)
    truth = dataset.test_target.to_numpy()
    start, near = (tried(dataset, truth + off, "mae", iteration=i) for i, off in enumerate((3, 2)))
    lacks = (truth + 1).astype(str).astype(object)
    lacks[:40] = NO_REPLY
    lost = passed(lacks, 1.0, metric="mae").model_copy(update={"iteration": 2})
    found = _built(_finished(start, near, lost, best=near), Evals("mae"), Look(dataset))
    said = "No answer came for 40 rows in try 2: the average there leaves them out."
    assert found.changed == (said,)


# ─── what the winner made better and worse ───────────────────────────────────


@pytest.mark.parametrize(
    ("rows", "before", "after", "cell", "words"),
    [
        pytest.param(
            29, 10, 9, "too few", ["Better: 40 more of the 100 with y = no."], id="29, one lost"
        ),
        pytest.param(
            29,
            0,
            29,
            "too few",
            [f"Better: 40 more of the 100 with y = no. {_NOT_WORSE}"],
            id="29, all won",
        ),
        pytest.param(
            30,
            0,
            30,
            "+30",
            [
                "Better: 40 more of the 100 with y = no; 30 more of the 30 with y = yes. "
                f"{_NOT_WORSE}"
            ],
            id="30, all won",
        ),
        pytest.param(
            30,
            30,
            0,
            "-30",
            [
                "Better: 40 more of the 100 with y = no.",
                "Worse: 30 fewer of the 30 with y = yes.",
                "Not fine with you? At your next run, type: y = yes must not get worse",
            ],
            id="30, all lost",
        ),
    ],
)
def test_a_label_with_under_30_rows_says_too_few_and_no_line_names_it(
    rows: int, before: int, after: int, cell: str, words: list[str]
) -> None:
    dataset = sides(["no", "yes"] * 50, ["yes"] * rows + ["no"] * 100)
    truth = dataset.test_target
    start = moved(moved(truth, truth, "no", lost=40), truth, "yes", lost=rows - before)
    winner = moved(truth, truth, "yes", lost=rows - after)

    found = _won(start, winner, Evals("accuracy"), Look(dataset))

    (screen,) = _tables(cases.render(found, 100), 100)
    assert _names(screen) == ["y = no", "y = yes"]
    assert [row.cells["vs base"] for row in screen] == ["+40", cell]
    assert list(found.changed) == words


@pytest.mark.parametrize(
    ("moves", "stands"),
    [
        pytest.param([("yes", 40, 0, None)], True, id="nothing lost"),
        pytest.param([("yes", 40, 0, None), ("no", 0, 3, None)], True, id="as few as luck takes"),
        pytest.param([("yes", 40, 0, None), ("no", 0, 30, None)], False, id="a label lost"),
        pytest.param(
            [("yes", 30, 0, "month"), ("yes", 0, 12, "year")], False, id="only a group lost"
        ),
        pytest.param(
            [("yes", 30, 0, "month"), ("yes", 0, 3, "year")], True, id="3 of the 63 in a group"
        ),
        pytest.param(
            [("yes", 30, 0, "month"), ("yes", 0, 4, "year")], False, id="4 of the 63 in a group"
        ),
    ],
)
def test_nothing_got_worse_is_said_only_where_it_is_true(moves: list[_Move], stands: bool) -> None:
    start = _base()

    found = _won(start, _after(start, moves), _EVALS, _seen())

    assert found.changed[0].startswith("Better: ")
    assert (_NOT_WORSE in " ".join(found.changed)) is stands


# A group has its number only in the run that shows it.
_HELD = "where plan is year must not get worse"


@pytest.mark.parametrize(
    ("moves", "words"),
    [
        pytest.param(
            [("yes", 30, 0, "month"), ("yes", 0, 12, "year")],
            [
                "Better: 18 more of the 182 with y = yes.",
                "Worse: 12 fewer of the 63 in group 1.",
                f"Not fine with you? At your next run, type: y = yes {_HELD}",
            ],
            id="under a label that rose",
        ),
        pytest.param(
            [("yes", 13, 0, "month"), ("yes", 0, 12, "year")],
            [
                "Worse: 12 fewer of the 63 in group 1.",
                f"Not fine with you? At your next run, type: y = yes {_HELD}",
            ],
            id="under a label that stayed",
        ),
        pytest.param(
            [("yes", 40, 0, None), ("no", 0, 60, None)],
            [
                "Better: 40 more of the 182 with y = yes.",
                # 51 of them are where plan is month, as most of the 418 are.
                "Worse: 60 fewer of the 418 with y = no.",
                "Not fine with you? At your next run, type: y = no must not get worse",
            ],
            id="with its whole label",
        ),
    ],
)
def test_a_group_that_clearly_fell_is_said_once(moves: list[_Move], words: list[str]) -> None:
    before = _base()
    after = _after(before, moves)
    start, winner = (tried(_seen().dataset, said, "f1 of yes") for said in (before, after))
    result = _finished(start, winner, best=winner)
    judge = judged(_EVALS, _seen(), result.baseline)

    found = cases.build(result, judge)

    assert found is not None
    assert [*found.changed] == words
    changed = read_reply(words[-1].partition("type: ")[2], _EVALS, _seen())
    assert isinstance(changed, Evals)
    assert (judge.evals, judge.broken) == (_EVALS, {})
    assert STAMP not in winner.candidate.changes
    assert judged(changed, _seen(), result.baseline).stamp(winner) is not None


def test_a_group_with_under_30_rows_is_not_called_worse() -> None:
    """The try loses all the base finds there, more than luck takes from 30 rows."""
    dataset, start = _seen().dataset, _base()
    held, truth = dataset.test_features, dataset.test_target
    here = ((held["plan"] == "year") & (held["colour"] == "red")).to_numpy()
    lost = int(((start == "yes") & (truth == "yes") & here).sum())
    assert lost > 4
    after = moved(_after(start, [("yes", 30, 0, "month")]), truth, "yes", lost=lost, where=here)
    group = Group('plan == "year" and colour == "red"', "yes", "plan is year and colour is red")

    found = _won(start, after, Evals("f1 of yes", (), (group,)), Look(dataset))

    (screen,) = _tables(cases.render(found, 100), 100)
    assert [row.cells["vs base"] for row in screen] == [f"+{30 - lost}", "too few", "+0"]
    assert [*found.changed] == [f"Better: {30 - lost} more of the 182 with y = yes. {_NOT_WORSE}"]


@pytest.mark.parametrize(
    ("moves", "line"),
    [
        pytest.param([("no", 0, 30, "year")], f"y = no {_HELD}", id="in one group"),
        pytest.param([("no", 0, 60, None)], "y = no must not get worse", id="all over a label"),
        pytest.param(
            [("no", 28, 40, "year"), ("no", 0, 10, "month")],
            None,
            id="a group too mixed for a bar of its own",
        ),
    ],
)
def test_the_offered_line_throws_this_win_out_at_the_next_run(
    moves: list[_Move], line: str | None
) -> None:
    before = _base()
    after = _after(before, [("yes", 40, 0, None), *moves])
    start, winner = (tried(_seen().dataset, said, "f1 of yes") for said in (before, after))
    result = _finished(start, winner, best=winner)

    found = _built(result, _EVALS, _seen())

    offer = "Not fine with you? At your next run, type: "
    assert found.changed[-1].startswith(offer)
    typed = found.changed[-1].removeprefix(offer)
    if line is not None:
        assert typed == line
    changed = read_reply(typed, _EVALS, _seen())
    assert isinstance(changed, Evals)
    assert judged(_EVALS, _seen(), result.baseline).stamp(winner) is None
    assert judged(changed, _seen(), result.baseline).stamp(winner) is not None


@pytest.mark.parametrize("line", ["y = yes must not get worse", "words nobody can read"])
def test_no_line_is_offered_that_would_not_stop_the_win(
    line: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Judge, "to_stop", lambda *_, **__: line)
    start = _base()

    found = _won(start, _after(start, [("yes", 40, 0, None)]), _EVALS, _seen())

    assert [*found.changed] == [f"Better: 40 more of the 182 with y = yes. {_NOT_WORSE}"]


def test_the_words_to_type_stay_in_one_piece() -> None:
    start = _base()
    found = _won(start, _after(start, [("no", 0, 30, "year")]), _EVALS, _seen())
    offer = f"Not fine with you? At your next run, type: y = no {_HELD}"
    assert found.changed[-1] == offer

    assert _printed(cases.render(found, 40), 40)[-1] == offer


@pytest.mark.parametrize(
    ("bar", "lost"),
    [
        pytest.param(Bar("no", _YEAR, 0.5, "you", "plan is year"), 30, id="that group"),
        pytest.param(Bar("no", "", 0.5, "you"), 60, id="that label"),
    ],
)
def test_no_line_is_offered_where_its_bar_is_on_already(bar: Bar, lost: int) -> None:
    start = _base()
    moves = [("yes", 40, 0, None), ("no", 0, lost, "year" if bar.group else None)]
    evals = dataclasses.replace(_EVALS, bars=(*_EVALS.bars, bar))

    found = _won(start, _after(start, moves), evals, _seen())

    assert found.changed[-1].startswith(f"Worse: {lost} fewer of the 418 with y = no.")


@pytest.mark.parametrize(
    "label",
    [
        "[b]no[/b]",
        "[/no]",
        "no, not yet",
        ":no_entry:",
        'a "no"',
        "no = never",
        "no.",
        "NO",
        "いいえ",
    ],
)
def test_odd_label_names_print_as_they_are(label: str, tmp_path: Path) -> None:
    dataset = sides(["yes", label] * 60, ["yes", label] * 40)
    truth = dataset.test_target
    start = moved(truth, truth, "yes", lost=20)
    evals, seen = Evals("accuracy", (Bar("yes"),)), Look(dataset)

    found = _won(start, moved(truth, truth, label, lost=10), evals, seen)

    names = sorted([label, "yes"])
    parts = cases.render(found, 100)
    printed = _printed(parts, 100)
    (rows,) = _tables(parts, 100)
    assert _names(rows) == [f"y = {name}" + " (bar)" * (name == "yes") for name in names]
    assert printed[-3:] == [
        "Better: 20 more of the 40 with y = yes.",
        f"Worse: 10 fewer of the 40 with y = {label}.",
        f"Not fine with you? At your next run, type: y = {label} must not get worse",
    ]
    changed = read_reply(printed[-1].partition("type: ")[2], evals, seen)
    assert isinstance(changed, Evals)
    assert [bar.on for bar in changed.bars] == [("", "yes"), ("", label)]
    assert [line["label"] for line in _csv(cases.write(found, tmp_path))] == names * 2


def test_two_labels_that_differ_in_a_space_do_not_read_the_same() -> None:
    """The leaderboard above the table calls them 'no' and 'no·'."""
    dataset = sides(["no", "no "] * 60, ["no", "no "] * 40)
    truth = dataset.test_target
    evals, seen = Evals("accuracy"), Look(dataset)

    found = _won(
        moved(truth, truth, "no ", lost=20), moved(truth, truth, "no", lost=10), evals, seen
    )

    (rows,) = _tables(cases.render(found, 100), 100)
    assert _names(rows) == ["y = 'no'", "y = 'no·'"]
    assert [*found.changed][:2] == [
        "Better: 20 more of the 40 with y = 'no·'.",
        "Worse: 10 fewer of the 40 with y = 'no'.",
    ]
    offered = [line.partition("type: ")[2] for line in found.changed if "type: " in line]
    assert all(isinstance(read_reply(line, evals, seen), Evals) for line in offered)


# ─── where there is no table, or not all of it ───────────────────────────────


@pytest.mark.parametrize(
    ("lost", "best", "heads"),
    [
        pytest.param([], None, ["rows", "base", "try 1", "try 2"], id="nothing won"),
        pytest.param(["1"], "2", ["rows", "base", "try 2, best", "vs base"], id="a loser's lost"),
        pytest.param(["2"], "2", ["rows", "base", "try 1"], id="the winner's lost"),
        pytest.param(["1", "2"], "2", None, id="every try's lost"),
        pytest.param(["base"], "2", None, id="the base's lost"),
    ],
)
def test_a_column_for_each_try_with_kept_answers(
    lost: list[str], best: str | None, heads: list[str] | None
) -> None:
    start, dataset = _base(), _seen().dataset
    said = {"base": start, "1": start, "2": _after(start, [("yes", 40, 0, None)])}
    ran = {
        name: tried(dataset, said[name], "f1 of yes", iteration=i) for i, name in enumerate(said)
    }
    for name in lost:
        result = ran[name].result
        assert result is not None
        del result.artifacts[codegen.ANSWERS_JSON]
    result = _finished(*ran.values(), best=ran[best] if best else None)

    found = cases.build(result, judged(_EVALS, _seen(), result.baseline))

    if heads is None:
        assert found is None
        return
    assert found is not None
    (rows,) = _tables(cases.render(found, 100), 100)
    assert [list(row.cells) for row in rows] == [heads] * 4
    assert bool(found.changed) == ("vs base" in heads)


def test_a_column_of_free_text_gives_no_table() -> None:
    """Its labels are answers of the sealed holdout."""
    words = [f"word {i}" for i in range(60)]
    dataset = sides(words, words[:40])
    truth = dataset.test_target
    start, winner = (tried(dataset, said, "accuracy") for said in (truth[::-1], truth))
    evals = Evals("accuracy", (Bar("word 1"),), (Group("a > 3", "word 1", "a over 3"),))
    result = _finished(start, winner, best=winner)

    assert cases.build(result, judged(evals, Look(dataset), result.baseline)) is None
