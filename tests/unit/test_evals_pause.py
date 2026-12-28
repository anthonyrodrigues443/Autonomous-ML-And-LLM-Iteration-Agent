"""The question before the first try: what each line a person types there does to the evals and
to the screen, and how the evals of an earlier run come back. What the screen says of the
evals code writes has its tests in test_evals."""

from __future__ import annotations

import functools
import io
import itertools
import os
import re
import sqlite3
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.adapters.data.tabular import dataset_from_frames, load_csv, train_fingerprint
from iterate.core import evals, groups, memory, weak_spots
from iterate.schemas.experiment import ExperimentResult
from tests.unit.evals_fixtures import (
    base,
    beside,
    frame,
    judged,
    leavers,
    look,
    moved,
    sides,
    tried,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    Seen = Callable[[], evals.Look]

pytestmark = pytest.mark.unit


# ─── files ───────────────────────────────────────────────────────────────────


@functools.cache
def _counted(train: Sequence[Any], held: Sequence[Any]) -> evals.Look:
    """A file with these labels in it, looked at without asking the base."""
    return evals.Look(sides(train, held))


def _two() -> evals.Look:
    """Two labels, of which "yes" is rare."""
    return _counted(("no",) * 200 + ("yes",) * 80, ("no",) * 80 + ("yes",) * 40)


def _three() -> evals.Look:
    """Three labels, of which c is the rarest."""
    return _counted(tuple("aaabbc" * 40), tuple("aaabbc" * 30))


def _three_without_c() -> evals.Look:
    return _counted(tuple("aaabbc" * 40), tuple("aab" * 30))


@functools.cache
def _few_yes() -> evals.Look:
    """The training rows of ``look()`` with another holdout, which has 20 "yes"."""
    held = frame(600, seed=1)
    few = [held[held["y"] == "no"].head(200), held[held["y"] == "yes"].head(20)]
    return evals.look_at(dataset_from_frames(frame(1200), pd.concat(few), "y"))


@functools.cache
def _untold() -> evals.Look:
    """No column tells the label, and the base finds almost none of the rare one."""

    def rows(many: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        x, yes = rng.normal(size=many), rng.random(many) < 0.15
        return pd.DataFrame({"x": x, "y": np.where(yes, "yes", "no")})

    return beside(dataset_from_frames(rows(400, 0), rows(300, 1), "y"), np.full(400, 0.02))


@functools.cache
def _prices(name: str = "scale {}") -> evals.Look:
    """Prices the base misses by more on the rarer products. ``name``: what they are called."""

    def rows(many: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        x, common = rng.normal(size=many), rng.random(many) < 0.7
        which = np.where(common, rng.integers(0, 12, many), rng.integers(12, 30, many))
        off = rng.normal(size=many) * np.where(common, 5, 30)
        product = [name.format(n) for n in which]
        return pd.DataFrame({"x": x, "product": product, "price": 100 + 20 * x + off})

    return evals.look_at(dataset_from_frames(rows(600, 0), rows(300, 1), "price"))


@functools.cache
def _texts() -> evals.Look:
    """Free text. Ten of the holdout's answers stand in training too."""
    said = [f"answer {n}" for n in range(300)]
    return evals.look_at(sides(said[:200], said[190:]))


# ─── typing ──────────────────────────────────────────────────────────────────


def _after(seen: evals.Look, typed: str = "") -> evals.Evals:
    """What code writes for this file, changed by "one line, then another"."""
    fresh = now = evals.by_code(seen)
    for line in filter(None, typed.split(", then ")):
        answer = evals.read_reply(line, now, seen, fresh=fresh)
        assert isinstance(answer, evals.Evals), f"{line}: {answer}"
        now = answer
    return now


def _parts(said: evals.Evals | str | None) -> Any:
    """The parts of the evals a person can change, or the line said back."""
    if not isinstance(said, evals.Evals):
        return said
    return said.main, said.why, said.by, said.bars, said.groups, said.aside


class _Pause(NamedTuple):
    # What the run goes on with, None where it does not start.
    judge: evals.Judge | None
    output: str
    exit_code: int


def _pause(
    seen: evals.Look,
    *typed: str,
    db: Path | None = None,
    metric: str | None = None,
    builder: Any = None,
) -> _Pause:
    """The question as a run on a terminal asks it, with these lines typed there."""
    started: list[evals.Judge | None] = []
    said = "".join(f"{line}\n" for line in typed)
    asks = typer.Typer()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
        patch.setattr(evals, "look_at", lambda dataset, average: seen)

        @asks.command()
        def run() -> None:
            # The runner puts its own stdout in place once the command has started.
            patch.setattr(sys.stdout, "isatty", lambda: True)
            started.append(
                cli_module._settle_evals(
                    seen.dataset,
                    metric=metric,
                    average=seen.average,
                    yes=False,
                    memory=db,
                    builder=builder,
                )
            )

        result = CliRunner(env={"COLUMNS": "1000"}).invoke(asks, [], input=said)
    return _Pause(started[0] if started else None, result.output, result.exit_code)


def _heads(output: str) -> list[str]:
    """What the title says each time the evals were shown."""
    title = "How every try will be judged      "
    lines = output.splitlines()
    return [line.removeprefix(title) for line in lines if line.startswith(title)]


_RUNS = itertools.count()


def _run(
    db: Path, seen: evals.Look, *typed: str, metric: str | None = None, builder: Any = None
) -> evals.Judge:
    """A run with these lines and a yes at its pause, up to where it has kept its evals."""
    judge = _pause(seen, *typed, "yes", db=db, metric=metric, builder=builder).judge
    assert judge is not None
    kept = memory.SqliteMemory(db)
    not_run = ExperimentResult(experiment_id="baseline", error="not run here")
    evals.begin(judge, not_run, kept, f"run {next(_RUNS)}")
    kept.close()
    return judge


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Where runs keep their evals, in a folder whose name has to be escaped in a link."""
    folder = tmp_path / "my runs #1, 100%"
    folder.mkdir()
    return folder / "memory.db"


# ─── every line, on the screen of churn ──────────────────────────────────────

_YEARS = evals.Group(
    'Contract in ["One year", "Two year"]', "1", "Contract is One year or Two year"
)
_SAFE = evals.Group(
    'OnlineSecurity in ["Yes", "No internet service"]',
    "1",
    "OnlineSecurity is Yes or No internet service",
)
_OLD = evals.Group("tenure > 10", "1", "tenure over 10")
_MONTHLY = evals.Group('Contract == "Month-to-month"', "0", "Contract is Month-to-month")
_OWN = evals.Bar("1")
_CHURN = evals.Evals(
    "f1 of 1",
    (_OWN,),
    (_OLD, _SAFE, _YEARS, _MONTHLY),
    why="because that label is rare: a try that finds none of them is still right 73 of 100 times",
)

_OF_1 = "of 100 with Churn = 1 it gets wrong"
_OF_0 = "of 100 with Churn = 0 it gets wrong"
_ONE = evals.Row("  1  ", "tenure over 10", "  65 (elsewhere 31)")
_TWO = evals.Row("  2  ", "OnlineSecurity is Yes or No internet service", "  78 (elsewhere 40)")
_THIRD = evals.Row("  3  ", "Contract is One year or Two year", "  99 (elsewhere 41)")
_FOUR = evals.Row("  4  ", "Contract is Month-to-month", "  25 (elsewhere 1)")


def _barred(row: evals.Row) -> evals.Row:
    return row._replace(counts=f"{row.counts}  has a bar")


_WEAK = "The base gets these wrong more often than the rest."
_NO_BAR_THERE = f"{_WEAK} They decide nothing until you give one a bar."
_A_BAR_THERE = f"{_WEAK} Only one with a bar can throw a try out."
_OWN_LINE = (
    "Code put a bar on Churn = 1, because a better f1 can hide a loss there. A try that finds"
    " clearly fewer than the base is thrown out."
)
_SCREEN = {
    "your data": [
        "27 of 100 rows have Churn = 1. Contract, tenure and OnlineSecurity tell the most about"
        " it.",
        "8 cells of TotalCharges are empty, and 15 rows repeat an earlier one.",
    ],
    "main": [
        "f1 of Churn = 1, because that label is rare: a try that finds none of them is still"
        " right 73 of 100 times."
    ],
    "important": [_OWN_LINE],
    "measured": [
        "accuracy, and f1, precision and recall of every label. They decide nothing.",
        "roc_auc, average_precision, log_loss and brier too, where a try's model gives them.",
    ],
    "groups": [_NO_BAR_THERE, _OF_1, _ONE, _TWO, _THIRD, _OF_0, _FOUR],
}
_WITH_4 = {
    "important": [
        _OWN_LINE,
        "Group 4 has a bar, as you asked. A try that finds clearly fewer there than the base is"
        " thrown out.",
    ],
    "groups": [_A_BAR_THERE, _OF_1, _ONE, _TWO, _THIRD, _OF_0, _barred(_FOUR)],
}
_REACHES = " If the base misses it, a try that reaches it wins, even with a lower main score."


def _bar(group: evals.Group, floor: float | None = None) -> evals.Bar:
    """The bar a person puts on a watched group."""
    return evals.Bar(group.label, group.rule, floor, "you", group.words)


def _churn(**changes: Any) -> evals.Evals:
    """Code's evals on churn with these parts changed by the person."""
    return replace(_CHURN, by="you", **changes)


def _types(
    *ways: str, gives: Any, reads: dict[str, list[Any]] | None = None, before: str = ""
) -> list[Any]:
    """A case for each way to type a line. ``reads``: the parts of the screen it changes."""
    return [pytest.param(line, before, gives, reads or {}, id=line) for line in ways]


@functools.cache
def _screen(now: evals.Evals) -> list[tuple[str, list[Any]]]:
    return evals.lines(now, leavers())


@pytest.mark.parametrize(
    ("typed", "before", "gives", "reads"),
    [
        *_types(
            "group 4 must not get worse",
            "Group 4 must not get worse.",
            "  group  4  must  not  get  worse ",
            "GROUP 4 MUST NOT BE WORSE!",
            gives=_churn(bars=(_OWN, _bar(_MONTHLY))),
            reads=_WITH_4,
        ),
        *_types(
            "Churn = 0 must not get worse",
            "churn=0 must not get worse.",
            "CHURN  =0  MUST NOT BE WORSE",
            gives=_churn(bars=(_OWN, evals.Bar("0", by="you"))),
            reads={
                "important": [
                    _OWN_LINE,
                    "Churn = 0 has a bar, as you asked. A try that finds clearly fewer than the"
                    " base is thrown out.",
                ]
            },
        ),
        *_types(
            "Churn = 1 must not get worse",
            gives=_churn(bars=(evals.Bar("1", by="you"),)),
            reads={
                "important": [
                    "Churn = 1 has a bar, as you asked. A try that finds clearly fewer than the"
                    " base is thrown out."
                ]
            },
        ),
        *_types(
            "find at least 1 in 10 of group 3",
            "Find at least 10% of group 3.",
            "find at least 10 of 100 in Group 3",
            "find  at  least  1  out  of  10  with  group  3",
            gives=_churn(bars=(_OWN, _bar(_YEARS, 0.1))),
            reads={
                "important": [
                    _OWN_LINE,
                    "Group 3 has a bar, as you asked: a try must find at least 10 of 100 there."
                    f" The base finds 1 of 100.{_REACHES}",
                ],
                "groups": [
                    _A_BAR_THERE,
                    _OF_1,
                    _ONE,
                    _TWO,
                    _barred(_THIRD),
                    _OF_0,
                    _FOUR,
                ],
            },
        ),
        *_types(
            "find at least 70% of Churn = 1",
            "FIND AT LEAST 70 % OF CHURN=1.",
            "find at least 7 in 10 of Churn =1",
            gives=_churn(bars=(evals.Bar("1", "", 0.7, "you"),)),
            reads={
                "important": [
                    "Churn = 1 has a bar, as you asked: a try must find at least 70 of 100. The"
                    f" base finds 52 of 100.{_REACHES}"
                ]
            },
        ),
        *_types(
            "find at least 40% of Churn = 1",
            before="find at least 70% of Churn = 1",
            gives=_churn(bars=(evals.Bar("1", "", 0.4, "you"),)),
            reads={
                "important": [
                    "Churn = 1 has a bar, as you asked: a try must find at least 40 of 100. The"
                    " base finds 52 of 100. A try may then find fewer than the base, as long as it"
                    " finds that many."
                ]
            },
        ),
        *_types(
            "drop group 3",
            "Drop  Group  3.",
            gives=_churn(groups=(_OLD, _SAFE, _MONTHLY)),
            reads={
                "groups": [
                    _NO_BAR_THERE,
                    _OF_1,
                    _ONE,
                    _TWO,
                    _OF_0,
                    _FOUR._replace(number="  3  "),
                ]
            },
        ),
        *_types(
            "drop group 4",
            before="group 4 must not get worse",
            gives=_churn(groups=(_OLD, _SAFE, _YEARS)),
            reads={"groups": [_NO_BAR_THERE, _OF_1, _ONE, _TWO, _THIRD]},
        ),
        *_types(
            "drop the bar on Churn = 1",
            "Drop the bar on churn=1.",
            "drop all bars",
            "DROP ALL BARS.",
            "drop the bars",
            "drop the bar",
            gives=_churn(bars=()),
            reads={
                "important": [
                    "No bar, as you asked, so only the main score decides. To add one, type:"
                    " group 4 must not get worse"
                ]
            },
        ),
        *_types(
            "drop the bar on group 4",
            "drop  the bar on  Group 4.",
            before="group 4 must not get worse",
            gives=_churn(),
        ),
        *_types(
            "drop the bar on group 4, then drop the bar on Churn = 1",
            "Drop the bar on Churn = 1,then Drop the bar on group 4.",
            before="group 4 must not get worse",
            gives=_churn(bars=()),
            reads={
                "important": [
                    "No bar, as you asked, so only the main score decides. To add one, type:"
                    " group 4 must not get worse"
                ]
            },
        ),
        *_types(
            "drop the bar on Churn = 1, then drop the bar on group 3",
            "drop the bar on group 3, then drop the bar on Churn = 1",
            before="group 4 must not get worse",
            gives="There is no bar on it.",
            reads=_WITH_4,
        ),
        *_types(
            "drop the bar on group 4, then drop the bar on Churn",
            # The group after it has another number on the next screen.
            "drop group 4, then drop the bar on Churn = 1",
            before="group 4 must not get worse",
            gives=None,
            reads=_WITH_4,
        ),
        *_types(
            "drop the bar ",
            before="group 4 must not get worse",
            gives="There are 2 bars. Type one of these: drop the bar on Churn = 1, drop the bar"
            " on group 4, drop all bars",
            reads=_WITH_4,
        ),
        *_types("drop the bar on group 3", gives="There is no bar on it."),
        *_types(
            "main is f1_macro",
            "main=f1_macro",
            "main = f1_macro",
            "Main:  f1_macro",
            "The main score is f1_macro",
            'main is "f1_macro"',
            "use f1_macro",
            "Use f1_macro.",
            "--metric f1_macro",
            "main is f1_macro.",
            "MAIN IS F1_MACRO",
            gives=_churn(main="f1_macro", why="as you asked"),
            reads={
                "main": ["f1_macro, the average of f1 over both labels, as you asked."],
                "important": [
                    "Code put a bar on Churn = 1, because a better f1_macro can hide a loss there."
                    " A try that finds clearly fewer than the base is thrown out."
                ],
            },
        ),
        *_types(
            "main is accuracy",
            "judge by accuracy",
            "Score by accuracy",
            "judge by accuracy.",
            "main is Accuracy!",
            "--metric=accuracy",
            gives=_churn(main="accuracy", why="as you asked"),
            reads={
                "main": [
                    "accuracy, as you asked.",
                    "Careful: a model that gives every row the same answer gets 0.73 on it.",
                ],
                "important": [
                    "Code put a bar on Churn = 1, because a better accuracy can hide a loss there."
                    " A try that finds clearly fewer than the base is thrown out."
                ],
                "measured": [
                    "f1, precision and recall of every label. They decide nothing.",
                    "roc_auc, average_precision, log_loss and brier too, where a try's model gives"
                    " them.",
                ],
            },
        ),
        *_types(
            "main is f1 of 0",
            '--metric "f1 of 0"',
            "--metric f1 of 0",
            "--metric='f1 of 0'",
            "main is F1 of 0",
            "main is f1  OF 0.",
            "main is f1 of Churn = 0",
            "main is f1 of churn=0.",
            'main is f1 of "0"',
            'main is "f1 of 0"',
            'main is "F1 of Churn = 0"',
            gives=_churn(main="f1 of 0", why="as you asked"),
            reads={
                "main": [
                    "f1 of Churn = 0, as you asked.",
                    "Careful: a model that gives every row the same answer gets 0.85 on it.",
                ]
            },
        ),
        *_types(
            "main is recall of 1",
            gives=_churn(main="recall of 1", why="as you asked", bars=()),
            reads={
                "main": [
                    "recall of Churn = 1, as you asked.",
                    "Careful: a model that gives every row the same answer gets 1.00 on it.",
                ],
                "important": [
                    "No bar, because the main score already counts how many of them are found, so"
                    " only the main score decides. To add one, type: group 4 must not get worse"
                ],
            },
        ),
        *_types(
            "start over",
            "Start  Over.",
            before="group 4 must not get worse, then drop group 1, then main is accuracy",
            gives=_CHURN,
        ),
        *_types(
            "group 4 can get worse",
            "group 4 must get worse",
            "group 4 must not get better",
            "group four must not get worse",
            "groups 3 and 4 must not get worse",
            "4 must not get worse",
            "Churn must not get worse",
            "Churn = 5 must not get worse",
            "yes but group 4 must not get worse",
            "find at least 0% of Churn = 1",
            "find at least 101% of Churn = 1",
            "find at least 11 in 10 of group 1",
            "find at least 1 in 0 of group 1",
            "find at least 40 of group 1",
            "find at most 70% of Churn = 1",
            "find 70% of Churn = 1",
            "drop 3",
            "drop groups 2 and 3",
            "drop Churn = 1",
            "drop the bar on Churn",
            "use a random forest",
            '--metric "f1 of 0',
            "also watch senior citizens",
            gives=None,
        ),
    ],
)
def test_what_you_can_type(
    typed: str, before: str, gives: evals.Evals | str | None, reads: dict[str, list[Any]]
) -> None:
    shown = _after(leavers(), before)
    said = evals.read_reply(typed, shown, leavers(), fresh=_CHURN)
    assert _parts(said) == _parts(gives)
    now = said if isinstance(said, evals.Evals) else shown
    assert _screen(now) == list((_SCREEN | reads).items())


@pytest.mark.parametrize(
    ("seen", "before", "offers"),
    [
        (
            leavers,
            "",
            "yes, no, group 4 must not get worse, Churn = 0 must not get worse, find at least 1 in"
            " 10 of group 4, drop group 4, drop the bar on Churn = 1, main is f1_macro, to say 0"
            " where Churn = 1 is worse, start over",
        ),
        (
            leavers,
            "group 4 must not get worse, then main is f1_macro",
            "yes, no, group 1 must not get worse, Churn = 0 must not get worse, drop group 4, drop"
            " the bar on Churn = 1, main is accuracy, to say 0 where Churn = 1 is worse, start over",
        ),
        (
            leavers,
            "drop group 4, then drop group 2, then drop group 1, then drop all bars",
            "yes, no, Churn = 1 must not get worse, find at least 1 in 10 of group 1, drop group"
            " 1, watch Churn = 1 where OnlineSecurity is Yes or No internet service, main is"
            " f1_macro, to say 0 where Churn = 1 is worse, start over",
        ),
        (
            _untold,
            "drop all bars",
            "yes, no, y = no must not get worse, find at least 1 in 10 of y = yes, main is"
            " accuracy, to say no where y = yes is worse, start over",
        ),
        (
            _few_yes,
            "",
            "yes, no, group 1 must not get worse, y = no must not get worse, find at least 1 in 10"
            " of group 1, drop group 1, main is accuracy, start over",
        ),
        (
            _prices,
            "",
            "yes, no, group 1 must not get worse, drop group 1, main is rmse, start over",
        ),
        (
            _prices,
            "main is rmse, then drop group 1",
            "yes, no, watch the rows where product is not one of its 12 most common values, main"
            " is mae, start over",
        ),
        (_texts, "", "yes, no, main is accuracy, start over"),
    ],
    ids=[
        "churn",
        "a bar on its best group",
        "only a group at the floor",
        "a label at the floor",
        "a label with few holdout rows",
        "a number",
        "a number with no group",
        "free text",
    ],
)
def test_every_line_it_offers_works_as_it_stands(seen: Seen, before: str, offers: str) -> None:
    now, fresh = _after(seen(), before), evals.by_code(seen())
    assert evals.can_read(now, seen()) == f"I could not read that. I can read: {offers}."
    yes, no, *changes, over = (
        evals.read_reply(line, now, seen(), fresh=fresh) for line in offers.split(", ")
    )
    assert (yes, no, over) == (True, False, fresh)
    assert all(isinstance(change, evals.Evals) and change != now for change in changes), changes


@pytest.mark.parametrize(
    ("label", "other", "target", "offers"),
    [
        ("New York", "zero", "city", "main is f1 of New York"),
        ("New  York", "zero", "city", "main is f1 of New  York"),
        ('"6"', "6", "size", 'main is f1 of "6"'),
        ("no", "zero", "main", "main = no must not get worse"),
        ("1 of 10", "10", "size", "main is f1 of 1 of 10"),
        ("Inc.", "zero", "firm", "main is f1 of Inc."),
    ],
    ids=[
        "a space in a label",
        "two spaces in it",
        "a label in quotes",
        "a column called main",
        "an of in a label",
        "a full stop at its end",
    ],
)
def test_an_offered_line_works_on_an_odd_name(
    label: str, other: str, target: str, offers: str
) -> None:
    rows = pd.DataFrame({"a": range(120), target: [label, other] * 60})
    seen = evals.Look(dataset_from_frames(rows, rows.copy(), target))
    now = _after(seen, f"main is f1 of {other}")
    said = evals.read_reply(offers, now, seen)
    assert isinstance(said, evals.Evals), said
    if offers.startswith("main is"):
        assert said.main == offers.removeprefix("main is ")
    else:
        assert said.bars == (*now.bars, evals.Bar(label, by="you"))
    shown = _after(seen, "main is f1")
    assert offers in f"{evals.can_read(shown, seen)} {evals.lines(shown, seen)}"


def test_no_bar_is_offered_on_a_label_no_training_row_has() -> None:
    """Only "new" has the 30 holdout rows a bar needs."""
    seen = _counted(("a", "b") * 60, ("a", "b") * 10 + ("new",) * 40)
    now = evals.by_code(seen)
    assert evals.example(now, seen) is None
    offers = "yes, no, main is accuracy, start over"
    assert evals.can_read(now, seen) == f"I could not read that. I can read: {offers}."


def test_no_line_is_offered_on_two_labels_that_differ_in_a_space() -> None:
    """Typed as the screen writes it, either name could be the other label's."""
    rows = pd.DataFrame({"a": range(300), "y": ["no", "no ", "yes"] * 100})
    seen = evals.Look(dataset_from_frames(rows, rows.copy(), "y"))
    now = evals.by_code(seen)
    assert evals.read_reply("y = no must not get worse", now, seen) is None
    assert evals.example(now, seen) == "y = yes must not get worse"
    offers = (
        "yes, no, y = yes must not get worse, find at least 1 in 10 of y = yes, main is accuracy,"
        " start over"
    )
    assert evals.can_read(now, seen) == f"I could not read that. I can read: {offers}."

    held = replace(now, bars=tuple(evals.Bar(label) for label in ("no", "no ", "yes")))
    offers = "yes, no, drop the bar on y = yes, main is accuracy, start over"
    assert evals.can_read(held, seen) == f"I could not read that. I can read: {offers}."
    assert evals.read_reply("drop the bar", held, seen) == (
        "There are 3 bars. Type one of these: drop the bar on y = yes, drop all bars"
    )


def test_the_bars_to_pick_from_have_the_numbers_of_the_screen_after_a_group_is_dropped() -> None:
    seen = leavers()
    screen = _after(seen, "group 2 must not get worse, then group 4 must not get worse")
    now = evals.read_line("drop group 1", screen, seen, screen)
    assert isinstance(now, evals.Evals)
    assert evals.read_line("drop the bar", now, seen, screen) == (
        "There are 3 bars. Type one of these: drop the bar on Churn = 1, drop the bar on group 2,"
        " drop the bar on group 4, drop all bars"
    )


# ─── a yes, a no and a number ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("said", "answer"),
    [
        *((word, True) for word in ("yes", "y", "start", "YES", " Yes. ", "Start!", "yes!!!!!!!")),
        *((word, False) for word in ("no", "n", "stop", "/stop", "quit", "exit", "No.", " STOP ")),
        *((word, None) for word in ("ye", "yes to all", "not yet", "no way", "help me")),
        *((word, None) for word in ("go away", "start again", "1", "true", "maybe", "worse")),
        *((word, None) for word in ("no?", "yes or no?")),
    ],
)
def test_these_words_are_a_yes_or_a_no(said: str, answer: bool | None) -> None:
    assert evals.read_reply(said, _after(_two()), _two()) is answer


@pytest.mark.parametrize("said", ["", "  ", ".", "?", "help", "Help!", "/help"])
def test_whoever_asks_for_help_gets_the_lines_code_reads(said: str) -> None:
    now, before = _after(leavers(), "drop group 1"), evals.by_code(leavers())
    offers = evals.can_read(now, leavers(), undo=True).partition("I can read: ")[2]
    assert offers.startswith("yes, no, ")
    assert offers.endswith(", undo, start over.")
    answer = evals.read_reply(said, now, leavers(), before=before)
    assert answer == f"I can read: {offers}"


def test_only_watch_stays_in_the_line_it_offers(monkeypatch: pytest.MonkeyPatch) -> None:
    truth = np.array(list("abcde") * 60, dtype=object)
    odds = pd.DataFrame({label: np.full(len(truth), 0.2) for label in "abcde"})
    first = weak_spots.First(np.roll(truth, 1), truth, odds, np.arange(len(truth)))
    monkeypatch.setattr(weak_spots, "first_answers", lambda dataset: first)
    seen = evals.look_at(sides(truth, truth))
    said = evals.read_reply("only watch a > 50", _after(seen), seen)
    assert isinstance(said, str)
    offered = said.removeprefix("Of which label? Type, for example: ")
    assert re.fullmatch(r"only watch y = [a-e] where a over 50", offered)
    also = evals.read_reply("watch a > 50", _after(seen), seen)
    assert also == f"Of which label? Type, for example: {offered.removeprefix('only ')}"
    first = _after(seen, f"watch y = {offered[15]} where a < 200")
    now = evals.read_reply(offered, first, seen)
    assert isinstance(now, evals.Evals)
    assert [group.words for group in now.groups] == ["a over 50"]


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_a_terminal_s_line_editor_is_told_the_whole_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("readline")
    monkeypatch.delitem(sys.modules, "readline")
    keyboard, asked, typed = _Terminal(), [], iter(["", "yes"])

    def reads(question: str) -> str:
        asked.append(question)
        return next(typed)

    for name, stands in (("stdin", keyboard), ("__stdin__", keyboard), ("stdout", _Terminal())):
        monkeypatch.setattr(sys, name, stands)
    monkeypatch.setattr("builtins.input", reads)
    # Nothing typed is asked for again.
    assert cli_module._a_line("start?") == "yes"
    assert asked == ["start?: "] * 2
    assert "readline" in sys.modules

    for leaves in (KeyboardInterrupt, EOFError):
        monkeypatch.setattr("builtins.input", mock.Mock(side_effect=leaves))
        with pytest.raises(typer.Abort):
            cli_module._a_line("start?")

    # A pipe has no line to edit.
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(typer, "prompt", lambda text, prompt_suffix: f"{text}{prompt_suffix}piped")
    assert cli_module._a_line("start?") == "start?: piped"


@pytest.mark.parametrize(
    "said",
    [
        *("ok", "Okay.", "go", "looks good", "Looks  fine!", "sure", "--yes"),
        *("yes?", "Y ?", "ok??", "yes please?", "? yes"),
    ],
)
def test_a_word_that_can_be_about_the_screen_or_asks_back_starts_no_run(said: str) -> None:
    assert evals.read_reply(said, _after(_two()), _two()) == "To start, type: yes"


_SIX = (
    "y = no must not get worse",
    "find at least 40% of y = yes",
    "main is accuracy",
    "drop group 1",
    "drop the bar on y = no",
    "main is f1_macro",
)


@pytest.mark.parametrize(
    ("typed", "asked", "shown", "starts"),
    [
        (("yes",), 1, 1, True),
        (("", "   ", "yes"), 3, 1, True),
        (("also watch senior citizens", "group 9 must not get worse", "no"), 3, 1, False),
        ((*_SIX, "yes"), 7, 7, True),
        ((*_SIX, "no"), 7, 7, False),
        (_SIX, 7, 7, False),
    ],
    ids=[
        "a yes",
        "Enter alone",
        "words it cannot read",
        "six changes and a yes",
        "six changes and a no",
        "six changes and no answer",
    ],
)
def test_only_a_yes_starts_the_run(
    typed: tuple[str, ...], asked: int, shown: int, starts: bool
) -> None:
    pause = _pause(look(), *typed)
    question = "yes to start, no to stop, or type a change (--yes skips this):"
    by_code = "worked out by code in 1 s from 1,200 training rows"
    assert pause.output.count(question) == asked
    assert _heads(pause.output) == [by_code, *[f"{by_code}, with your changes"] * (shown - 1)]
    assert (pause.judge is not None, pause.exit_code) == (starts, 0 if starts else 1)
    if pause.judge is not None:
        changes = ", then ".join(line for line in typed if line in _SIX)
        assert pause.judge.evals == _after(look(), changes)


def test_undo_goes_back_one_change_at_a_time() -> None:
    """A start over is a change too, and with nothing left to take back it says so."""
    typed = ("drop group 1", "undo", "undo", "main is accuracy", "start over", "undo", "undo")
    pause = _pause(leavers(), *typed, "yes")
    first = "worked out by code in 1 s from 5,634 training rows"
    yours = f"{first}, with your changes"
    assert _heads(pause.output) == [first, yours, first, yours, first, yours, first]
    assert pause.output.count("There is nothing to undo.") == 1
    assert pause.judge is not None
    assert pause.judge.evals == _CHURN


@pytest.mark.parametrize("typed", ["undo\t", "\t undo", "Undo !", "undo  ."])
def test_undo_is_read_with_any_blanks_around_it(typed: str) -> None:
    pause = _pause(look(), "drop group 1", typed, "yes")
    assert pause.judge is not None
    assert pause.judge.evals == evals.by_code(look())
    first = "worked out by code in 1 s from 1,200 training rows"
    assert _heads(pause.output) == [first, f"{first}, with your changes", first]


@pytest.mark.parametrize("typed", ["undo", "undo\t"])
def test_a_second_undo_goes_on_back(typed: str) -> None:
    """And a line that changed nothing is none of the changes."""
    same = ("main is accuracy", "main is accuracy")
    pause = _pause(look(), "drop group 1", *same, typed, typed, "yes")
    assert pause.output.count("That changes nothing.") == 1
    assert pause.judge is not None
    assert pause.judge.evals == evals.by_code(look())


def test_undo_goes_back_to_an_earlier_runs_evals(db: Path) -> None:
    kept = _run(db, look(), "drop group 1").evals
    pause = _pause(look(), "start over", "undo", "yes", db=db)
    was, fresh, back = _heads(pause.output)
    assert was.startswith("as in your run of ")
    assert (fresh, back) == ("worked out by code in 1 s from 1,200 training rows", was)
    assert pause.judge is not None
    assert pause.judge.evals == kept


def test_a_use_with_no_model_to_weigh_it_gets_the_two_lines_that_work() -> None:
    pause = _pause(leavers(), "I use it to visit everyone it marks", "yes")
    assert (
        "No model can weigh that here. Type one of these: to say 0 where Churn = 1 is worse, to"
        " say 1 where Churn = 0 is worse"
    ) in pause.output
    assert pause.judge is not None
    assert pause.judge.evals == _CHURN


@pytest.mark.parametrize(
    ("before", "typed", "gives"),
    [
        ("drop group 1", "group 1 must not get worse", {"bars": (_OWN, _bar(_SAFE))}),
        ("drop group 2", "find at least 1 in 2 of group 3", {"bars": (_OWN, _bar(_MONTHLY, 0.5))}),
        (
            "drop group 2",
            "drop group 2",
            {"groups": (_OLD, _MONTHLY), "off": (_SAFE.on, _YEARS.on)},
        ),
        ("", "group 9 must not get worse", "There is no group 9 on this screen, only 1 to 4."),
        ("", "find at least 9% of group 9", "There is no group 9 on this screen, only 1 to 4."),
        ("", "drop the bar on group 0", "There is no group 0 on this screen, only 1 to 4."),
        ("drop group 2", "drop group 4", "There is no group 4 on this screen, only 1 to 3."),
        (
            "drop group 1, then drop group 1, then drop group 1",
            "drop group 2",
            "There is no group 2 on this screen, only 1.",
        ),
        (
            "drop group 1, then drop group 1, then drop group 1, then drop group 1",
            "drop group 1",
            "There is no group 1 on this screen.",
        ),
    ],
    ids=[
        "a bar on the new 1",
        "a number of yours on the new 3",
        "the new 2 dropped",
        "9 of 4",
        "9 of 4 with a number of yours",
        "0 of 4",
        "4 of 3",
        "2 of 1",
        "1 of none",
    ],
)
def test_a_number_means_the_screen_you_saw(
    before: str, typed: str, gives: dict[str, Any] | str
) -> None:
    now = _after(leavers(), before)
    said = evals.read_reply(typed, now, leavers())
    assert said == (gives if isinstance(gives, str) else replace(now, **gives))


@pytest.mark.parametrize(
    ("seen", "typed", "says", "offers", "enough", "where"),
    [
        (
            leavers,
            "group 3 must not get worse",
            "The base finds 1 of 100 there, so it can hardly get worse. You can ask for a number,"
            " such as: find at least 1 in 10 of group 3. Then a try needs 5 of the 45.",
            "find at least 1 in 10 of group 3",
            5,
            ("Contract", ["One year", "Two year"]),
        ),
        (
            _untold,
            "y = yes must not get worse",
            "The base finds 4 of 100 there, so it can hardly get worse. You can ask for a number,"
            " such as: find at least 1 in 10 of y = yes. Then a try needs 4 of the 38.",
            "find at least 1 in 10 of y = yes",
            4,
            None,
        ),
    ],
    ids=["a group", "a label"],
)
def test_a_label_or_a_group_at_the_floor_asks_for_a_number(
    seen: Seen,
    typed: str,
    says: str,
    offers: str,
    enough: int,
    where: tuple[str, list[str]] | None,
) -> None:
    assert evals.read_reply(typed, _after(seen()), seen()) == says
    asked = _after(seen(), offers)
    dataset, bar = seen().dataset, asked.bars[-1]
    held = dataset.test_features
    there = held[where[0]].isin(where[1]).to_numpy() if where else None
    nobody = [next(label for label in seen().labels if label != bar.label)] * len(held)

    def finds(many: int) -> Any:
        said = moved(nobody, dataset.test_target, bar.label, won=many, where=there)
        return tried(dataset, said, "accuracy")

    judge = judged(replace(asked, bars=(bar,)), seen(), finds(0).result)
    assert judge.stamp(finds(enough)) is None
    assert judge.stamp(finds(enough - 1)) is not None


@pytest.mark.parametrize(
    ("seen", "typed", "says"),
    [
        (
            _few_yes,
            "y = yes must not get worse",
            "The holdout has 20 rows with y = yes, and a bar needs 30.",
        ),
        (
            _few_yes,
            "find at least 60% of y = yes",
            "The holdout has 20 rows with y = yes, and a bar needs 30.",
        ),
        (
            _prices,
            "find at least 1 in 10 of group 1",
            "That is for labels. For a number, type: group 1 must not get worse",
        ),
    ],
    ids=["too few rows", "too few rows for a number of yours", "no label"],
)
def test_a_bar_that_cannot_be_says_why(seen: Seen, typed: str, says: str) -> None:
    assert evals.read_reply(typed, _after(seen()), seen()) == says


def test_the_bar_a_number_can_have_is_not_offered_where_it_is_on() -> None:
    held = _after(_prices(), "group 1 must not get worse")
    says = "That is for labels. A number has the other bar, and group 1 has it already."
    assert evals.read_reply("find at least 1 in 10 of group 1", held, _prices()) == says


@pytest.mark.parametrize(
    ("typed", "gives"),
    [
        ("y = Yes must not get worse", {"bars": (evals.Bar("Yes", by="you"),)}),
        ("y = yes must not get worse", {"bars": (evals.Bar("yes", by="you"),)}),
        ("y = YES must not get worse", None),
        ("find at least 9% of y = no.", {"bars": (evals.Bar("no.", "", 0.09, "you"),)}),
        ("find at least 9% of y = no", {"bars": (evals.Bar("no", "", 0.09, "you"),)}),
        ("main is f1 of no.", {"main": "f1 of no.", "why": "as you asked", "main_by": "you"}),
        ("main is f1 of no", {"main": "f1 of no", "why": "as you asked", "main_by": "you"}),
    ],
    ids=[
        "Yes",
        "yes",
        "YES",
        "a number for no.",
        "a number for no",
        "the main score of no.",
        "the main score of no",
    ],
)
def test_a_label_is_the_one_the_screen_writes(typed: str, gives: dict[str, Any] | None) -> None:
    """Two labels here differ in a capital only, and two in a full stop."""
    seen = _counted(("Yes", "yes", "no.", "no") * 60, ("Yes", "yes", "no.", "no") * 40)
    now = _after(seen)
    said = evals.read_reply(typed, now, seen)
    assert said == (gives and replace(now, by="you", **gives))


@pytest.mark.parametrize(
    ("typed", "says"),
    [
        ("drop the bar on y = no.", "There is no bar on it."),
        ("y = no. must not get worse", "The holdout has 0 rows with y = no., and a bar needs 30."),
        ("find at least 9% of y = no.", "The holdout has 0 rows with y = no., and a bar needs 30."),
        (
            "find at least 9% of y = no..",
            "The holdout has 0 rows with y = no., and a bar needs 30.",
        ),
        (
            "find at least 9% of y = no.!",
            "The holdout has 0 rows with y = no., and a bar needs 30.",
        ),
        ("main is f1 of no.", "the holdout holds no 'no.', so it cannot be scored"),
        ("main is f1 of no.!", "the holdout holds no 'no.', so it cannot be scored"),
        ("--metric 'recall of no.'", "the holdout holds no 'no.', so it cannot be scored"),
        ("main is f1 of a  b", "the holdout holds no 'a  b', so it cannot be scored"),
    ],
)
def test_a_line_about_one_label_never_acts_on_another(typed: str, says: str) -> None:
    """Two of the labels are another one with a full stop or a space more."""
    seen = _counted(("no.", "no", "a  b", "a b") * 60, ("no", "a b") * 40)
    now = _after(seen, "y = no must not get worse")
    said = evals.read_reply(typed, now, seen)
    assert said == (f"That cannot be the main score: {says}" if "holds no" in says else says)


def test_a_label_that_ends_in_dots_is_reached_past_four_signs_more() -> None:
    seen = _counted(("wait", "wait...") * 60, ("wait", "wait...") * 40)
    now = _after(seen)
    for more in ("", ".", "!", "..", "!!!", "...."):
        main = evals.read_reply(f"main is f1 of wait...{more}", now, seen)
        assert isinstance(main, evals.Evals)
        assert main.main == "f1 of wait...", more


def test_a_line_of_many_dots_is_not_read_once_for_each(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every reading is held against each label, and a file can have thousands."""
    read: list[str] = []
    monkeypatch.setattr(evals, "_change", lambda typed, *args: read.append(typed))
    assert evals.read_reply("yes" + "." * 3000, _after(_two()), _two()) is True
    assert len(read) < 10


def test_a_label_that_no_training_row_has_gets_no_bar() -> None:
    """No model learns it, so no try can find fewer of it than the base."""
    seen = evals.look_at(sides(["no", "no", "yes"] * 60, ["no", "no", "other"] * 40))
    for typed in ("y = other must not get worse", "find at least 9% of y = other"):
        said = evals.read_reply(typed, _after(seen), seen)
        assert said == "No training row has y = other, so no try can learn it."


def test_two_labels_a_space_apart_are_each_reached() -> None:
    seen = _counted(("New York", "New  York", "Rome") * 60, ("New York", "New  York", "Rome") * 40)
    now = _after(seen)
    for label in ("New York", "New  York"):
        main = evals.read_reply(f"main is f1 of {label}", now, seen)
        bar = evals.read_reply(f"y = {label} must not get worse", now, seen)
        assert isinstance(main, evals.Evals)
        assert isinstance(bar, evals.Evals)
        assert (main.main, bar.bars) == (f"f1 of {label}", (evals.Bar(label, by="you"),))
    assert evals.read_reply("y = new york must not get worse", now, seen) is None
    for typed in ("main is f1 of rome", "main is f1 of y = ROME"):
        main = evals.read_reply(typed, now, seen)
        assert isinstance(main, evals.Evals)
        assert main.main == "f1 of Rome"


def test_a_column_called_main_is_no_main_score() -> None:
    rows = pd.DataFrame({"a": range(120), "main": ["no", "yes"] * 60})
    seen = evals.Look(dataset_from_frames(rows, rows.copy(), "main"))
    now = _after(seen)
    assert evals.read_reply("main = maybe must not get worse", now, seen) is None
    judge = evals.Judge(now, seen)
    assert isinstance(judge.read("main = no must not get worse"), evals.Evals)
    assert judge.read("main = maybe must not get worse") is None


# ─── another main score ──────────────────────────────────────────────────────

_CANNOT = "That cannot be the main score: "
_THESE_CAN = ". Some that can: accuracy, f1, f1_macro, precision, recall, roc_auc, log_loss"


@pytest.mark.parametrize(
    ("seen", "typed", "gives"),
    [
        (_two, "main is f1_macro", ("f1_macro", "as you asked")),
        (_two, "use f1_macro", ("f1_macro", "as you asked")),
        (_two, "judge by accuracy", ("accuracy", "as you asked")),
        (_two, "main is f1 of no", ("f1 of no", "as you asked")),
        (
            _two,
            "main is f1",
            (
                "f1 of yes",
                "the label that sorts last, because you typed f1 and no label. For the other,"
                ' type: main is f1 of no (in a script: --metric "f1 of no")',
            ),
        ),
        (_two, '--metric "f1 of no"', ("f1 of no", "as you asked")),
        (_prices, "main is rmse", ("rmse", "as you asked")),
        (
            _two,
            "main is rmse",
            f"{_CANNOT}'rmse' is a regression metric but the target looks like classification"
            f"{_THESE_CAN}",
        ),
        (
            _prices,
            "main is f1_macro",
            f"{_CANNOT}'f1_macro' is a classification metric but the target looks like regression"
            ". Some that can: mae, rmse, r2",
        ),
        (
            _two,
            "main is f1 of maybe",
            f"{_CANNOT}no row of 'y' is labelled 'maybe'; its labels are no (280), yes (120)",
        ),
        (
            _three_without_c,
            "main is f1 of c",
            f"{_CANNOT}the holdout holds no 'c', so it cannot be scored",
        ),
        (_two, "main is sharper", f"{_CANNOT}'sharper' is not a known metric{_THESE_CAN}"),
        (_two, "Main is Sharper.", f"{_CANNOT}'Sharper' is not a known metric{_THESE_CAN}"),
        (_two, "main is AUC", f"{_CANNOT}'AUC' is not a known metric{_THESE_CAN}"),
        (
            _three_without_c,
            "main is AUC",
            f"{_CANNOT}'AUC' is not a known metric. Some that can: accuracy, f1_macro",
        ),
        (
            _three_without_c,
            "main is roc_auc",
            f"{_CANNOT}'roc_auc' reads a probability for each label, so the training rows and the"
            " holdout have to hold the same ones, and only one of them has 'c'",
        ),
    ],
    ids=[
        "main is",
        "use",
        "judge by",
        "a label",
        "no label",
        "the flag",
        "a number's on a number",
        "a number's on labels",
        "a label's on a number",
        "a label that is not there",
        "a label the holdout has not",
        "no score",
        "no score, with a full stop",
        "a name of its own",
        "a name of its own where few scores can",
        "a score of its kind that cannot",
    ],
)
def test_a_main_score_typed_at_the_pause(
    seen: Seen, typed: str, gives: tuple[str, str] | str
) -> None:
    said = evals.read_reply(typed, _after(seen()), seen())
    assert ((said.main, said.why) if isinstance(said, evals.Evals) else said) == gives


@pytest.mark.parametrize("seen", [_two, _three, _three_without_c, _untold, _prices, _texts])
def test_every_score_a_refusal_names_is_taken(seen: Seen) -> None:
    now = _after(seen())
    refused = evals.read_reply("main is AUC", now, seen())
    assert isinstance(refused, str)
    names = refused.partition(". Some that can: ")[2].split(", ")
    for name in names:
        said = evals.read_reply(f"main is {name}", now, seen())
        assert isinstance(said, evals.Evals), f"{name}: {said}"


@pytest.mark.parametrize(
    ("typed", "asked"),
    [
        ("main is AUC", ["AUC"]),
        ("main is AUC...", ["AUC"]),
        ("main is accuracy.", []),
        ("main is f1 of maybe", ["f1 of maybe"]),
    ],
)
def test_the_scores_that_can_are_looked_for_once_and_only_for_a_refusal(
    typed: str, asked: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each look tries seven scores on every holdout row. A line has a reading for each full
    stop in it."""
    looked: list[str] = []
    monkeypatch.setattr(evals, "_that_can", lambda metric, look: looked.append(metric) or "")
    evals.read_reply(typed, _after(_two()), _two())
    assert looked == asked


@pytest.mark.parametrize(
    ("train", "held", "typed", "offers", "main"),
    [
        (("a", "b"), ("a", "z"), "main is f1", '--metric "f1 of a"', "f1 of a"),
        (("a", "b", "c"), ("a", "b"), "main is precision", '--metric "f1 of b"', "f1 of b"),
        (("$5", "$6", "$7"), ("$5", "$6"), "main is f1", "--metric 'f1 of $6'", "f1 of $6"),
    ],
    ids=["a label to pick", "one of three", "a label a shell would change"],
)
def test_the_flag_a_refusal_offers_works_when_typed(
    train: tuple[str, ...], held: tuple[str, ...], typed: str, offers: str, main: str
) -> None:
    seen = _counted(train * 60, held * 40)
    refused = evals.read_reply(typed, _after(seen), seen)
    assert isinstance(refused, str)
    assert refused.startswith(_CANNOT)
    assert refused.endswith(offers)
    assert _after(seen, offers).main == main


@pytest.mark.parametrize(
    ("seen", "metric"),
    [
        (look, "f1_samples"),
        (lambda: evals.look_at(_three().dataset), "brier"),
        (lambda: evals.look_at(sides(range(-60, 60), range(-30, 30))), "mean_gamma_deviance"),
    ],
    ids=["for several labels a row", "for two labels", "for numbers over zero"],
)
def test_a_score_the_base_cannot_get_is_refused(seen: Seen, metric: str) -> None:
    """A run that takes it ends at its base, with no try made."""
    asked = seen()
    with pytest.raises(ValueError, match=r"\w"):
        base(asked.dataset, metric)
    said = evals.read_reply(f"main is {metric}", _after(asked), asked)
    assert str(said).startswith(f"{_CANNOT}{metric} cannot score ")
    refused = _pause(asked, "yes", metric=metric)
    assert (refused.judge, refused.exit_code) == (None, 2)
    assert f"--metric: {metric} cannot score " in refused.output


_YES, _NO = evals.Bar("yes"), evals.Bar("no", by="you")
_YOUR_YES = evals.Bar("yes", by="you")

_BARS = {
    "main is roc_auc": (),
    "main is average_precision": (),
    "main is recall of yes": (),
    "main is recall of no": (_YES,),
    "main is roc_auc, then main is f1 of yes": (_YES,),
    "main is recall of yes, then main is f1_macro": (_YES,),
    "main is f1_macro, then drop all bars": (),
    "drop all bars, then main is f1_macro": (),
    "drop the bar on y = yes, then main is accuracy, then main is f1 of yes": (),
    "main is roc_auc, then y = no must not get worse": (_NO,),
    "y = no must not get worse, then main is roc_auc": (_NO,),
    "y = no must not get worse, then main is roc_auc, then main is f1 of yes": (_YES, _NO),
    "main is roc_auc, then y = yes must not get worse": (_YOUR_YES,),
    "y = yes must not get worse, then main is roc_auc": (_YOUR_YES,),
    "y = yes must not get worse, then main is roc_auc, then main is f1_macro": (_YOUR_YES,),
    "drop all bars, then main is roc_auc, then main is f1 of yes": (),
    "drop the bar on y = yes, then main is recall of yes, then main is f1_macro": (),
}


@pytest.mark.parametrize("typed", _BARS)
def test_the_bar_follows_the_main_score_you_type(typed: str) -> None:
    assert _after(_two(), typed).bars == _BARS[typed]


# ─── the next run ────────────────────────────────────────────────────────────


@pytest.fixture
def clock() -> Iterator[Callable[[str], None]]:
    """Puts this machine in another zone until the test is over."""
    before = os.environ.get("TZ")

    def to(zone: str) -> None:
        os.environ["TZ"] = zone
        time.tzset()

    yield to
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


@pytest.mark.parametrize(
    ("zone", "day"), [("Asia/Kolkata", "Jan 1"), ("America/New_York", "Dec 31")]
)
def test_saved_evals_come_back_with_your_changes(
    monkeypatch: pytest.MonkeyPatch, db: Path, clock: Callable[[str], None], zone: str, day: str
) -> None:
    clock(zone)
    days = iter(datetime(2026, 12, day_, 20, 0, tzinfo=UTC) for day_ in (30, 31))
    monkeypatch.setattr(memory, "_now", lambda: next(days))
    _run(db, look(), "drop group 1")
    _run(db, look(), "y = no must not get worse")
    before = _files(db.parent)
    connect = sqlite3.connect

    def reads_only(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        opened = connect(*args, **kwargs)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            opened.execute("CREATE TABLE more (one)")
        return opened

    monkeypatch.setattr(memory.sqlite3, "connect", reads_only)
    pause = _pause(look(), "yes", db=db)
    assert pause.judge is not None
    assert pause.judge.evals == _after(look(), "drop group 1, then y = no must not get worse")
    assert _heads(pause.output) == [f"as in your run of {day}"]
    assert _files(db.parent) == before


def test_evals_code_wrote_alone_are_worked_out_new(db: Path) -> None:
    """What an older version picked does not outlive it."""
    first = _run(db, look())
    assert _heads(_pause(look(), "yes", db=db).output)[0].startswith("as in your run of ")
    kept = memory.SqliteMemory(db)
    kept.keep_evals("older", first.kept_for, replace(first.evals, main="accuracy").kept())
    kept.close()
    pause = _pause(look(), "yes", db=db)
    assert pause.judge is not None
    assert pause.judge.evals == evals.by_code(look())
    assert _heads(pause.output) == ["worked out by code in 1 s from 1,200 training rows"]


@pytest.mark.parametrize(
    ("holds", "said"),
    [("nothing", 0), ("the tables of 0.7.1", 0), ("no database", 0), ("evals it cannot read", 1)],
)
def test_a_file_with_no_evals_to_read_is_left_as_it_is(db: Path, holds: str, said: int) -> None:
    if holds == "no database":
        db.write_text("notes on my runs")
    elif holds != "nothing":
        _run(db, _two(), "drop all bars")
        with sqlite3.connect(db) as conn:
            if holds == "the tables of 0.7.1":
                conn.execute("DROP TABLE run_evals")
            else:
                conn.execute("UPDATE run_evals SET evals_json = '{}'")
        conn.close()
    before = _files(db.parent)
    pause = _pause(_two(), "yes", db=db)
    assert pause.judge is not None
    assert pause.judge.evals == evals.by_code(_two())
    assert pause.output.count("could not be read") == said
    assert _files(db.parent) == before


def test_a_score_typed_at_the_pause_comes_back_with_the_same_command(db: Path) -> None:
    first = _run(db, _two(), "main is accuracy", "y = no must not get worse", metric="f1_macro")
    for _ in range(2):
        then = _run(db, _two(), metric="f1_macro")
        assert (then.evals.main, then.evals.bars) == ("accuracy", first.evals.bars)
        assert dict(evals.lines(then.evals, then.look))["main"][0] == (
            "accuracy, as you asked in that run, in place of f1_macro."
        )
    assert _run(db, _two()).evals == evals.by_code(_two())
    fresh = _run(db, _two(), "start over", metric="f1_macro").evals
    assert fresh == evals.by_code(_two(), "f1_macro")


def test_a_score_typed_over_an_average_names_the_score_it_stands_in_for(db: Path) -> None:
    seen = replace(_two(), average="macro")
    _run(db, seen, "main is accuracy")
    then = _run(db, seen)
    assert dict(evals.lines(then.evals, then.look))["main"][0] == (
        "accuracy, as you asked in that run, in place of f1_macro."
    )


def test_the_score_of_the_command_typed_again_is_yours(db: Path) -> None:
    _run(db, _two(), "main is accuracy", "main is f1_macro", metric="f1_macro")
    then = _run(db, _two(), metric="f1_macro").evals
    assert (then.main, then.why) == ("f1_macro", "as you asked")


def test_the_score_of_a_command_is_read_anew_on_another_holdout(db: Path) -> None:
    """f1 is the average over three labels, and on two the f1 of the one that sorts last."""
    train, held = ("no",) * 200 + ("yes",) * 80, ("no",) * 80 + ("yes",) * 40
    three = _counted(train, (*held, "zebra"))
    first = _run(db, three, "y = no must not get worse", metric="f1").evals
    then = _run(db, _counted(train, held), metric="f1").evals
    assert (first.main, then.main) == ("f1_macro", "f1 of yes")
    assert _NO in then.bars


def _unordered(kept: evals.Evals) -> Any:
    """The parts without their order, which has a test of its own."""
    main, why, by, bars, groups, left = _parts(kept)
    return main, why, by, set(bars), set(groups), left


_FEW = "this holdout has 20 such rows and 30 are needed."
_FEW_IN_YEAR = "this holdout has 7 such rows and 30 are needed."
_KEPT = "Kept for your next run on these training rows."


@pytest.mark.parametrize(
    ("big", "small", "typed", "names", "holds"),
    [
        (
            look,
            _few_yes,
            "drop group 1, then find at least 60% of y = yes",
            [f"The bar on y = yes: {_FEW}"],
            (),
        ),
        (
            look,
            _few_yes,
            "drop all bars, then find at least 1 in 10 of group 1",
            [f"The bar on y = yes where plan is year: {_FEW_IN_YEAR}"],
            (),
        ),
        (
            look,
            _few_yes,
            "drop all bars, then y = no must not get worse",
            [f"The group y = yes where plan is year: {_FEW_IN_YEAR}"],
            (_NO,),
        ),
        (
            look,
            _few_yes,
            "drop group 1",
            [f"The bar on y = yes: {_FEW}"],
            (),
        ),
        (
            _three,
            _three_without_c,
            "main is f1 of c, then drop all bars",
            ["f1 of c as the main score: this file cannot be scored on it."],
            (),
        ),
    ],
    ids=["a bar on a label", "a bar on a group", "a group", "code's own bar", "a main score"],
)
def test_a_saved_bar_too_small_for_this_holdout_is_named_and_kept(
    db: Path, big: Seen, small: Seen, typed: str, names: list[str], holds: tuple[evals.Bar, ...]
) -> None:
    first = _run(db, big(), *typed.split(", then "))
    second = _run(db, small())
    assert dict(evals.lines(second.evals, second.look))["left out"] == [*names, _KEPT]
    assert second.evals.bars == holds
    assert _unordered(_run(db, big()).evals) == _unordered(first.evals)


@pytest.mark.parametrize(
    ("big", "small", "typed", "then", "left", "stays"),
    [
        (
            look,
            _few_yes,
            "find at least 60% of y = yes",
            "drop all bars",
            [f"The group y = yes where plan is year: {_FEW_IN_YEAR}", _KEPT],
            "drop all bars",
        ),
        (
            look,
            _few_yes,
            "find at least 60% of y = yes",
            "drop the bar on y = yes",
            [f"The group y = yes where plan is year: {_FEW_IN_YEAR}", _KEPT],
            "drop all bars",
        ),
        (
            look,
            _few_yes,
            "drop group 1, then find at least 60% of y = yes",
            "drop all bars",
            None,
            "drop group 1, then drop all bars",
        ),
        (
            _three,
            _three_without_c,
            "main is f1 of c, then y = c must not get worse",
            "main is accuracy",
            ["The bar on y = c: this holdout has 0 such rows and 30 are needed.", _KEPT],
            "main is accuracy, then y = c must not get worse",
        ),
        (
            look,
            _few_yes,
            "find at least 60% of y = yes",
            "drop all groups",
            [f"The bar on y = yes: {_FEW}", _KEPT],
            "find at least 60% of y = yes, then drop all groups",
        ),
        (
            look,
            _few_yes,
            "drop all bars",
            "only watch y = no where x > 0",
            None,
            "drop all bars, then only watch y = no where x > 0",
        ),
        (
            look,
            _few_yes,
            "drop all bars",
            "only watch y = no",
            None,
            "drop all bars, then drop group 1",
        ),
        (
            look,
            _few_yes,
            "drop all bars",
            'only watch plan == "year"',
            [f"The group y = yes where plan is year: {_FEW_IN_YEAR}", _KEPT],
            'drop all bars, then only watch plan == "year"',
        ),
        (look, _few_yes, "find at least 60% of y = yes", "start over", None, ""),
    ],
    ids=[
        *("all bars", "by its name", "the only one left out", "a main score"),
        *("all groups", "only these rows", "only this label", "only its own rows", "start over"),
    ],
)
def test_what_you_drop_while_it_is_left_out_stays_away(
    db: Path, big: Seen, small: Seen, typed: str, then: str, left: list[str] | None, stays: str
) -> None:
    _run(db, big(), *typed.split(", then "))
    second = _run(db, small(), then)
    assert dict(evals.lines(second.evals, second.look)).get("left out") == left
    assert _unordered(_run(db, big()).evals) == _unordered(_after(big(), stays))


@pytest.mark.parametrize(
    ("big", "small", "typed", "then"),
    [
        (_three, _three_without_c, "main is f1 of c", ()),
        (look, _few_yes, "y = no must not get worse", ("main is roc_auc",)),
    ],
    ids=["back with the score it is for", "none beside roc_auc"],
)
def test_codes_own_bar_goes_by_the_main_score_on_a_later_run_too(
    db: Path, big: Seen, small: Seen, typed: str, then: tuple[str, ...]
) -> None:
    _run(db, big(), typed)
    _run(db, small(), *then)
    third = _run(db, big()).evals
    assert _unordered(third) == _unordered(_after(big(), ", then ".join((typed, *then))))


def test_codes_left_out_bar_goes_with_the_score_it_was_for(db: Path) -> None:
    _run(db, look(), "y = no must not get worse")
    shown = _run(db, _few_yes())
    now = evals.read_reply("main is accuracy", shown.evals, shown.look)
    assert isinstance(now, evals.Evals)
    left = [dict(evals.lines(each, shown.look))["left out"] for each in (shown.evals, now)]
    group = f"The group y = yes where plan is year: {_FEW_IN_YEAR}"
    assert left == [[group, f"The bar on y = yes: {_FEW}", _KEPT], [group, _KEPT]]


def test_a_score_that_a_mistake_made_is_left_out_with_its_reason(db: Path) -> None:
    _run(db, look(), "to say yes where y = no is worse", "drop all groups")
    small = _run(db, _few_yes())
    says = "precision of yes as the main score: a mistake sets it only where each label has 30"
    left = dict(evals.lines(small.evals, small.look))["left out"]
    assert left[0] == f"{says} holdout rows."


def test_a_main_score_that_stands_all_the_same_is_not_left_out(db: Path) -> None:
    _run(db, look(), "both are as bad", "drop all groups", "drop all bars")
    small = _run(db, _few_yes())
    assert (small.evals.main, small.evals.aside is not None) == ("f1_macro", True)
    assert "left out" not in dict(evals.lines(small.evals, small.look))


def test_a_question_ends_the_reason_why_words_were_not_read() -> None:
    typed = 'watch coulour == "red"'
    told = evals.can_read(evals.by_code(look()), look(), typed)
    says = "I could not read that: no column 'coulour'; did you mean colour? I can read: yes, no,"
    assert told.startswith(says)


def test_a_left_out_group_that_goes_is_told_once(db: Path) -> None:
    _run(db, look(), 'y = yes where plan == "year" must not get worse')
    shown = _run(db, _few_yes())
    now = evals.read_reply("drop all groups", shown.evals, shown.look)
    assert isinstance(now, evals.Evals)
    told = evals.read_as(shown.evals, now, shown.look)
    assert told == "drop group 1. Drop y = yes where plan is year"


def test_a_bar_you_type_again_is_on_again() -> None:
    now = _after(_two(), "drop the bar on y = yes, then y = yes must not get worse")
    assert (now.bars, now.kept()["taken_off"]) == ((_YOUR_YES,), [])


def test_the_screen_is_the_same_again_after_a_small_holdout(db: Path) -> None:
    """In its order too: a person knows the groups by their numbers."""
    first = _run(db, look(), "y = no must not get worse")
    _run(db, _few_yes())
    then = _run(db, look())
    assert evals.lines(then.evals, then.look) == evals.lines(first.evals, first.look)


def test_a_reason_about_one_holdout_is_not_given_on_another(db: Path) -> None:
    """Code took f1_macro because of the few rows of the first one."""
    first = _run(db, _few_yes(), "y = no must not get worse")
    assert "because y = yes has too few holdout rows" in str(evals.lines(first.evals, first.look))
    then = _run(db, look())
    assert "too few holdout rows" not in str(evals.lines(then.evals, then.look))


def test_a_main_score_of_yours_stands_and_codes_is_picked_anew(db: Path) -> None:
    assert evals.by_code(_two()).main_by == "code"
    assert evals.by_code(_two(), "accuracy").main_by == "command"
    first = _run(db, _three(), "main is accuracy")
    assert (first.evals.main, first.evals.main_by) == ("accuracy", "you")
    then = _run(db, _three_without_c()).evals
    assert (then.main, then.why, then.main_by) == ("accuracy", "as you asked", "you")


def _watching(*spots: tuple[str, str]) -> evals.Look:
    """The file of ``_two()`` where the base does worst on these rows, the surest first: a rule
    and a label."""
    seen = _two()

    def spot(text: str, label: str) -> weak_spots.Spot:
        rule = groups.read(text, seen.dataset.train_features)
        return weak_spots.Spot(rule, label, f"it is {text}", 90, 40, 0.6, 0.3, 9.0)

    return replace(seen, spots=tuple(spot(*each) for each in spots))


def _over(label: str, *numbers: int) -> list[tuple[str, str]]:
    return [(f"a > {n}", label) for n in numbers]


def _watched(judge: evals.Judge) -> list[int]:
    return [int(group.rule.removeprefix("a > ")) for group in judge.evals.groups]


@pytest.mark.parametrize(
    ("typed", "there", "left"),
    [
        # Code's own there are 1, 3 and 4 of yes and 91 of no. Yours stands behind them.
        (("group 3 must not get worse",), [1, 3, 4, 91, 2], [0, 90]),
        (("group 3 must not get worse", "drop group 2"), [3, 4, 91, 2], [0, 90]),
        (("group 3 must not get worse", "drop group 1"), [1, 3, 4, 91, 2], [90]),
        (("drop group 2",), [3, 4, 91], [0, 90]),
        (("group 1 must not get worse",), [1, 3, 4, 91], [0, 90]),
    ],
    ids=["a bar", "a bar and one dropped", "one dropped that is not there", "one dropped", "gone"],
)
def test_another_holdout_shows_codes_own_groups_beside_the_ones_you_barred(
    db: Path, typed: tuple[str, ...], there: list[int], left: list[int]
) -> None:
    big = _watching(*_over("yes", 0, 1), *_over("no", 90), *_over("yes", 2))
    small = _watching(*_over("yes", 1), *_over("no", 91), *_over("yes", 3, 4, 2))
    first = _run(db, big, *typed)
    then = _run(db, small)
    assert _watched(then) == there
    aside = then.evals.aside
    assert aside is not None
    assert [group.rule for group in aside.groups] == [f"a > {n}" for n in left]
    here = {bar.group for bar in first.evals.bars if bar.group == "a > 2"}
    assert {bar.group for bar in then.evals.bars if bar.group} == here
    again = _run(db, big)
    assert (_watched(again), again.evals.bars) == (_watched(first), first.evals.bars)


@pytest.mark.parametrize(
    ("spots", "there"),
    [
        ((("yes", 1), ("no", 91), ("yes", 3), ("no", 92), ("yes", 2)), [1, 3, 91, 92, 2]),
        ((("yes", 2), ("no", 91), ("no", 92), ("no", 93), ("yes", 1)), [2, 1, 91, 92]),
    ],
    ids=["code has others", "code has it too"],
)
def test_a_group_you_barred_is_there_beside_those_of_code(
    db: Path, spots: tuple[tuple[str, int], ...], there: list[int]
) -> None:
    _run(db, _watching(*_over("yes", 2)), "group 1 must not get worse")
    seen = _watching(*(each for label, n in spots for each in _over(label, n)))
    assert _watched(_run(db, seen)) == there


def test_your_changes_beside_other_groups_of_code_are_not_called_the_earlier_runs(
    db: Path,
) -> None:
    """That run showed one group, and this one shows two. A change more is said once."""
    _run(db, _watching(*_over("yes", 2)), "group 1 must not get worse")
    same = _pause(_watching(*_over("yes", 2)), "no", db=db)
    assert _heads(same.output)[0].startswith("as in your run of ")

    other = _pause(_watching(*_over("yes", 1, 2)), "drop group 1", "no", db=db)
    head, then = _heads(other.output)
    assert re.fullmatch(r"worked out by code, with your changes of \w+ \d+", head)
    # They are of this run now, too.
    now = r"worked out by code in \d+ s from [\d,]+ training rows, with your changes"
    assert re.fullmatch(now, then)


def test_all_the_groups_you_barred_are_watched_however_many(db: Path) -> None:
    first, more = _over("yes", 0, 1, 2, 3), _over("no", 10, 11, 12, 13)
    each = [f"group {n} must not get worse" for n in range(1, 5)]
    _run(db, _watching(*first), *each)
    # Code's own four, two of each label, and the two of yours it does not have.
    assert _watched(_run(db, _watching(*more, *first))) == [0, 1, 10, 11, 2, 3]
    _run(db, _watching(*more), *each)
    both = _run(db, _watching(*_over("yes", 7), *first, *more))
    assert _watched(both) == [7, 0, 10, 11, 12, 13, 1, 2, 3]
    assert {bar.group for bar in both.evals.bars if bar.group} == {rule for rule, _ in first + more}


def test_a_group_you_added_is_there_in_the_next_run_beside_all_of_codes(db: Path) -> None:
    """The same rows and the same base, so the screen is the one you said yes to."""
    first = _run(db, leavers(), "watch Churn = 1 where SeniorCitizen is 1")
    assert [group.by for group in first.evals.groups] == [*["code"] * 4, "you"]
    assert _run(db, leavers()).evals.groups == first.evals.groups


def test_a_group_left_out_once_is_watched_again_beside_its_bar(db: Path) -> None:
    """Also on a holdout where code finds no group of its own."""
    first = _run(db, look(), "find at least 1 in 10 of group 1")
    _run(db, _few_yes())
    then = _run(db, replace(look(), spots=())).evals
    (bar,) = (bar for bar in first.evals.bars if bar.group)
    assert bar in then.bars
    assert [group.on for group in then.groups] == [bar.on]


def test_a_holdout_too_small_for_your_groups_says_so(db: Path) -> None:
    def shown(*typed: str) -> list[str]:
        _run(db, _watching(*_over("yes", 0)), "start over", *typed)
        then = _run(db, _watching())
        return dict(evals.lines(then.evals, then.look))["groups"]

    few = ["None: this holdout has too few rows for those of your earlier run."]
    assert shown("y = no must not get worse") == few
    # What you dropped has too few rows here too, so your word is not why none is shown.
    nothing = ["None: the base is not clearly worse on any kind of row it could check."]
    assert shown("drop group 1") == nothing


def test_a_bar_on_a_group_waits_for_a_run_that_can_ask_the_base(db: Path) -> None:
    [_, other] = evals.by_code(look()).groups
    _run(db, look(), "find at least 1 in 10 of group 1", "find at least 60% of y = yes")
    broken = replace(_few_yes(), first=None, spots=(), trouble="ValueError: no such column")
    then = _run(db, broken)
    assert not then.evals.bars
    cannot = "the base could not be asked about them (ValueError: no such column)."
    assert set(dict(evals.lines(then.evals, then.look))["left out"]) == {
        f"The bar on y = yes: {_FEW}",
        f"The bar on y = yes where plan is year: {cannot}",
        f"The group {other.who('y')}: {cannot}",
        _KEPT,
    }
    assert len(_run(db, look()).evals.bars) == 2


def _rated(
    rows: int = 280,
    held: int = 140,
    target: str = "stars",
    labels_as: str = "classes",
    average: str | None = None,
) -> evals.Look:
    """One to three stars, read as labels or as a number."""
    train, holdout = (
        pd.DataFrame({"a": range(many), target: [1, 1, 1, 1, 2, 2, 3] * (many // 7)})
        for many in (rows, held)
    )
    return evals.Look(dataset_from_frames(train, holdout, target, labels_as=labels_as), average)


@pytest.mark.parametrize(
    ("changes", "metric", "found"),
    [
        ({}, None, True),
        ({"held": 210}, None, True),
        ({"rows": 287}, None, False),
        ({"target": "score"}, None, False),
        ({"labels_as": "numbers"}, None, False),
        ({"average": "weighted"}, None, False),
        ({}, "f1_macro", False),
    ],
    ids=[
        "the same command",
        "another holdout",
        "other training rows",
        "another column",
        "another task",
        "another average",
        "another metric",
    ],
)
def test_other_rows_or_another_column_get_their_own(
    db: Path, changes: dict[str, Any], metric: str | None, found: bool
) -> None:
    first, then = _rated(), _rated(**changes)
    same_rows = train_fingerprint(first.dataset) == train_fingerprint(then.dataset)
    assert same_rows is ("rows" not in changes)
    _run(db, first, "drop all bars")
    pause = _pause(then, "yes", db=db, metric=metric)
    assert pause.judge is not None
    assert pause.judge.evals.by == ("you" if found else "code")
    head = "as in your run of " if found else "worked out by code in "
    assert _heads(pause.output)[0].startswith(head)


_BY_CODE = "worked out by code in 1 s from 160 training rows"


@pytest.mark.parametrize(
    ("flags", "typed", "heads"),
    [
        ((), "yes", ["as in your run of Dec 31"]),
        (("--fresh",), "yes", [_BY_CODE]),
        (("--spec", "--source", "notes.md"), "yes", [_BY_CODE]),
        ((), "start over\nyes", ["as in your run of Dec 31", _BY_CODE]),
    ],
    ids=["neither", "fresh", "a source", "start over"],
)
def test_fresh_brings_no_old_evals(
    monkeypatch: pytest.MonkeyPatch,
    db: Path,
    flags: tuple[str, ...],
    typed: str,
    heads: list[str],
) -> None:
    folder = db.parent
    frame(200).to_csv(folder / "data.csv", index=False)
    (folder / "notes.md").write_text("We tried a forest.")
    monkeypatch.setattr(memory, "_now", lambda: datetime(2026, 12, 31, 12, 0).astimezone())
    _run(db, evals.Look(load_csv(folder / "data.csv", "y")), "drop all bars")
    settle, judges = cli_module._settle_evals, []

    def settled(*args: Any, **asked: Any) -> None:
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        judges.append(settle(*args, **asked))
        raise typer.Exit

    monkeypatch.setattr(cli_module, "_settle_evals", settled)
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    monkeypatch.setattr(evals, "look_at", evals.Look)
    monkeypatch.setattr(
        "iterate.llm.factory.build_client", lambda *args, **asked: SimpleNamespace(model="none")
    )
    monkeypatch.chdir(folder)
    command = ["run", "--data", "data.csv", "--target", "y", "--memory", "memory.db", *flags]
    result = CliRunner(env={"COLUMNS": "1000"}).invoke(cli_module.app, command, input=f"{typed}\n")
    assert result.exit_code == 0, result.output
    assert _heads(result.output) == heads
    [judge] = judges
    assert judge is not None
    assert (judge.evals == evals.by_code(judge.look)) is (heads[-1] == _BY_CODE)


def test_a_bar_on_a_group_of_long_names_holds() -> None:
    seen = _prices("a kitchen scale with a name of forty letters, no {}")
    asked = _after(seen, "group 1 must not get worse")
    [bar] = asked.bars
    assert bar.words == "product is not one of its 12 most common values"
    truth = seen.dataset.test_target
    judge = judged(asked, seen, tried(seen.dataset, truth, "mae").result)
    far_off = tried(seen.dataset, truth + 1000, "mae")
    evals.hold(judge, far_off)
    assert evals.STAMP in far_off.candidate.changes
