"""The end of a run, through `iterate run` itself: what the last lines say of a try that a bar
threw out, the same at every way a run can end, and that no model was told more on the way
than which bar was broken."""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import functools
import itertools
import json
import os
import signal
import sqlite3
import sys
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import nbformat
import numpy as np
import pytest
import typer

from iterate import cli as cli_module
from iterate.adapters.data.tabular import dataset_from_frames, load_csv
from iterate.adapters.research.papers import Paper
from iterate.core import codegen, evals, groups, interactive, profile, serving, weak_spots
from iterate.core import memory as memory_module
from iterate.core.orchestrator import RunResult
from iterate.deliver import cases
from iterate.targets.model import ModelTarget
from tests.unit import evals_fixtures as made
from tests.unit import test_cli_run as whole
from tests.unit.prompt_fixtures import keep_import_hooks
from tests.unit.test_cli_run import _Models, _on_a_terminal, _submits, _the_real_run, app, runner

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from iterate.schemas.experiment import Experiment, ExperimentResult

pytestmark = pytest.mark.unit

_METRIC = "f1 of yes"
_BAR = "group 2 must not get worse"
_FIND = "find at least 70% of y = yes"
_FEWER = "finds clearly fewer with y = no where plan is year than the base"
_WHY = "It is kept because it finds at least 70 of 100 with y = yes, which the base does not."
_THROWN_OUT = "thrown-out.ipynb"


# ─── the tries, and a run of them ────────────────────────────────────────────


@functools.cache
def _look() -> evals.Look:
    """What code sees of the table, held to the two groups the tests name: which ones the
    search finds moves with the version of scikit-learn."""
    look = made.look()
    year = groups.read('plan == "year"', look.dataset.train_features)
    assert look.first is not None
    measured = functools.partial(weak_spots.measure, look.dataset, look.first, year)
    spots = [measured(label, "plan is year") for label in ("yes", "no")]
    return dataclasses.replace(look, spots=tuple(filter(None, spots)))


@functools.cache
def _truth() -> tuple[np.ndarray, np.ndarray]:
    """The holdout's answers, and which of its rows are on a yearly plan."""
    held = _look().dataset
    year = held.test_features["plan"] == "year"
    return held.test_target.to_numpy(dtype=object), year.to_numpy()


@functools.cache
def _base() -> ExperimentResult:
    """A base that misses most of the "yes" on a yearly plan. Its answers are written down, for
    a fitted model's move with the version of scikit-learn too."""
    truth, year = _truth()
    said = truth
    for label, inside, elsewhere in (("yes", 49, 9), ("no", 28, 2)):
        said = made.moved(said, truth, label, lost=inside, where=year)
        said = made.moved(said, truth, label, lost=elsewhere, where=~year)
    result = made.tried(_look().dataset, said, _METRIC).result
    assert result is not None
    return result


@functools.cache
def _answers() -> dict[str, np.ndarray]:
    """What each try says of the holdout: the base's own answers, some of them changed, so
    that what a try wins and loses beside the base is known."""
    base = evals.answers_of(_base())
    assert base is not None
    truth, year = _truth()
    more = functools.partial(made.moved, truth=truth)
    return {
        "same": base,
        "better": more(base, label="yes", won=20),
        # The highest f1 of all, paid for in group 2.
        "bold": more(more(base, label="yes", won=45, where=year), label="no", lost=30, where=year),
        # A better f1 than the base's with clearly fewer "yes", under 70 of 100.
        "shy": more(more(base, label="yes", lost=14), label="no", won=30),
        "fewer": more(base, label="yes", lost=20),
        # Both find 70 of 100 "yes" at a lower f1 than the base's. "low" pays in group 2.
        "reach": more(more(base, label="yes", won=10), label="no", lost=40, where=~year),
        "low": more(more(base, label="yes", won=10), label="no", lost=40, where=year),
        # An f1 between the base's and that of those two.
        "between": more(base, label="yes", lost=3),
        # The base's f1 to the last digit, paid for in group 2.
        "tie": more(more(base, label="yes", won=31), label="no", lost=53, where=year),
    }


def _f1(name: str) -> float:
    said, (truth, _) = _answers()[name], _truth()
    both = ((said == "yes") & (truth == "yes")).sum()
    return float(2 * both / ((said == "yes").sum() + (truth == "yes").sum()))


def _files(folder: Path) -> tuple[Path, Path]:
    """The user's own two files, with a column for each try: its answers on the holdout, and
    one value in training, so that nobody learns from it."""
    train, held = made.frame(1200), made.frame(600, seed=1)
    # The rows were shuffled as they were read, and the answers stand in that order.
    rows = _look().dataset.test_features.index - len(train)
    for name, said in _answers().items():
        train[name], held.loc[rows, name] = "no", said
    paths = folder / "fit.csv", folder / "held.csv"
    train.to_csv(paths[0], index=False)
    held.to_csv(paths[1], index=False)
    return paths


def _looked_at_once(patched: pytest.MonkeyPatch) -> None:
    """The look is most of what a short run costs. A column with one value in training changes
    nothing it finds."""
    seen = _look()

    def look(dataset: Any, average: str | None = None) -> evals.Look:
        return dataclasses.replace(seen, dataset=dataset, average=average)

    patched.setattr(evals, "look_at", look)


class _Exited(SystemExit):
    pass


class _Person:
    """Someone at the terminal: what they type at the pause, the keys they press inside a try,
    and the question they ask after each one."""

    def __init__(self, *typed: str, asks: str = "") -> None:
        self.typed = [*typed]
        self._asks = asks
        self._chats: list[interactive.RunController] = []
        self._handlers: dict[int, Callable[..., None]] = {}

    def sit_down(self, patched: pytest.MonkeyPatch) -> None:
        def owns() -> bool:
            # The runner puts its own stdout in place once the command has started.
            patched.setattr(sys.stdout, "isatty", lambda: True)
            return True

        chat = interactive.RunController
        patched.setattr(interactive, "RunController", lambda: self._opened(chat()))
        patched.setattr(typer, "prompt", lambda *args, **kwargs: self.typed.pop(0))
        patched.setattr(cli_module, "_offer_setup_on_a_first_run", lambda: None)
        _on_a_terminal(patched)
        patched.setattr(cli_module, "_stdin_owns_tty", owns)
        patched.setattr(signal, "signal", self._handlers.__setitem__)

    def _opened(self, chat: interactive.RunController) -> interactive.RunController:
        def ask(event: str, _: dict[str, object]) -> None:
            if event == "score" and self._asks:
                chat.submit_line(self._asks)

        chat.on_event = ask
        self._chats.append(chat)
        return chat

    def stop(self) -> None:
        self._chats[0].submit_line("stop")

    def ctrl_c(self) -> None:
        self._handlers[signal.SIGINT](signal.SIGINT, None)

    def ctrl_c_twice(self) -> None:
        with contextlib.suppress(KeyboardInterrupt):
            self.ctrl_c()
        self.ctrl_c()


class _Ran(NamedTuple):
    exit_code: int
    output: str
    folder: Path
    # What each file of the folder held when the process ended.
    files: dict[str, str]
    asked: list[tuple[str, str]]

    @property
    def last(self) -> list[str]:
        """The lines a run ends on, but for the price of serving the winner."""
        lines = _under("operating: ", self.output)
        return [line for line in lines if not line.startswith("serving: ")]


def _under(head: str, output: str) -> list[str]:
    lines = output.splitlines()
    at = next((i for i, line in enumerate(lines) if line.startswith(head)), len(lines))
    return [line for line in lines[at + 1 :] if line.strip()]


def _play(
    folder: Path,
    *tries: str | list[Any],
    person: _Person | None = None,
    flags: Sequence[str] = (),
    models: type[_Models] = _Models,
    base: ExperimentResult | None = None,
) -> _Ran:
    """`iterate run` on the two files. A try is one of ``_answers``, or the cells it runs. With
    nobody at the terminal it runs as in a script."""
    left: dict[str, str] = {}

    def files() -> dict[str, str]:
        (run,) = (folder / "runs").iterdir()
        return {file.name: file.read_text() for file in run.iterdir() if file.is_file()}

    def exit_now(code: int) -> None:
        left.update(files())
        raise _Exited(code)

    folder.mkdir(parents=True)
    roles = models(*([_submits(t)] if isinstance(t, str) else t for t in tries))
    flags = ("--max-iterations", str(len(tries)), "--notebooks", "best", *flags)
    base = base or _base()
    with pytest.MonkeyPatch.context() as patched:
        _looked_at_once(patched)
        patched.setattr(ModelTarget, "baseline", lambda self: base.model_copy(deep=True))
        patched.setattr(whole, "_spam_files", _files)
        patched.setattr(os, "_exit", exit_now)
        if person is not None:
            person.sit_down(patched)
        result, run = _the_real_run(folder, patched, roles, *flags)
    assert person is None or not person.typed, result.output
    return _Ran(result.exit_code, result.output, run, left or files(), roles.asked)


def _on_the_same_memory(folder: Path) -> tuple[str, str]:
    return "--memory", str(folder / "m.db")


def _won(number: int, name: str) -> list[str]:
    """The lines on the winner. One with a lower f1 than the base's won by the user's number."""
    more = _f1(name) - _f1("same")
    best = f"best: try {number} (f1 of yes = {_f1(name):.4f}, {more:+.4f} vs baseline)"
    return [best] if more > 0 else [best, _WHY]


def _cells(notebook: str) -> list[str]:
    """The code of a try's notebook, after the cell that loads the data."""
    cells = nbformat.reads(notebook, as_version=4).cells
    return [cell.source for cell in cells if cell.cell_type == "code"][1:]


def _holds_the_winner(ran: _Ran, number: int | None, name: str) -> None:
    """The files of the winner are the ones of the try the screen names, or there are none."""
    if number is None:
        assert not {"best.json", "best.ipynb"} & {*ran.files}
        return
    saved = json.loads(ran.files["best.json"])
    assert (saved["description"], saved["metric"]) == (f"try {number}", _METRIC)
    assert saved["score"] == pytest.approx(_f1(name))
    assert _cells(ran.files["best.ipynb"]) == [_submits(name)]


def _run_all(notebook: Path) -> dict[str, Any]:
    """The names the notebook leaves behind when it is run where it was saved."""
    cells = nbformat.read(notebook, as_version=4).cells
    names: dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as patched, contextlib.chdir(notebook.parent):
        keep_import_hooks(patched)
        exec("\n".join(cell.source for cell in cells if cell.cell_type == "code"), names)
    return names


def _rows(text: str, *names: str) -> list[tuple[str, ...]]:
    return [tuple(row[name] for name in names) for row in csv.DictReader(text.splitlines())]


# ─── the last lines ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tries", "typed", "kept", "out", "said", "drop"),
    [
        # Nothing typed: the bar is the one that code put on the rare label.
        (
            ["same", "shy"],
            [],
            None,
            2,
            "no try was kept. Try 2 beat the base on f1 of yes ({shy:.4f}) and broke a bar: it"
            " finds clearly fewer with y = yes than the base.",
            "drop the bar on y = yes",
        ),
        (
            ["bold", "better"],
            [_BAR],
            2,
            1,
            f"Try 1 scored higher ({{bold:.4f}}) and broke a bar: it {_FEWER}.",
            "drop the bar on group 2",
        ),
        (
            ["shy", "bold", "fewer"],
            [_BAR],
            None,
            2,
            "no try was kept. 2 tries beat the base on f1 of yes and broke a bar. The highest,"
            f" try 2 ({{bold:.4f}}), {_FEWER}.",
            "drop the bar on group 2",
        ),
        (
            ["bold"],
            [_BAR, "y = no must not get worse"],
            None,
            1,
            "no try was kept. Try 1 beat the base on f1 of yes ({bold:.4f}) and broke a bar: it"
            f" {_FEWER} and finds clearly fewer with y = no than the base.",
            "drop the bar on group 2, then drop the bar on y = no",
        ),
        (
            ["shy", "reach"],
            [_FIND],
            2,
            1,
            "Try 1 scored higher ({shy:.4f}) and broke a bar: it finds under 70 of 100 with"
            " y = yes.",
            "drop the bar on y = yes",
        ),
        (
            ["low"],
            [_FIND, _BAR],
            None,
            1,
            "no try was kept. Try 1 finds at least 70 of 100 with y = yes, and broke another bar:"
            f" it {_FEWER}.",
            "drop the bar on group 2",
        ),
    ],
    ids=[
        *("no try kept", "another winner", "the highest of two", "two bars"),
        *("a number of yours", "a bar beside your number"),
    ],
)
def test_the_last_line_names_what_was_thrown_out(
    tmp_path: Path,
    tries: list[str],
    typed: list[str],
    kept: int | None,
    out: int,
    said: str,
    drop: str,
) -> None:
    """What the line says to type is typed at the pause of a second run of the same tries."""
    ran = _play(tmp_path / "run", *tries, person=_Person(*typed, "yes"))

    said = said.format(**{name: _f1(name) for name in tries})
    where = f"Its notebook: {ran.folder / _THROWN_OUT}. To let it win, at your next run type: "
    assert ran.last == [*(_won(kept, tries[kept - 1]) if kept else []), f"{said} {where}{drop}"]
    _run_all(ran.folder / _THROWN_OUT)
    submitted = (ran.folder / "predictions.csv").read_text().split()
    assert submitted == [*_answers()[tries[out - 1]]]
    _holds_the_winner(ran, kept, tries[kept - 1] if kept else "")

    again = _play(
        tmp_path / "again",
        *tries,
        person=_Person(*drop.split(", then "), "yes"),
        flags=_on_the_same_memory(tmp_path / "run"),
    )

    assert again.last == _won(out, tries[out - 1])
    _holds_the_winner(again, out, tries[out - 1])
    assert _THROWN_OUT not in again.files


def test_a_thrown_out_try_below_the_winner_is_not_named(tmp_path: Path) -> None:
    ran = _play(tmp_path / "run", "shy", "better")

    marks = [("base", ""), ("1", "thrown out"), ("2", "best")]
    assert _rows(ran.files["leaderboard.csv"], "iter", "mark") == marks
    assert ran.last == _won(2, "better")
    assert _THROWN_OUT not in ran.files


def test_a_run_that_saves_no_notebook_names_none(tmp_path: Path) -> None:
    person = _Person(_BAR, "yes")

    ran = _play(tmp_path / "run", "bold", person=person, flags=("--notebooks", "none"))

    assert ran.last == [
        f"no try was kept. Try 1 beat the base on f1 of yes ({_f1('bold'):.4f}) and broke a bar:"
        f" it {_FEWER}. To let it win, at your next run type: drop the bar on group 2"
    ]
    assert not [name for name in ran.files if name.endswith(".ipynb")]


def test_a_leak_is_told_with_no_way_to_let_it_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The try broke a bar too, and with the bar gone it would still be a leak."""
    says = {"leak": True, "mirage": False, "reason": "it reads y"}
    monkeypatch.setitem(_Models._SAYS, "review_experiment", says)

    ran = _play(tmp_path / "run", "same", "bold", person=_Person(_BAR, "yes"))

    assert ran.last == [
        f"no try was kept. Try 2 scored higher than the base ({_f1('bold'):.4f}) and the Critic"
        " found a leak in it."
    ]
    assert _THROWN_OUT not in ran.files
    mark = "thrown out, not kept: the Critic found a leak"
    assert _rows(ran.files["leaderboard.csv"], "mark")[2] == (mark,)


# ─── the last lines of a run made by hand ────────────────────────────────────


_LEAK = {"critic_rejected": "leak: it reads y"}


def _judge(*typed: str) -> evals.Judge:
    """What code writes for the table and what is typed at the pause, the base's answers
    taken."""
    look = _look()
    settled = evals.by_code(look)
    for line in typed:
        changed = evals.read_reply(line, settled, look)
        assert isinstance(changed, evals.Evals), changed
        settled = changed
    return made.judged(settled, look, _base())


def _tried(judge: evals.Judge, name: str, number: int = 1, **changes: Any) -> Experiment:
    """A finished try, held to the bars as the loop does it."""
    said = _answers()[name]
    tried = made.tried(judge.dataset, said, _METRIC, iteration=number, title=name, **changes)
    judge.stamp(tried)
    return tried


def _ends_on(
    monkeypatch: pytest.MonkeyPatch,
    judge: evals.Judge | None,
    *tries: Experiment,
    base: ExperimentResult | None = None,
    best: Experiment | None = None,
    budget: float | None = None,
    notebook: Path | None = None,
    columns: int = 1000,
) -> list[str]:
    """The last lines of a run that ended with these tries."""
    monkeypatch.setenv("COLUMNS", str(columns))
    base = base or _base()
    assert base.metrics is not None
    result = RunResult(base, history=[*tries], best=best, stopped_because="max_iterations")
    wall = None
    if budget is not None:
        wall = serving.Wall(requests_per_hour=1000, prices=serving.load_prices(), budget=budget)
    with cli_module.console.capture() as shown:
        cli_module._render_summary(
            result, base.metrics.primary, judge=judge, thrown_out=notebook, wall=wall
        )
    return _under("stopped: ", shown.get())


def _best(name: str) -> str:
    return f"best: {name} (f1 of yes = {_f1(name):.4f}, {_f1(name) - _f1('same'):+.4f} vs baseline)"


@pytest.mark.parametrize(
    ("name", "why"),
    [("reach", [_WHY]), ("better", [])],
    ids=["a lower score", "a higher score too"],
)
def test_a_try_kept_for_your_number_says_so(
    monkeypatch: pytest.MonkeyPatch, name: str, why: list[str]
) -> None:
    judge = _judge(_FIND)
    kept = _tried(judge, name)
    assert evals.REACHED in kept.candidate.changes

    assert _ends_on(monkeypatch, judge, kept, best=kept) == [_best(name), *why]


def test_a_number_that_no_try_reaches_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = _judge(_FIND)
    tries = _tried(judge, "same"), _tried(judge, "fewer", 2)

    assert _ends_on(monkeypatch, judge, *tries) == [
        "no try was kept: none finds at least 70 of 100 with y = yes, and neither does the base."
    ]


def test_a_run_with_no_finished_try_blames_no_number(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _ends_on(monkeypatch, _judge(_FIND)) == ["no candidate beat the baseline."]


_BESIDE = pytest.mark.parametrize("winner", [False, True], ids=["no try kept", "another winner"])


@_BESIDE
def test_a_narrow_screen_breaks_neither_the_path_nor_the_words_to_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, winner: bool
) -> None:
    judge, notebook = _judge(_BAR), tmp_path / _THROWN_OUT
    tries = [_tried(judge, "bold"), _tried(judge, "better", 2)][: 1 + winner]

    said = _ends_on(
        monkeypatch,
        judge,
        *tries,
        best=tries[1] if winner else None,
        notebook=notebook,
        columns=60,
    )

    assert said[-1].endswith(
        f" and broke a bar: it {_FEWER}. Its notebook: {notebook}. To let it win, at your next"
        " run type: drop the bar on group 2"
    )


_FOR_THE_MONEY = (
    "no candidate within the serving budget beat the baseline; the ones that beat it could not be"
    " served for the money."
)


def test_a_price_over_the_budget_keeps_its_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """The try broke a bar too, and with the bar gone it would still cost too much."""
    judge = _judge(_BAR)
    bold = _tried(judge, "bold", over_budget=36.79)
    assert evals.STAMP in bold.candidate.changes

    assert _ends_on(monkeypatch, judge, bold, budget=20.0) == [_FOR_THE_MONEY]


@pytest.mark.parametrize("judged", [True, False], ids=["the base", "the baseline"])
def test_a_leak_is_told_with_and_without_a_judge(
    monkeypatch: pytest.MonkeyPatch, judged: bool
) -> None:
    judge = _judge()
    leaks = [_tried(judge, name, i, **_LEAK) for i, name in enumerate(("better", "bold"), 1)]

    start = "the base" if judged else "the baseline"
    assert _ends_on(monkeypatch, judge if judged else None, *leaks) == [
        f"no try was kept. Try 2 scored higher than {start} ({_f1('bold'):.4f}) and the Critic"
        " found a leak in it."
    ]


@pytest.mark.parametrize(
    ("typed", "name", "stopped_by", "winner"),
    [
        ([_BAR], "tie", {}, None),
        ([_FIND, _BAR], "low", {}, "better"),
        ([], "between", _LEAK, None),
        ([], "bold", _LEAK, "better"),
    ],
    ids=[
        *("a tie with the base", "your number, under the winner"),
        *("a leak under the base", "a leak beside a winner"),
    ],
)
def test_nothing_is_said_of_a_try_that_would_not_have_won(
    monkeypatch: pytest.MonkeyPatch,
    typed: list[str],
    name: str,
    stopped_by: dict[str, Any],
    winner: str | None,
) -> None:
    judge = _judge(*typed)
    tries = [_tried(judge, name, **stopped_by)]
    assert {evals.STAMP, "critic_rejected"} & {*tries[0].candidate.changes}
    if winner is not None:
        tries.append(_tried(judge, winner, 2))

    said = _ends_on(monkeypatch, judge, *tries, best=tries[1] if winner else None)

    assert said == [_best(winner) if winner else "no candidate beat the baseline."]


def test_a_price_is_not_blamed_for_a_broken_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    """One try beat the base and costs too much. Another beat it within the budget, and a bar
    threw it out."""
    judge = _judge(_BAR)
    tries = _tried(judge, "better", over_budget=36.79), _tried(judge, "bold", 2)

    said = _ends_on(monkeypatch, judge, *tries, budget=20.0)

    assert said[0].startswith("no try was kept. Try 2 beat the base on f1 of yes")
    assert _FOR_THE_MONEY not in said


@pytest.mark.parametrize(
    "stopped_by",
    [_LEAK, {"over_budget": 36.79}],
    ids=["a leak", "a price"],
)
def test_a_try_that_reached_your_number_is_not_denied(
    monkeypatch: pytest.MonkeyPatch, stopped_by: dict[str, Any]
) -> None:
    """It finds what the user asked for, and something else than a bar kept it from winning."""
    judge = _judge(_FIND)
    reach = _tried(judge, "reach", **stopped_by)
    assert evals.REACHED in reach.candidate.changes

    said = " ".join(_ends_on(monkeypatch, judge, reach, budget=20.0))

    assert "none finds at least 70 of 100" not in said


def test_only_the_tries_that_beat_the_base_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Try 1 finds what the user asked for at a lower f1 than the base's. Both broke a bar."""
    judge = _judge(_FIND, _BAR)
    tries = _tried(judge, "low"), _tried(judge, "bold", 2)
    assert _f1("low") < _f1("same") < _f1("bold")

    (said,) = _ends_on(monkeypatch, judge, *tries)

    assert "2 tries beat the base" not in said
    assert f"ry 2 beat the base on f1 of yes ({_f1('bold'):.4f}) and broke a bar" in said


def test_a_try_that_would_not_win_gets_no_advice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Try 1 scored higher than the winner and lower than the base, so with its bar gone the
    base stays the best."""
    judge = _judge(_FIND)
    between, reach = _tried(judge, "between"), _tried(judge, "reach", 2)
    assert _f1("reach") < _f1("between") < _f1("same")

    said = " ".join(_ends_on(monkeypatch, judge, between, reach, best=reach))

    assert _WHY in said
    assert "To let it win" not in said


@functools.cache
def _number() -> tuple[Any, ExperimentResult]:
    """A table whose y is a number, and the base on it."""
    sides = [made.frame(rows, seed=seed).drop(columns="y") for rows, seed in ((400, 0), (200, 1))]
    rng = np.random.default_rng(0)
    for side in sides:
        side["y"] = 100 + 10 * side["x"] + rng.normal(0, 5, len(side))
    dataset = dataset_from_frames(*sides, "y")
    return dataset, made.base(dataset, "mae")


def _ends_on_a_number(
    monkeypatch: pytest.MonkeyPatch, *, winner: bool
) -> tuple[evals.Judge, float, str]:
    """The last line of a run scored by mae, where the lowest wins, and how far off its try 2
    is. Tries 1 and 2 are closer than the base over all rows and clearly further off on a
    yearly plan, where the user put a bar."""
    dataset, base = _number()
    group = evals.Group('plan == "year"', "", "plan is year")
    bar = evals.Bar("", group.rule, by="you", words=group.words)
    judge = made.judged(evals.Evals("mae", (bar,), (group,)), evals.Look(dataset), base)
    truth, started = dataset.test_target.to_numpy(dtype=float), evals.answers_of(base)
    assert started is not None
    year = (dataset.test_features["plan"] == "year").to_numpy()
    tries, off = [], []
    for number, (there, elsewhere) in enumerate(((1.3, 0.2), (1.3, 0.1), (0.9, 0.9)), 1):
        wrong = (started.astype(float) - truth) * np.where(year, there, elsewhere)
        off.append(float(np.abs(wrong).mean()))
        tries.append(made.tried(dataset, truth + wrong, "mae", iteration=number))
        judge.stamp(tries[-1])
    assert [evals.STAMP in t.candidate.changes for t in tries] == [True, True, False]
    kept = tries.pop()
    said = _ends_on(monkeypatch, judge, *tries, base=base, best=kept if winner else None)
    return judge, off[1], said[-1]


@_BESIDE
def test_on_a_number_the_closest_try_is_named(
    monkeypatch: pytest.MonkeyPatch, winner: bool
) -> None:
    judge, off, said = _ends_on_a_number(monkeypatch, winner=winner)

    assert f" try 2 ({off:.4f}), is clearly further off on the rows where plan is year " in said
    typed = evals.read_reply(said.rpartition("type: ")[2], judge.evals, judge.look)
    assert isinstance(typed, evals.Evals)
    assert not typed.bars


@_BESIDE
def test_on_a_number_the_lowest_is_not_called_the_highest(
    monkeypatch: pytest.MonkeyPatch, winner: bool
) -> None:
    *_, said = _ends_on_a_number(monkeypatch, winner=winner)

    assert "high" not in said


# ─── what to type so that a win is none ──────────────────────────────────────


def test_the_line_that_stops_a_win_stops_it(tmp_path: Path) -> None:
    """The try wins by what code writes. The line under the table is typed at the next pause,
    and throws the same try out."""
    ran = _play(tmp_path / "run", "bold")

    assert ran.last == _won(1, "bold")
    yes, _, no, group = _counted("bold")
    lost = no.right[0] - no.right[1]
    assert lost == group.right[0] - group.right[1]
    lines = ran.output.splitlines()
    better = f"Better: {yes.right[1] - yes.right[0]} more of the {yes.records} with y = yes."
    worse = f"Worse: {lost} fewer of the {no.records} with y = no. All of them are in group 2."
    stop = f"Not fine with you? At your next run, type: {_BAR}"
    at = lines.index(better)
    assert lines[at + 1 : at + 3] == [worse, stop]

    person = _Person(stop.rpartition("type: ")[2], "yes")
    memory = _on_the_same_memory(tmp_path / "run")
    again = _play(tmp_path / "again", "bold", person=person, flags=memory)

    beat = f"no try was kept. Try 1 beat the base on f1 of yes ({_f1('bold'):.4f}) and broke a bar:"
    assert again.last[0].startswith(f"{beat} it {_FEWER}.")


_NO = weak_spots.Paid("no", 418, 388, 358, -5.0)
_YES = weak_spots.Paid("yes", 182, 124, 104, -4.0)


@pytest.mark.parametrize(
    ("typed", "paid", "line"),
    [
        ([], [dataclasses.replace(_NO, number=2)], "group 2 must not get worse"),
        ([], [_NO], "y = no must not get worse"),
        (
            ["drop all bars"],
            [_NO, dataclasses.replace(_YES, after=90)],
            "y = yes must not get worse",
        ),
        (["drop all bars"], [_YES, _NO], "y = no must not get worse"),
        ([_BAR], [dataclasses.replace(_NO, number=2)], None),
        ([], [dataclasses.replace(_NO, after=410, clear=4.0)], None),
        ([], [dataclasses.replace(_NO, clear=-1.0)], None),
    ],
    ids=[
        *("a group", "a label", "the label that lost most", "whichever comes first"),
        *("a bar is on it", "nothing lost", "lost by luck"),
    ],
)
def test_the_line_that_stops_a_win_names_what_paid(
    typed: list[str], paid: list[weak_spots.Paid], line: str | None
) -> None:
    judge = _judge(*typed)

    assert judge.to_stop(paid) == line
    if line is not None:
        settled = evals.read_reply(line, judge.evals, judge.look)
        assert isinstance(settled, evals.Evals)
        assert len(settled.bars) == len(judge.evals.bars) + 1


def test_a_group_the_base_finds_nobody_in_asks_for_a_number() -> None:
    """A bar that holds a try to the base there could never break, so one is refused."""
    judge = _judge()
    spots = tuple(dataclasses.replace(spot, here=0.98) for spot in judge.look.spots)
    judge.look = dataclasses.replace(judge.look, spots=spots)

    line = judge.to_stop([dataclasses.replace(_YES, number=1)])

    assert line == "find at least 1 in 10 of group 1"
    settled = evals.read_reply(line, judge.evals, judge.look)
    assert isinstance(settled, evals.Evals)
    assert [bar.floor for bar in settled.bars] == [None, 0.1]


# ─── every way a run ends ────────────────────────────────────────────────────


class _Row(NamedTuple):
    label: str
    group: str
    where: str
    records: int
    # The rows of it the base and each try got right.
    right: tuple[int, ...]
    bar: str


def _counted(*tries: str) -> list[_Row]:
    """The table of groups with a bar on group 2, counted from the answers."""
    truth, year = _truth()
    out = []
    for label, group in (("yes", ""), ("yes", "1"), ("no", ""), ("no", "2")):
        rows = (truth == label) & (year if group else True)
        right = [int((rows & (_answers()[name] == truth)).sum()) for name in ("same", *tries)]
        bar = "yes" if (label, group) in {("yes", ""), ("no", "2")} else ""
        where = "plan is year" if group else ""
        out.append(_Row(label, group, where, int(rows.sum()), tuple(right), bar))
    return out


@pytest.mark.parametrize(
    ("press", "stopped"),
    [
        (None, "max_iterations"),
        (_Person.stop, "stopped-by-user"),
        (_Person.ctrl_c, "interrupted"),
        (_Person.ctrl_c_twice, "stopped-by-user"),
    ],
    ids=["the last try", "a typed stop", "Ctrl-C", "Ctrl-C twice"],
)
def test_every_end_of_a_run_says_the_same(
    tmp_path: Path, press: Callable[[_Person], None] | None, stopped: str
) -> None:
    """Ended after its second try, or stopped inside a third."""
    person = _Person(_BAR, "yes")
    third = [] if press is None else [[functools.partial(press, person)]]

    ran = _play(tmp_path / "run", "bold", "better", *third, person=person)

    rows, shown = _counted("bold", "better"), []
    for row in rows:
        name = f"{row.group} {row.where}" if row.group else f"y = {row.label}"
        base, first, best = row.right
        bar = " (bar)" if row.bar else ""
        shown.append(f"{name}{bar} {row.records} {base} {first} {best} {best - base:+}")
    more = rows[0].right[2] - rows[0].right[0]
    paid = f"Better: {more} more of the {rows[0].records} with y = yes. Nothing got clearly worse."
    lines = [" ".join(line.split()) for line in ran.output.splitlines()]
    at = lines.index("rows each try got right rows base try 1 try 2, best vs base")
    assert lines[at + 2 : at + 8] == [*shown, "", paid]

    by_hand = stopped == "stopped-by-user"
    assert f"stopped: {stopped}" in lines
    assert [line for line in ran.last if not line.startswith(">> stopped")] == [
        *_won(2, "better"),
        f"Try 1 scored higher ({_f1('bold'):.4f}) and broke a bar: it {_FEWER}. Its notebook:"
        f" {ran.folder / _THROWN_OUT}. To let it win, at your next run type: drop the bar on"
        " group 2",
        *["stopped before best.json was written; the winner is in best.ipynb"][:by_hand],
    ]

    bars = json.loads(ran.files["evals.json"])["bars"]
    assert [(bar["label"], bar["by"]) for bar in bars] == [("yes", "code"), ("no", "you")]
    base, bold, _ = rows[3].right
    why = f"finds {bold} of the {rows[3].records} with y = no where plan is year, the base {base}"
    assert _rows(ran.files["leaderboard.csv"], "iter", "mark", "error") == [
        ("base", "", ""),
        ("1", "thrown out", why),
        ("2", "best", ""),
    ]
    assert list(csv.reader(ran.files["leaderboard_by_group.csv"].splitlines())) == [
        ["iter", "label", "group", "where", "records", "right", "bar"],
        *(
            [name, row.label, row.group, row.where, str(row.records), str(row.right[i]), row.bar]
            for i, name in enumerate(("base", "1", "2"))
            for row in rows
        ),
    ]
    assert _cells(ran.files[_THROWN_OUT]) == [_submits("bold")]
    assert _cells(ran.files["best.ipynb"]) == [_submits("better")]
    assert ("best.json" in ran.files) == (not by_hand)
    with contextlib.closing(sqlite3.connect(tmp_path / "run" / "m.db")) as db:
        assert db.execute("SELECT stopped_because FROM runs").fetchall() == [(stopped,)]


_FULL = OSError(28, "No space left on device")
_BROKEN = RuntimeError("a broken step")


@pytest.mark.parametrize("press", [None, _Person.stop], ids=["the last try", "a typed stop"])
@pytest.mark.parametrize(
    ("home", "step", "error", "costs", "said"),
    [
        (
            cli_module,
            "_save_thrown_out",
            _FULL,
            _THROWN_OUT,
            f"{_THROWN_OUT} was not written: {_FULL}",
        ),
        (
            evals.Judge,
            "to_stop",
            _BROKEN,
            "leaderboard_by_group.csv",
            f"how each try did on the groups could not be worked out: {_BROKEN}",
        ),
        (cli_module, "_save_thrown_out", _BROKEN, _THROWN_OUT, None),
        (cases, "render", _BROKEN, None, None),
        (evals.Evals, "write", _BROKEN, "evals.json", None),
    ],
    ids=[
        *("a full disk", "the groups counted", "the notebook saved", "the groups drawn"),
        "the evals written",
    ],
)
def test_a_step_that_fails_at_the_end_costs_nothing_else(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    home: Any,
    step: str,
    error: Exception,
    costs: str | None,
    said: str | None,
    press: Callable[[_Person], None] | None,
) -> None:
    """The finished run keeps its table, its last lines and its other files, and one line says
    what broke. Where ``said`` is None any line with the error will do."""

    def broken(*_: Any, **__: Any) -> Any:
        raise error

    monkeypatch.setattr(home, step, broken)
    person = _Person(_BAR, "yes")
    third = [] if press is None else [[functools.partial(press, person)]]

    ran = _play(tmp_path / "run", "bold", "better", *third, person=person)

    lines = [" ".join(line.split()) for line in ran.output.splitlines()]
    assert [line for line in lines if line.startswith("2 try 2 ← best ")]
    told = [line for line in lines if str(error) in line]
    assert len(told) == 1
    assert said is None or told == [said]
    assert ran.last[0] == _won(2, "better")[0]
    named = f"Try 1 scored higher ({_f1('bold'):.4f}) and broke a bar: it {_FEWER}."
    assert ran.last[1].startswith(named)
    assert ("Its notebook: " in ran.last[1]) == (costs != _THROWN_OUT)
    if error is _FULL:
        assert ran.exit_code == (1 if press is None else 0)
    boards = {"leaderboard.csv", "leaderboard_by_label.csv", "leaderboard_by_group.csv"}
    files = boards | {"evals.json", "best.ipynb", _THROWN_OUT, *["best.json"][: press is None]}
    assert files - {costs} <= {*ran.files}


def _no_words(judge: evals.Judge, experiment_id: str) -> str:
    raise _BROKEN


def test_last_lines_that_cannot_be_made_cost_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evals.Judge, "to_drop", _no_words)

    ran = _play(tmp_path / "run", "bold", "better", person=_Person(_BAR, "yes"))

    assert (ran.exit_code, ran.last[0]) == (0, _won(2, "better")[0])
    tables = {"leaderboard.csv", "leaderboard_by_group.csv"}
    assert tables | {"evals.json", "best.json", "best.ipynb", _THROWN_OUT} <= {*ran.files}


def test_last_lines_that_cannot_be_made_say_so_and_nothing_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The try beat the base, whatever broke while the line on it was made."""
    judge = _judge(_BAR)
    bold = _tried(judge, "bold")
    monkeypatch.setattr(evals.Judge, "to_drop", _no_words)

    said = _ends_on(monkeypatch, judge, bold)

    assert "no candidate beat the baseline." not in said
    assert [line for line in said if str(_BROKEN) in line]


# ─── a run that starts from an earlier winner ────────────────────────────────


def _from_the_list(folder: Path, model: str, *flags: str, person: _Person | None = None) -> str:
    """`iterate run --spec` for one try, on the one table in this folder."""
    from iterate.config import get_settings
    from iterate.llm import factory

    with pytest.MonkeyPatch.context() as patched:
        _looked_at_once(patched)
        for build in ("build_client", "build_target_client"):
            patched.setattr(factory, build, lambda *args, **kwargs: _Models(model))
        if person is not None:
            person.sit_down(patched)
        patched.chdir(folder)
        get_settings.cache_clear()
        try:
            result = runner.invoke(
                app,
                [
                    *("run", "--data", "d.csv", "--target", "y", "--spec", "--no-research"),
                    *("--max-iterations", "1", *flags),
                ],
            )
        finally:
            get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert person is None or not person.typed, result.output
    return result.output


_EAGER = "sklearn.neighbors.NearestCentroid"


def test_a_thrown_out_try_from_the_fixed_list_has_its_notebook_too(tmp_path: Path) -> None:
    """It finds more "yes" than the base and clearly fewer "no". Its notebook fits it again."""
    made.frame(900).to_csv(tmp_path / "d.csv", index=False)
    person = _Person("y = no must not get worse", "yes")

    ran = _from_the_list(tmp_path, _EAGER, "--metric", "recall of yes", person=person)

    (notebook,) = (tmp_path / ".iterate" / "runs").glob(f"*/{_THROWN_OUT}")
    again = _run_all(notebook)["result"].metrics.values
    assert (
        f"no try was kept. Try 1 beat the base on recall of yes ({again['recall of yes']:.4f}) and"
        " broke a bar: it finds clearly fewer with y = no than the base. Its notebook:"
        f" {notebook.relative_to(tmp_path)}. To let it win, at your next run type: drop the bar on"
        " y = no"
    ) in ran.splitlines()


def test_the_start_under_your_line_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first run leaves a winner that finds more "yes" than the first model and fewer "no".
    The second starts from it, with a line typed on each of the two."""
    made.frame(900).to_csv(tmp_path / "d.csv", index=False)
    caplog.set_level("INFO")
    starts, begin = [], evals.begin

    def begins(judge: evals.Judge | None, baseline: ExperimentResult, *rest: Any) -> None:
        starts.append(evals.answers_of(baseline))
        begin(judge, baseline, *rest)

    monkeypatch.setattr(evals, "begin", begins)

    ran = _from_the_list(tmp_path, _EAGER, "--metric", "recall of yes")

    assert f"best: try {_EAGER} (recall of yes = " in ran
    assert not [line for line in caplog.messages if line.startswith("evals: your bar")]
    caplog.clear()

    typed = ("y = yes must not get worse", "y = no must not get worse", "yes")
    ran = _from_the_list(tmp_path, "sklearn.svm.SVC", person=_Person(*typed))

    assert f"baseline from memory: try {_EAGER} " in ran
    truth = load_csv(tmp_path / "d.csv", "y").test_target.to_numpy()
    first, start = [{x: int((s[truth == x] == x).sum()) for x in ("yes", "no")} for s in starts]
    assert start["yes"] > first["yes"]
    assert start["no"] < first["no"]
    line = (
        f"evals: your bar on y = no: the start gets {start['no']} of the {(truth == 'no').sum()}"
        f" there, the first model {first['no']}. A try has to get near {first['no']} to win."
    )
    said = caplog.messages
    assert [x for x in said if x.startswith("evals: your bar")] == [line]
    tried = next(i for i, x in enumerate(said) if x.startswith("orchestrator: iteration 1 "))
    assert said.index(line) < tried


# ─── what the models were told ───────────────────────────────────────────────

# In the place of the kept answers that are wrong, of the words on the groups, and of the study.
_ANSWER, _WORDS, _STUDY = "7373737373", "8484848484", "9595959595"


class _Roles(_Models):
    """The models of a run with research on."""

    _SAYS: ClassVar[dict[str, dict[str, Any]]] = {
        **_Models._SAYS,
        "suggest_techniques": {"suggestions": []},
    }


class _Papers:
    name = "fake"

    def __init__(self, cache_dir: Any = None) -> None:
        pass

    def search(self, query: str, *, limit: int = 5) -> list[Paper]:
        return [Paper(title="Who says yes", identifier="10.1/yes", abstract="Some do.")]


def _planted(result: ExperimentResult) -> ExperimentResult:
    """The wrong answers alone, so that every try is judged as it was."""
    truth, _ = _truth()
    kept = zip(json.loads(result.artifacts[codegen.ANSWERS_JSON]), truth, strict=True)
    said = json.dumps([answer if answer == true else _ANSWER for answer, true in kept])
    return result.model_copy(update={"artifacts": {**result.artifacts, codegen.ANSWERS_JSON: said}})


def _two_runs(folder: Path, *, judged: bool) -> list[_Ran]:
    """Two runs on one memory, the second told of the first, with a question typed after every
    try. The first try wins and the second breaks the bar on group 2. Without a judge it is a
    run of the day before the evals, given the main score they settle on."""
    ids = itertools.count(1)
    base, by_code, scored = _base(), evals.by_code, codegen.score_predictions

    def written(look: evals.Look, metric: str | None = None) -> evals.Evals:
        settled = by_code(look, metric)
        watched = [
            dataclasses.replace(group, words=f"{_WORDS} {number}")
            for number, group in enumerate(settled.groups, 1)
        ]
        return dataclasses.replace(settled, groups=tuple(watched), why=_WORDS)

    typed: list[list[str]] = [[], []]
    flags = ["--research"]
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(memory_module, "uuid4", lambda: uuid.UUID(int=next(ids) << 96))
        patched.setattr(memory_module, "_now", lambda: datetime(2026, 1, 1, tzinfo=UTC))
        for source in ("OpenAlexClient", "ArxivClient"):
            patched.setattr(f"iterate.core.researcher.{source}", _Papers)
        if judged:
            typed = [[_BAR, "yes"], ["yes"]]
            patched.setattr(evals, "by_code", written)
            patched.setattr(profile, "lines", lambda study: [_STUDY])
            patched.setattr(
                codegen, "score_predictions", lambda *a, **kw: _planted(scored(*a, **kw))
            )
            base = _planted(base)
        else:
            patched.setattr(cli_module, "_settle_evals", lambda *a, **kw: None)
            flags += ["--metric", _METRIC]
        return [
            _play(
                folder / name,
                *("better", "low", "same"),
                person=_Person(*lines, asks="how did that try do?"),
                flags=(*flags, *_on_the_same_memory(folder / "first")),
                models=_Roles,
                base=base,
            )
            for name, lines in zip(("first", "second"), typed, strict=True)
        ]


def test_no_model_reads_the_evals_before_day_4(tmp_path: Path) -> None:
    """Every message of the two runs is the one of a run without a judge, but for the words on
    the bar a try broke."""
    runs, without = (_two_runs(tmp_path / name, judged=name == "with") for name in ("with", "out"))

    for ran in runs:
        assert _WORDS in ran.files["evals.json"]
        assert _STUDY in ran.output
        assert ran.last[0] == _won(1, "better")[0]
        marks = [("base", ""), ("1", "best"), ("2", "thrown out"), ("3", "")]
        assert _rows(ran.files["leaderboard.csv"], "iter", "mark") == marks
    assert _ANSWER.encode() in (tmp_path / "with" / "first" / "m.db").read_bytes()

    told = f"thrown out, it finds clearly fewer with y = no where {_WORDS} 2 than the base"
    readers = set()
    for ran, plain in zip(runs, without, strict=True):
        for (role, sent), day_1 in zip(ran.asked, plain.asked, strict=True):
            if told in sent:
                readers.add(role)
            as_before = sent.replace(f" [{told}: a real score, but never the winner]", "")
            lost = f"settled: its holdout was {_f1('low'):.4f}, not the best."
            assert (role, as_before.replace(f"settled: {told}.", lost)) == day_1
    assert readers == {"plan_next", "run_cell", "read_notebook"}
    assert {role for role, _ in runs[0].asked} == {
        *("plan_next", "run_cell", "summarize_experiment", "review_experiment"),
        *("route_message", "read_notebook", "plan_queries", "suggest_techniques"),
    }
