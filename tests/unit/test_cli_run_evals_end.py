"""The end of a run, through `iterate run` itself: what the last lines say of a try that a bar
threw out, the same at every way a run can end, and that no model was told a thing of the
holdout on the way but the main score and which bar was broken."""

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
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import nbformat
import numpy as np
import pytest
import typer

from iterate import cli as cli_module
from iterate.adapters.data import tabular
from iterate.adapters.data.tabular import dataset_from_frames, load_csv
from iterate.adapters.research.papers import Paper
from iterate.core import codegen, evals, groups, interactive, operating, serving, weak_spots
from iterate.core import memory as memory_module
from iterate.core.orchestrator import RunResult
from iterate.deliver import cases, leaderboard
from iterate.targets.model import ModelTarget
from tests.unit import evals_fixtures as made
from tests.unit import test_cli_run as whole
from tests.unit.prompt_fixtures import keep_import_hooks
from tests.unit.test_cli_run import _Models, _on_a_terminal, _submits, _the_real_run, app, runner

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.schemas.experiment import Experiment, ExperimentResult

pytestmark = pytest.mark.unit

_METRIC = "f1 of yes"
_BAR = "group 2 must not get worse"
_FIND = "find at least 70% of y = yes"
# A group has its number only in the run that shows it.
_GROUP = "y = no where plan is year"
_FEWER = f"finds clearly fewer with {_GROUP} than the base"
_FEWER_NO = "finds clearly fewer with y = no than the base"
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
        # As "low", with an f1 between the two and the base's.
        "costly": more(more(base, label="yes", won=10), label="no", lost=35, where=year),
        # An f1 between the base's and that of those three.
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

    def types(self, line: str) -> None:
        self._chats[0].submit_line(line)

    def stop(self) -> None:
        self.types("stop")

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
    # The columns of the tries hold one value in training, and have to stay in.
    flags = ("--drop", "none", *flags)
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


def test_a_line_typed_while_the_table_is_written_is_answered_behind_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    person, render = _Person("yes"), leaderboard.render

    class _Slow:
        """A part of the table that is not there before somebody has typed a line and the answer
        to it waits."""

        def __rich_console__(self, *_: Any) -> Iterator[str]:
            threading.Thread(target=person.types, args=("no trees",), daemon=True).start()
            until = time.monotonic() + 60
            while not cli_module._REPLIES.waiting and time.monotonic() < until:
                time.sleep(0.01)
            yield "the slow part"

    monkeypatch.setattr(leaderboard, "render", lambda *x, **y: [_Slow(), *render(*x, **y)])
    ran = _play(tmp_path / "run", "better", person=person)
    lines = ran.output.splitlines()
    late = lines.index(">> the run is over, so this came too late: no trees")
    table = [n for n, line in enumerate(lines) if line.startswith(("the slow part", "beside it: "))]
    assert len(table) == 2
    assert late > max(table)
    assert late == len(lines) - 1


@pytest.mark.parametrize("who", ["the run itself", "another thread"])
def test_the_last_lines_never_wait_for_an_answer_that_is_being_printed(
    who: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second Ctrl-C has the run write them from the middle of any line, an answer too."""
    replies, printed = cli_module._Replies(), []
    begun, done = threading.Event(), threading.Event()

    def last_lines() -> None:
        with replies.held():
            replies.say("late")
            # A second Ctrl-C in the middle of the table has it written once more.
            with replies.held():
                replies.say("later")
                printed.append("the table")
        done.set()

    def printing(text: str) -> None:
        printed.append(text)
        if text == "an answer":
            begun.set()
            if who == "the run itself":
                last_lines()
            done.wait(10)

    monkeypatch.setattr(replies, "_print", printing)
    threading.Thread(target=replies.say, args=("an answer",), daemon=True).start()
    assert begun.wait(5)
    if who == "another thread":
        threading.Thread(target=last_lines, daemon=True).start()
    assert done.wait(5)
    assert printed == ["an answer", "the table", "late", "later"]
    assert replies.waiting is None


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
            f"drop the bar on {_GROUP}",
        ),
        (
            ["shy", "bold", "fewer"],
            [_BAR],
            None,
            2,
            "no try was kept. 2 tries beat the base on f1 of yes and broke a bar. The highest,"
            f" try 2 ({{bold:.4f}}), {_FEWER}.",
            f"drop the bar on {_GROUP}",
        ),
        (
            ["bold"],
            [_BAR, "y = no must not get worse"],
            None,
            1,
            "no try was kept. Try 1 beat the base on f1 of yes ({bold:.4f}) and broke 2 bars: it"
            f" {_FEWER} and {_FEWER_NO}.",
            f"drop the bar on {_GROUP}, then drop the bar on y = no",
        ),
        (
            ["bold"],
            ["find at least 95% of y = yes", _BAR, "y = no must not get worse"],
            None,
            1,
            "no try was kept. Try 1 beat the base on f1 of yes ({bold:.4f}) and broke 3 bars: it"
            f" finds under 95 of 100 with y = yes and {_FEWER} and {_FEWER_NO}.",
            f"drop the bar on y = yes, then drop the bar on {_GROUP}, then drop the bar on y = no",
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
            f"drop the bar on {_GROUP}",
        ),
        # Both are under the base. With its bar gone the first still finds 70 of 100.
        (
            ["costly", "reach"],
            [_FIND, _BAR],
            2,
            1,
            f"Try 1 scored higher ({{costly:.4f}}) and broke a bar: it {_FEWER}.",
            f"drop the bar on {_GROUP}",
        ),
    ],
    ids=[
        *("no try kept", "another winner", "the highest of two", "two bars", "three bars"),
        *("a number of yours", "a bar beside your number", "your number under the base"),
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

    why = "finds 110 of the 182 with y = yes, the base 124"
    marks = [("base", ""), ("1", f"thrown out: {why}"), ("2", "best")]
    assert _rows(ran.files["leaderboard.csv"], "iter", "mark") == marks
    assert ran.last == _won(2, "better")
    assert _THROWN_OUT not in ran.files


def test_a_run_that_saves_no_notebook_names_none(tmp_path: Path) -> None:
    person = _Person(_BAR, "yes")

    ran = _play(tmp_path / "run", "bold", person=person, flags=("--notebooks", "none"))

    assert ran.last == [
        f"no try was kept. Try 1 beat the base on f1 of yes ({_f1('bold'):.4f}) and broke a bar:"
        f" it {_FEWER}. To let it win, at your next run type: drop the bar on {_GROUP}"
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
    mark = "not kept: the Critic found a leak"
    assert _rows(ran.files["leaderboard.csv"], "mark", "error")[2] == (mark, "")
    assert "thrown out: " not in ran.output


# ─── the last lines of a run made by hand ────────────────────────────────────


_LEAK = {"critic_rejected": "leak: it reads y"}
_DEAR = {"over_budget": 36.79}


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
    held_back: Sequence[str] = (),
    notebook: Path | None = None,
    columns: int = 1000,
    stopped: str = "max_iterations",
) -> list[str]:
    """The last lines of a run that ended with these tries. ``held_back``: what the budget kept
    from being tried."""
    monkeypatch.setenv("COLUMNS", str(columns))
    base = base or _base()
    assert base.metrics is not None
    result = RunResult(base, history=[*tries], best=best, stopped_because=stopped)
    wall = None
    if budget is not None:
        wall = serving.Wall(requests_per_hour=1000, prices=serving.load_prices(), budget=budget)
        for network in held_back:
            wall.record_refusal(network, 40.0, "brief refused", network=network)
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


def test_a_stop_before_the_last_try_was_checked_is_said_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody weighed it, so nothing else is blamed for it: no budget, and no number of yours."""
    said = "the run was stopped before try {} was checked, so it was not kept. It {}."
    against = f"got {_f1('better'):.4f} against the baseline's {_f1('same'):.4f}"
    ends = functools.partial(_ends_on, monkeypatch, stopped="stopped-by-user")

    judge = _judge(_FIND)
    assert _f1("reach") < _f1("same")
    reached = said.format(1, "finds at least 70 of 100 with y = yes")
    assert ends(judge, _tried(judge, "reach")) == [reached]
    assert ends(judge, _tried(judge, "better")) == [said.format(1, against)]

    judge = _judge(_BAR)
    first, last = ends(judge, _tried(judge, "bold"), _tried(judge, "better", 2))
    assert first == said.format(2, against)
    assert last.startswith("no try was kept. Try 1 beat the base on f1 of yes")


def test_a_run_with_no_finished_try_blames_no_number(monkeypatch: pytest.MonkeyPatch) -> None:
    said = ["no try was finished, so the baseline stays."]
    assert _ends_on(monkeypatch, _judge(_FIND)) == said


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
        f" run type: drop the bar on {_GROUP}"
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


@pytest.mark.parametrize(
    ("first", "held_back"),
    [(("better", _DEAR), []), (("same", {}), ["resnet50"])],
    ids=["another try costs too much", "one was held back"],
)
def test_a_price_is_not_blamed_for_a_broken_bar(
    monkeypatch: pytest.MonkeyPatch, first: tuple[str, dict[str, Any]], held_back: list[str]
) -> None:
    """Try 2 beat the base within the budget, and a bar threw it out."""
    judge = _judge(_BAR)
    name, stopped_by = first
    tries = _tried(judge, name, **stopped_by), _tried(judge, "bold", 2)

    said = _ends_on(monkeypatch, judge, *tries, budget=20.0, held_back=held_back)

    assert said[0].startswith("no try was kept. Try 2 beat the base on f1 of yes")
    assert not [line for line in said if "within the serving budget" in line]


@pytest.mark.parametrize("judged", [True, False], ids=["a judge", "no judge"])
def test_a_price_is_not_blamed_for_a_leak(monkeypatch: pytest.MonkeyPatch, judged: bool) -> None:
    """Try 2 beat the base within the budget, and the Critic found a leak in it."""
    judge = _judge()
    tries = _tried(judge, "better", **_DEAR), _tried(judge, "bold", 2, **_LEAK)

    start = "the base" if judged else "the baseline"
    assert _ends_on(monkeypatch, judge if judged else None, *tries, budget=20.0) == [
        f"no try was kept. Try 2 scored higher than {start} ({_f1('bold'):.4f}) and the Critic"
        " found a leak in it."
    ]


def test_a_try_that_reached_your_number_alone_leaves_the_price_its_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Try 2 finds enough and scores under the base, and only what costs too much beat it."""
    judge = _judge(_FIND, _BAR)
    tries = _tried(judge, "better", **_DEAR), _tried(judge, "low", 2)

    first, last = _ends_on(monkeypatch, judge, *tries, budget=20.0)

    assert first.startswith(
        "no try was kept. Try 2 finds at least 70 of 100 with y = yes, and broke"
    )
    assert last == _FOR_THE_MONEY


def test_a_bar_that_cost_no_win_leaves_the_price_its_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """The try that broke a bar only ties with the base."""
    judge = _judge(_BAR)
    tries = _tried(judge, "better", **_DEAR), _tried(judge, "tie", 2)

    assert _ends_on(monkeypatch, judge, *tries, budget=20.0) == [_FOR_THE_MONEY]


_REACHES = "finds at least 70 of 100 with y = yes, but"
_LEAKS = f"{_REACHES} the Critic found a leak in it."
_COSTS = f"{_REACHES} it costs more to serve than your budget."
_LOST = "it did not beat the best on the holdout, so no second pass"
_SWITCH = {"switch": {"outcome": "stayed", "why": _LOST}}


@pytest.mark.parametrize(
    ("tries", "said"),
    [
        ([("reach", _LEAK)], ["no try was kept. Try 1 {leaks}"]),
        ([("reach", _DEAR)], ["no try was kept. Try 1 {costs}"]),
        ([("reach", {**_LEAK, **_DEAR})], ["no try was kept. Try 1 {leaks}"]),
        ([("reach", _SWITCH)], [f"no try was kept. Try 1 {_REACHES} the switch did not stay: {_LOST}."]),
        ([("costly", _LEAK), ("reach", _DEAR)], ["no try was kept. Try 2 {costs}"]),
        ([("reach", _DEAR), ("costly", _DEAR)], ["no try was kept. Try 2 {costs}"]),
        (
            [("better", _LEAK), ("reach", _DEAR)],
            [
                "no try was kept. Try 1 scored higher than the base ({better:.4f}) and the Critic"
                " found a leak in it.",
                "Try 2 {costs}",
            ],
        ),
        (
            [("better", _LEAK), ("same", {})],
            [
                "no try was kept. Try 1 scored higher than the base ({better:.4f}) and the Critic"
                " found a leak in it."
            ],
        ),
    ],
    ids=[
        *("a leak", "a price", "both", "a switch", "a leak and a price", "the higher of two"),
        *("a leak that would have won and a price", "a leak that would have won"),
    ],
)
def test_a_try_that_reached_your_number_is_not_denied(
    monkeypatch: pytest.MonkeyPatch, tries: list[tuple[str, dict[str, Any]]], said: list[str]
) -> None:
    """It finds what the user asked for, and something else than a bar kept it from winning."""
    judge = _judge(_FIND)
    ended = [_tried(judge, name, i, **stopped) for i, (name, stopped) in enumerate(tries, 1)]
    assert evals.REACHED in ended[0].candidate.changes

    words = {"leaks": _LEAKS, "costs": _COSTS, "better": _f1("better")}
    assert _ends_on(monkeypatch, judge, *ended, budget=20.0) == [s.format(**words) for s in said]


def test_your_number_beside_two_broken_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = _judge(_FIND, _BAR, "y = no must not get worse")

    assert _ends_on(monkeypatch, judge, _tried(judge, "low")) == [
        "no try was kept. Try 1 finds at least 70 of 100 with y = yes, and broke 2 other bars: it"
        f" {_FEWER} and {_FEWER_NO}. To let it win, at your next run type: drop the bar on"
        f" {_GROUP}, then drop the bar on y = no"
    ]


def test_only_the_tries_that_beat_the_base_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Try 1 finds what the user asked for at a lower f1 than the base's. Both broke a bar."""
    judge = _judge(_FIND, _BAR)
    tries = _tried(judge, "low"), _tried(judge, "bold", 2)
    assert _f1("low") < _f1("same") < _f1("bold")

    (said,) = _ends_on(monkeypatch, judge, *tries)

    assert "2 tries beat the base" not in said
    assert f"ry 2 beat the base on f1 of yes ({_f1('bold'):.4f}) and broke a bar" in said


@pytest.mark.parametrize("name", ["between", "same"])
def test_a_try_that_would_not_win_gets_no_advice(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Try 1 scored higher than the winner and no higher than the base, so with its bar gone
    the base stays the best."""
    judge = _judge(_FIND)
    higher, reach = _tried(judge, name), _tried(judge, "reach", 2)
    assert _f1("reach") < _f1(name) <= _f1("same")
    notebook = Path("runs", _THROWN_OUT)

    said = _ends_on(monkeypatch, judge, higher, reach, best=reach, notebook=notebook)

    assert said == [
        *(_best("reach"), _WHY),
        f"Try 1 scored higher ({_f1(name):.4f}) and broke a bar: it finds under 70 of 100"
        f" with y = yes. Its notebook: {notebook}.",
    ]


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
    monkeypatch: pytest.MonkeyPatch, *, winner: bool, alone: bool = False, **stopped_by: Any
) -> tuple[evals.Judge, float, str]:
    """The last line of a run scored by mae, where the lowest wins, and how far off its try 2
    is. Tries 1 and 2 are closer than the base over all rows and clearly further off on a
    yearly plan, where the user put a bar. ``alone``: without try 1."""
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
        tries.append(made.tried(dataset, truth + wrong, "mae", iteration=number, **stopped_by))
        judge.stamp(tries[-1])
    assert [evals.STAMP in t.candidate.changes for t in tries] == [True, True, False]
    kept = tries.pop()
    best = kept if winner else None
    said = _ends_on(monkeypatch, judge, *tries[alone:], base=base, best=best)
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
    *_, off, said = _ends_on_a_number(monkeypatch, winner=winner)
    *_, one = _ends_on_a_number(monkeypatch, winner=winner, alone=True)

    kept, over = "no try was kept. ", "beat the base on mae"
    if winner:
        kept, over = "", "scored better"
    assert said.startswith(
        f"{kept}2 tries {over} and broke a bar. The best of them, try 2 ({off:.4f}), is clearly"
        " further off on the rows where plan is year "
    )
    assert one.startswith(f"{kept}Try 2 {over} ({off:.4f}) and broke a bar: it is clearly further")
    assert "high" not in said + one


def test_a_leak_on_a_number_scored_better(monkeypatch: pytest.MonkeyPatch) -> None:
    *_, off, said = _ends_on_a_number(monkeypatch, winner=False, alone=True, **_LEAK)

    assert said == (
        f"no try was kept. Try 2 scored better than the base ({off:.4f}) and the Critic found a"
        " leak in it."
    )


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
    stop = f"Not fine with you? At your next run, type: {_GROUP} must not get worse"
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
        ([], [dataclasses.replace(_NO, number=2)], f"{_GROUP} must not get worse"),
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


def test_a_group_has_its_number_while_the_run_goes() -> None:
    """The next run can show other groups, or these in another order."""
    judge = _judge(_BAR)
    bold, paid = _tried(judge, "bold"), [dataclasses.replace(_YES, number=1)]

    assert judge.to_drop(bold.id, now=True) == "drop the bar on group 2"
    assert judge.to_drop(bold.id) == f"drop the bar on {_GROUP}"
    assert judge.to_stop(paid, now=True) == "group 1 must not get worse"
    assert judge.to_stop(paid) == "y = yes where plan is year must not get worse"


def test_a_group_the_base_finds_nobody_in_asks_for_a_number() -> None:
    """A bar that holds a try to the base there could never break, so one is refused."""
    judge = _judge()
    spots = tuple(dataclasses.replace(spot, here=0.98) for spot in judge.look.spots)
    judge.look = dataclasses.replace(judge.look, spots=spots)

    line = judge.to_stop([dataclasses.replace(_YES, number=1)])

    assert line == "find at least 1 in 10 of y = yes where plan is year"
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


_CHANGED = "You changed the bars after try 1. Every try here is judged by the new ones."


def test_a_bar_typed_after_a_try_moves_the_winner_and_its_files(tmp_path: Path) -> None:
    person = _Person("yes", asks=_BAR)

    ran = _play(tmp_path / "run", "bold", "better", person=person)

    assert (
        f"Done: {_BAR.replace('group 2', 'group 2 (y = no where plan is year)')}. Every try was "
        "judged again. Try 1 is thrown out, and the base is the best again. Up to 1 more try can "
        "come. (undo takes it back)"
    ) in " ".join(ran.output.split())
    assert ran.last[0] == _won(2, "better")[0]
    marks = _rows(ran.files["leaderboard.csv"], "iter", "mark")
    assert [(name, mark.split(":")[0]) for name, mark in marks] == [
        *[("base", ""), ("1", "thrown out"), ("2", "best")]
    ]
    assert [line for line in ran.output.splitlines() if line == _CHANGED] == [_CHANGED]
    assert _cells(ran.files["best.ipynb"]) == [_submits("better")]
    assert _cells(ran.files[_THROWN_OUT]) == [_submits("bold")]
    heads = {
        name: nbformat.reads(ran.files[name], as_version=4).cells[0].source
        for name in ("best.ipynb", _THROWN_OUT)
    }
    assert "thrown out, so it could not win: it finds clearly fewer" in heads[_THROWN_OUT]
    assert "thrown out" not in heads["best.ipynb"]
    # The next run starts from the bars as they were in the end.
    bars = json.loads(ran.files["evals.json"])["bars"]
    assert [(bar["label"], bar["by"]) for bar in bars] == [("yes", "code"), ("no", "you")]


def test_a_bar_typed_during_the_last_try_leaves_no_winner(tmp_path: Path) -> None:
    ran = _play(tmp_path / "run", "bold", person=_Person("yes", asks=_BAR))

    said = " ".join(ran.output.split())
    assert "and the base is the best again. That was the last try." in said
    # Nothing reads an undo any more.
    assert "undo takes it back" not in said
    assert ran.last[0].startswith("no try was kept. Try 1 beat the base on f1 of yes")
    _holds_the_winner(ran, None, "")
    assert _CHANGED in ran.output.splitlines()


def test_a_bar_typed_just_before_a_stop_moves_nothing(tmp_path: Path) -> None:
    """The table, the files and the memory name one winner, and the person reads why."""
    person = _Person("yes")

    def ends() -> None:
        person.types(_BAR)
        person.stop()

    ran = _play(tmp_path / "run", "bold", [ends], person=person)

    said = " ".join(ran.output.split())
    assert f">> the run is over, so this came too late: {_BAR}" in said
    assert "Every try was judged again" not in said
    assert ran.last[0] == _won(1, "bold")[0]
    assert [bar["by"] for bar in json.loads(ran.files["evals.json"])["bars"]] == ["code"]


@pytest.mark.parametrize("notebooks", ["best", "none"])
def test_a_try_let_in_again_gets_its_files(tmp_path: Path, notebooks: str) -> None:
    person = _Person("yes", asks="drop the bar on y = yes")

    ran = _play(tmp_path / "run", "shy", person=person, flags=("--notebooks", notebooks))

    assert ran.last == _won(1, "shy")
    wanted = {"best.json", *["best.ipynb"][: notebooks == "best"]}
    assert {name for name in ran.files if name.startswith("best")} == wanted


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
        f" {_GROUP}",
        *["stopped before best.json was written; the winner is in best.ipynb"][:by_hand],
    ]

    bars = json.loads(ran.files["evals.json"])["bars"]
    assert [(bar["label"], bar["by"]) for bar in bars] == [("yes", "code"), ("no", "you")]
    base, bold, _ = rows[3].right
    why = f"finds {bold} of the {rows[3].records} with y = no where plan is year, the base {base}"
    assert _rows(ran.files["leaderboard.csv"], "iter", "mark", "error") == [
        ("base", "", ""),
        ("1", f"thrown out: {why}", ""),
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


_AT_THE_END = pytest.mark.parametrize(
    "press", [None, _Person.stop], ids=["the last try", "a typed stop"]
)
_BOARDS = ("leaderboard.csv", "leaderboard_by_label.csv", "leaderboard_by_group.csv")


def _ends_without(
    ran: _Ran, press: Callable[[_Person], None] | None, *costs: str, says: str
) -> None:
    """The run of "bold" and "better" keeps its last lines and all its files but ``costs``, and
    only the line ``says`` tells of what broke."""
    lines = [" ".join(line.split()) for line in ran.output.splitlines()]
    assert [line for line in lines if says.rpartition(": ")[2] in line] == [says]
    assert ran.last[0] == _won(2, "better")[0]
    named = f"Try 1 scored higher ({_f1('bold'):.4f}) and broke a bar: it {_FEWER}."
    assert ran.last[1].startswith(named)
    assert ("Its notebook: " in ran.last[1]) == (_THROWN_OUT not in costs)
    # A typed stop ends with 0 whatever broke, and so does a run that lost its table alone.
    assert ran.exit_code == int(press is None and _THROWN_OUT in costs)
    files = {*_BOARDS, "evals.json", "best.ipynb", _THROWN_OUT, *["best.json"][: press is None]}
    assert files - {*ran.files} == {*costs}


def _breaks(error: Exception) -> Callable[..., Any]:
    def broken(*_: Any, **__: Any) -> Any:
        raise error

    return broken


@_AT_THE_END
@pytest.mark.parametrize(
    ("home", "step", "error", "costs", "says"),
    [
        (cli_module, "_save_thrown_out", _FULL, [_THROWN_OUT], f"{_THROWN_OUT} was not written"),
        (cli_module, "_save_thrown_out", _BROKEN, [_THROWN_OUT], f"{_THROWN_OUT} was not written"),
        (
            evals.Judge,
            "to_stop",
            _BROKEN,
            [_BOARDS[2]],
            "how each try did on the groups could not be worked out",
        ),
        (cases, "render", _BROKEN, [], "the table of the groups could not be shown"),
        (leaderboard, "write", _BROKEN, _BOARDS[:2], "the leaderboard files were not written"),
        (cases, "write", _FULL, [_BOARDS[2]], f"{_BOARDS[2]} was not written"),
        (evals.Evals, "write", _BROKEN, ["evals.json"], "evals.json was not written"),
    ],
    ids=[
        *("a full disk", "the notebook saved", "the groups counted", "the groups drawn"),
        *("the tables written", "the groups written", "the evals written"),
    ],
)
def test_a_step_that_fails_at_the_end_costs_nothing_else(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    home: Any,
    step: str,
    error: Exception,
    costs: Sequence[str],
    says: str,
    press: Callable[[_Person], None] | None,
) -> None:
    monkeypatch.setattr(home, step, _breaks(error))
    person = _Person(_BAR, "yes")
    third = [] if press is None else [[functools.partial(press, person)]]

    ran = _play(tmp_path / "run", "bold", "better", *third, person=person)

    _ends_without(ran, press, *costs, says=f"{says}: {error}")
    lines = [" ".join(line.split()) for line in ran.output.splitlines()]
    assert [line for line in lines if line.startswith("2 try 2 ← best ")]
    first = ran.folder / "leaderboard.csv", "every score of every try"
    if step == "write" and home is leaderboard:
        first = ran.folder / _BOARDS[2], "how each try did on the groups"
    where = [line for line in lines if line.endswith(f": {first[0]}")]
    assert where == [f"{first[1]}: {first[0]}"]


class _Undrawn:
    def __rich_console__(self, *_: Any) -> Any:
        raise _BROKEN


@_AT_THE_END
@pytest.mark.parametrize("whole_table", [True, False], ids=["all of it", "a part of it"])
def test_a_table_that_cannot_be_drawn_costs_nothing_else(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    whole_table: bool,
    press: Callable[[_Person], None] | None,
) -> None:
    render = leaderboard.render

    def one_part(*args: Any) -> list[Any]:
        head, line, _, *rest = render(*args)
        return [head, line, _Undrawn(), *rest]

    monkeypatch.setattr(leaderboard, "render", _breaks(_BROKEN) if whole_table else one_part)
    person = _Person(_BAR, "yes")
    third = [] if press is None else [[functools.partial(press, person)]]

    ran = _play(tmp_path / "run", "bold", "better", *third, person=person)

    what = "the table of the tries" if whole_table else "a part of the table"
    _ends_without(ran, press, says=f"{what} could not be shown: {_BROKEN}")
    for part in ("Run summary, ", "rows each try got right", "every score of every try: "):
        assert (f"\n{part}" in ran.output) == (not whole_table)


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


@pytest.mark.parametrize(
    ("home", "step"),
    [(evals.Judge, "to_drop"), (cli_module, "_thrown_out")],
    ids=["the words", "the tries"],
)
@_BESIDE
def test_last_lines_that_cannot_be_made_say_so_and_nothing_false(
    monkeypatch: pytest.MonkeyPatch, home: Any, step: str, winner: bool
) -> None:
    """Tries 1 and 2 beat the base, whatever broke while the line on them was made, and only
    the first for the money."""
    judge = _judge(_BAR)
    tries = [_tried(judge, "better", **_DEAR), _tried(judge, "bold", 2), _tried(judge, "better", 3)]
    monkeypatch.setattr(home, step, _breaks(_BROKEN))

    said = _ends_on(
        monkeypatch, judge, *tries[: 2 + winner], best=tries[2] if winner else None, budget=20.0
    )

    line = f"no try was kept, and why could not be worked out: {_BROKEN}"
    if winner:
        line = f"whether a better try broke a bar could not be worked out: {_BROKEN}"
    assert said == [_best("better"), line][not winner :]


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
    """It finds more "yes" than the base and clearly fewer "no". Its notebook fits it again, on
    the user's own file without the column that was left out."""
    frame = made.frame(900)
    tells = (frame["y"] == "yes") * 100.0
    frame.assign(tells=tells).to_csv(tmp_path / "d.csv", index=False)
    person = _Person("y = no must not get worse", "yes")
    flags = ("--metric", "recall of yes", "--drop", "tells")

    ran = _from_the_list(tmp_path, _EAGER, *flags, person=person)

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

# In the place of the kept answers that are wrong, of the scores of the labels and of every
# count of the holdout.
_PLANTED = 7373737373


class _Hub(_Models):
    """The models of a run whose agents hand on what the Eval Builder found. The Supervisor
    asks for another search and a look with every brief, and the Eval Builder tests two groups."""

    _SAYS: ClassVar[dict[str, dict[str, Any]]] = {
        **_Models._SAYS,
        "ask_researcher": {"question": "What finds the ones on a yearly plan?"},
        "suggest_techniques": {"suggestions": [{"technique": "bands of x", "paper": 1}]},
    }

    def _reply(self, tool: str, messages: list[Any]) -> tuple[str, dict[str, Any]]:
        if tool == "look_at_column":
            tested = sum(message.role == "assistant" for message in messages)
            rules = ('plan == "year" and z > 0', "z > 0")
            if tested < len(rules):
                return "test_group", {"rule": rules[tested], "label": "yes"}
            return "write_evals", {}
        name, given = super()._reply(tool, messages)
        return name, given | ({"want_inspect": True} if tool == "plan_next" else {})


class _Papers:
    name = "fake"

    def __init__(self, cache_dir: Any = None) -> None:
        pass

    def search(self, query: str, *, limit: int = 5) -> list[Paper]:
        return [Paper(title="Who says yes", identifier="10.1/yes", abstract="Some do.")]


class _CodesOwn(cli_module._Builder):
    """An Eval Builder that writes what code did. Its look while the run goes is the real one."""

    def write(self, look: evals.Look, code: evals.Evals, told: Any = None) -> Any:
        return cli_module._Shown(code, "by code", "by code")


def _hub_runs(folder: Path, patch: Callable[[pytest.MonkeyPatch], None], base: Any) -> list[_Ran]:
    """Two runs on one memory, the second told of the first, with a question typed after every
    try. The first try wins, the other three bring nothing, and the second of them breaks the
    bar on every "no". ``patch``: what differs from another call."""
    ids = itertools.count(1)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(memory_module, "uuid4", lambda: uuid.UUID(int=next(ids) << 96))
        patched.setattr(memory_module, "_now", lambda: datetime(2026, 1, 1, tzinfo=UTC))
        for source in ("OpenAlexClient", "ArxivClient"):
            patched.setattr(f"iterate.core.researcher.{source}", _Papers)

        def hired(client: Any, tally: Any, **_: Any) -> _CodesOwn:
            counted = operating.RoleClient(client, operating.EVAL_BUILDER, tally)
            return _CodesOwn(counted, tally, None)

        patched.setattr(cli_module, "_eval_builder", hired)
        patch(patched)
        typed = {"first": ["y = no must not get worse", "yes"], "second": ["yes"]}
        return [
            _play(
                folder / name,
                *("better", "same", "low", "same"),
                person=_Person(*lines, asks="how did that try do?"),
                flags=("--research", *_on_the_same_memory(folder / "first")),
                models=_Hub,
                base=base,
            )
            for name, lines in typed.items()
        ]


def _every_agent_was_told(runs: list[_Ran]) -> None:
    """The runs did what they are there for: each agent read what is meant for it."""
    for ran in runs:
        assert ran.last[0] == _won(1, "better")[0]
        marks = [mark.split(":")[0] for (mark,) in _rows(ran.files["leaderboard.csv"], "mark")]
        assert marks == ["", "best", "", "thrown out", "an earlier try's answers again"]
        told = {role: [sent for by, sent in ran.asked if by == role] for role, _ in ran.asked}
        assert {*told} == {
            *("plan_next", "run_cell", "summarize_experiment", "review_experiment"),
            *("route_message", "read_notebook", "plan_queries", "suggest_techniques"),
            *("ask_researcher", "look_at_column"),
        }
        for words, roles in {
            "How the tries are judged and where the base fails": ("plan_next",),
            "of 100 with y = yes it gets wrong": ("plan_next", "ask_researcher", "plan_queries"),
            "The Supervisor asks you: What finds": ("plan_queries", "suggest_techniques"),
            "Thrown out, whatever its score: a try that": ("plan_next", "run_cell"),
            "What one column alone tells about": ("plan_next", "run_cell", "plan_queries"),
        }.items():
            for role in roles:
                assert all(words in sent for sent in told[role]), (role, words)
        for words in ("Ideas from the papers", "measured by the Eval Builder while the run went"):
            assert words not in told["plan_next"][0]
            assert words in told["plan_next"][-1]
        # The question counts as the Supervisor's, and the look as the Eval Builder's.
        supervisor = ("plan_next", "ask_researcher", "route_message", "read_notebook")
        with sqlite3.connect(runs[0].folder.parents[1] / "m.db") as db:
            by_role = "SELECT role, SUM(calls) FROM operating_usage WHERE run_id = ? GROUP BY role"
            calls = dict(db.execute(by_role, (ran.folder.name,)))
        assert calls[operating.SUPERVISOR] == sum(len(told[by]) for by in supervisor)
        assert calls[operating.EVAL_BUILDER] == len(told["look_at_column"])


def _another_order(rows: int) -> np.ndarray:
    return np.random.default_rng(5).permutation(rows)


def _of_another_row(dataset: TabularDataset) -> TabularDataset:
    """The holdout with the truth of each row, and what every try says of it, taken from another
    row. Each try scores as before, on the whole and for each label. Only which kinds of rows
    it gets wrong is another."""
    order = _another_order(len(dataset.test_target))
    rows, truth = dataset.test_features.copy(), dataset.test_target
    for name in _answers():
        rows[name] = rows[name].to_numpy()[order]
    truth = truth.iloc[order].set_axis(truth.index)
    return dataclasses.replace(dataset, test_features=rows, test_target=truth)


def test_shuffled_answers_of_the_holdout_change_no_message_by_a_letter(tmp_path: Path) -> None:
    """What the agents read of the evals comes from the training rows and from the score of a
    try on the whole holdout, whatever kinds of rows its answers belong to."""
    look_at, load, there = evals.look_at, tabular.load_split, []

    def look(dataset: Any, average: str | None = None) -> evals.Look:
        found = look_at(dataset, average)
        there.append([spot.holdout for spot in found.spots])
        return found

    def as_it_is(patched: pytest.MonkeyPatch) -> None:
        def looks(within: pytest.MonkeyPatch) -> None:
            within.setattr(evals, "look_at", look)

        # Each run looks at its own rows, for the look counts those of the holdout.
        patched.setattr(sys.modules[__name__], "_looked_at_once", looks)

    def shuffled(patched: pytest.MonkeyPatch) -> None:
        as_it_is(patched)
        patched.setattr(tabular, "load_split", lambda *a, **kw: _of_another_row(load(*a, **kw)))

    said = np.array(json.loads(_base().artifacts[codegen.ANSWERS_JSON]))
    said = said[_another_order(len(said))]
    artifacts = {**_base().artifacts, codegen.ANSWERS_JSON: json.dumps(said.tolist())}
    runs = _hub_runs(tmp_path / "as it is", as_it_is, _base())
    others = _hub_runs(
        tmp_path / "shuffled", shuffled, _base().model_copy(update={"artifacts": artifacts})
    )

    _every_agent_was_told(runs)
    # The shuffle did reach the kinds of rows.
    assert there[0] == there[1] != there[2]
    for ran, other in zip(runs, others, strict=True):
        assert ran.asked == other.asked


def test_no_model_reads_a_kept_answer_a_labels_score_or_a_count_of_the_holdout(
    tmp_path: Path,
) -> None:
    scored, measure = codegen.score_predictions, weak_spots.measure

    def planted(result: ExperimentResult) -> ExperimentResult:
        """The wrong answers alone, so that every try is judged as it was."""
        truth, _ = _truth()
        kept = zip(json.loads(result.artifacts[codegen.ANSWERS_JSON]), truth, strict=True)
        said = json.dumps([x if x == true else str(_PLANTED) for x, true in kept])
        assert result.metrics is not None
        main = result.metrics.primary
        values = {k: v if k == main else _PLANTED for k, v in result.metrics.values.items()}
        metrics = result.metrics.model_copy(update={"values": values})
        artifacts = {**result.artifacts, codegen.ANSWERS_JSON: said}
        return result.model_copy(update={"artifacts": artifacts, "metrics": metrics})

    def counted(spot: weak_spots.Spot | None) -> weak_spots.Spot | None:
        return None if spot is None else dataclasses.replace(spot, holdout=_PLANTED)

    def plant(patched: pytest.MonkeyPatch) -> None:
        patched.setattr(codegen, "score_predictions", lambda *a, **kw: planted(scored(*a, **kw)))
        patched.setattr(weak_spots, "measure", lambda *a: counted(measure(*a)))
        seen = dataclasses.replace(_look(), spots=tuple(map(counted, _look().spots)))
        patched.setattr(sys.modules[__name__], "_look", lambda: seen)
        held = dict.fromkeys(seen.held, _PLANTED)
        patched.setattr(evals.Look, "held", property(lambda self: held))

    runs = _hub_runs(tmp_path / "as it is", lambda patched: None, _base())
    others = _hub_runs(tmp_path / "planted", plant, planted(_base()))

    _every_agent_was_told(runs)
    kept = (tmp_path / "planted" / "first" / "m.db").read_bytes()
    assert str(_PLANTED).encode() in kept
    for ran, other in zip(runs, others, strict=True):
        assert ran.asked == other.asked
        assert not any(str(_PLANTED) in sent for _, sent in other.asked)
