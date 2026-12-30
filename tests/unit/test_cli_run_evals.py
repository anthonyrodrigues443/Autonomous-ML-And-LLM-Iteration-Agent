"""The question a table run asks before it starts, through `iterate run` itself: what it
shows, when it asks, what a no leaves behind, and what a yes sets going."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import logging
import math
import re
import signal
import sqlite3
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, ClassVar

import httpx
import numpy as np
import pandas as pd
import pytest
import typer
from rich.cells import cell_len

from iterate import cli as cli_module
from iterate import userconfig
from iterate.adapters.data.tabular import dataset_from_frames, load_csv
from iterate.adapters.research import papers
from iterate.adapters.research.papers import Paper
from iterate.core import evals, profile, weak_spots
from tests.unit import evals_fixtures as made
from tests.unit.prompt_fixtures import InProcessKernel, keep_import_hooks
from tests.unit.test_cli_run import (
    _IS_IT_SPAM,
    _a_picture_winner,
    _asks,
    _Models,
    _plain,
    _spam_files,
    _submits,
    app,
    runner,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path
    from types import ModuleType

    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit

_HEAD = "How every try will be judged      "
_BY_CODE = "worked out by code in N s from 400 training rows"
_KERNELS = itertools.count()
_LOOK_AT = evals.look_at
_LOOKS: dict[str, evals.Look] = {}


class _Roles(_Models):
    """The models of a run with research on. The Researcher would score it by accuracy."""

    _SAYS: ClassVar[dict[str, dict[str, Any]]] = {
        **_Models._SAYS,
        "choose_setup": {"metric": "accuracy", "starting_model": "sklearn.svm.SVC", "why": "w"},
        "suggest_techniques": {"suggestions": []},
    }

    @property
    def tools(self) -> list[str]:
        return [tool for tool, _ in self.asked]


class _Papers:
    """One paper on any question: with none the Researcher is never asked for a metric."""

    name = "fake"

    def __init__(self, cache_dir: Any = None) -> None:
        pass

    def search(self, query: str, *, limit: int = 5) -> list[Paper]:
        return [Paper(title="Who says yes", identifier="10.1/yes", abstract="Some do.")]


@pytest.fixture(autouse=True)
def _no_paper_is_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("iterate.core.researcher.OpenAlexClient", _Papers)
    monkeypatch.setattr("iterate.core.researcher.ArxivClient", _Papers)


@pytest.fixture(autouse=True)
def _a_table_is_looked_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The look is most of what a short run costs, and most runs here are on one table."""

    def look(dataset: TabularDataset, average: str | None = None) -> evals.Look:
        if dataset.data_hash not in _LOOKS:
            _LOOKS[dataset.data_hash] = _LOOK_AT(dataset)
        return dataclasses.replace(_LOOKS[dataset.data_hash], average=average)

    monkeypatch.setattr(evals, "look_at", look)


def _terminal(monkeypatch: pytest.MonkeyPatch, *, reads: bool = True, shows: bool = True) -> None:
    """``reads``: the run owns the terminal it reads from. ``shows``: what it prints reaches
    one, told from inside, since the runner swaps stdout only once the command has started."""

    def owns() -> bool:
        monkeypatch.setattr(sys.stdout, "isatty", lambda: shows)
        return reads

    monkeypatch.setattr(cli_module, "_stdin_owns_tty", owns)
    monkeypatch.setattr(signal, "signal", lambda *args, **kwargs: None)
    userconfig.save_user_config({"backend": "ollama"})


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    models: _Models,
    *flags: str,
    typed: str | None = None,
    columns: int = 1000,
) -> Any:
    """`iterate run` for one try, with its loop, roles and coder real and the cells run in
    this process. ``typed`` is what stands on its stdin."""
    from iterate.adapters.compute import kernel as kernel_module
    from iterate.config import get_settings
    from iterate.llm import factory

    for build in ("build_client", "build_target_client"):
        monkeypatch.setattr(factory, build, lambda *args, **kwargs: models)
    monkeypatch.setattr(
        kernel_module,
        "LocalKernel",
        lambda **kwargs: InProcessKernel(tmp_path / f"kernel-{next(_KERNELS)}"),
    )
    keep_import_hooks(monkeypatch)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    try:
        return runner.invoke(
            app,
            ["run", *flags, "--target", "y", "--max-iterations", "1", "--plain"],
            input=typed,
            env={"COLUMNS": str(columns)},
        )
    finally:
        get_settings.cache_clear()


def _files(
    folder: Path, train: pd.DataFrame, held: pd.DataFrame, said: Sequence[Any] | None = None
) -> list[str]:
    """The user's own two files. A try can submit ``said``, the truth where none is given. It
    has one value in training, so nobody learns from it."""
    train.assign(said=train["y"].iloc[0]).to_csv(folder / "train.csv", index=False)
    held.assign(said=held["y"] if said is None else said).to_csv(folder / "held.csv", index=False)
    return ["--train", "train.csv", "--holdout", "held.csv"]


def _yes_and_no(folder: Path) -> list[str]:
    """Four hundred training rows and two hundred held out. About one in four says "yes", and
    the base misses many of them."""
    return _files(folder, made.frame(400), made.frame(200, seed=1))


def _counted(*labels: Sequence[Any]) -> list[pd.DataFrame]:
    """A table for each side, with these labels in it and nothing else to learn from."""
    return [pd.DataFrame({"a": range(len(y)), "y": y}) for y in labels]


def _screens(output: str) -> list[tuple[str, list[str]]]:
    """Each time the evals were shown: what the header says, N for the seconds the look took,
    and the lines under it."""
    lines = [line.rstrip() for line in output.splitlines()]
    return [
        (
            re.sub(r" in \d+ s ", " in N s ", line.removeprefix(_HEAD)),
            list(itertools.takewhile(bool, lines[at + 2 :])),
        )
        for at, line in enumerate(lines)
        if line.startswith(_HEAD)
    ]


def _everything(folder: Path) -> dict[str, bytes | None]:
    """Every file and folder below this one, and what each file holds."""
    return {
        str(path.relative_to(folder)): path.read_bytes() if path.is_file() else None
        for path in sorted(folder.rglob("*"))
    }


def _at_each_question(
    monkeypatch: pytest.MonkeyPatch, look: Callable[[], Any] = lambda: "asked"
) -> list[Any]:
    """What ``look`` finds whenever a question is on the screen, before the answer is read."""
    found: list[Any] = []
    ask = typer.prompt

    def asked(*args: Any, **kwargs: Any) -> Any:
        found.append(look())
        return ask(*args, **kwargs)

    monkeypatch.setattr(typer, "prompt", asked)
    return found


@pytest.mark.parametrize(
    ("flags", "older", "head"),
    [
        ((), False, "as in your run of "),
        ((), True, "worked out by code "),
        (("--fresh",), False, "worked out by code "),
    ],
    ids=["the next run", "a file from before the evals", "fresh"],
)
def test_the_pause_comes_before_anything_is_paid_or_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    older: bool,
    head: str,
) -> None:
    _terminal(monkeypatch)
    files = _yes_and_no(tmp_path)
    changed = "y = no must not get worse\nyes\n"
    first = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files, typed=changed)
    assert first.exit_code == 0, first.output
    if older:
        with sqlite3.connect(tmp_path / ".iterate" / "memory.db") as db:
            db.execute("DROP TABLE run_evals")
        db.close()
    models = _Roles([_submits("said")])
    before = _everything(tmp_path)
    at = _at_each_question(monkeypatch, lambda: (_everything(tmp_path), models.tools))

    result = _run(tmp_path, monkeypatch, models, *files, *flags, typed="no\n")

    assert result.exit_code == 1, result.output
    assert _screens(result.output)[0][0].startswith(head)
    assert at == [(before, [])]
    assert (_everything(tmp_path), models.tools) == (before, [])


@pytest.mark.parametrize("ends", ["well", "badly", "at once"])
def test_a_slow_look_says_what_it_is_doing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], ends: str
) -> None:
    """A slow look ends while the line about it is still being written. That line goes on once
    the run waits for it, or once something else is on the screen."""
    looks = "looking at your 1,200 training rows to work out how every try will be judged"
    slow = "a big file can take a few minutes"
    screen = f"{_HEAD}worked out by code in 4 s from a random 100 of 1,200 training rows"
    broke = (
        "the evals could not be worked out (MemoryError: too many rows), so only the main score"
        " decides in this run"
    )
    seen = evals.look_at(made.table(100, 100))
    begun, go_on = threading.Event(), threading.Event()
    dim, show, now = cli_module._dim, cli_module._show_evals, [100.0]

    class Timer(threading.Timer):
        def join(self, timeout: float | None = None) -> None:
            go_on.set()
            super().join(timeout)

    def says(line: str) -> None:
        if line == slow:
            begun.set()
            go_on.wait(5)
        dim(line)

    def shows(*args: Any) -> None:
        show(*args)
        go_on.set()

    def look(*args: Any) -> evals.Look:
        assert ends == "at once" or begun.wait(5)
        if ends == "badly":
            raise MemoryError("too many rows")
        now[0] += 4.2
        return seen

    monkeypatch.setenv("COLUMNS", "1000")
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(threading, "Timer", Timer)
    monkeypatch.setattr(cli_module, "_dim", says)
    monkeypatch.setattr(cli_module, "_show_evals", shows)
    monkeypatch.setattr(evals, "look_at", look)
    if ends != "at once":
        monkeypatch.setattr(cli_module, "_SLOW_LOOK", 0.0)
    running = set(threading.enumerate())

    judge = cli_module._settle_evals(made.table(), metric=None, average=None, yes=True, memory=None)

    assert set(threading.enumerate()) <= running
    then = {"well": [slow, screen], "badly": [slow, broke], "at once": [screen]}[ends]
    first = [looks, *then]
    said = [line.rstrip() for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert said[: len(first)] == first
    assert (judge is None) == (ends == "badly")


@pytest.mark.parametrize("ends", ["no", "Ctrl-C"])
def test_a_ctrl_c_held_down_does_not_cut_the_way_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """What the question came to is said as the run leaves, and one more press would end that."""
    _terminal(monkeypatch)
    handled: list[tuple[Any, ...]] = []
    monkeypatch.setattr(signal, "signal", lambda *args: handled.append(args))

    def pressed(*args: Any, **kwargs: Any) -> str:
        raise KeyboardInterrupt

    if ends == "Ctrl-C":
        monkeypatch.setattr(typer, "prompt", pressed)
    result = _run(tmp_path, monkeypatch, _Roles(), *_yes_and_no(tmp_path), typed="no\n")

    assert result.exit_code == (1 if ends == "no" else 130), result.output
    assert handled[-1] == (signal.SIGINT, signal.SIG_IGN)


@pytest.mark.parametrize("flags", [(), ("--fresh",)], ids=["as it is", "put aside"])
def test_a_memory_that_can_keep_no_try_is_said_before_a_model_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    mine = tmp_path / "mine.txt"
    mine.write_text("my own notes. " * 300)
    models = _Roles([_submits("said")])
    files = ["--memory", "mine.txt", *_yes_and_no(tmp_path), *flags]
    before = _everything(tmp_path)

    result = _run(tmp_path, monkeypatch, models, *files)

    if flags:
        assert result.exit_code == 0, result.output
        assert before["mine.txt"] in _everything(tmp_path).values()
        return
    assert result.exit_code == 2, result.output
    assert (
        "this run could not keep its tries in mine.txt: file is not a database. --memory FILE"
        " keeps them in another file"
    ) in result.output
    assert (_everything(tmp_path), models.tools) == (before, [])


def test_a_sign_the_output_has_no_bytes_for_ends_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    monkeypatch.setitem(globals(), "runner", CliRunner(charset="ascii"))
    train, held = (
        side.assign(y=side["y"].replace("yes", "s\u00ed"))
        for side in (made.frame(400), made.frame(200, seed=1))
    )
    files = _files(tmp_path, train, held)

    result = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files)

    assert result.exit_code == 0, result.output
    assert "y = s?" in result.output
    assert "Run summary" in result.output


@pytest.mark.parametrize("word", ["no", "n", "stop", "quit", "exit", " No. ", None])
def test_no_ends_the_run_with_nothing_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, word: str | None
) -> None:
    """What stands behind the word is never read. None: Ctrl-D, or a terminal that closes."""
    _terminal(monkeypatch)
    files = _yes_and_no(tmp_path)
    models = _Roles([_submits("said")])
    typed = "" if word is None else f"{word}\nyes\n"
    before = _everything(tmp_path)

    result = _run(tmp_path, monkeypatch, models, *files, typed=typed)

    assert result.exit_code == 1, result.output
    assert len(_screens(result.output)) == 1
    assert (_everything(tmp_path), models.tools) == (before, [])


def test_a_change_shows_the_whole_screen_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enter alone and words nobody can read ask again under the same screen."""
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    typed = "\nalso watch the young\ny = no must not get worse\nstart over\nno\n"

    result = _run(tmp_path, monkeypatch, _Roles([]), *_yes_and_no(tmp_path), typed=typed)

    first, changed, over = _screens(result.output)
    important, measured = (
        next(at for at, line in enumerate(first[1]) if line.startswith(name))
        for name in ("important", "measured")
    )
    assert measured == important + 1
    mine = " " * 12 + (
        "y = no has a bar, as you asked. A try that finds clearly fewer than the base is thrown out."
    )
    assert first[0] == _BY_CODE
    assert changed == (
        f"{_BY_CODE}, with your changes",
        [*first[1][:measured], mine, *first[1][measured:]],
    )
    assert over == first
    assert result.output.count("\nI could not read that: no column 'the'; the columns are ") == 1
    assert result.output.count(". I can read: yes, no, ") == 1
    assert len(asked) == 4


@pytest.mark.parametrize("columns", [30, 40, 60, 80, 130])
def test_a_group_wraps_beside_its_counts(monkeypatch: pytest.MonkeyPatch, columns: int) -> None:
    """From 60 columns on the counts stand whole on the group's first line, each under those
    of the group above."""
    groups = [
        evals.Row("  1  ", "OnlineSecurity is No internet service or Yes", "  100 (elsewhere 38)"),
        evals.Row(
            "  2  ",
            "契約 is 一年ごとのお客様の契約 or 二年ごとのお客様の契約",
            "   24 (elsewhere 1)  has a bar",
        ),
        evals.Row("  3  ", "months_with_us_since_the_first_bill over 1", "    7 (elsewhere 1)"),
    ]
    monkeypatch.setenv("COLUMNS", str(columns))

    with cli_module.console.capture() as shown:
        cli_module._show_evals("worked out by code", [("groups", ["The base does", *groups])])

    screen = shown.get()
    whole = "".join([_HEAD, "worked out by code", "groups", "The base does", *map("".join, groups)])
    assert sorted("".join(screen.split())) == sorted("".join(whole.split()))
    lines = screen.splitlines()
    assert max(map(cell_len, lines)) <= columns
    if columns < 60:
        return
    firsts = [line.rstrip() for line in lines if line[12:].startswith(("  1", "  2", "  3"))]
    before = [line.removesuffix(row.counts) for line, row in zip(firsts, groups, strict=True)]
    widest = max(cell_len(row.words) for row in groups)
    room = columns - 12 - len(groups[1].number + groups[1].counts)
    assert {cell_len(line) for line in before} == {12 + 5 + min(widest, room)}
    assert (len(lines) == 4 + len(groups)) == (columns == 130)


def test_the_screen_loses_no_word(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Labels in square brackets, which rich reads as a style, and a terminal eighty wide."""
    sides = (made.frame(400), made.frame(200, seed=1))
    files = _files(tmp_path, *(side.assign(y="[" + side["y"] + "]") for side in sides))
    _terminal(monkeypatch)

    wide, narrow = (
        re.sub(r" in \d+ s ", " in N s ", result.output[result.output.index(_HEAD) :])
        for result in (
            _run(tmp_path, monkeypatch, _Roles([]), *files, typed="what\nno\n", columns=columns)
            for columns in (1000, 80)
        )
    )

    assert "important   Code put a bar on y = [yes], because" in wide
    assert "I can read: yes, no, " in wide
    assert "y = [no] must not get worse" in wide
    assert narrow.split() == wide.split()
    lines = narrow.partition("your data")[2].partition("yes to start")[0].splitlines()
    heads = {line[:12].strip() for line in lines[1:]}
    assert heads == {"", "main", "important", "measured", "groups"}
    assert max(map(len, narrow.splitlines())) <= 80


_LONG = "customer_left_us_within_the_next_thirty_days_after_the_bill_was_sent_out"
_STAYS = "継続中のお客様"


@functools.cache
def _wide() -> evals.Look:
    """A target with no space to break at, and labels and a column in letters that take two
    columns each."""
    names = {"yes": "解約済みのお客様", "no": _STAYS}
    sides = [
        side.assign(y=side["y"].map(names)).rename(columns={"y": _LONG, "plan": "契約の種類"})
        for side in (made.frame(400), made.frame(200, seed=1))
    ]
    return _LOOK_AT(dataset_from_frames(*sides, _LONG))


@pytest.mark.parametrize("columns", [40, 55, 80, 100, 200])
def test_the_screen_loses_no_letter_at_any_width(
    monkeypatch: pytest.MonkeyPatch, columns: int
) -> None:
    look = _wide()
    settled = evals.read_reply(f"{_LONG} = {_STAYS} must not get worse", evals.by_code(look), look)
    assert isinstance(settled, evals.Evals)
    assert settled.groups
    rows, head = evals.lines(settled, look), "as in your run of Jan 3, with your changes"
    monkeypatch.setenv("COLUMNS", str(columns))

    with cli_module.console.capture() as shown:
        cli_module._show_evals(head, rows)

    parts = (part for name, lines in rows for part in (name, *lines))
    whole = "".join([_HEAD, head, *map("".join, parts)])
    # A group's words wrap beside its counts, so the letters of a row can change places.
    assert sorted("".join(shown.get().split())) == sorted("".join(whole.split()))
    assert max(map(cell_len, shown.get().splitlines())) <= columns


def test_a_name_with_a_line_break_breaks_no_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    row = evals.Row("  1  ", "price\nin euros over 40", "  60 (elsewhere 20)")
    rows = [("main", ["f1 of left\r\n us = 1"]), ("groups", ["with left\n\tus = 1", row])]
    cli_module._show_evals("worked out by code", rows)
    cli_module._say("Done: left\nus = 1 must not get worse.")
    assert capsys.readouterr().out.splitlines()[3:] == [
        "main        f1 of left us = 1",
        "groups      with left us = 1",
        "              1  price in euros over 40  60 (elsewhere 20)",
        "Done: left us = 1 must not get worse.",
    ]


@pytest.mark.parametrize(("columns", "breaks"), [(80, True), (100, True), (130, False)])
def test_what_to_type_is_not_broken_where_it_fits_a_line(
    monkeypatch: pytest.MonkeyPatch, columns: int, breaks: bool
) -> None:
    read = "I read y = 1 as: customers who left; 0 as: customers who stayed with us."
    asks, one = "Is one of them worse?", "to say 0 where y = 1 is worse"
    other = "to say 1 where the_target_column = 0 is worse"
    add, stop = "To add one, type: y = no must not get worse", "To stop that, type: watch y = yes"
    none, wins = "No bar, because no label is rare.", "A try that finds no y = yes at all can win."
    rows = [
        ("main", [f"{read} Wrong? Type: 1 means ...", f"{asks} Type: {one}   or: {other}"]),
        ("important", [f"{none} So only the main score decides. {add}", f"{none} {wins} {stop}"]),
    ]
    monkeypatch.setenv("COLUMNS", str(columns))
    with cli_module.console.capture() as shown:
        cli_module._show_evals("worked out by code", rows)

    lines = [line[12:].strip() for line in shown.get().splitlines() if line[:12] != _HEAD[:12]]
    hints = ["Wrong? Type: 1 means ...", f"{asks} Type: {one}", f"or: {other}", add, stop]
    assert [hint in lines for hint in hints] == [breaks] * 5
    if not breaks:
        assert lines[-4:] == [line for _, said in rows for line in said]


def test_a_number_to_ask_for_is_not_broken_where_it_fits_a_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bar = "The base finds 1 of 100 of them, so this can hardly stop a try."
    asks = "You can ask for a number, such as: find at least 1 in 10 of y = yes"
    monkeypatch.setenv("COLUMNS", "80")
    with cli_module.console.capture() as shown:
        cli_module._show_evals("worked out by code", [("important", [f"{bar} {asks}"])])
    assert [line[12:].strip() for line in shown.get().splitlines()[-2:]] == [bar, asks]


def _nth(call: int, home: Any, part: str, error: Exception) -> Callable[..., Any]:
    """``part`` as it is, but for this call of it."""
    real, calls = getattr(home, part), itertools.count(1)

    def breaks(*args: Any, **kwargs: Any) -> Any:
        if next(calls) == call:
            raise error
        return real(*args, **kwargs)

    return breaks


_CHANGE = "y = no must not get worse"
_ODD = UnicodeDecodeError("utf-8", b"\xe8", 0, 1, "unexpected end of data")


@pytest.mark.parametrize(
    ("home", "part", "call", "error", "typed"),
    [
        (typer, "prompt", 1, _ODD, ""),
        (evals, "read_reply", 1, ValueError("no such column"), f"{_CHANGE}\n"),
        (evals, "can_read", 1, ValueError("no such column"), "what can I type\n"),
        (evals, "lines", 2, ValueError("no such column"), f"{_CHANGE}\n"),
        (cli_module, "_show_evals", 2, RecursionError("too deep"), f"{_CHANGE}\n"),
    ],
    ids=["half a letter", "the reading", "what can be typed", "the new screen", "the drawing"],
)
def test_a_line_that_cannot_be_done_changes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    home: Any,
    part: str,
    call: int,
    error: Exception,
    typed: str,
) -> None:
    """One line says so, the question is asked again, and the yes after it starts the run on
    what the first screen shows."""
    monkeypatch.setattr(home, part, _nth(call, home, part, error))
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)

    result = _run(
        *(tmp_path, monkeypatch, _Roles([_submits("said")]), *_yes_and_no(tmp_path)),
        typed=f"{typed}yes\n",
    )

    assert result.exit_code == 0, result.output
    assert len(asked) == 2
    ((head, _),) = _screens(result.output)
    assert head == _BY_CODE
    line = f"I could not do that ({type(error).__name__}: {error}). Nothing changed."
    assert result.output.count(line) == 1
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    kept = json.loads((folder / "evals.json").read_text())
    assert ([bar["by"] for bar in kept["bars"]], kept["by"]) == (["code"], "code")


def test_a_change_after_one_that_failed_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = _nth(2, evals, "lines", ValueError("no such column"))
    monkeypatch.setattr(evals, "lines", broken)
    _terminal(monkeypatch)
    typed = f"{_CHANGE}\n{_CHANGE}\nyes\n"
    models = _Roles([_submits("said")])

    result = _run(tmp_path, monkeypatch, models, *_yes_and_no(tmp_path), typed=typed)

    assert result.exit_code == 0, result.output
    heads = [head for head, _ in _screens(result.output)]
    assert heads == [_BY_CODE, f"{_BY_CODE}, with your changes"]
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    kept = json.loads((folder / "evals.json").read_text())
    assert ([bar["by"] for bar in kept["bars"]], kept["by"]) == (["code", "you"], "you")


def test_a_terminal_that_goes_away_starts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = OSError(5, "Input/output error")
    monkeypatch.setattr(typer, "prompt", _nth(1, typer, "prompt", gone))
    _terminal(monkeypatch)
    files, models = _yes_and_no(tmp_path), _Roles([_submits("said")])
    before = _everything(tmp_path)

    result = _run(tmp_path, monkeypatch, models, *files, typed="yes\n")

    assert result.exit_code == 1, result.output
    assert (_everything(tmp_path), models.tools) == (before, [])


@pytest.mark.parametrize(
    ("reads", "shows"), [(False, True), (True, False)], ids=["nobody types", "output to a file"]
)
def test_a_script_is_never_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: bool, shows: bool
) -> None:
    """It gets the screen a person gets, and starts."""
    files = _yes_and_no(tmp_path)
    _terminal(monkeypatch)
    person = _run(tmp_path, monkeypatch, _Roles([]), *files, typed="no\n")
    _terminal(monkeypatch, reads=reads, shows=shows)
    asked = _at_each_question(monkeypatch)

    result = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files)

    assert result.exit_code == 0, result.output
    assert asked == []
    assert _screens(result.output) == _screens(person.output)
    says = "Nobody can be asked here, so the run starts. At a terminal it waits for your yes."
    assert says in result.output.splitlines()
    assert "best: try 1 (f1 of yes = 1.0000" in result.output


def test_a_script_with_a_yes_is_told_of_that(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, reads=False, shows=False)
    result = _run(
        tmp_path, monkeypatch, _Roles([_submits("said")]), *_yes_and_no(tmp_path), "--yes"
    )
    assert result.exit_code == 0, result.output
    says = "--yes starts the run as it stands. At a terminal, leave it out to change that."
    assert says in result.output.splitlines()
    assert "Nobody can be asked" not in result.output


def test_yes_skips_the_pause_on_a_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The try calls no "no" a "yes" and gives away six of the "yes" the base finds: a better
    f1, and a loss too big to be luck."""
    table = made.table(400, 200)
    truth = table.test_target.to_numpy()
    base = evals.answers_of(made.base(table, "f1 of yes"))
    fewer = made.moved(np.where(truth == "yes", base, "no"), truth, "yes", lost=6)
    many, found = (truth == "yes").sum(), (fewer == "yes").sum()
    answers = "\n".join(fewer)
    files = _yes_and_no(tmp_path)
    _terminal(monkeypatch)
    person = _run(tmp_path, monkeypatch, _Roles([]), *files, typed="no\n")
    asked = _at_each_question(monkeypatch)

    result = _run(
        tmp_path,
        monkeypatch,
        _Roles([f"open('predictions.csv', 'w').write({answers!r})"]),
        *files,
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert asked == []
    assert _screens(result.output) == _screens(person.output)
    says = "--yes starts the run as it stands. At a terminal, leave it out to change that."
    assert says in result.output.splitlines()
    out = f"1 thrown out: finds {found} of the {many} with y = yes, the base {found + 6}"
    assert out in result.output.splitlines()
    kept = (
        f"no try was kept. Try 1 beat the base on f1 of yes ({2 * found / (found + many):.4f}) and"
        " broke a bar: it finds clearly fewer with y = yes than the base."
    )
    assert f"\n{kept}" in result.output


@pytest.mark.parametrize(
    ("table", "flags", "metric", "main"),
    [
        (
            "labels",
            ("--metric", "f1"),
            "f1 of yes",
            "f1 of y = yes, the label that sorts last, because you typed f1 and no label. For the"
            ' other, type: main is f1 of no (in a script: --metric "f1 of no").',
        ),
        ("1 and 0", ("--metric", "f1 of 0"), "f1 of 0", "f1 of y = 0, as you asked."),
        ("labels", ("--metric", "accuracy"), "accuracy", "accuracy, as you asked."),
        ("labels", ("--metric", "roc_auc"), "roc_auc", "roc_auc, as you asked."),
        (
            "labels",
            ("--average", "macro"),
            "f1_macro",
            "f1_macro, the average of f1 over both labels, as you asked.",
        ),
        ("labels", ("--average", "weighted"), "f1_weighted", "f1_weighted, as you asked."),
        ("a number", ("--metric", "rmse"), "rmse", "rmse, as you asked. The lowest wins."),
        (
            "a number",
            ("--average", "macro"),
            "mae",
            "mae, how far off a prediction of y is on average, because it reads in the unit of"
            " your column. The lowest wins.",
        ),
        (
            "a number",
            ("--average", "binary", "--metric", "rmse"),
            "rmse",
            "rmse, as you asked. The lowest wins.",
        ),
    ],
    ids=[
        *("f1", "f1 of 0", "accuracy", "roc_auc", "average macro", "average weighted"),
        *("rmse", "average macro on a number", "average binary on a number"),
    ],
)
def test_your_metric_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    flags: tuple[str, ...],
    metric: str,
    main: str,
) -> None:
    train, held = made.frame(400), made.frame(200, seed=1)
    if table == "1 and 0":
        train, held = (side.assign(y=1 * (side["y"] == "yes")) for side in (train, held))
    elif table == "a number":
        train, held = (side.assign(y=100 + 10 * side["x"] + side["z"]) for side in (train, held))
    files = _files(tmp_path, train, held)

    result = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files, *flags)

    assert result.exit_code == 0, result.output
    ((_, lines),) = _screens(result.output)
    assert f"main        {main}" in lines
    assert f"Running on tabular-model; target='y', metric={metric}, mode=" in result.output
    assert "base failed" not in result.output
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    assert json.loads((folder / "evals.json").read_text())["main"] == metric


_AB, _AZ = ["a", "b"] * 30, ["a", "z"] * 30
_NOBODY_LEARNS_Z = (
    "no training rows hold 'z', the label f1 scores when none is picked, so it cannot be learned."
    ' Pick one: --metric "f1 of a"'
)


@pytest.mark.parametrize(
    ("train", "held", "flags", "why", "looks"),
    [
        (_AB, _AB, ("--metric", "rmse"), "rmse scores numbers, and 'y' has 2 text labels", 0),
        (
            _AB,
            ["a", "b", "z"] * 20,
            ("--metric", "roc_auc"),
            "roc_auc reads a probability for each label, so the training rows and the holdout have"
            " to hold the same ones, and only one of them has 'z'",
            0,
        ),
        (
            ["a"] * 60,
            _AB,
            (),
            "every training row is 'a', so there is nothing to learn; the training rows need"
            " another label too",
            0,
        ),
        (
            _AB,
            ["a"] * 60,
            (),
            "every holdout row is 'a', so no score can tell a good model from one that always says"
            " it; the holdout needs rows of another label too",
            0,
        ),
        (
            _AB,
            ["y", "z"] * 30,
            (),
            "no training row has a label the holdout has, so nothing learned from them can be scored",
            0,
        ),
        (_AB, _AZ, (), _NOBODY_LEARNS_Z, 1),
    ],
    ids=[
        *("rmse on labels", "roc_auc", "one label to learn", "one held out", "none in common"),
        "no evals to start on",
    ],
)
def test_a_table_nothing_can_score_is_refused_as_on_day_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train: list[str],
    held: list[str],
    flags: tuple[str, ...],
    why: str,
    looks: int,
) -> None:
    """All but the last are refused before the data is looked at. That one starts on a score
    the evals pick, and here they cannot be worked out."""
    looked: list[Any] = []

    def broken(*args: Any) -> Any:
        looked.append(args)
        raise ValueError("no such column")

    monkeypatch.setattr(evals, "look_at", broken)
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    files = _files(tmp_path, *_counted(train, held))
    models = _Roles([_submits("said")])
    before = _everything(tmp_path)

    result = _run(tmp_path, monkeypatch, models, *files, *flags, typed="yes\n")

    assert result.exit_code == 2, result.output
    assert f"Invalid value: --metric: {why}" in _plain(result.output)
    assert (len(looked), asked) == (looks, [])
    assert (_everything(tmp_path), models.tools) == (before, [])


_FOR_A_NUMBER = "for a number use --metric mae, rmse or r2"
_NONE_SHARED = "no training row has a 'y' the holdout has"
_BY_HAND = "split those rows yourself and pass --train and --holdout"
_FEWER = "pick a --target with fewer different answers"
_FOR_LABELS_FEWER = f"{_FOR_A_NUMBER}; for labels {_FEWER}"
_PRICES = [*range(900, 1060)], [*range(1060, 1100)]
_YEARS = [*range(2000, 2015)] * 10, [*range(2015, 2020)] * 8
_STARS = [1 + x % 5 for x in range(160)], [4.5, *(1 + x % 5 for x in range(39))]


@pytest.mark.parametrize(
    ("table", "flags", "why", "instead", "then"),
    [
        (
            _PRICES,
            ("--metric", "f1"),
            f"--metric: f1 scores labels, and {_NONE_SHARED}",
            _FOR_A_NUMBER,
            ("--metric", "mae"),
        ),
        (
            _PRICES,
            ("--labels-as", "classes"),
            f"--labels-as: classes repeat from row to row, and {_NONE_SHARED}",
            "for a number use --labels-as numbers",
            ("--labels-as", "numbers"),
        ),
        (
            _PRICES,
            ("--labels-as", "classes", "--metric", "accuracy"),
            f"--metric: accuracy scores labels, and {_NONE_SHARED}",
            f"{_FOR_A_NUMBER} and leave --labels-as out",
            ("--metric", "r2"),
        ),
        (
            _YEARS,
            (),
            f"'y' is read as labels (15 distinct integer values), and {_NONE_SHARED}",
            _FOR_A_NUMBER,
            ("--metric", "rmse"),
        ),
        (
            _YEARS,
            ("--average", "binary"),
            f"'y' is read as labels (15 distinct integer values), and {_NONE_SHARED}",
            _FOR_A_NUMBER,
            ("--average", "binary", "--metric", "mae"),
        ),
        (
            _STARS,
            (),
            "'y' is read as labels (5 distinct integer values), and the holdout's 'y' has 6"
            " distinct numbers with fractional values",
            _FOR_A_NUMBER,
            ("--metric", "mae"),
        ),
        (
            _STARS,
            ("--metric", "accuracy"),
            "--metric: accuracy scores labels, and the holdout's 'y' has 6 distinct numbers with"
            " fractional values",
            _FOR_A_NUMBER,
            ("--metric", "r2"),
        ),
    ],
    ids=[
        *("prices", "prices as classes", "both flags", "years to come", "with an average"),
        *("half a star held out", "half a star and a metric"),
    ],
)
def test_a_number_no_try_can_be_scored_on_as_a_label_is_refused_with_what_to_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: tuple[list[float], list[float]],
    flags: tuple[str, ...],
    why: str,
    instead: str,
    then: tuple[str, ...],
) -> None:
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    files = _files(tmp_path, *_counted(*table))
    before = _everything(tmp_path)
    models = _Roles([_submits("a")])

    result = _run(tmp_path, monkeypatch, models, *files, *flags, typed="yes\n")

    assert result.exit_code == 2, result.output
    assert _plain(result.output).endswith(f"Invalid value: {why}; {instead}")
    assert (asked, _everything(tmp_path), models.tools) == ([], before, [])

    result = _run(tmp_path, monkeypatch, models, *files, *then, typed="no\n")

    assert result.exit_code == 1, result.output
    assert (len(asked), len(_screens(result.output))) == (1, 1)


_AMOUNTS = [0] * 90 + [*range(500, 610)]
_NAMES = [f"home {x}" for x in range(200)]
_NAME_OR_NONE = ["none"] * 90 + _NAMES[:110]


@pytest.mark.parametrize(
    ("y", "flags", "why", "instead", "ways_out"),
    [
        ([*range(900, 1100)], ("--metric", "f1"), 200, _FOR_LABELS_FEWER, [("--metric", "mae")]),
        (
            [*range(900, 1100)],
            ("--labels-as", "classes"),
            200,
            f"for a number use --labels-as numbers; for labels {_FEWER}",
            [("--labels-as", "numbers")],
        ),
        (
            _AMOUNTS,
            ("--metric", "f1 of 0"),
            111,
            f"{_FOR_A_NUMBER}; for labels {_BY_HAND}",
            [("--metric", "rmse"), None],
        ),
        (
            _AMOUNTS,
            ("--metric", "accuracy", "--labels-as", "classes"),
            111,
            f"{_FOR_A_NUMBER} and leave --labels-as out; for labels {_BY_HAND}",
            [("--metric", "r2"), None],
        ),
        (_AMOUNTS, ("--metric", "log_loss"), 111, _FOR_LABELS_FEWER, [("--metric", "mae")]),
        (
            _AMOUNTS,
            ("--spec", "--metric", "f1"),
            111,
            _FOR_LABELS_FEWER,
            [("--spec", "--metric", "mae")],
        ),
        (_NAMES, (), 200, _FEWER, []),
        (_NAME_OR_NONE, (), 111, _BY_HAND, [None]),
        (_NAME_OR_NONE, ("--metric", "accuracy"), 111, _BY_HAND, [None]),
        (_NAME_OR_NONE, ("--metric", "f1 of none"), 111, _FEWER, []),
        (_NAME_OR_NONE, ("--metric", "roc_auc"), 111, _FEWER, []),
        (_NAME_OR_NONE, ("--spec",), 111, _FEWER, []),
        (
            [1 + x % 9 / 2 for x in range(200)],
            ("--metric", "f1"),
            "--metric: f1 scores labels, and 'y' has 9 distinct numbers with fractional values",
            _FOR_A_NUMBER,
            [("--metric", "rmse")],
        ),
    ],
    ids=[
        *("prices", "prices as classes", "an amount or 0", "both flags", "an amount's odds"),
        *("an amount with --spec", "names", "a name or none", "and a metric", "and its label"),
        *("and its odds", "and --spec", "half stars"),
    ],
)
def test_one_file_that_cannot_be_split_by_label_is_refused_with_each_way_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    y: list[Any],
    flags: tuple[str, ...],
    why: int | str,
    instead: str,
    ways_out: list[tuple[str, ...] | None],
) -> None:
    """``ways_out``: the flags the message offers, or None for the rows split by hand."""
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    (table,) = _counted(y)
    table.to_csv(tmp_path / "all.csv", index=False)
    by_hand = _files(tmp_path, table[table["a"] % 5 > 0], table[table["a"] % 5 == 0])
    before = _everything(tmp_path)
    models = _Roles([_submits("a")])
    if isinstance(why, int):
        why = (
            f"the data could not be split as given: 'y' has {why} different answers in 200 rows,"
            " too many for a split to have each on both sides"
        )

    result = _run(tmp_path, monkeypatch, models, "--data", "all.csv", *flags, typed="yes\n")

    assert result.exit_code == 2, result.output
    assert _plain(result.output).endswith(f"Invalid value: {why}; {instead}")
    assert (asked, _everything(tmp_path), models.tools) == ([], before, [])

    for way_out in ways_out:
        again = [*by_hand, *flags] if way_out is None else ["--data", "all.csv", *way_out]
        result = _run(tmp_path, monkeypatch, models, *again, typed="no\n")
        assert result.exit_code == 1, result.output
        assert len(_screens(result.output)) == 1


_PAID = [0] * 70 + [*range(500, 590)]


@pytest.mark.parametrize(
    ("train", "held", "flags", "says"),
    [
        (
            _PAID,
            [0] * 19 + [700] * 10 + [*range(710, 721)],
            ("--metric", "accuracy"),
            f"21 of the 40 holdout rows have a 'y' no training row has, so no try can get them"
            f" right; {_FOR_A_NUMBER}",
        ),
        (_PAID, [0] * 20 + [*range(700, 720)], ("--metric", "accuracy"), None),
        (_PAID, [0] * 10 + [*range(700, 730)], ("--metric", "f1 of 0"), None),
        (
            _PAID,
            [0, *range(500, 510), *range(700, 729)],
            ("--metric", "accuracy", "--labels-as", "classes"),
            f"29 of the 40 holdout rows have a 'y' no training row has, so no try can get them"
            f" right; {_FOR_A_NUMBER} and leave --labels-as out",
        ),
        (
            [*range(12)],
            [*range(9, 18)],
            (),
            f"6 of the 9 holdout rows have a 'y' no training row has, so no try can get them"
            f" right; {_FOR_A_NUMBER}",
        ),
        (_PAID, [*range(700, 740)], ("--metric", "mae"), None),
        (["a", "b"] * 80, ["a", "b", "c", "d", "e"] * 8, (), None),
    ],
    ids=[
        *("an amount or 0", "half of them", "one label", "as classes", "no flag"),
        *("as a number", "words"),
    ],
)
def test_a_table_is_told_how_many_numbers_no_try_can_get_right(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train: list[Any],
    held: list[Any],
    flags: tuple[str, ...],
    says: str | None,
) -> None:
    """It starts all the same: an id that stands on two rows can be scored. The score of one
    label can be perfect, so there nothing is said."""
    _terminal(monkeypatch)
    files = _files(tmp_path, *_counted(train, held))
    result = _run(tmp_path, monkeypatch, _Roles([]), *files, *flags, typed="no\n")
    assert result.exit_code == 1, result.output
    assert len(_screens(result.output)) == 1
    told = [line for line in result.output.splitlines() if "no try can get them right" in line]
    assert told == ([] if says is None else [says])


def test_words_for_a_prompt_run_are_split_by_hand_with_the_flag_that_scores_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = pd.DataFrame({"trap": "no", "said": _NAMES, "y": _NAMES})
    table.to_csv(tmp_path / "all.csv", index=False)
    flags = ("--task", "Say it again", "--target-model", "fake", "--metric", "accuracy")
    refused = _run(tmp_path, monkeypatch, _Models([]), "--data", "all.csv", *flags)
    assert refused.exit_code == 2, refused.output
    assert _plain(refused.output).endswith(
        f"{_BY_HAND}, and --allow-free-text, as each answer has to match word for word"
    )
    label = ("--metric", "f1 of home 3")
    refused = _run(tmp_path, monkeypatch, _Models([]), "--data", "all.csv", *flags[:4], *label)
    assert refused.exit_code == 2, refused.output
    assert _plain(refused.output).endswith(f"for a split to have each on both sides; {_FEWER}")

    rows = table.index % 5
    files = _files(tmp_path, table[rows > 0], table[rows == 0])
    result = _run(
        tmp_path, monkeypatch, _Models([_asks("said")]), *files, "--allow-free-text", *flags
    )
    assert result.exit_code == 0, result.output
    assert "best: try 1 (accuracy=1.0000" in result.output


def test_a_prompt_run_can_be_right_on_a_number_it_has_not_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It works the answer out from the row, so there the split of your own is the way."""
    table = pd.DataFrame({"trap": 7000, "many": range(60), "y": range(60)})
    table.to_csv(tmp_path / "all.csv", index=False)
    flags = ("--task", "How many are there?", "--target-model", "fake", "--metric", "accuracy")
    result = _run(tmp_path, monkeypatch, _Models([]), "--data", "all.csv", *flags)
    assert result.exit_code == 2, result.output
    assert _plain(result.output).endswith(f"for a split to have each on both sides; {_BY_HAND}")

    files = _files(tmp_path, table[table["many"] % 5 > 0], table[table["many"] % 5 == 0])
    result = _run(tmp_path, monkeypatch, _Models([_asks("many")]), *files, *flags)
    assert result.exit_code == 0, result.output
    assert "best: try 1 (accuracy=1.0000" in result.output


def test_infinity_among_the_stars_is_corrected_before_they_are_scored_as_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _files(tmp_path, *_counted([math.inf, *_STARS[0][1:]], _STARS[0][:40]))
    result = _run(tmp_path, monkeypatch, _Roles([]), *files, "--metric", "accuracy")
    assert result.exit_code == 2, result.output
    assert _plain(result.output).endswith(
        "--metric: accuracy scores labels, and 'y' has 6 distinct numbers with fractional values;"
        " for a number correct the 1 row that holds none and use --metric mae, rmse or r2"
    )


_ASK = ["call us", *range(900, 1059)]
_READ_IT = ("--task", "Read it", "--target-model", "fake", "--metric", "mae")


@pytest.mark.parametrize(
    ("train", "held", "flags", "rows"),
    [
        (_PRICES[0], ["call us", "1,200", *range(38)], (), 2),
        (_PRICES[0], ["call us", "1,200", *range(38)], ("--metric", "rmse"), 2),
        (_PRICES[0], ["call us", *range(39)], _READ_IT, 1),
        (_PRICES[0], [math.inf, *range(39)], (), 1),
        ([-math.inf, *range(900, 1059)], _PRICES[1], (), 1),
        (_ASK, _PRICES[1], ("--metric", "mae"), 1),
        (_ASK, _PRICES[1], _READ_IT, 1),
        (_ASK, ["call us", *range(39)], ("--metric", "mae"), 2),
        (["1_000", *range(900, 1059)], ["850\u00a0", *range(39)], ("--metric", "mae"), 1),
        (_ASK, ["call us", "850\u00a0", *range(38)], ("--metric", "mae"), 2),
        ([f"{x}\u00a0" for x in range(900, 1060)], _PRICES[1], ("--metric", "mae"), 160),
        (["call us"] * 99 + [*range(61)], _PRICES[1], ("--metric", "mae"), 99),
        (["ask"] * 80 + [*range(80)], ["ask"] * 20 + [*range(20)], ("--metric", "mae"), None),
        ([10**23 + x for x in range(160)], _PRICES[1], ("--metric", "mae"), None),
    ],
    ids=[
        *("held out", "held out from a score", "held out from a prompt", "infinity held out"),
        *("infinity to learn from", "to learn from", "a prompt's examples", "on both sides"),
        *("text to pandas alone", "a word and a number with a space held out"),
        "each of them text to pandas alone",
        *("just under half", "half of the rows", "too long for a number"),
    ],
)
def test_a_row_without_a_number_is_refused_before_the_question(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train: list[Any],
    held: list[Any],
    flags: tuple[str, ...],
    rows: int | None,
) -> None:
    """``rows``: how many hold none, or None where the column is one of text."""
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    files = _files(tmp_path, *_counted(train, held))
    before = _everything(tmp_path)
    models = _Roles([_submits("a")])

    result = _run(tmp_path, monkeypatch, models, *files, *flags, typed="yes\n")

    assert result.exit_code == 2, result.output
    why = f"--metric: mae scores numbers, and 'y' has {len(set(train))} text labels"
    if rows is not None:
        why = (
            f"'y' is not a number in {rows} of the 200 rows, and no model can learn from such a row"
            " or be scored on it; correct each or take it out, and start again"
        )
    assert _plain(result.output).endswith(f"Invalid value: {why}")
    assert (asked, _everything(tmp_path), models.tools) == ([], before, [])


def test_one_file_is_told_of_each_odd_row_whichever_side_the_split_puts_it_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a row taken out the split falls another way, and a model may learn from any."""
    (table,) = _counted([f"{x}\u00a0" if x % 10 == 0 else x for x in range(900, 1100)])
    table.to_csv(tmp_path / "all.csv", index=False)
    flags = ("--data", "all.csv", "--metric", "mae")
    refused = _run(tmp_path, monkeypatch, _Roles([]), *flags, "--yes")
    assert refused.exit_code == 2, refused.output
    assert "'y' is not a number in 20 of the 200 rows" in _plain(refused.output)


@pytest.mark.parametrize(
    ("flags", "score"),
    [((), "  160.0060  "), (("--metric", "max_error"), "  169.4833  ")],
    ids=["no flag", "a score that takes no text"],
)
def test_a_held_out_number_beside_a_space_is_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...], score: str
) -> None:
    """No model learns from it, and every score reads it as the number it is."""
    scores = []
    for first in (1060, "1060\u00a0", "1_060"):
        files = _files(tmp_path, *_counted(_PRICES[0], [first, *_PRICES[1][1:]]))
        result = _run(tmp_path, monkeypatch, _Roles([_submits("a")]), *files, *flags, "--yes")
        assert result.exit_code == 0, result.output
        scores.append(result.output.partition("Run summary, ")[2].partition("every score")[0])
    assert score in scores[0]
    assert scores[1:] == scores[:1] * 2


def test_a_prompt_is_scored_on_a_held_out_number_beside_a_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every holdout row was answered and paid for, and then nothing could be scored."""
    table = pd.DataFrame({"trap": 1030, "many": range(1000, 1060), "y": range(1000, 1060)})
    held = table[1::5].astype({"y": object})
    held.loc[[1, 6], "y"] = "1_001", "1006\u00a0"
    files = _files(tmp_path, table.drop(held.index), held)
    flags = ("--task", "How many are there?", "--target-model", "fake", "--metric", "mae")

    result = _run(tmp_path, monkeypatch, _Counts([_asks("many")]), *files, *flags)

    assert result.exit_code == 0, result.output
    assert "best: try 1 (mae=0.0000" in result.output


@pytest.mark.parametrize(
    ("train", "held", "flags", "said", "correct"),
    [
        (_ASK, _PRICES[1], (), "'y' is read as labels (160 text labels)", 1),
        (_ASK, _PRICES[1], ("--metric", "f1"), "--metric: f1 scores labels", 1),
        (_ASK, ["ask", *_PRICES[1][1:]], (), "'y' is read as labels (160 text labels)", 2),
        (
            _PRICES[0],
            ["1060\u00a0", *_PRICES[1][1:]],
            ("--metric", "f1"),
            "--metric: f1 scores labels",
            0,
        ),
    ],
    ids=["a word", "a word and a metric", "a word on each side", "a space held out"],
)
def test_prices_with_a_word_among_them_in_two_files_are_told_what_to_correct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train: list[Any],
    held: list[Any],
    flags: tuple[str, ...],
    said: str,
    correct: int,
) -> None:
    """The word makes the column one of text, and no price of one file is in the other."""
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    files = _files(tmp_path, *_counted(train, held))
    refused = _run(tmp_path, monkeypatch, _Roles([]), *files, *flags, typed="yes\n")
    assert refused.exit_code == 2, refused.output
    rows = {0: "", 1: "correct the 1 row that holds none and ", 2: "correct the 2 rows that hold"}
    use = f"{rows[correct]}{' none and ' if correct == 2 else ''}use --metric mae, rmse or r2"
    assert _plain(refused.output).endswith(
        f"Invalid value: {said}, and {_NONE_SHARED}; for a number {use}"
    )
    assert asked == []

    numbers = [[1000 if x in ("call us", "ask") else x for x in side] for side in (train, held)]
    files = _files(tmp_path, *_counted(*numbers))
    result = _run(tmp_path, monkeypatch, _Roles([]), *files, "--metric", "mae", typed="no\n")
    assert result.exit_code == 1, result.output
    assert len(_screens(result.output)) == 1


@pytest.mark.parametrize(
    ("odd", "correct", "flags", "labels"),
    [
        (["ask"], "the 1 row that holds none", (), _FEWER),
        (["ask", None, "inf"], "the 3 rows that hold none", ("--metric", "f1"), _FEWER),
        (["ask", "850\u00a0"], "the 2 rows that hold none", ("--metric", "f1"), _FEWER),
        ([f"{x}\u00a0" for x in range(150)], "the 150 rows that hold none", (), _FEWER),
        ([None, None], "the 2 rows that hold none", ("--metric", "f1"), _FEWER),
        (
            ["ask"],
            "the 1 row that holds none",
            ("--task", "Read it", "--target-model", "fake"),
            f"{_BY_HAND}, and --allow-free-text, as each answer has to match word for word",
        ),
    ],
    ids=["a word", "of each kind", "a space from a web page", "in most", "empty cells", "a prompt"],
)
def test_a_row_without_a_price_in_one_file_is_what_to_correct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    odd: list[str | None],
    correct: str,
    flags: tuple[str, ...],
    labels: str,
) -> None:
    """One word, and pandas reads the whole column as text. It may be an answer held out, so it
    is counted and not printed."""
    _terminal(monkeypatch)
    (table,) = _counted([*odd, *range(900, 1100 - len(odd))])
    table.to_csv(tmp_path / "all.csv", index=False)
    refused = _run(tmp_path, monkeypatch, _Roles([]), "--data", "all.csv", *flags, typed="yes\n")
    assert refused.exit_code == 2, refused.output
    given = table["y"].count()
    rows = "200 rows" if given == 200 else f"the {given} of its 200 rows that have one"
    assert _plain(refused.output).endswith(
        f"'y' has {given} different answers in {rows}, too many for a split to have each on both"
        f" sides; for a number correct {correct} and use --metric mae, rmse or r2; for labels"
        f" {labels}"
    )

    table.iloc[: len(odd), 1] = 800
    table.to_csv(tmp_path / "all.csv", index=False)
    score = ("--metric", "mae")
    result = _run(tmp_path, monkeypatch, _Roles([]), "--data", "all.csv", *score, typed="no\n")
    assert result.exit_code == 1, result.output
    assert len(_screens(result.output)) == 1


@pytest.mark.parametrize("flags", [(), ("--metric", "rmse"), ("--spec",)], ids=str)
@pytest.mark.parametrize("held_out", [False, True], ids=["to learn from", "held out"])
def test_a_table_with_a_number_missing_is_refused_before_the_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held_out: bool, flags: tuple[str, ...]
) -> None:
    """The base cannot learn from such a row or be scored on it, so no yes could start it."""
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    table = pd.DataFrame({"x": range(200), "y": [x * 1.5 for x in range(200)]})
    table.to_csv(tmp_path / "all.csv", index=False)
    split = load_csv(tmp_path / "all.csv", "y")
    empty = (split.test_target if held_out else split.train_target).index[:3]
    table.loc[empty, "y"] = None
    table.to_csv(tmp_path / "all.csv", index=False)
    before = _everything(tmp_path)

    models = _Roles([_submits("x")])
    result = _run(
        tmp_path, monkeypatch, models, "--data", "all.csv", "--target", "y", *flags, typed="yes\n"
    )

    assert result.exit_code == 2, result.output
    assert (
        "Invalid value: 'y' is empty in 3 of the 200 rows, and no model can learn from such a row"
        " or be scored on it; take them out and start again" in _plain(result.output)
    )
    assert (asked, _everything(tmp_path), models.tools) == ([], before, [])


@pytest.mark.parametrize(
    "flags",
    [(), ("--metric", "f1 of 1"), ("--spec",), ("--task", "Say it", "--target-model", "fake")],
    ids=["no flag", "a label", "--spec", "a prompt"],
)
@pytest.mark.parametrize("y", [[None, "0", "1"], [None, "0", "1", "2 or more"]], ids=str)
def test_one_file_with_a_label_missing_is_refused_with_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, y: list[str | None], flags: tuple[str, ...]
) -> None:
    """It ended in scikit-learn's own words: "Input contains NaN"."""
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    (table,) = _counted([y[x % len(y)] if x < 9 else y[1 + x % (len(y) - 1)] for x in range(200)])
    table.to_csv(tmp_path / "all.csv", index=False)
    before, models = _everything(tmp_path), _Roles([_submits("a")])

    result = _run(tmp_path, monkeypatch, models, "--data", "all.csv", *flags, typed="yes\n")

    assert result.exit_code == 2, result.output
    assert _plain(result.output).endswith(
        "Invalid value: the data could not be split as given: 'y' is empty in 3 of the 200 rows,"
        " and no model can learn from such a row or be scored on it; take them out and start again;"
        " a label written None, NA, N/A or null reads as empty too, so write it as another word"
    )
    assert (asked, _everything(tmp_path), models.tools) == ([], before, [])


class _Counts(_Models):
    """The model under test, where the answer is a number."""

    def _reply(self, tool: str, messages: Any) -> tuple[str, dict[str, Any]]:
        name, said = super()._reply(tool, messages)
        return name, {"value": float(said["value"])} if tool == "answer" else said


def test_a_prompt_run_goes_on_past_a_number_missing_in_its_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As on Day 1: the prompt is scored on the holdout rows, and none of those is empty."""
    _terminal(monkeypatch)
    table = pd.DataFrame({"trap": 30, "many": range(60), "y": [float(x) for x in range(60)]})
    table.to_csv(tmp_path / "all.csv", index=False)
    (row, *_) = load_csv(tmp_path / "all.csv", "y").train_target.index
    table.loc[row, "y"] = None
    table.to_csv(tmp_path / "all.csv", index=False)
    flags = ("--task", "How many are there?", "--target-model", "fake", "--metric", "mae")

    models = _Counts([_asks("many")])
    files = ("--data", "all.csv", "--target", "y")
    result = _run(tmp_path, monkeypatch, models, *files, *flags, typed="yes\n")

    assert result.exit_code == 0, result.output
    assert "Run summary, 12 holdout rows. main: mae" in result.output
    assert "best: try 1 (mae=2.2500" in result.output


@pytest.mark.parametrize("score", [(), ("--metric", "mae")], ids=["no flag", "mae"])
def test_a_prompt_run_with_a_held_out_number_missing_is_refused_before_a_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, score: tuple[str, ...]
) -> None:
    """Every holdout row was answered and paid for, and then nothing could be scored."""
    table = pd.DataFrame({"trap": 30, "many": range(60), "y": [x + 0.5 for x in range(60)]})
    table.to_csv(tmp_path / "all.csv", index=False)
    table.loc[load_csv(tmp_path / "all.csv", "y").test_target.index[:2], "y"] = None
    table.to_csv(tmp_path / "all.csv", index=False)
    flags = ("--task", "How many are there?", "--target-model", "fake", *score)

    models = _Roles([_asks("many")])
    result = _run(tmp_path, monkeypatch, models, "--data", "all.csv", "--target", "y", *flags)

    assert result.exit_code == 2, result.output
    assert _plain(result.output).endswith(
        "Invalid value: 'y' is empty in 2 of the 60 rows, and no model can learn from such a row or"
        " be scored on it; take them out and start again"
    )
    assert models.tools == []


@pytest.mark.parametrize("yes", [(), ("--yes",)], ids=["alone", "with --yes"])
def test_a_prompt_run_asks_and_counts_as_a_table_run_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yes: tuple[str, ...]
) -> None:
    """With no model fitted on its rows and no line of its own on whose number it is."""
    _terminal(monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(typer, "prompt", lambda text, **_: asked.append(text) or "yes")
    looked: list[Any] = []
    monkeypatch.setattr(evals, "look_at", lambda *args: looked.append(args))
    monkeypatch.setattr(weak_spots, "first_answers", lambda *args: looked.append(args))
    train, held = map(str, _spam_files(tmp_path))
    flags = ("--train", train, "--holdout", held, *_IS_IT_SPAM, "--metric", "f1", *yes)
    result = _run(tmp_path, monkeypatch, _Models([_asks("many")]), *flags)
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()

    assert result.exit_code == 0, result.output
    question = "yes to start, no to stop, or type a change (--yes skips this)"
    assert (asked, looked) == ([question][: not yes], [])
    ((_, lines),) = _screens(result.output)
    main = "f1 of y = spam, the label your task names, because you typed f1 and no label."
    assert main in " ".join(" ".join(lines).split())
    assert "of the 12 holdout rows have" not in result.output
    assert "best: try 1" in result.output
    assert re.search(r"^rows each try got right +rows ", result.output, re.MULTILINE)
    written = {path.name for path in folder.iterdir()}
    assert {"leaderboard.csv", "evals.json", "leaderboard_by_group.csv"} <= written


@pytest.mark.parametrize("yes", [(), ("--yes",)], ids=["alone", "with --yes"])
def test_a_photo_run_is_as_on_day_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yes: tuple[str, ...]
) -> None:
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    looked: list[Any] = []
    monkeypatch.setattr(evals, "look_at", lambda *args: looked.append(args))
    monkeypatch.setattr(cli_module, "_eval_builder", lambda *args, **given: looked.append(args))
    flags = ("--metric", "f1", *yes)
    result, folder = _a_picture_winner(tmp_path, monkeypatch, *flags)

    assert result.exit_code == 0, result.output
    assert (asked, looked, _screens(result.output)) == ([], [], [])
    whose = (
        "f1 of spam: 3 of the 12 holdout rows have label = 'spam', the label that sorts last."
        ' For the other label: --metric "f1 of ham"'
    )
    assert whose in result.output.splitlines()
    assert "best: try 1" in result.output
    assert "rows each try got right" not in result.output
    written = {path.name for path in folder.iterdir()}
    assert "leaderboard.csv" in written
    assert written.isdisjoint({"evals.json", "leaderboard_by_group.csv"})


_BROKE = "ValueError: no such column"


@pytest.mark.parametrize(
    ("home", "part", "says", "best"),
    [
        (profile, "study", _BROKE, "f1 of yes = 1.0000"),
        (
            weak_spots,
            "first_answers",
            f"groups      None could be looked for, because the base could not be asked: {_BROKE}\n",
            "f1 of yes = 1.0000",
        ),
        (weak_spots, "find", _BROKE, "f1 of yes = 1.0000"),
        (
            evals,
            "look_at",
            f"the evals could not be worked out ({_BROKE}), so only the main score decides in this"
            " run\n",
            "accuracy=1.0000",
        ),
        (
            evals,
            "lines",
            f"the evals could not be worked out ({_BROKE}), so only the main score decides in this"
            " run\n",
            "accuracy=1.0000",
        ),
    ],
    ids=["the study", "the base's answers", "the groups", "everywhere", "the first screen"],
)
def test_a_table_the_first_model_cannot_fit_still_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    home: ModuleType,
    part: str,
    says: str,
    best: str,
) -> None:
    """With no evals at all nothing is asked, and the Researcher picks the score as on Day 1."""

    def broken(*args: Any) -> Any:
        raise ValueError("no such column")

    monkeypatch.setattr(evals, "look_at", _LOOK_AT)
    monkeypatch.setattr(home, part, broken)
    _terminal(monkeypatch)
    asked = _at_each_question(monkeypatch)
    judged = part not in {"look_at", "lines"}
    typed = "yes\n" if judged else None
    files = _yes_and_no(tmp_path)

    result = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files, typed=typed)

    assert result.exit_code == 0, result.output
    assert f"\nbest: try 1 ({best}" in result.output
    assert len(asked) == judged
    before_the_start = result.output.partition("\nRunning on ")[0]
    assert says in re.sub(r" +\n", "\n", before_the_start)


@pytest.mark.parametrize(
    ("train", "held", "why", "main"),
    [
        (
            ["a", "b", "c"] * 20,
            _AB,
            "the holdout holds 2 of the 3 training labels, so it would be scored as two; add holdout"
            ' rows of the missing ones, or score one label, as in --metric "f1 of b"',
            "f1_macro, the average of f1 over the labels, so a rare label counts as much as a"
            " common one.",
        ),
        (
            _AB,
            _AZ,
            _NOBODY_LEARNS_Z,
            "f1_macro, the average of f1 over both labels, because y = b has too few holdout rows"
            " for an f1 of its own.",
        ),
    ],
    ids=["two of three labels held out", "a held out label nobody can learn"],
)
def test_the_two_odd_files_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train: list[str],
    held: list[str],
    why: str,
    main: str,
) -> None:
    """With f1 typed they are refused as before, and what the refusal says to type starts."""
    files = _files(tmp_path, *_counted(train, held))

    started = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files)

    assert started.exit_code == 0, started.output
    ((_, lines),) = _screens(started.output)
    assert f"main        {main}" in lines
    assert "Run summary, 60 holdout rows. main: f1_macro, higher is better" in started.output
    before = _everything(tmp_path)

    refused = _run(tmp_path, monkeypatch, _Roles([]), *files, "--metric", "f1")

    assert refused.exit_code == 2, refused.output
    assert f"Invalid value: --metric: {why}" in _plain(refused.output)
    assert _everything(tmp_path) == before
    (way_out,) = re.findall(r'--metric "(.+)"', _plain(refused.output))

    again = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files, "--metric", way_out)

    assert again.exit_code == 0, again.output
    assert f"Run summary, 60 holdout rows. main: {way_out}, higher is better" in again.output


def test_free_text_names_no_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Four holdout answers stand in training too, and the try gets those right. No line typed
    here is a whole label, so any label in the output was put there by the run."""
    known = [f"known {i:02}" for i in range(20)]
    held = known[10:14] + [f"sealed {i:02}" for i in range(16)]
    files = _files(tmp_path, *_counted(known, held), said=known[10:14] + known[:1] * 16)
    _terminal(monkeypatch)
    typed = [
        *("group 1 must not get worse", "y = known must not get worse", "drop the bar"),
        *("find at least 1 in 10 of y = sealed", "main is f1 of sealed", "main is f1"),
        *("what can I type", "main is accuracy", "yes", ""),
    ]

    result = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files, typed="\n".join(typed))

    assert result.exit_code == 0, result.output
    assert len(_screens(result.output)) == 4
    why = (
        "important   No bar and no group, because y reads as free text: a label is then an answer"
        " of the sealed holdout, so none is named."
    )
    assert why in _screens(result.output)[0][1]
    assert "\nbest: try 1 (accuracy=0.2000" in result.output
    label = r"(?:known|sealed) \d\d"
    assert re.findall(label, result.output) == []
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    own = {"train.csv", "holdout.csv", "best.ipynb"}
    written = {path.name: path.read_text() for path in folder.iterdir() if path.name not in own}
    assert {"best.json", "evals.json", "leaderboard.csv"} <= set(written)
    assert {name: re.findall(label, text) for name, text in written.items()} == {
        name: [] for name in written
    }
    assert b"sealed " not in (tmp_path / ".iterate" / "memory.db").read_bytes()


@pytest.fixture
def _in_india(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with monkeypatch.context() as clock:
        clock.setenv("TZ", "Asia/Kolkata")
        time.tzset()
        yield
    time.tzset()


@pytest.mark.usefixtures("_in_india")
@pytest.mark.parametrize(
    ("typed", "kept", "head", "line"),
    [
        ("y = no must not get worse\n", {}, "as in your run of Jan 3", ""),
        ("", {}, "as in your run of Jan 3", ""),
        ("", {"main": "accuracy"}, _BY_CODE, ""),
        (
            "y = no must not get worse\n",
            {"bars": [{}]},
            _BY_CODE,
            "the evals of your last run here could not be read ('label'), so these are new",
        ),
    ],
    ids=["a change typed", "nothing typed", "code picks another score now", "nobody can read them"],
)
def test_the_next_run_comes_up_with_the_same_evals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: str,
    kept: dict[str, Any],
    head: str,
    line: str,
) -> None:
    """The first run was on the evening of January 2 in London, when it was January 3 here.
    ``kept``: what the memory holds in place of what that run wrote."""
    _terminal(monkeypatch)
    files = _yes_and_no(tmp_path)
    first = _run(tmp_path, monkeypatch, _Roles([_submits("said")]), *files, typed=f"{typed}yes\n")
    assert first.exit_code == 0, first.output
    with sqlite3.connect(tmp_path / ".iterate" / "memory.db") as db:
        ((stored,),) = db.execute("SELECT evals_json FROM run_evals")
        db.execute(
            "UPDATE run_evals SET evals_json = ?, created_at = '2027-01-02T20:00:00+00:00'",
            (json.dumps(json.loads(stored) | kept),),
        )
    db.close()

    result = _run(tmp_path, monkeypatch, _Roles([]), *files, typed="start over\nno\n")

    was = _screens(first.output)
    assert _screens(result.output) == [(head, was[0 if kept else -1][1]), was[0]]
    assert line in result.output.splitlines()


def test_the_researcher_is_asked_for_no_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The research inside the loop stays."""
    _terminal(monkeypatch)
    models = _Roles([_submits("said")])
    at = _at_each_question(monkeypatch, lambda: models.tools)

    result = _run(tmp_path, monkeypatch, models, *_yes_and_no(tmp_path), typed="yes\n")

    assert result.exit_code == 0, result.output
    assert at == [[]]
    assert "suggest_techniques" in models.tools
    assert "choose_setup" not in models.tools


@pytest.mark.parametrize("key", [None, "oa-FAKEKEY-9c1f77"])
def test_a_run_whose_paper_search_is_refused_says_so_and_goes_on_without_a_paper(
    key: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With the run's own clients, and no answer from either source. A key of the user's stands
    in nothing the run says, writes or sends to a model."""
    _terminal(monkeypatch)
    if key is not None:
        monkeypatch.setenv("OPENALEX_API_KEY", key)
    asked: list[httpx.Request] = []

    def refuses(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if request.url.host == "export.arxiv.org":
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        return httpx.Response(
            429, headers={"retry-after": "14584"}, json={"reason": "daily_budget"}
        )

    monkeypatch.setattr("iterate.core.researcher.OpenAlexClient", papers.OpenAlexClient)
    monkeypatch.setattr("iterate.core.researcher.ArxivClient", papers.ArxivClient)
    monkeypatch.setattr(
        papers, "_client", lambda timeout: httpx.Client(transport=httpx.MockTransport(refuses))
    )
    caplog.set_level("DEBUG")
    models = _Roles([_submits("said")])

    result = _run(tmp_path, monkeypatch, models, *_yes_and_no(tmp_path), "--yes")

    assert result.exit_code == 0, result.output
    assert [request.headers.get("authorization") for request in asked] == [
        key and f"Bearer {key}",
        None,
    ]
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    openalex, arxiv, goes_on = [
        line for line in said if line.startswith("paper search") or "researched" in line
    ]
    whose = "its free" if key is None else "your key's"
    assert re.fullmatch(
        f"paper search: OpenAlex refused, {whose} searches for today are used up, again from "
        r"(tomorrow )?\d\d:\d\d",
        openalex,
    )
    assert arxiv == "paper search: arXiv did not answer a search within 20 seconds"
    assert goes_on == (
        "agent loop: researched 0 papers: no source gave one, so this try goes on without"
    )
    assert any(line.startswith("agent loop: iteration 1 ") for line in said)
    if key is not None:
        written = b"".join(filter(None, _everything(tmp_path).values()))
        for text in (result.output, caplog.text, str(models.asked), written.decode("latin-1")):
            assert key not in text


def test_a_spec_run_asks_for_a_starting_model_after_the_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Researcher answers with a model and with accuracy, which was not on offer."""
    _terminal(monkeypatch)
    models = _Roles("sklearn.linear_model.LogisticRegression")
    at = _at_each_question(monkeypatch, lambda: models.tools)
    made.frame(600).to_csv(tmp_path / "all.csv", index=False)

    result = _run(tmp_path, monkeypatch, models, "--data", "all.csv", "--spec", typed="yes\n")

    assert result.exit_code == 0, result.output
    assert at == [[]]
    assert models.tools[:2] == ["plan_queries", "choose_setup"]
    question = json.loads(models.asked[1][1])[0][-1]["content"]
    assert "Allowed metric names (choose exactly one, spelled exactly as here):\nf1\n\n" in question
    # The papers it reads are looked for with the score that was settled.
    assert "You are optimizing 'f1 of yes' (" in models.asked[0][1]
    assert "\nstarting model: sklearn.svm.SVC\n" in result.output
    assert "Running on tabular-model; target='y', metric=f1 of yes, mode=spec" in result.output
