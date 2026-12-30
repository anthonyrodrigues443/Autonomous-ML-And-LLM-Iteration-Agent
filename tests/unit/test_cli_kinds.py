"""What the starting prompt gets wrong, through `iterate run` itself: what is asked for it and
when, what the person sees, and what its groups do to the tries that follow."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import os
import re
import sqlite3
from typing import TYPE_CHECKING, Any, NamedTuple

import pandas as pd
import pytest
from rich.console import Console

from iterate import cli as cli_module
from iterate.adapters.data.tabular import load_csv
from iterate.core import kinds
from tests.unit.test_cli_pause_by_names import _JOKE, _Weighs
from tests.unit.test_cli_run import _asks, _Exited, _keys, _ProbeClient, _prompt_run, runner
from tests.unit.test_cli_run_evals import _no_paper_is_fetched, _run, _screens
from tests.unit.test_cli_run_evals_end import _Person
from tests.unit.test_prompt_runtime import _SPEND_LIMITS

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

__all__ = ["_no_paper_is_fetched"]

pytestmark = [pytest.mark.unit, pytest.mark.eval_builder]

_TASK = ("--task", "decide whether this tweet is ironic", "--target-model", "gemma4:12b")
_HEAD = "What the starting prompt gets wrong      "
_ASKING = (
    "evals: asking gemma4:12b the starting prompt on 200 training records, to see what it gets"
    " wrong: 199 calls, no API fees"
)
_BAR = "group 1 must not get worse"
_GROUP = "y = ironic where length(tweet) under 56"


def _tweets(folder: Path, train: int = 400, held: int = 400) -> list[str]:
    """The user's own two files. A tweet says in its first letter which label it has, then the
    file and its number, and is as long as 40, 60, 80 or 100 letters, a fourth of a label each."""
    for name, many in (("fit", train), ("held", held)):
        tweets = [
            f"{'in'[n % 2]}{name[0]}{n // 2:04d}".ljust((40, 60, 80, 100)[n // 2 % 4], "a")
            for n in range(many)
        ]
        said = [("ironic", "not ironic")[n % 2] for n in range(many)]
        pd.DataFrame({"tweet": tweets, "y": said}).to_csv(folder / f"{name}.csv", index=False)
    return ["--train", "fit.csv", "--holdout", "held.csv"]


def _wrong(tweet: str, prompt: str) -> bool:
    """The starting prompt gets three in five of the short ironic tweets wrong, one in ten of the
    other ironic ones and one in five of the rest. ``Read long`` gets every short ironic one
    wrong and every other tweet right, and ``Read well`` them all."""
    ironic, short, turn = tweet[0] == "i", len(tweet) == 40, int(tweet[2:6]) // 4
    if "Read well" in prompt:
        return False
    if "Read long" in prompt:
        return ironic and short
    if not ironic:
        return turn % 5 == 0
    return turn % 5 < 3 if short else turn % 10 == 0


class _Answers(_Weighs):
    """The models of a run. The one under test reads the label out of the tweet, and gives the
    other one where ``_wrong`` says so. Each tweet it was asked is kept with its prompt.
    ``reads``: the line that words typed while the run goes are read as."""

    def __init__(self, *sessions: Any, reads: str = "") -> None:
        super().__init__(*sessions, says=_JOKE)
        self._reads = reads
        self.records: list[tuple[str, str]] = []

    def chat(self, messages: Any, *, tools: Any = None, **more: Any) -> Any:
        says, whole = self._says, "".join(str(m.content) for m in messages)
        if self._reads and "THE PERSON TYPED" in whole:
            self._says = self._reads
        elif self._reads and "What is it?" in whole:
            self._says = "wish"
        try:
            return super().chat(messages, tools=tools, **more)
        finally:
            self._says = says

    def _reply(self, tool: str, messages: Any) -> tuple[str, dict[str, Any]]:
        if tool == "route_message" and self._reads:
            return tool, {"kind": "evals"}
        if tool != "answer":
            return super()._reply(tool, messages)
        found = re.search(r"[in][fh]\d{4}a+", str(messages[-1].content))
        assert found is not None
        tweet, prompt = found[0], str(messages[0].content)
        self.records.append((tweet, prompt))
        is_ironic = (tweet[0] == "i") != _wrong(tweet, prompt)
        return tool, {"value": "ironic" if is_ironic else "not ironic"}

    @property
    def of_training(self) -> list[int]:
        """Where a training record was asked, among everything the model was asked."""
        return [at for at, (tweet, _) in enumerate(self.records) if tweet[1] == "f"]


def _second(output: str) -> tuple[str, list[str]]:
    """The head of the second screen and the lines under it."""
    lines = output.splitlines()
    (at,) = (n for n, line in enumerate(lines) if line.startswith(_HEAD))
    end = next(n for n, line in enumerate(lines[at + 2 :], at + 2) if not line.strip())
    return lines[at].removeprefix(_HEAD), [line.rstrip() for line in lines[at + 2 : end]]


def _under(folder: Path, name: str) -> Any:
    """A file that the one run of this folder left."""
    (run,) = (folder / ".iterate" / "runs").iterdir()
    text = (run / name).read_text()
    return json.loads(text) if name.endswith(".json") else [*csv.DictReader(text.splitlines())]


# ─── what is asked and what is shown ─────────────────────────────────────────


_SHOWN = [
    "labels      y = ironic: 80 of 100 right",
    "            y = not ironic: 83 of 100 right",
    "            Most often: real ironic, said not ironic, 20 times.",
    "groups      It gets this kind wrong more often than other records with the same label:",
    "              1  y = ironic, short texts, under 56 characters: 13 of 23 wrong, the others 7 of"
    " 77.",
]
_COUNTS_ONLY = "            It decides nothing. The table at the end counts it for every try."


def test_it_is_asked_between_the_baseline_and_the_first_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    ranks = "rank(BASE); rank(Prompt(BASE.system + ' Read well.', BASE.user_template)); best()"
    models = _Answers([ranks, _asks("well")])
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK)
    assert result.exit_code == 0, result.output
    head, shown = _second(result.output)
    assert (head, shown) == ("gemma4:12b, 200 training records", [*_SHOWN, _COUNTS_ONLY])

    # The probe, the holdout, then 199 training records, and the try asks none of them again.
    of_base = [tweet for tweet, prompt in models.records if "Read" not in prompt]
    assert [tweet[1] for tweet in of_base] == ["f"] + ["h"] * 400 + ["f"] * 199
    assert len({*of_base}) == len(of_base)
    said = caplog.messages
    began = next(n for n, line in enumerate(said) if line.startswith("coder[iter-01]"))
    assert said.index(_ASKING) < began


def test_what_it_answered_before_is_free_and_is_not_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    files = _tweets(tmp_path)
    first = _run(tmp_path, monkeypatch, _Answers([_asks("well")]), *files, *_TASK)
    caplog.set_level(logging.INFO)
    caplog.clear()
    models = _Answers([_asks("well")])
    again = _run(tmp_path, monkeypatch, models, *files, *_TASK)
    assert again.exit_code == 0, again.output
    assert _second(again.output) == _second(first.output)
    assert models.records == []
    assert not [line for line in caplog.messages if line.startswith("evals: asking")]


def test_the_end_counts_the_group_the_screen_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _Answers([_asks("long")])
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK)
    assert result.exit_code == 0, result.output
    kept = _under(tmp_path, "evals.json")["groups"]
    assert kept == [
        {
            "rule": "length(tweet) < 56",
            "label": "ironic",
            "words": "length(tweet) under 56",
            "name": "short texts",
            "by": "code",
        }
    ]
    # Every try is counted there on the holdout, as the file and the prompts say.
    held = pd.read_csv(tmp_path / "held.csv")
    its = [x for x in held["tweet"] if x[0] == "i" and len(x) < 56]
    right = [sum(not _wrong(x, prompt) for x in its) for prompt in ("", "Read long")]
    rows = _under(tmp_path, "leaderboard_by_group.csv")
    assert [(r["iter"], r["records"], r["right"]) for r in rows if r["group"] == "1"] == [
        ("base", str(len(its)), str(right[0])),
        ("1", str(len(its)), str(right[1])),
    ]
    assert (len(its), right) == (50, [20, 0])
    said = " ".join(result.output.split())
    assert "1 short texts (length(tweet) under 56) 50 20 0 -20" in said
    assert (
        f"Worse: 20 fewer of the 50 in group 1. Not fine with you? At your next run, type: {_GROUP}"
        " must not get worse"
    ) in said


def test_with_a_smaller_holdout_the_loop_s_rows_are_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _tweets(tmp_path)
    flags = ("--loop-holdout", "300")
    result = _run(tmp_path, monkeypatch, _Answers([_asks("well")]), *files, *_TASK, *flags)
    assert result.exit_code == 0, result.output
    assert _second(result.output)[1][3:5] == _SHOWN[3:]
    (row, _) = (r for r in _under(tmp_path, "leaderboard_by_group.csv") if r["group"])
    assert 30 <= int(row["records"]) < 50
    few = tmp_path / "few"
    few.mkdir()
    flags = ("--loop-holdout", "80")
    result = _run(few, monkeypatch, _Answers([_asks("well")]), *_tweets(few), *_TASK, *flags)
    assert _second(result.output)[1][-1] == (
        "groups      None: y = ironic, short texts, under 56 characters, stands out (13 of 23 wrong,"
        " the others 7 of 77), but a group needs 30 holdout rows with the same label."
    )


# ─── a person at the terminal ────────────────────────────────────────────────


def _with_a_person(
    folder: Path, monkeypatch: pytest.MonkeyPatch, person: _Person, *cells: Any, **more: Any
) -> Any:
    person.sit_down(monkeypatch)
    flags = more.pop("flags", ())
    models = more.pop("models", None) or _Answers([*cells], **more)
    files = [] if (folder / "fit.csv").exists() else _tweets(folder)
    files = files or ["--train", "fit.csv", "--holdout", "held.csv"]
    result = _run(folder, monkeypatch, models, *files, *_TASK, *flags)
    assert result.exit_code == 0, result.output
    return result


@pytest.mark.parametrize("flags", [(), ("--yes",)], ids=["after a yes", "with --yes"])
def test_a_bar_typed_on_the_group_throws_out_a_try_that_loses_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    """The try gets every other tweet right and wins but for that bar. ``--yes`` skips the
    question at the pause, and a line can still be typed while the run goes."""
    person = _Person(*["yes"] * (not flags))
    cells = lambda: person.types(_BAR), _asks("long")
    result = _with_a_person(tmp_path, monkeypatch, person, *cells, flags=flags)
    assert _second(result.output)[1][-1] == (
        f"            It decides nothing until you give it a bar. To add one, type: {_BAR}"
    )
    said = " ".join(result.output.split())
    assert f"Done: group 1 ({_GROUP}) must not get worse. No try has finished yet" in said
    assert "no try was kept. Try 1 beat the base on f1_macro" in said
    assert f"finds clearly fewer with {_GROUP} than the base" in said
    (row, *_) = (r for r in _under(tmp_path, "leaderboard_by_group.csv") if r["group"])
    assert row["bar"] == "yes"


def test_a_bar_asked_for_in_own_words_is_read_by_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = _Person("yes")
    words = "the short jokes have to stay as good"
    cells = lambda: person.types(words), lambda: person.types("yes"), _asks("long")
    models = _Answers([*cells], reads=_BAR)
    result = _with_a_person(tmp_path, monkeypatch, person, models=models)
    said = " ".join(result.output.split())
    assert f"I read that as: group 1 ({_GROUP}) must not get worse." in said
    assert "no try was kept. Try 1 beat the base on f1_macro" in said
    # What the model that reads them saw of the group.
    (sent,) = {text for name, text in models.asked if "THE PERSON TYPED" in text}
    shown = sent.partition("groups ")[2].partition("\n\nTHE COLUMNS")[0]
    assert "  1  short texts (length(tweet) under 56)  (too few training rows to say)" in shown
    assert f"\n\nTHE PERSON TYPED\n{words}" in sent


def test_a_run_that_starts_from_kept_evals_asks_for_its_own_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bar that was typed comes back at the pause, before any answer. The kinds do not, and are
    found again behind it."""
    person = _Person("yes")
    line = "y = not ironic where length(tweet) > 90 must not get worse"
    _with_a_person(tmp_path, monkeypatch, person, lambda: person.types(line), _asks("well"))
    result = _with_a_person(tmp_path, monkeypatch, _Person("yes"), _asks("well"))
    ((head, shown),) = _screens(result.output)
    assert "with your changes, as in your run of" in head
    at = next(n for n, row in enumerate(shown) if row.startswith("groups "))
    assert [row.strip() for row in shown[at + 1 :]] == [
        "with y = not ironic",
        "1  length(tweet) over 90  (no number yet)  has a bar",
    ]
    assert _second(result.output)[1][3:] == [
        "groups      Every try is counted on these:",
        "              1  y = not ironic, length(tweet) over 90: 4 of 22 wrong, the others 13 of"
        " 78. It has a bar.",
        "              2  y = ironic, short texts, under 56 characters: 13 of 23 wrong, the others"
        " 7 of 77.",
        "            Only one with a bar can throw a try out. To add one, type: group 2 must not"
        " get worse",
    ]


def test_evals_nobody_changed_come_back_as_those_of_the_last_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _tweets(tmp_path)
    flags = ("--metric", "f1_macro")
    for head in ("worked out by code in N s from", "as in your run of"):
        result = _run(tmp_path, monkeypatch, _Answers([_asks("well")]), *files, *_TASK, *flags)
        ((said, shown),) = _screens(result.output)
        assert said.startswith(head)
        assert shown[-1] == (
            "groups      None yet, because no model has answered your rows. Once the starting prompt has, "
            "the run looks for some."
        )


# ─── stopped in the middle of it ─────────────────────────────────────────────


class _Once:
    """Something a person does one time, however many calls are on their way then."""

    def __init__(self, does: Callable[[], None]) -> None:
        self._does = [does]

    def __call__(self) -> None:
        does = None
        with contextlib.suppress(IndexError):
            does = self._does.pop()
        if does is not None:
            does()


class _Pressed(_Answers):
    """One whose user does something once it has answered so many records, of the training rows
    alone or, with ``every``, of all."""

    def __init__(
        self, *sessions: Any, press: Callable[[], None], at: int = 100, every: bool = False
    ) -> None:
        super().__init__(*sessions)
        self._press, self._at, self._every = _Once(press), at, every

    def _reply(self, tool: str, messages: Any) -> tuple[str, dict[str, Any]]:
        said = super()._reply(tool, messages)
        if len(self.records if self._every else self.of_training) >= self._at:
            self._press()
        return said


def _finished(folder: Path) -> list[tuple[str, int]]:
    """Why each run in memory ended, and its tries."""
    with contextlib.closing(sqlite3.connect(folder / ".iterate" / "memory.db")) as db:
        runs = db.execute("SELECT id, stopped_because FROM runs").fetchall()
        tries = "SELECT count(*) FROM experiments WHERE run_id = ?"
        return [(why, db.execute(tries, (run,)).fetchone()[0]) for run, why in runs]


def test_a_ctrl_c_in_the_middle_ends_the_run_with_its_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = _Person("yes")
    models = _Pressed([_asks("well")], press=person.ctrl_c)
    result = _with_a_person(tmp_path, monkeypatch, person, models=models)
    assert _HEAD not in result.output
    assert "stopped: interrupted" in result.output
    assert _finished(tmp_path) == [("interrupted", 0)]
    # What was on its way comes back, and nothing more is asked.
    assert 100 <= len(models.of_training) < 120
    assert {name for name, _ in models.asked} == {"the Eval Builder", "answer"}


def test_a_typed_stop_in_the_middle_quits_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def exit_now(code: int) -> None:
        raise _Exited(code)

    monkeypatch.setattr(os, "_exit", exit_now)
    caplog.set_level(logging.INFO)
    person = _Person("yes")
    models = _Pressed([_asks("well")], press=person.stop)
    result = _with_a_person(tmp_path, monkeypatch, person, models=models)
    assert _HEAD not in result.output
    assert ">> stopped" in result.output
    assert "Run summary, 400 holdout rows. main: f1_macro" in result.output
    assert 100 <= len(models.of_training) < 120
    # The run does not go on, so nothing says that it does.
    assert [line for line in caplog.messages if line.startswith("evals:")] == [_ASKING]


@pytest.mark.parametrize(("at", "asked"), [(50, 1), (500, 200)], ids=["before it", "during it"])
def test_a_run_asked_to_wind_down_ends_with_the_pass_it_is_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: int, asked: int
) -> None:
    """The first Ctrl-C of the full screen. The baseline is 400 records, behind the probe."""
    person = _Person("yes")

    def wind_down() -> None:
        person._chats[0].request_graceful_stop()

    models = _Pressed([_asks("well")], press=wind_down, at=at, every=True)
    result = _with_a_person(tmp_path, monkeypatch, person, models=models)
    assert (_HEAD in result.output) == (asked > 1)
    assert len(models.of_training) == asked
    assert _finished(tmp_path) == [("stopped-by-user", 0)]
    assert {name for name, _ in models.asked} == {"the Eval Builder", "answer"}


# ─── what fails costs the run nothing ────────────────────────────────────────


class _Silent(_Answers):
    """One whose provider answers no training record that ``lost`` holds."""

    def __init__(self, *sessions: Any, lost: Callable[[str], bool]) -> None:
        super().__init__(*sessions)
        self._lost = lost

    def _reply(self, tool: str, messages: Any) -> tuple[str, dict[str, Any]]:
        said = super()._reply(tool, messages)
        if tool == "answer" and len(self.of_training) > 1 and self.records[-1][0][1] == "f":
            tweet = re.search(r"[in][fh]\d{4}a+", str(messages[-1].content))
            assert tweet is not None
            if self._lost(tweet[0]):
                raise ConnectionError("503")
        return said


def _table(output: str) -> str:
    """The summary, from its head to the last row on the groups."""
    whole = output.partition("Run summary")[2].partition("every score of every try")[0]
    return "\n".join(line.rstrip() for line in whole.splitlines())


def test_records_that_get_no_answer_are_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _Silent([_asks("well")], lost=lambda tweet: int(tweet[2:6]) % 7 == 0)
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK)
    assert result.exit_code == 0, result.output
    head, shown = _second(result.output)
    many = int(re.findall(r"(\d+) training records", head)[0])
    assert 160 < many < 180
    counts = [int(n) for row in shown[:2] for n in re.findall(r"of (\d+) right", row)]
    assert sum(counts) == many
    assert "short texts, under 56 characters" in shown[4]


def test_a_provider_that_answers_nothing_costs_a_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The baseline was answered, so the run goes on, to the end it had without this step."""
    caplog.set_level(logging.INFO)
    models = _Silent([_asks("well")], lost=lambda tweet: True)
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK)
    assert result.exit_code == 0, result.output
    assert _HEAD not in result.output
    assert (
        "evals: what the starting prompt gets wrong is not known (1 of 200 training records got an"
        " answer). The run goes on"
    ) in caplog.messages
    without = tmp_path / "without"
    without.mkdir()
    monkeypatch.setattr(cli_module, "_ask_the_start", lambda *args, **more: None)
    plain = _run(without, monkeypatch, _Answers([_asks("well")]), *_tweets(without), *_TASK)
    assert _table(result.output) == _table(plain.output)
    assert _under(tmp_path, "evals.json")["groups"] == []


def test_an_error_of_its_own_costs_a_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    def broken(*_: Any) -> Any:
        raise MemoryError("too many texts")

    monkeypatch.setattr(kinds, "find", broken)
    models = _Answers([_asks("well")])
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK)
    assert result.exit_code == 0, result.output
    assert "best: try 1 (f1_macro=1.0000" in result.output
    assert (
        "evals: what the starting prompt gets wrong is not known (MemoryError: too many texts)."
        " The run goes on"
    ) in caplog.messages


def test_a_screen_that_cannot_be_drawn_leaves_its_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._show_screen

    def broken(title: str, rows: Any) -> None:
        if title.startswith(_HEAD):
            raise UnicodeEncodeError("ascii", "é", 0, 1, "ordinal not in range")
        real(title, rows)

    monkeypatch.setattr(cli_module, "_show_screen", broken)
    models = _Answers([_asks("well")])
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK)
    assert result.exit_code == 0, result.output
    assert _HEAD not in result.output
    (group,) = _under(tmp_path, "evals.json")["groups"]
    assert group["rule"] == "length(tweet) < 56"
    assert "best: try 1 (f1_macro=1.0000" in result.output


# ─── other files ─────────────────────────────────────────────────────────────


class _Stars(_Answers):
    """A model that is a quarter of a star off on every review."""

    def _reply(self, tool: str, messages: Any) -> tuple[str, dict[str, Any]]:
        if tool != "answer":
            return super()._reply(tool, messages)
        number = re.search(r"r(\d+)a+", str(messages[-1].content))
        assert number is not None
        stars = int(number[1]) % 40 / 8
        return tool, {"value": f"{stars + (0.25 if stars < 4 else -0.25)}"}


@pytest.mark.parametrize("missing", [False, True], ids=["every number", "some are missing"])
def test_a_rating_gets_one_line_and_no_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    """A review with no number is asked about, for a session ranks its prompts on it, and counts
    for nothing here: one row further on every number would be another one's."""
    table = pd.DataFrame(
        {
            "review": [f"r{n}a".ljust(20 + n % 60, "a") for n in range(500)],
            "y": [n % 40 / 8 for n in range(500)],
        }
    )
    table.to_csv(tmp_path / "all.csv", index=False)
    if missing:
        rows = load_csv(tmp_path / "all.csv", "y").train_target.index
        table.loc[rows[::9], "y"] = None
        table.to_csv(tmp_path / "all.csv", index=False)
    task = ("--task", "rate this review", "--target-model", "gemma4:12b", "--metric", "mae")
    result = _run(tmp_path, monkeypatch, _Stars([_asks("well")]), "--data", "all.csv", *task)
    assert result.exit_code == 0, result.output
    head, shown = _second(result.output)
    many = int(re.findall(r"(\d+) training records", head)[0])
    assert (many == 200) != missing
    assert shown == ["answers     It is off by 0.25 on average."]


def test_free_text_has_nothing_to_count_and_is_asked_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each answer is a label of its own there."""

    class _Repeats(_Answers):
        def _reply(self, tool: str, messages: Any) -> tuple[str, dict[str, Any]]:
            if tool != "answer":
                return super()._reply(tool, messages)
            self.records.append((str(messages[-1].content), ""))
            return tool, {"value": "the same words"}

    for name in ("fit", "held"):
        rows = {"tweet": [f"{name} {n}" for n in range(200)]}
        rows["y"] = [f"what {name} number {n} says" for n in range(200)]
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.csv", index=False)
    files = ("--train", "fit.csv", "--holdout", "held.csv")
    flags = ("--task", "sum it up", "--target-model", "gemma4:12b", "--metric", "accuracy")
    models = _Repeats(["finish"])
    result = _run(tmp_path, monkeypatch, models, *files, *flags, "--allow-free-text")
    assert _HEAD not in result.output
    assert sum("fit " in text for text, _ in models.records[:201]) == 1
    assert "Run summary, 200 holdout rows" in result.output, result.output


# ─── under --tuning-budget ───────────────────────────────────────────────────


class _Toxic(_ProbeClient):
    """A priced model that calls every comment toxic, at a thousand tokens each. ``press``: what
    its user does while it answers the 50th call from there on."""

    def __init__(self) -> None:
        super().__init__(usage=(1000, 10))
        self._press: tuple[int, _Once] | None = None

    def press(self, does: Callable[[], None]) -> None:
        self._press = len(self.requests) + 50, _Once(does)

    def chat(self, *args: Any, **more: Any) -> Any:
        if self._press is not None and len(self.requests) >= self._press[0]:
            self._press[1]()
        return super().chat(*args, **more)


class _Spent(NamedTuple):
    output: str
    said: list[str]
    # What the step asked, and how many of those stand in the run's own count.
    calls: int
    paid: int
    ledger: Any
    # The dollars of the first try when the step began, and the cap then.
    first: float
    cap: float
    # The reason to end the run there, and the calls that the money stop then has on a try.
    ends: str | None
    tried: int


def _under_a_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    left_for: int | None,
    then: Callable[[_Toxic, Any], None] = lambda client, ledger: None,
) -> _Spent:
    """The step after the baseline of a run with a budget. ``left_for``: so many calls are paid
    for from there on, beside the room for those in flight; all of $5 where none is given.
    ``then``: what becomes of the model once the baseline is scored."""
    caplog.set_level(logging.INFO)
    client, seen = _Toxic(), dict[str, Any]()

    def step(loop: dict[str, Any], _: Any) -> None:
        assert loop["target"].baseline().succeeded
        ledger = loop["tuning_check"].__self__.ledger
        each = ledger.average_call_usd()
        if left_for is not None:
            ledger.set_cap(ledger.spent() + ledger.reserve() + left_for * each + 1e-9)
        # The first try as the estimate has it, less the 99 records it finds answered.
        seen.update(ledger=ledger, first=(ledger._pass_calls - 99) * each, cap=ledger.cap())
        then(client, ledger)
        calls, paid = len(client.requests), ledger.totals()["requests"]
        stop = loop["tuning_check"].__self__
        stop._began = stop._seen = paid
        seen["ends"] = loop["before_the_first_try"]()
        seen["calls"] = len(client.requests) - calls
        seen["paid"] = ledger.totals()["requests"] - paid
        seen["tried"] = ledger.totals()["requests"] - stop._seen

    flags = ["--target-backend", "openai", "--target-model", "gpt-4.1-mini"]
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*flags, "--tuning-budget", "5"],
        env={"OPENAI_API_KEY": "sk-test"},
        rows=500,
        probe_client=client,
        on_loop=step,
    )
    assert result.exit_code == 0, result.output
    said = [line for line in caplog.messages if line.startswith("evals:")]
    return _Spent(result.output, said, **seen)


_ON = "evals: asking gpt-4.1-mini the starting prompt on {} training records, to see what it gets"


@pytest.mark.parametrize(
    ("left_for", "calls", "said"),
    [
        (None, 199, [f"{_ON.format(200)} wrong: 199 calls, about $0.0828"]),
        (1463, 199, [f"{_ON.format(200)} wrong: 199 calls, about $0.0828"]),
        (
            1459,
            99,
            [
                f"{_ON.format(100)} wrong: 99 calls, about $0.0412. The tuning budget does not"
                " carry the next 100"
            ],
        ),
        (1363, 99, None),
        (
            1359,
            0,
            [
                "evals: the tuning budget does not carry 100 more training records beside the"
                " first try, so what the starting prompt gets wrong is not known"
            ],
        ),
    ],
    ids=["a wide one", "just both", "not quite both", "just the sample", "not even that"],
)
def test_the_budget_carries_both_parts_the_sample_alone_or_neither(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    left_for: int | None,
    calls: int,
    said: list[str] | None,
) -> None:
    """The first try is 1,360 calls by the estimate, and asks 99 of the sample itself. A pass
    that just fits has three calls to spare, for each call goes out only with room for it at its
    dearest."""
    spent = _under_a_budget(tmp_path, monkeypatch, caplog, left_for)
    assert (spent.calls, spent.paid) == (calls, calls)
    # The next try is weighed at what a try makes, and these calls are none's.
    assert (spent.ends, spent.tried) == (None, 0)
    assert said is None or spent.said == said
    shown = f"{_HEAD}gpt-4.1-mini, {calls + 1} training records"
    assert (shown in spent.output) == (calls > 0)
    # The first try is paid for as before, and nothing stops the run.
    ledger = spent.ledger
    assert (ledger.cap(), ledger.stopped()) == (spent.cap, None)
    ledger.set_pass_size(1360 - 99 if calls else 1359)
    assert ledger.stop_reason() is None


@pytest.mark.parametrize("answers", [True, False], ids=["it answers", "it does not"])
def test_on_the_full_screen_it_stands_in_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: bool
) -> None:
    """What is printed while that screen is open stands behind it until the run is over."""
    _keys(monkeypatch, screen=True)
    invoke = runner.invoke
    monkeypatch.setattr(
        runner, "invoke", lambda app, args: invoke(app, [x for x in args if x != "--plain"])
    )
    client, events = _Toxic(), list[tuple[str, dict[str, Any]]]()

    def step(loop: dict[str, Any], _: Any) -> None:
        assert loop["target"].baseline().succeeded
        loop["controller"].on_event = lambda kind, payload: events.append((kind, payload))
        if not answers:
            monkeypatch.setattr(kinds, "answered", lambda *_: 1 / 0)
        loop["before_the_first_try"]()

    flags = ["--target-backend", "openai", "--target-model", "gpt-4.1-mini", "--yes"]
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        flags,
        env={"OPENAI_API_KEY": "sk-test"},
        rows=500,
        probe_client=client,
        on_loop=step,
    )
    assert result.exit_code == 0, result.output
    assert _HEAD not in result.output
    assert [kind for kind, _ in events] == ["screen"] * answers
    for _, payload in events:
        drawn = Console(file=io.StringIO(), width=100)
        for part in payload["parts"]:
            drawn.print(part)
        lines = drawn.file.getvalue().splitlines()  # type: ignore[attr-defined]
        assert [line.rstrip() for line in lines] == [
            f"{_HEAD}gpt-4.1-mini, 200 training records",
            "",
            "labels      label = toxic: 67 of 67 right",
            "            label = clean: 0 of 133 right",
            "            Most often: real clean, said toxic, 133 times.",
            "groups      None: these 200 records are too few or too alike to tell kinds of them"
            " apart.",
        ]


def test_calls_dearer_than_the_average_stop_before_the_first_try_s_money(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def dearer(client: _Toxic, _: Any) -> None:
        client.usage = (5_000, 10)

    spent = _under_a_budget(tmp_path, monkeypatch, caplog, 1463, dearer)
    assert 20 < spent.calls < 60
    assert _HEAD not in spent.output
    assert re.fullmatch(
        r"evals: what the starting prompt gets wrong is not known \(the tuning budget of \$5 cannot"
        r" pay for another call: .+ more is held for the first experiment\)\. The run goes on",
        spent.said[-1],
    )
    ledger = spent.ledger
    assert (ledger.cap(), ledger.stopped()) == (spent.cap, None)
    assert ledger.cap() - ledger.spent() >= spent.first


def test_a_run_stopped_by_hand_is_not_said_to_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The process ends a moment later, and what it says until then is still seen."""

    def stops(client: _Toxic, ledger: Any) -> None:
        client.press(lambda: ledger.stop(cli_module._STOPPED_BY_HAND, "the run was stopped"))

    spent = _under_a_budget(tmp_path, monkeypatch, caplog, None, stops)
    assert 50 <= spent.calls < 70
    assert spent.ends is None
    assert _HEAD not in spent.output
    assert spent.said == [f"{_ON.format(200)} wrong: 199 calls, about $0.0828"]


def test_a_provider_that_takes_no_more_calls_is_not_said_to_go_on_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first try would meet the same limit, and the run ends with it."""

    def unpaid(client: _Toxic, _: Any) -> None:
        client.press(lambda: setattr(client, "error", _SPEND_LIMITS["deepseek-no-balance"]()))

    spent = _under_a_budget(tmp_path, monkeypatch, caplog, None, unpaid)
    assert _HEAD not in spent.output
    code, why = spent.ledger.stopped()
    assert (code, spent.ledger.cap()) == ("provider_spend_limit", spent.cap)
    assert spent.ends == code
    assert why.startswith("the provider says this account's spend limit is reached (HTTP 402")
    assert spent.said[1:] == [f"evals: what the starting prompt gets wrong is not known ({why})"]
