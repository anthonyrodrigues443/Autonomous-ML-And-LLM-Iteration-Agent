"""What `iterate run` predicts and what it leaves out: the line and the file behind it, the
question in front, the corrections at both questions and the start over behind them, what a script
does, what the next run remembers, and that a column that is left out reaches nobody. The loop is
stopped at its door in most of these, and every model is a stand-in."""

from __future__ import annotations

import contextlib
import functools
import io
import json
import re
import shlex
import signal
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import nbformat
import numpy as np
import pandas as pd
import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate import userconfig
from iterate.adapters.compute import deps
from iterate.adapters.data import tabular
from iterate.adapters.data.tabular import read_table, split_frame, train_fingerprint
from iterate.cli import app
from iterate.core import agent_loop, columns, eval_builder, evals, giveaway, together
from iterate.core.orchestrator import RunResult
from iterate.llm import factory
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, ToolCall
from tests.unit.image_fixtures import class_tree, png, stub_image_run
from tests.unit.test_cli_eval_builder import _Asked, _writes
from tests.unit.test_cli_run import _submits
from tests.unit.test_cli_run_evals import _no_paper_is_fetched, _Papers
from tests.unit.test_cli_run_evals import _run as _whole
from tests.unit.test_shell import read_back
from tests.unit.test_together import _visits

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = ["_no_paper_is_fetched"]

pytestmark = [pytest.mark.unit, pytest.mark.eval_builder]

_ENTER = "Enter for yes, no to stop, or type another column: "
_YES = "yes to start, no to stop, or type a change (--yes skips this): "
_BLOCK = "What this run predicts"


# ─── a run up to the loop ────────────────────────────────────────────────────


def _churn(rows: int = 400) -> pd.DataFrame:
    draw = np.random.default_rng(0)
    contract = draw.choice(["Month-to-month", "One year", "Two year"], rows)
    tenure = draw.integers(0, 72, rows)
    leaves = 0.15 + 0.65 * ((contract == "Month-to-month") & (tenure < 40))
    letters = ["".join(draw.choice([*"ABCDEFGH"], 5)) for _ in range(rows)]
    return pd.DataFrame(
        {
            "customerID": [f"{1000 + 7 * n % 9000}-{x}" for n, x in enumerate(letters)],
            "gender": draw.choice(["Male", "Female"], rows),
            "tenure": tenure,
            "Contract": contract,
            "rooms": draw.integers(1, 7, rows),
            "Charges": (20 + 80 * draw.random(rows)).round(2),
            "Churn": np.where(draw.random(rows) < leaves, "Yes", "No"),
        }
    )


class _Client:
    """The model behind every agent. It keeps what it is sent."""

    model = "gemma4:12b"

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.dead = False

    def chat(self, messages: Any, *, tools: Any = None, **_: Any) -> ChatResponse:
        self.sent.append(" ".join(str(message.content) for message in messages))
        if self.dead:
            raise ConnectionError("nobody answers")
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        if tools:
            # The one record that a prompt run asks before the loop.
            value = tools[0].parameters["properties"]["value"]
            call = ToolCall(id="1", name=tools[0].name, arguments={"value": value["enum"][0]})
            return ChatResponse(model=self.model, tool_calls=[call], usage=usage)
        return ChatResponse(model=self.model, content="ok", usage=usage)


class _Agent:
    """The Eval Builder: it picks what ``picks`` says, writes evals of its own in one call, and
    keeps its jobs."""

    jobs: list[tuple[Any, ...]]
    picks: tuple[str, str] | None

    def __init__(self, client: Any, *, python: Any = None, say: Any = None) -> None:
        self._client, self.calls, self.seconds = client, 0, 0.0

    def _call(self) -> None:
        self.calls += 1
        self._client.chat([])

    def pick_target(self, line: str, seen: Sequence[Any]) -> tuple[str, str] | None:
        self.jobs.append(("pick", line, [column.name for column in seen]))
        try:
            self._call()
        except ConnectionError:
            return None
        return self.picks

    def write(self, look: evals.Look, code: evals.Evals, told: Any = None) -> evals.Evals:
        self.jobs.append(("write", look.target, [*look.dataset.features]))
        self._call()
        return _writes(look, code)

    def read(self, typed: str, now: evals.Evals, look: evals.Look) -> Any:
        from iterate.core.eval_words import Reading

        self.jobs.append(("read", typed))
        return Reading(said="That cannot be done.", read=True)


class _Ran(NamedTuple):
    exit_code: int
    output: str
    # What reached the loop, None where no run started.
    door: dict[str, Any] | None

    @property
    def lines(self) -> list[str]:
        return [line.rstrip() for line in self.output.splitlines() if line.strip()]

    @property
    def features(self) -> list[str]:
        assert self.door is not None, self.output
        return list(self.door["dataset"].features)

    @property
    def target(self) -> str:
        assert self.door is not None, self.output
        return str(self.door["dataset"].target)

    @property
    def blocks(self) -> list[str]:
        """What stands under each `What this run predicts`, on one line."""
        parts = self.output.split(f"\n{_BLOCK}\n")[1:]
        return [" ".join(part.split("How every try")[0].split()) for part in parts]


class _Desk:
    """A folder with the user's files, a run typed there, and what its stand-ins saw."""

    def __init__(
        self, folder: Path, patch: pytest.MonkeyPatch, doors: list[dict[str, Any]]
    ) -> None:
        self.folder, self._patch, self._doors = folder, patch, doors
        self.client = _Client()
        self.agent = type("_Agent", (_Agent,), {"jobs": [], "picks": ("Churn", "it says who left")})
        for build in ("build_client", "build_target_client"):
            patch.setattr(factory, build, lambda *args, **kwargs: self.client)
        patch.setattr(eval_builder, "EvalBuilder", self.agent)

    @property
    def jobs(self) -> list[tuple[Any, ...]]:
        jobs: list[tuple[Any, ...]] = self.agent.jobs
        return jobs

    @property
    def db(self) -> Path:
        return self.folder / ".iterate" / "memory.db"

    def __call__(self, *argv: str, typed: Sequence[str] | None = None) -> _Ran:
        """`iterate run` with these words. ``typed``: the lines of somebody at a terminal, None
        for a script."""
        there = typed is not None

        def owns() -> bool:
            self._patch.setattr(sys.stdout, "isatty", lambda: there)
            return there

        self._patch.setattr(cli_module, "_stdin_owns_tty", owns)
        if there:
            userconfig.save_user_config({"backend": "ollama"})
        self._doors.clear()
        lines = "".join(f"{line}\n" for line in typed or ())
        plain = ["--plain"] if there else []
        result = CliRunner(env={"COLUMNS": "1000"}).invoke(app, ["run", *argv, *plain], input=lines)
        if result.exception is not None and not isinstance(result.exception, SystemExit):
            raise result.exception
        door = self._doors[0] if self._doors else None
        return _Ran(result.exit_code, result.output, door)


def _loop(doors: list[dict[str, Any]]) -> Callable[..., RunResult]:
    """The loop: it keeps the run and its evals in the memory, as the real one does first, and
    ends there."""

    def loop(**given: Any) -> RunResult:
        doors.append(given)
        base = ExperimentResult(experiment_id="baseline", error="stopped at the door")
        kept = given["memory"]
        run = kept.start_run(given["target"].name, base)
        kept.describe_run(run, given["run_record"])
        if given.get("judge") is not None:
            evals.keep_for_later(given["judge"], kept, run)
        return RunResult(base, [], None, "baseline_failed")

    return loop


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Desk]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    # On a busy machine the line about a slow look would come at any time.
    monkeypatch.setattr(cli_module, "_SLOW_LOOK", 600.0)
    cli_module.get_settings.cache_clear()
    _churn().to_csv("churn.csv", index=False)
    doors = stub_image_run(monkeypatch, tmp_path)
    monkeypatch.setattr(agent_loop, "run_supervised", _loop(doors))
    yield _Desk(tmp_path, monkeypatch, doors)
    cli_module.get_settings.cache_clear()


def _error(ran: _Ran) -> str:
    """A refusal without the box around it."""
    return " ".join(ran.output.replace("│", "").split())


def _all_of_the_record(ran: _Ran) -> dict[str, Any]:
    assert ran.door is not None, ran.output
    return dict(json.loads(ran.door["run_record"].to_json()))


def _handed(ran: _Ran) -> dict[str, Any]:
    """All that says which run the loop is handed."""
    assert ran.door is not None, ran.output
    data, record = ran.door["dataset"], ran.door["run_record"]
    judge = ran.door["judge"]
    judged = None if judge is None else judge.evals.kept()
    if judged and "eval_builder" in judged:
        # The groups it tested first do not go along where a column goes.
        del judged["eval_builder"]["seen"]
    record = json.loads(record.to_json())
    # What was typed back in is for the next run alone.
    record["away"] = record["away"] and [[name, why] for name, why in record["away"] if why]
    return {
        "train": train_fingerprint(data),
        "rows": (data.n_train, data.n_test, [*data.train_features.index[:20]]),
        "holdout": data.test_features.to_csv(index=False) + data.test_target.to_csv(index=False),
        "features": data.features,
        "record": record,
        "summary": ran.door["data_summary"],
        "judged by": judged,
        "kept for": None if judge is None else judge.kept_for,
        "scored by": (ran.door["target"]._metric, ran.door["target"]._average),
    }


# ─── the words behind run ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "words",
    [
        ("--data", "churn.csv"),
        ("churn.csv",),
        ("predict churn", "churn.csv"),
        ("churn.csv", "predict churn"),
        ("predict", "churn", "--data", "churn.csv"),
        ("churn", "churn.csv"),
        ("predict churn, as in old.csv", "churn.csv", "--target", "Churn"),
    ],
    ids=[
        *("the flag", "the file", "line and file", "file and line", "no quotes", "one word"),
        "a line that ends in a file",
    ],
)
def test_the_file_can_stand_behind_run(desk: _Desk, words: tuple[str, ...]) -> None:
    asked = desk("--data", "churn.csv", "--target", "Churn")
    names_it = "--target" in words or any(word.endswith("churn") for word in words)
    ran = desk(*words, *(() if names_it else ("--target", "Churn")))
    assert ran.exit_code == 0, ran.output
    assert _handed(ran)["train"] == _handed(asked)["train"]
    assert _handed(ran)["record"] == _handed(asked)["record"]


def test_a_folder_with_the_name_of_a_column_is_no_second_file(desk: _Desk) -> None:
    Path("tenure").mkdir()
    ran = desk("predict", "tenure", "--data", "churn.csv")
    assert (ran.exit_code, ran.target) == (0, "tenure")


_SPLIT = ("--train", "fit.csv", "--holdout", "held.csv")


def _your_split(*, more: str = "", less: str = "") -> None:
    """``more``: a column that the holdout alone has. ``less``: one that it lacks."""
    frame = _churn()
    frame[:300].to_csv("fit.csv", index=False)
    held = frame[300:].drop(columns=[less] if less else [])
    held.assign(**({more: 1} if more else {})).to_csv("held.csv", index=False)


def test_a_split_of_your_own_goes_by_its_training_file(desk: _Desk) -> None:
    _your_split()
    stops = desk(*_SPLIT)
    assert (stops.exit_code, stops.door) == (2, None)
    assert "  iterate run --train fit.csv --holdout held.csv --target Churn" in stops.lines
    ran = desk("predict churn", *_SPLIT, "--drop", "gender", "--drop", "customerID")
    assert (ran.target, ran.features) == ("Churn", ["tenure", "Contract", "rooms", "Charges"])


@pytest.mark.parametrize("target", [(), ("--target", "Churn")])
@pytest.mark.parametrize("typed", [None, ["", "yes"]], ids=["a script", "a terminal"])
@pytest.mark.parametrize(
    ("other", "said"),
    [
        ({"less": "gender"}, "held.csv has no column gender, and both files need the same"),
        ({"more": "extra"}, "fit.csv has no column extra, and both files need the same"),
    ],
)
def test_two_files_with_other_columns_are_refused_first_with_the_flag(
    desk: _Desk,
    target: tuple[str, ...],
    typed: list[str] | None,
    other: dict[str, str],
    said: str,
) -> None:
    _your_split(**other)
    ran = desk(*_SPLIT, *target, typed=typed)
    assert (ran.exit_code, ran.door, desk.jobs) == (2, None, [])
    (name,) = other.values()
    assert f"{said} columns. To run without, add: --drop {name}" in _error(ran)
    # What it says to add is enough, for a column of either file.
    ran = desk("predict churn", *_SPLIT, "--drop", name)
    assert (ran.exit_code, ran.target) == (0, "Churn")
    assert name not in ran.features


def test_a_column_that_goes_anyway_may_be_missing_in_the_holdout(desk: _Desk) -> None:
    _your_split(less="customerID")
    assert desk(*_SPLIT, "--target", "Churn", typed=["yes"]).exit_code == 0
    assert "--drop customerID" in _error(desk(*_SPLIT, "--target", "Churn"))


def test_a_holdout_without_the_answer_is_no_reason_to_leave_the_answer_out(desk: _Desk) -> None:
    _your_split(less="Churn")
    for words, typed in (((), None), (("predict churn",), None), ((), ["", "yes"])):
        ran = desk(*words, *_SPLIT, typed=typed)
        assert (ran.exit_code, ran.door, desk.jobs) == (2, None, [])
        assert (
            "held.csv has no column Churn, and both files need the same columns. The run needs the "
            "one to predict in both. If that is not Churn, add: --drop Churn"
        ) in _error(ran)
    assert "column 'Churn' not in" in _error(desk(*_SPLIT, "--target", "Churn"))
    assert "To run without, add: --drop Churn" in _error(desk(*_SPLIT, "--target", "rooms"))


def test_a_holdout_that_cannot_be_read_is_refused_before_the_model_is_asked(desk: _Desk) -> None:
    _your_split()
    Path("held.csv").write_bytes(b"PK\x03\x04 and more")
    ran = desk(*_SPLIT, typed=["", "yes"])
    assert (ran.exit_code, ran.door, desk.jobs) == (2, None, [])
    assert "held.csv is an Excel file" in _error(ran)


_ONE_MORE = (
    "a run takes one file or link, and 'more.csv' is one more. For a split of your own pass "
    "--train and --holdout"
)


@pytest.mark.parametrize(
    ("words", "said"),
    [
        (("churn.csv", "more.csv"), _ONE_MORE),
        (("--data", "churn.csv", "more.csv"), _ONE_MORE),
        (("chrun.csv",), "there is no file 'chrun.csv' here"),
        (("my churn.csv",), "there is no file 'my churn.csv' here"),
        (
            ("predict churn from churn.csv",),
            'here. Put churn.csv on its own, as in: iterate run "predict churn" churn.csv',
        ),
        (("--data", "churn.csv", "--until", "2", "h"), "'h' is no column of churn.csv"),
        (("--data", "churn.csv", "--no-critique", "true"), "'true' is no column of churn.csv"),
        (("which customers leave",), "name your file, as in: iterate run churn.csv"),
        ((), "name your file, as in: iterate run churn.csv"),
        (("photos", "which cat is it"), "the labels of a folder are found for you"),
        (("photos", "--drop", "x"), "a folder of images has none"),
        (("churn.csv", "who leaves", "--task", "say who leaves"), "'who leaves' is one too many"),
    ],
)
def test_a_stray_word_is_not_taken_for_the_line(
    desk: _Desk, words: tuple[str, ...], said: str
) -> None:
    _churn(20).to_csv("more.csv", index=False)
    class_tree(desk.folder / "photos")
    named = () if "photos" in words else ("--target", "Churn")
    ran = desk(*words, *named)
    assert (ran.exit_code, ran.door) == (2, None)
    assert said in _error(ran)
    assert desk.client.sent == []


def test_a_folder_can_stand_behind_run(desk: _Desk) -> None:
    class_tree(desk.folder / "photos", per_class=6)
    ran = desk("photos", typed=["yes"])
    assert ran.exit_code == 0, ran.output
    assert type(ran.door and ran.door["target"]).__name__ == "DLModelTarget"
    assert ran.door is not None
    assert ran.door["run_record"].dropped is None
    assert ran.blocks == []


@pytest.mark.parametrize("sign", [";", "\t"])
def test_a_file_split_by_another_sign_starts_the_same_run(desk: _Desk, sign: str) -> None:
    _churn().to_csv("other.csv", index=False, sep=sign)
    asked, other = desk("churn.csv", "--target", "Churn"), desk("other.csv", "--target", "Churn")
    assert _handed(other)["train"] == _handed(asked)["train"]


@pytest.mark.parametrize("flags", [(), ("--target", "Churn")])
def test_an_excel_file_is_refused_with_what_to_do(desk: _Desk, flags: tuple[str, ...]) -> None:
    Path("churn.xlsx").write_bytes(b"PK\x03\x04 and more")
    ran = desk("churn.xlsx", *flags)
    assert (ran.exit_code, ran.door) == (2, None)
    said = _error(ran)
    assert "Invalid value: churn.xlsx is an Excel file" in said
    assert "save the sheet as CSV" in said


# ─── a script ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("typed", [None, ()], ids=["no terminal", "--yes at one"])
@pytest.mark.parametrize(
    "line",
    [
        "",
        "which customers will churn",
        "find customers who are about to cancel their contract",
        "predict house prices",
    ],
)
def test_a_script_stops_where_nobody_named_the_column(
    desk: _Desk, line: str, typed: Sequence[str] | None
) -> None:
    flags = ("--until", "8h", "--yes") if typed is not None else ("--until", "8h")
    ran = desk(*filter(None, [line]), "churn.csv", *flags, typed=typed)
    assert (ran.exit_code, ran.door, desk.client.sent, desk.jobs) == (2, None, [], [])
    assert not desk.db.exists()
    head = "No --target was given, so no run was started. Type the one you mean:"
    at = ran.lines.index(head)
    commands = _commands(ran)
    named = [command[-1] for command in commands]
    assert len({*named} - {"customerID"}) == len(commands) == 4
    assert ran.lines[at + 5] == "or the same with another column behind --target"
    assert ran.lines[-1] == (
        f"For --target {named[0]}, better left out: customerID (every row has its own). To leave "
        "it out, add: --drop customerID"
    )
    # What it prints starts the run, and leaves nothing out.
    assert commands[0][:2] == ["--data", "churn.csv"]
    assert "--until 8h" in ran.lines[at + 1]
    started = desk(*commands[0])
    assert (started.target, len(started.features)) == (named[0], 6)


def test_a_class_column_alone_does_not_start_a_script(desk: _Desk) -> None:
    """Code is sure of it, and it can still be the wrong one."""
    _churn().rename(columns={"Churn": "class"}).to_csv("class.csv", index=False)
    assert columns.choose(columns.look(pd.read_csv("class.csv"))).sure
    assert desk("class.csv").exit_code == 2
    assert desk("class.csv", "--yes", typed=()).exit_code == 2


@pytest.mark.parametrize("typed", [None, ()], ids=["no terminal", "--yes at one"])
def test_a_line_that_names_the_whole_column_starts_a_script(
    desk: _Desk, typed: Sequence[str] | None
) -> None:
    ran = desk("predict churn", "churn.csv", *([] if typed is None else ["--yes"]), typed=typed)
    assert (ran.exit_code, ran.target) == (0, "Churn")
    assert ran.lines[0] == "the run predicts Churn (No or Yes), because your line asks for it"
    assert not [job for job in desk.jobs if job[0] == "pick"]


def test_a_script_with_a_target_says_one_line_more_and_leaves_nothing_out(desk: _Desk) -> None:
    flags = ("--data", "churn.csv", "--target", "Churn")
    plain = desk(*flags, "--memory", "one.db", "--drop", "none")
    asked = desk(*flags, "--memory", "two.db")
    more = [line for line in asked.lines if line not in plain.lines]
    assert [line for line in plain.lines if line not in asked.lines] == []
    assert more == [
        "still in the run: customerID (every row has its own). To leave it out, add: "
        "--drop customerID"
    ]
    assert asked.features == plain.features == [*_churn().columns][:-1]
    # Nobody chose to keep that column, so no later run may read it as a choice.
    assert asked.door is not None
    assert plain.door is not None
    assert (asked.door["run_record"].dropped, plain.door["run_record"].dropped) == (None, ())
    at_a_terminal = desk(*flags, "--yes", "--memory", "three.db", typed=())
    assert at_a_terminal.features == plain.features
    assert at_a_terminal.blocks == []


def _commands(ran: _Ran) -> list[list[str]]:
    """The printed commands, as a shell hands them on."""
    return [read_back(line)[2:] for line in ran.lines if line.startswith("  iterate run ")]


@pytest.mark.parametrize("flags", [(), ("--metric", "rmse")])
def test_no_command_names_a_column_that_cannot_be_predicted(
    desk: _Desk, flags: tuple[str, ...]
) -> None:
    _holed().assign(bill=[f"{n}.5" if n % 9 else " " for n in range(400)]).to_csv(
        "tips.csv", index=False
    )
    ran = desk("tips.csv", *flags)
    commands = _commands(ran)
    assert (ran.exit_code, len(commands) > 1) == (2, True)
    for command in commands:
        assert desk(*command).exit_code == 0, command
    if flags:
        assert {command[-1] for command in commands} == {"size", "tenure", "Charges"}
        assert "or the same with another column" not in ran.output


def _survey(cells: list[Any]) -> pd.DataFrame:
    """Two numbers in front of more columns than are tried, all like these cells."""
    frame = _churn()
    asked = {f"question{n}": cells for n in range(12)}
    return frame[["Charges", "tenure"]].assign(**asked, sold=frame["Churn"])


@pytest.mark.parametrize(
    ("last", "flags"), [(None, ()), (None, ("--metric", "rmse")), ("c", ("--metric", "rmse"))]
)
def test_columns_that_are_known_to_be_refused_stand_in_the_way_of_no_other(
    desk: _Desk, last: str | None, flags: tuple[str, ...]
) -> None:
    _survey(["a", "b", last, "b"] * 100).to_csv("houses.csv", index=False)
    desk.agent.picks = None
    script = desk("houses.csv", *flags)
    named = [command[-1] for command in _commands(script)]
    assert named == [*([] if flags else ["sold"]), "tenure", "Charges"]
    assert "another column behind --target" not in script.output
    ran = desk("houses.csv", *flags, typed=["", "yes"])
    assert ran.target == ("tenure" if flags else "sold")


def test_a_script_says_so_where_no_likely_column_can_be_predicted(desk: _Desk) -> None:
    _churn()[["gender", "Contract", "Churn"]].to_csv("words.csv", index=False)
    ran = desk("words.csv", "--metric", "rmse")
    assert ran.exit_code == 2
    assert "no --target was given, and Churn cannot be predicted: --metric: rmse" in _error(ran)
    assert "Another one" not in _error(ran)
    # Not all of these are tried.
    _survey(["a", "b", "c", "b"] * 100).to_csv("houses.csv", index=False)
    said = _error(desk("houses.csv", "--metric", "f1 of d"))
    assert "Another one can still be named with --target" in said


_MORE = "Your line only helps to find the column to predict. Nothing else was done with it; to "


@pytest.mark.parametrize(
    ("line", "said"),
    [
        (
            "predict churn, dont use gender",
            "Your line also names gender. Nothing was done with that; to leave it out, add: "
            "--drop gender",
        ),
        ("predict churn, leave out customerID", ""),
        (
            "predict rooms as numbers",
            "Your line also says how to read rooms. Nothing was done with that; for numbers, add: "
            "--labels-as numbers",
        ),
        (
            "predict rooms as numbers, without gender or contract",
            "Your line also names gender and Contract and says how to read rooms. Nothing was done "
            "with that; to leave them out, add: --drop gender --drop Contract; for numbers, add: "
            "--labels-as numbers",
        ),
        ("predict churn, leave out the postcode", f"{_MORE}leave a column out, add: --drop NAME"),
    ],
)
def test_a_script_does_nothing_with_what_else_its_line_says_and_names_the_flag(
    desk: _Desk, line: str, said: str
) -> None:
    ran = desk(line, "churn.csv")
    assert ran.exit_code == 0
    assert ran.features == [x for x in _churn() if x != ran.target]
    assert ran.door is not None
    assert ran.door["dataset"].task == "classification"
    assert [x for x in ran.lines if x.startswith("Your line")] == ([said] if said else [])
    # A column that would go anyway has its flag in the line for those.
    assert "To leave it out, add: --drop customerID" in ran.output
    flags = [flag for part in said.split("add: ")[1:] for flag in part.split(";")[0].split()]
    if flags and "NAME" not in flags:
        assert "Your line" not in desk(line, "churn.csv", *flags).output


def test_a_line_about_people_without_something_leaves_nothing_out(desk: _Desk) -> None:
    _churn().assign(job=["yes", "no"] * 200).to_csv("people.csv", index=False)
    line = "predict churn for people without a job"
    script = desk(line, "people.csv")
    assert "job" in script.features
    ran = desk(line, "people.csv", typed=["yes"])
    assert "job" in ran.features
    said = "Your line also names job. Nothing was done with that; to leave it out, type: leave out"
    assert ran.blocks[0].endswith(f"{said} job")
    # Where the line settles the target, what else it names is no other target.
    ran = desk("predict churn, not contract", "churn.csv", typed=["yes"])
    assert "Your line also names Contract. Nothing was done with that" in ran.blocks[0]


def test_a_column_that_the_line_goes_by_is_not_told(desk: _Desk) -> None:
    _tweets().rename(columns={"tweet": "title"}).to_csv("goods.csv", index=False)
    task = ("--task", "say which label the title belongs to", *_IRONY[2:])
    script = desk("goods.csv", "--target", "label", *task)
    assert "--drop title" not in script.output
    for line in ("predict churn from tenure and contract", "which gender will leave"):
        assert "also names" not in desk(line, "churn.csv", typed=["", "yes"]).output


def test_two_wishes_in_front_are_both_taken(desk: _Desk) -> None:
    ran = desk("churn.csv", typed=["predict churn, leave out gender", "yes please", "yes"])
    assert "Noted: without gender" in ran.output
    assert (ran.target, "gender" in ran.features) == ("Churn", False)


def test_nope_in_front_is_a_no(desk: _Desk) -> None:
    ran = desk("churn.csv", typed=["nope"])
    assert (ran.exit_code, ran.door) == (1, None)


def test_part_of_a_name_behind_drop_is_no_line(desk: _Desk) -> None:
    ran = desk("--data", "churn.csv", "--target", "Churn", "--drop", "gender", "customer")
    assert (ran.exit_code, ran.door) == (2, None)
    assert "'customer' stands there without a flag. Did you mean --drop customerID?" in ran.output


def test_where_a_script_stops_the_line_is_told_too(desk: _Desk) -> None:
    ran = desk("leave out gender. who is about to go", "churn.csv")
    assert (ran.exit_code, "gender" in str(_commands(ran))) == (2, False)
    assert ran.lines[-1] == (
        "Your line also names gender. Nothing was done with that; to leave it out, add: "
        "--drop gender"
    )
    # Contract is among those that it offers.
    ran = desk("who will cancel the contract", "churn.csv")
    assert "Contract" in str(_commands(ran))
    assert "Your line" not in ran.output


def test_what_a_task_names_stands_in_the_one_line_of_a_script(desk: _Desk) -> None:
    _tweets().to_csv("tweets.csv", index=False)
    task = ("--task", "say whether the tweet is ironic, ignoring lang", *_IRONY[2:])
    flags = ("tweets.csv", "--target", "label", *task)
    ran = desk(*flags)
    more = [line for line in ran.lines if "--drop" in line]
    assert more == [
        "still in the run: tweet_id (it only numbers the rows), lang (your task names it). To "
        "leave them out, add: --drop tweet_id --drop lang"
    ]
    assert ran.features == ["tweet_id", "tweet", "lang"]
    assert "--drop" not in desk(*flags, "--drop", "none").output
    asked = desk(*flags, typed=["yes"])
    said = "Your task also names lang. Nothing was done with that; to leave it out, type: leave out"
    assert said in asked.blocks[0]
    assert "lang" in asked.features


@pytest.mark.parametrize(
    "words",
    [
        ("customer churn", "--drop", "customerID"),
        ("monthly charges", "--target", "Churn"),
        ("customer", "--target", "Churn"),
    ],
)
def test_a_headline_is_no_list_of_columns(desk: _Desk, words: tuple[str, ...]) -> None:
    ran = desk(*words, "churn.csv", typed=["yes"] if "--target" in words else ["", "yes"])
    assert (ran.exit_code, ran.target) == (0, "Churn")


@pytest.mark.parametrize(
    ("words", "said"),
    [
        (
            ("--target", "Churn", "--drop", "customerID", "gender"),
            "'gender' stands there without a flag. --drop takes one column each: --drop "
            "customerID --drop gender",
        ),
        (("--target", "Churn", "--drop", "none", "gender"), "one column each: --drop gender"),
        (
            ("--drop", "customerID", "gender", "Churn"),
            "'gender Churn' stands there without a flag. --drop takes one column each: --drop "
            "customerID --drop gender --drop Churn. To predict it, type: --target gender",
        ),
        (("--drop", "gender", "gender", "tenure"), "each: --drop gender --drop tenure. To predict"),
        (
            ("--target", "Churn", "gender"),
            "--target names the column to predict already, so 'gender' is one too many. To leave "
            "it out, add: --drop gender",
        ),
    ],
)
def test_the_name_of_a_column_behind_a_flag_is_not_taken_for_the_line(
    desk: _Desk, words: tuple[str, ...], said: str
) -> None:
    ran = desk("--data", "churn.csv", *words)
    assert (ran.exit_code, ran.door) == (2, None)
    assert said in _error(ran)


def test_drop_none_goes_on_into_the_printed_commands(desk: _Desk) -> None:
    commands = _commands(desk("churn.csv", "--drop", "none"))
    assert [command[-2:] for command in commands] == [["--drop", "none"]] * 4


def test_a_column_called_none_can_be_left_out(desk: _Desk) -> None:
    _churn().assign(none=[1, 2] * 200).to_csv("none.csv", index=False)
    ran = desk("none.csv", "--target", "Churn", "--drop", "none")
    assert ("none" in ran.features, "customerID" in ran.features) == (False, True)


def test_the_printed_command_can_be_pasted_and_holds_no_secret(desk: _Desk) -> None:
    frame = _churn().rename(columns={"Churn": "it's gone", "tenure": "months here"})
    frame.to_csv("my file.csv", index=False)
    ran = desk(
        *("my file.csv", "--api-key", "sk-secret", "--base-url", "http://me:pass@here:11434"),
        *("--no-critique", "--drop", "gender", "--drop", "customerID"),
    )
    assert ran.exit_code == 2, ran.output
    assert "sk-secret" not in ran.output
    assert "me:pass" not in ran.output
    assert "Not shown above, so type it again: --api-key, --base-url" in ran.lines
    commands = _commands(ran)
    assert [c[c.index("--target") + 1] for c in commands if "it's gone" in c] == ["it's gone"]
    for command in commands:
        assert command[:2] == ["--data", "my file.csv"]
        assert "--no-critique" in command
        assert command[-4:] == ["--drop", "gender", "--drop", "customerID"]
    assert desk(*commands[0]).features == [
        x for x in frame.columns if x not in ("gender", "customerID", commands[0][-5])
    ]


# ─── the question in front ───────────────────────────────────────────────────


@pytest.mark.parametrize("answer", ["", "yes", "Churn", "predict churn"])
def test_enter_takes_the_column_the_eval_builder_picked(desk: _Desk, answer: str) -> None:
    ran = desk("which customers are about to leave us", "churn.csv", typed=[answer, "yes"])
    assert (ran.exit_code, ran.target) == (0, "Churn")
    assert ran.lines[:2] == [
        "asking the Eval Builder (gemma4:12b) which column to predict",
        "I would predict Churn: it says who left.",
    ]
    assert ran.lines[2].startswith(_ENTER.strip())
    assert [job[0] for job in desk.jobs] == ["pick", "write"]
    assert desk.jobs[0][1] == "which customers are about to leave us"
    assert "Churn (No or Yes), because it says who left." in ran.blocks[0]


@pytest.mark.parametrize("answer", ["tenure", "predict tenure", "no, tenure", "the tenure column"])
def test_another_column_is_typed_there_before_the_eval_builder_starts(
    desk: _Desk, answer: str
) -> None:
    ran = desk("churn.csv", typed=[answer, "yes"])
    assert ran.target == "tenure"
    assert [job[:2] for job in desk.jobs] == [("pick", ""), ("write", "tenure")]
    assert (
        "tenure (whole numbers, 0 to 71), as you said. Another one? Type: predict Churn"
        in (ran.blocks[0])
    )


def test_a_no_there_starts_nothing_and_says_what_it_cost(desk: _Desk) -> None:
    ran = desk("churn.csv", typed=["no"])
    assert (ran.exit_code, ran.door) == (1, None)
    assert ran.lines[-1].endswith("no run started. The Eval Builder made 1 call, no API fees")
    assert not desk.db.exists()


def test_a_column_nobody_can_predict_is_not_proposed_and_refused_there(desk: _Desk) -> None:
    _holed().to_csv("tips.csv", index=False)
    desk.agent.picks = ("tip", "")
    ran = desk("tips.csv", typed=["predict the tip", "what", "", "yes"])
    empty = "'tip' is empty in 30 of the 400 rows"
    assert ran.lines[1].startswith(f"tip cannot be predicted: {empty}")
    assert ran.lines[2] == "I would predict size: it is the likeliest one that can be."
    (refused,) = [line for line in ran.lines if f"I cannot predict tip: {empty}" in line]
    assert refused.endswith(" Type another column, or no to stop.")
    assert ran.target == "size"
    assert (ran.output.count(_BLOCK), [job[0] for job in desk.jobs]) == (1, ["pick"])


def _holed() -> pd.DataFrame:
    frame = _churn().drop(columns=["Churn", "customerID"])
    tip = np.random.default_rng(1).random(len(frame)).round(3) * 9
    tip[:30] = np.nan
    return frame.assign(tip=tip, size=frame.pop("rooms"))


@pytest.mark.parametrize(
    ("line", "noted", "features"),
    [
        ("keep customerID", "with customerID", 6),
        ("leave out gender", "without gender", 4),
        ("as numbers", "rooms is read as numbers", 5),
    ],
)
def test_a_line_on_the_other_columns_is_no_yes_to_the_guess(
    desk: _Desk, line: str, noted: str, features: int
) -> None:
    desk.agent.picks = ("rooms", "how big it is")
    ran = desk("churn.csv", typed=[line, "no"])
    assert (ran.exit_code, ran.door) == (1, None)
    assert [job[0] for job in desk.jobs] == ["pick"]
    assert f"Noted: {noted}." in ran.lines
    assert ran.lines.count("I would predict rooms: how big it is.") == 2
    ran = desk("churn.csv", typed=[line, "", "yes"])
    assert (ran.target, len(ran.features)) == ("rooms", features)


def test_undo_takes_back_the_last_change_in_front(desk: _Desk) -> None:
    typed = ["leave out gender", "leave out rooms", "undo", "yes", "yes"]
    ran = desk("churn.csv", typed=typed)
    assert ran.features == ["tenure", "Contract", "rooms", "Charges"]
    assert "Noted: with rooms." in ran.lines
    typed = ["undo", "leave out gender", "undo", "undo", "", "yes"]
    ran = desk("churn.csv", "--fresh", typed=typed)
    assert "gender" in ran.features
    assert ran.output.count("There is nothing to undo.") == 2


def test_a_labels_flag_counts_for_the_column_that_is_typed_in_front(desk: _Desk) -> None:
    desk.agent.picks = ("Charges", "")
    flags = ("churn.csv", "--labels-as", "numbers", "--fresh")
    ran = desk(*flags, typed=["rooms", "yes"])
    assert _handed(ran) == _handed(desk(*flags, "--target", "rooms", typed=["yes"]))
    assert ran.door is not None
    assert ran.door["dataset"].task == "regression"


def test_a_column_named_with_drop_is_neither_picked_nor_told(desk: _Desk) -> None:
    desk("churn.csv", "--drop", "gender", typed=["", "yes"])
    assert desk.jobs[0][2] == ["customerID", "tenure", "Contract", "rooms", "Charges", "Churn"]
    # Code would be sure of this one.
    _churn().assign(**{"class": ["a", "b"] * 200}).to_csv("class.csv", index=False)
    assert desk("class.csv", "--drop", "class", typed=["", "yes"]).target == "Churn"


def test_what_else_the_line_says_is_told_once_at_the_question(desk: _Desk) -> None:
    flags = ("churn.csv", "--fresh")
    line = "predict rooms as numbers, ignore gender"
    ran = desk(line, *flags, typed=["yes"])
    said = (
        "Your line also names gender and says how to read rooms. Nothing was done with that; to "
        "leave it out, type: leave out gender; for numbers, type: as numbers"
    )
    assert ran.blocks[0].endswith(said)
    named = ("--target", "rooms", "--drop", "customerID")
    assert _handed(ran) == _handed(desk(*flags, *named, typed=["yes"]))
    # What it says to type does it.
    ran = desk(line, *flags, typed=["leave out gender", "as numbers", "yes"])
    more = ("--drop", "gender", "--labels-as", "numbers")
    assert _handed(ran) == _handed(desk(*flags, *named, *more, typed=["yes"]))
    assert ran.output.count("Your line") == 1
    # No reading is offered that is refused.
    ran = desk("predict rooms as numbers", *flags, "--metric", "f1_macro", typed=["yes"])
    assert (ran.exit_code, "Your line" in ran.output) == (0, False)


def test_where_the_model_is_not_sure_code_guesses_and_asks(desk: _Desk) -> None:
    desk.agent.picks = None
    ran = desk("churn.csv", typed=["", "yes"])
    assert ran.lines[1] == (
        "I would predict Churn: it is the last column that could be the answer, so this is a guess."
    )
    assert ran.exit_code == 0


def test_a_model_that_answers_nothing_ends_the_run_there(desk: _Desk) -> None:
    desk.client.dead = True
    ran = desk("churn.csv", typed=["", "yes"])
    assert (ran.exit_code, ran.door) == (2, None)
    said = _error(ran)
    assert "gemma4:12b runs the loop and gave no answer, asked twice. No run started." in said


@pytest.mark.parametrize(
    ("words", "frame"),
    [
        (("predict churn", "churn.csv"), None),
        (("class.csv",), {"Churn": "class"}),
        (("churn.csv", "--target", "Churn"), None),
    ],
    ids=["the line names it", "it is called class", "--target"],
)
def test_no_question_stands_in_front_where_code_is_sure(
    desk: _Desk, words: tuple[str, ...], frame: dict[str, str] | None
) -> None:
    if frame is not None:
        _churn().rename(columns=frame).to_csv("class.csv", index=False)
    ran = desk(*words, typed=["yes"])
    assert ran.exit_code == 0, ran.output
    assert _ENTER.strip() not in ran.output
    assert [job[0] for job in desk.jobs] == ["write"]
    waits = [line for line in ran.lines if "press Ctrl-C and add --target NAME" in line]
    assert len(waits) == (0 if "--target" in words else 1)


def test_the_model_reads_no_value_of_the_file(desk: _Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real Eval Builder is asked here, before the rows are split."""
    frame = _churn()
    monkeypatch.undo()
    monkeypatch.chdir(desk.folder)
    client = _Client()
    seen = columns.look(frame)
    eval_builder.pick_target(client, "which customers leave", seen)  # type: ignore[arg-type]
    sent = " ".join(client.sent)
    assert "Contract: a few values" in sent
    for name in frame:
        for cell in {str(value) for value in frame[name]}:
            assert len(cell) < 3 or cell not in sent


# ─── the two lines of the usual question ─────────────────────────────────────


def test_a_target_at_a_terminal_shows_what_goes_and_the_yes_takes_it(desk: _Desk) -> None:
    ran = desk("churn.csv", "--target", "Churn", typed=["yes"])
    assert ran.blocks == [
        "predicts Churn (No or Yes), as you said. Another one? Type: predict Charges columns 5 of "
        "the other 6 are used. Left out: customerID, because every row has its own. Wrong? Type: "
        "keep customerID"
    ]
    assert ran.output.index(_BLOCK) < ran.output.index("How every try will be judged")
    assert ran.features == ["gender", "tenure", "Contract", "rooms", "Charges"]
    assert ran.door is not None
    assert ran.door["run_record"].dropped == ("customerID",)
    assert desk("churn.csv", "--target", "Churn", typed=["no"]).door is None


def test_with_drop_the_run_proposes_nothing_more(desk: _Desk) -> None:
    ran = desk("churn.csv", "--target", "Churn", "--drop", "gender", typed=["yes"])
    assert "Left out: gender, as you said." in ran.blocks[0]
    assert "customerID" in ran.features
    kept = desk("churn.csv", "--target", "Churn", "--drop", "none", typed=["yes"])
    assert "All 6 others are used." in kept.blocks[0]


@pytest.mark.parametrize(
    ("drop", "said"),
    [
        (["customerid"], "there is no column 'customerid' in churn.csv. Did you mean customerID?"),
        (["nothing"], "there is no column 'nothing' in churn.csv. The columns: customerID, gender"),
        (["Churn"], "--target and --drop both name 'Churn'"),
        ([x for x in _churn().columns if x != "Churn"], "no column is left to learn from"),
    ],
)
def test_a_drop_that_cannot_be_is_refused(desk: _Desk, drop: list[str], said: str) -> None:
    ran = desk("churn.csv", "--target", "Churn", *(w for x in drop for w in ("--drop", x)))
    assert (ran.exit_code, ran.door) == (2, None)
    assert said in _error(ran)


@pytest.mark.parametrize(
    ("target", "said"),
    [
        ("churn", "Did you mean Churn?"),
        ("Chrun", "Did you mean Churn?"),
        ("contarct", "Did you mean Contract?"),
        ("nothing", "The columns: customerID, gender, tenure"),
    ],
)
def test_a_target_that_is_not_there_is_refused_with_the_names_that_are(
    desk: _Desk, target: str, said: str
) -> None:
    for typed in (None, ["yes"]):
        ran = desk("churn.csv", "--target", target, typed=typed)
        assert (ran.exit_code, ran.door, desk.jobs) == (2, None, [])
        assert f"--target: there is no column '{target}' in churn.csv. {said}" in _error(ran)


def test_no_offer_names_a_column_that_cannot_be_predicted(desk: _Desk) -> None:
    _churn()[["rooms", "tenure", "gender", "Contract", "Churn"]].to_csv("few.csv", index=False)
    flags = ("few.csv", "--target", "tenure", "--metric", "rmse")
    typed = ["help", "I would rather go by Contract", "I would rather go by rooms", "no"]
    ran = desk(*flags, typed=typed)
    # The labels of the other three cannot be scored as numbers.
    assert "Another one? Type: predict rooms" in ran.blocks[0]
    assert "Of the columns: predict rooms, leave out rooms." in ran.lines
    way = "To leave a column out of the run, type: leave out"
    assert f"{way} Contract" in ran.lines
    assert f"{way} rooms   to predict it: predict rooms" in ran.lines
    ran = desk(*flags, typed=["leave out tenure", "no"])
    assert "tenure is what it predicts. For another one, type: predict rooms" in ran.output
    ran = desk(*flags, "--drop", "rooms", typed=["leave out tenure", "no"])
    assert "tenure is what it predicts." in ran.output
    assert "For another one" not in ran.output


@pytest.mark.usefixtures("no_evals")
def test_the_short_question_tells_what_else_the_line_says(desk: _Desk) -> None:
    ran = desk("predict churn, ignore gender", "churn.csv", typed=["leave out gender", "no"])
    assert ["Your line also names gender." in block for block in ran.blocks] == [True, False]


@pytest.mark.usefixtures("no_evals")
def test_the_short_question_offers_a_column_that_can_be_predicted(desk: _Desk) -> None:
    _churn()[["tenure", "Contract", "rooms"]].to_csv("few.csv", index=False)
    flags = ("few.csv", "--metric", "rmse")
    ran = desk("predict rooms", *flags, typed=["hm", "predict tenure", "undo", "yes"])
    assert "I could not read that. Type yes, no or: predict tenure" in ran.output
    assert (ran.target, len(ran.blocks)) == ("rooms", 3)


# ─── a correction is the same run as the flags ───────────────────────────────

_IRONY = ("--task", "say whether the tweet is ironic", "--target-model", "gemma4:12b")


def _tweets(rows: int = 300) -> pd.DataFrame:
    draw = np.random.default_rng(3)
    words = ["sun", "rain", "train", "late", "again", "great", "monday", "coffee", "queue", "yes"]
    return pd.DataFrame(
        {
            "tweet_id": np.arange(rows) * 3 + 100_000,
            "tweet": [" ".join(draw.choice(words, 8)) + f" {n}" for n in range(rows)],
            "lang": draw.choice(["en", "de"], rows),
            "label": draw.choice(["ironic", "not ironic"], rows),
        }
    )


def _photo_list(folder: Path, rows: int = 60) -> None:
    for n in range(rows):
        png(folder / "images" / f"{n:03}.png", n, klass=n % 3)
    pd.DataFrame(
        {
            "image": [f"images/{n:03}.png" for n in range(rows)],
            "camera": ["left", "right", "right", "left"] * (rows // 4),
            "label": ["cat", "dog", "fox"] * (rows // 3),
        }
    ).to_csv(folder / "pets.csv", index=False)


@pytest.mark.parametrize(
    ("words", "typed", "flags"),
    [
        (("churn.csv", "--target", "Churn"), ["predict tenure"], ("--target", "tenure")),
        (
            ("churn.csv", "--target", "Churn"),
            ["leave out gender"],
            ("--target", "Churn", "--drop", "customerID", "--drop", "gender"),
        ),
        (
            ("churn.csv", "--target", "Churn"),
            ["keep customerID"],
            ("--target", "Churn", "--drop", "none"),
        ),
        (
            ("churn.csv", "--target", "rooms"),
            ["as numbers"],
            ("--target", "rooms", "--labels-as", "numbers"),
        ),
        (
            ("churn.csv",),
            ["", "leave out gender", "predict rooms", "as numbers", "keep gender"],
            ("--target", "rooms", "--labels-as", "numbers"),
        ),
        (("tweets.csv", "--target", "lang", *_IRONY), ["predict label"], ("--target", "label")),
        (
            ("tweets.csv", "--target", "label", *_IRONY),
            ["leave out lang"],
            ("--target", "label", "--drop", "tweet_id", "--drop", "lang"),
        ),
        (
            ("churn.csv", "--target", "Churn"),
            ["the target is rooms", "drop gender, keep customerID"],
            ("--target", "rooms", "--drop", "gender"),
        ),
        (
            ("pets.csv", "--target", "label"),
            ["keep camera"],
            ("--target", "label", "--drop", "none"),
        ),
    ],
    ids=[
        *("target", "out", "keep", "numbers", "a chain", "prompt target", "prompt out"),
        *("two at once", "photos"),
    ],
)
def test_a_corrected_run_is_the_one_with_the_flags_typed(
    desk: _Desk, words: tuple[str, ...], typed: list[str], flags: tuple[str, ...]
) -> None:
    _tweets().to_csv("tweets.csv", index=False)
    _photo_list(desk.folder)
    task = _IRONY if "--task" in words else ()
    corrected = desk(*words, "--fresh", typed=[*typed, "yes"])
    assert corrected.exit_code == 0, corrected.output
    assert "starting over" in corrected.output

    as_typed = desk(words[0], *task, "--fresh", *flags, typed=["yes"])

    assert as_typed.exit_code == 0, as_typed.output
    assert "starting over" not in as_typed.output
    assert _handed(corrected) == _handed(as_typed)


def test_a_correction_of_a_split_of_your_own_is_the_run_with_the_flags_typed(desk: _Desk) -> None:
    _your_split()
    split = (*_SPLIT, "--fresh")
    corrected = desk(*split, typed=["", "predict gender", "leave out rooms", "yes"])
    flags = ("--target", "gender", "--drop", "customerID", "--drop", "rooms")
    assert _handed(corrected) == _handed(desk(*split, *flags, typed=["yes"]))
    assert corrected.features == ["tenure", "Contract", "Charges", "Churn"]


def test_the_evals_stay_where_a_column_goes_and_are_made_anew_for_another_target(
    desk: _Desk,
) -> None:
    ran = desk(
        *("churn.csv", "--target", "Churn"),
        typed=["drop all bars", "leave out gender", "predict tenure", "yes"],
    )
    assert [job[:2] for job in desk.jobs] == [("write", "Churn"), ("write", "tenure")]
    # Neither a left-out column nor the old one goes to the Eval Builder.
    assert desk.jobs[1][2] == ["Contract", "rooms", "Charges", "Churn"]
    assert "starting over: without gender" in ran.output
    screens = ran.output.split("How every try will be judged")
    assert "with your changes" in screens[3].splitlines()[0]
    assert (
        "starting over: the run predicts tenure now, so how every try is judged is worked out "
        "anew, without what you typed about it"
    ) in ran.output
    assert "with your changes" not in screens[4].splitlines()[0]


def test_a_group_on_the_column_that_goes_has_the_evals_made_anew(desk: _Desk) -> None:
    _churn(2_000).to_csv("churn.csv", index=False)
    lines = ['watch Contract == "Month-to-month"', "drop Contract", "leave out Contract", "yes"]
    ran = desk("churn.csv", "--target", "Churn", typed=lines)
    assert "Out of the run, or only the group? Type: leave out Contract" in ran.output
    assert "A group or a bar stands on Contract, so how every try is judged" in ran.output
    assert [job[0] for job in desk.jobs] == ["write", "write"]
    assert ran.features == ["gender", "tenure", "rooms", "Charges"]


def test_the_group_on_a_column_is_named_by_its_own_number(desk: _Desk) -> None:
    _churn(2_000).to_csv("churn.csv", index=False)
    watch = ["watch tenure < 20", 'watch Contract == "Month-to-month"']
    ran = desk("churn.csv", "--target", "Churn", typed=["drop all groups", *watch, "drop Contract"])
    (said,) = [x for x in ran.output.splitlines() if "Out of the run, or only the group?" in x]
    drop = said.rpartition("or: ")[2]
    typed = ["drop all groups", *watch, drop, "yes"]
    door = desk("churn.csv", "--target", "Churn", "--fresh", typed=typed).door
    assert door is not None
    # A rule is watched for each of the two labels.
    left = [group.rule for group in door["judge"].evals.groups]
    assert sorted(left) == ['Contract == "Month-to-month"', "tenure < 20", "tenure < 20"]


def test_a_line_with_a_wish_of_each_kind_is_not_read_in_half(desk: _Desk) -> None:
    ran = desk("churn.csv", "--target", "Churn", typed=["drop all bars, leave out gender", "yes"])
    said = "Type them one at a time: leave out gender   then: drop all bars"
    assert said in ran.output
    assert ("gender" in ran.features, len(ran.blocks)) == (True, 1)
    assert "with your changes" not in ran.output


def test_as_numbers_changes_nothing_where_they_are_read_so(desk: _Desk) -> None:
    ran = desk("churn.csv", "--target", "tenure", typed=["main is rmse", "as numbers", "yes"])
    assert "tenure is predicted as numbers already." in ran.output
    assert [job[0] for job in desk.jobs] == ["write"]
    assert ran.door is not None
    assert ran.door["judge"].evals.main == "rmse"


def test_your_own_evals_stay_where_the_agents_first_ones_stood_on_the_column(desk: _Desk) -> None:
    """The group that it wrote goes with the column, and the rest of its evals can come back."""
    frame = _churn(3_000)
    of_women = (frame["gender"] == "Female") & (np.arange(3_000) % 3 > 0)
    frame.assign(Churn=frame["Churn"].mask(of_women, "Yes")).to_csv("churn.csv", index=False)
    flags = ("churn.csv", "--target", "Churn", "--fresh")
    first = desk(*flags, typed=["yes"]).door
    assert first is not None
    groups = first["judge"].evals.groups
    ours = [str(n) for n, group in enumerate(groups, 1) if "gender" in group.rule]
    assert ours
    desk.jobs.clear()

    drops = [f"drop group {n}" for n in reversed(ours)]
    typed = [*drops, "drop all bars", "leave out gender", "yes"]
    ran = desk(*flags, typed=typed)

    assert [job[0] for job in desk.jobs] == ["write"]
    assert ran.door is not None
    kept = ran.door["judge"].evals
    assert (kept.by, kept.bars, "gender" in ran.features) == ("you", (), False)
    assert len(kept.groups) == len(groups) - len(ours)
    assert "gender" not in json.dumps(kept.kept())
    # What the agent wrote first is there to go back to, without that group.
    ran = desk(*flags, typed=[*typed[:-1], "start over", "yes"])
    assert ran.door is not None
    back = ran.door["judge"].evals
    assert (back.by, back.bars) == ("agent", first["judge"].evals.bars)
    assert len(back.groups) == len(kept.groups)


@pytest.mark.parametrize(
    ("line", "seen"),
    [("leave out tenure", ()), ("keep customerID", ("tenure over 10: 66 to 30",))],
)
def test_what_the_eval_builder_tested_goes_with_a_column_and_stays_where_one_comes_back(
    desk: _Desk, line: str, seen: tuple[str, ...]
) -> None:
    ran = desk("churn.csv", "--target", "Churn", typed=[line, "yes"])
    assert [job[0] for job in desk.jobs] == ["write"]
    assert ran.door is not None
    assert ran.door["judge"].evals.notes.seen == seen
    back = desk("churn.csv", "--target", "Churn", "--fresh", typed=[line, "undo", "yes"])
    assert back.door is not None
    assert back.door["judge"].evals.notes.seen == ("tenure over 10: 66 to 30",)


def test_no_word_of_the_eval_builder_on_a_column_outlives_it() -> None:
    frame = _churn(2_000)
    look = evals.look_at(split_frame(frame.drop(columns="customerID"), "Churn"))
    on = evals.Group('gender == "Male"', "Yes", name="the men", by="agent")
    of = evals.Group("tenure < 20", "Yes", name="new, of any gender", by="agent")
    yours = evals.Group("rooms > 2", "Yes", name="gender aside", by="you")
    notes = evals.Notes(
        *("gemma4:12b", "call them by gender", "agent"),
        (evals.Meaning("Yes", "gender left"), evals.Meaning("No", "gender stays", "you")),
        ("gender is Male: 3 to 1",),
        "I look at gender",
    )
    now = evals.Evals(
        "f1_macro",
        *((evals.Bar("Yes", on.rule), evals.Bar("Yes")), (on, of, yours), "agent"),
        *("each gender counts", evals.Evals("", (), (on,))),
        main_by="agent",
        off=((on.rule, "No"), ("", "")),
        notes=notes,
        danger=evals.Danger("Yes", "gender"),
    )

    left = evals.without_columns(now, look, {"gender"})

    assert (left.bars, left.off) == ((evals.Bar("Yes"),), (("", ""),))
    assert [group.rule for group in left.groups] == [of.rule, yours.rule]
    # Only what the user typed names it still.
    own = ("gender aside", "gender stays", "I look at gender")
    text = json.dumps(left.kept())
    assert text.count("gender") == len(own)
    assert all(words in text for words in own)


def test_undo_brings_the_question_before_the_correction_back(desk: _Desk) -> None:
    lines = ["drop all bars", "predict tenure", "undo", "yes"]
    ran = desk("churn.csv", "--target", "Churn", typed=lines)
    assert ran.target == "Churn"
    assert [job[:2] for job in desk.jobs] == [("write", "Churn"), ("write", "tenure")]
    assert ran.door is not None
    judge = ran.door["judge"]
    assert (judge.evals.by, judge.evals.bars) == ("you", ())
    assert ran.features == ["gender", "tenure", "Contract", "rooms", "Charges"]


@pytest.mark.parametrize("question", ["the usual one", "the short one", "in front"])
def test_the_reason_behind_a_change_is_said_back(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, question: str
) -> None:
    if question == "the short one":
        monkeypatch.setattr(evals, "look_at", None)
    flags = ("churn.csv",) if question == "in front" else ("churn.csv", "--target", "Churn")
    ran = desk(*flags, typed=["leave out gender, we must not miss a leaver", "no"])
    head = "Noted" if question == "in front" else "starting over"
    assert (
        f"{head}: without gender. The rest of your line was not read: we must not miss a leaver. "
        "If it is about how tries are judged, type it alone"
    ) in ran.output
    if question == "in front":
        ran = desk(*flags, typed=["predict tenure, we want to plan", "no"])
        assert "The rest of your line was not read: we want to plan. If it is" in ran.output
        assert "tenure (whole numbers, 0 to 71), as you said." in ran.blocks[0]


@pytest.mark.parametrize(
    ("typed", "gender", "main"),
    [
        # An undo goes back over the last line, of either kind.
        (["leave out gender", "main is accuracy", "undo", "yes"], False, "f1_macro"),
        (["leave out gender", "main is accuracy", "undo", "undo", "yes"], True, "f1_macro"),
        (["main is accuracy", "leave out gender", "undo", "yes"], True, "accuracy"),
    ],
)
def test_undo_takes_back_the_last_line(
    desk: _Desk, typed: list[str], gender: bool, main: str
) -> None:
    ran = desk("churn.csv", "--target", "Churn", typed=typed)
    assert ran.door is not None
    assert ("gender" in ran.features, ran.door["judge"].evals.main) == (gender, main)


def test_undo_goes_back_over_a_column_that_came_back_first(desk: _Desk) -> None:
    lines = ["main is accuracy", "keep customerID", "undo", "yes"]
    ran = desk("churn.csv", "--target", "Churn", typed=lines)
    assert "starting over: without customerID" in ran.output
    assert "customerID" not in ran.features
    assert ran.door is not None
    assert ran.door["judge"].evals.main == "accuracy"


def test_undo_is_offered_after_a_change_of_the_columns(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stops(self: Any, *_: Any, **__: Any) -> Any:
        raise eval_builder.Stopped("no answer")

    monkeypatch.setattr(desk.agent, "read", stops)
    for line in ("help", "make it so somehow"):
        ran = desk("churn.csv", "--target", "Churn", typed=[line, "leave out gender", line, "no"])
        offers = [x for x in ran.output.splitlines() if "I can read: " in x]
        assert [", undo, " in offer for offer in offers] == [False, True]


def test_undo_goes_on_to_what_was_typed_before_the_correction(desk: _Desk) -> None:
    lines = ["main is accuracy", "leave out gender", "undo", "undo", "yes"]
    ran = desk("churn.csv", "--target", "Churn", typed=lines)
    assert "nothing to undo" not in ran.output
    assert "gender" in ran.features
    assert ran.door is not None
    assert (ran.door["judge"].evals.by, ran.door["judge"].evals.main) == ("agent", "f1_macro")
    assert [job[0] for job in desk.jobs] == ["write"]


# ─── what is refused before a run starts over ────────────────────────────────


@pytest.mark.parametrize(
    ("line", "flags", "said"),
    [
        ("predict the tip", (), "I cannot predict tip: 'tip' is empty in 30 of the 400 rows"),
        ("predict note", (), "I cannot predict note: "),
        ("predict gender", ("--metric", "rmse"), "I cannot predict gender: --metric: rmse scores"),
        ("as labels", ("--metric", "mae"), "I cannot do that: --metric mae scores numbers"),
        ("predict empty", (), "I cannot predict empty: it is empty on every row."),
        ("leave out size", (), "size is what it predicts. For another one, type: predict "),
        ("leave out nothing at all", (), "There is no column 'nothing at all'."),
        ("keep note", (), "note is used already."),
    ],
)
def test_what_cannot_be_is_refused_at_the_question_and_nothing_is_lost(
    desk: _Desk, line: str, flags: tuple[str, ...], said: str
) -> None:
    frame = _holed().assign(empty=np.nan, note=[f"note {n} of {n * 7}" for n in range(400)])
    frame.to_csv("tips.csv", index=False)
    ran = desk("tips.csv", "--target", "size", *flags, typed=["drop all bars", line, "yes"])
    assert ran.exit_code == 0, ran.output
    assert said in ran.output
    assert "starting over" not in ran.output
    assert (ran.target, len(ran.blocks)) == ("size", 1)
    assert len(desk.jobs) <= 1


def test_photos_without_torch_are_refused_at_the_question(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    _photo_list(desk.folder)
    typed = ["leave out camera", "yes"]
    ran = desk("pets.csv", "--target", "label", "--no-install", typed=typed)
    assert (ran.exit_code, _family(ran)) == (0, "ModelTarget")
    assert "I cannot do that: " in ran.output
    assert "starting over" not in ran.output


def test_a_run_refused_after_it_started_over_goes_back_to_the_question(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as a budget or photos that are read only then."""
    draw = cli_module._draw_sample

    def refuses(dataset: Any, **how: Any) -> Any:
        if dataset.target == "label":
            raise typer.BadParameter("over the budget")
        return draw(dataset, **how)

    monkeypatch.setattr(cli_module, "_draw_sample", refuses)
    _tweets().to_csv("tweets.csv", index=False)
    ran = desk("tweets.csv", "--target", "lang", *_IRONY, typed=["predict label", "yes"])
    assert (ran.exit_code, ran.target) == (0, "lang")
    assert "That cannot run: over the budget" in ran.output
    assert len(ran.blocks) == 2
    assert desk("tweets.csv", "--target", "label", *_IRONY, typed=["yes"]).exit_code == 2


def test_a_refusal_behind_the_yes_of_a_corrected_run_ends_it(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuses(*_: Any, **__: Any) -> Any:
        raise typer.BadParameter("too late")

    monkeypatch.setattr(cli_module, "_run_record", refuses)
    ran = desk("churn.csv", "--target", "Churn", typed=["leave out gender", "yes", "no"])
    assert (ran.exit_code, "too late" in _error(ran)) == (2, True)
    assert "That cannot run" not in ran.output


def test_on_a_table_the_model_cannot_read_no_line_is_read_by_it_after_a_change(
    desk: _Desk,
) -> None:
    _churn(60).to_csv("small.csv", index=False)
    typed = ["make it so somehow", "leave out gender", "make it so somehow", "no"]
    desk("small.csv", "--target", "Charges", typed=typed)
    assert [job for job in desk.jobs if job[0] == "read"] == []


# ─── nothing is asked, installed or counted twice ────────────────────────────


def test_a_run_that_starts_over_checks_and_installs_once(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[str] = []

    def once(where: Any, name: str) -> None:
        real = getattr(where, name)
        monkeypatch.setattr(where, name, lambda *a, **k: (done.append(name), real(*a, **k))[1])

    once(factory, "harness_refusal")
    once(cli_module, "_install_saved_packages")
    once(cli_module, "_model_under_test")
    once(cli_module, "_live_price")
    once(factory, "build_client")
    _tweets().to_csv("tweets.csv", index=False)
    ran = desk(
        *("tweets.csv", "--target", "lang", *_IRONY),
        typed=["predict label", "leave out lang", "undo", "yes"],
    )
    assert ran.exit_code == 0, ran.output
    assert ran.output.count("starting over") == 3
    assert sorted(done) == [
        *("_install_saved_packages", "_live_price", "_model_under_test", "build_client"),
        "harness_refusal",
    ]
    ran = desk("churn.csv", "--target", "Churn", typed=["leave out gender", "yes"])
    assert sum(line.startswith("cells are ") for line in ran.lines) == 1


def test_the_calls_of_every_pass_are_counted_once(desk: _Desk) -> None:
    lines = ["", "predict tenure", "leave out gender", "no"]
    ran = desk("churn.csv", typed=lines)
    assert [job[0] for job in desk.jobs] == ["pick", "write", "write"]
    assert ran.lines[-1].endswith("no run started. The Eval Builder made 3 calls, no API fees")
    started = desk("churn.csv", typed=[*lines[:-1], "yes"])
    assert started.door is not None
    tally = started.door["operating"]
    assert (tally.by_role()["eval builder"].calls, tally.totals().calls) == (3, 3)


def test_what_the_eval_builder_ran_is_kept_over_a_start_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_cli_eval_builder import _Agent as _Playing
    from tests.unit.test_cli_run_evals import _terminal, _yes_and_no

    agent = _Playing(_writes)
    agent.cell = "print(train.shape)"
    monkeypatch.setattr(eval_builder, "EvalBuilder", agent.hired)
    files = _yes_and_no(tmp_path)
    _terminal(monkeypatch)
    typed = "leave out z\nyes\n"
    result = _whole(tmp_path, monkeypatch, _Asked([_submits("said")]), *files, typed=typed)

    assert result.exit_code == 0, result.output
    assert "starting over: without z" in result.output
    assert [job[0] for job in agent.jobs] == ["write"]
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    notebook = nbformat.read(folder / "eval_builder.ipynb", as_version=4)
    assert notebook.cells[-1].source == "print(train.shape)"


# ─── the one rule: nothing without a yes ─────────────────────────────────────


@pytest.fixture
def no_evals(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(*_: Any) -> Any:
        raise MemoryError("too many rows")

    monkeypatch.setattr(evals, "look_at", fails)


@pytest.mark.usefixtures("no_evals")
def test_a_guess_still_waits_for_a_yes_where_there_are_no_evals(desk: _Desk) -> None:
    words = ("predict churn", "churn.csv")
    assert desk(*words, typed=["no"]).door is None
    asked = desk(*words, typed=["hm", "predict tenure", "yes"])
    assert (asked.target, len(asked.blocks)) == ("tenure", 2)
    assert "I could not read that. Type yes, no or: predict Charges" in asked.output
    # What would be left out needs one too.
    proposed = desk("churn.csv", "--target", "Churn", typed=["keep customerID", "yes"])
    assert (len(proposed.blocks), "customerID" in proposed.features) == (2, True)


@pytest.mark.usefixtures("no_evals")
@pytest.mark.parametrize("line", ["keep customerID", "as numbers"])
def test_a_line_in_front_on_the_other_columns_starts_nothing(desk: _Desk, line: str) -> None:
    desk.agent.picks = ("rooms", "")
    assert desk("churn.csv", typed=[line, "no"]).door is None
    assert desk("churn.csv", typed=[line, "", "yes"]).target == "rooms"


@pytest.mark.usefixtures("no_evals")
def test_one_yes_in_front_is_enough_where_nothing_else_is_proposed(desk: _Desk) -> None:
    _churn().drop(columns="customerID").to_csv("plain.csv", index=False)
    ran = desk("plain.csv", typed=[""])
    assert (ran.exit_code, ran.target, ran.blocks) == (0, "Churn", [])
    # It counts for the next run too.
    assert _handed(ran)["record"]["dropped"] == []


def _keyboard(monkeypatch: pytest.MonkeyPatch, *keys: str) -> None:
    """These lines on the way to the run. One that starts with ~ was typed before the question
    behind it was there."""
    left = [*keys]

    def forget(*_: Any) -> list[str]:
        while left and left[0].startswith("~"):
            left.pop(0)
        return []

    monkeypatch.setattr(cli_module, "_forget_typed_ahead", forget)
    monkeypatch.setattr(cli_module, "_a_line", lambda *_, **__: left.pop(0).lstrip("~"))


@pytest.mark.parametrize(
    "keys",
    [
        ("~", "no"),
        ("what", "~yes", "no"),
        ("tip", "~yes", "no"),
        ("leave out Contract", "~", "no"),
    ],
    ids=["the first", "behind a slip", "behind a refusal", "behind a change"],
)
def test_a_key_pressed_too_early_accepts_no_guess(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, keys: tuple[str, ...]
) -> None:
    _holed().to_csv("tips.csv", index=False)
    desk.agent.picks = ("size", "")
    _keyboard(monkeypatch, *keys, "no", "no")
    ran = desk("tips.csv", typed=[])
    assert (ran.exit_code, ran.blocks) == (1, [])


def test_a_yes_typed_too_early_starts_nothing(desk: _Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    flags = ("churn.csv", "--target", "Churn")
    _keyboard(monkeypatch, "leave out nothing at all", "~yes", "no")
    assert desk(*flags, typed=[]).door is None
    monkeypatch.setattr(evals, "look_at", None)
    for keys in (("~yes", "no"), ("hm", "~yes", "no")):
        _keyboard(monkeypatch, *keys)
        assert desk(*flags, typed=[]).door is None


@pytest.mark.usefixtures("no_evals")
@pytest.mark.parametrize("there", [True, False], ids=["a terminal", "a script"])
def test_what_was_typed_needs_no_yes_there(desk: _Desk, there: bool) -> None:
    flags = ("churn.csv", "--target", "Churn", "--drop", "customerID")
    ran = desk(*flags, typed=[] if there else None)
    assert (ran.exit_code, ran.blocks) == (0, [])


def test_where_the_columns_cannot_be_looked_at_a_typed_target_goes_on(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(frame: Any) -> Any:
        raise RuntimeError("odd cells")

    monkeypatch.setattr(columns, "look", fails)
    ran = desk("churn.csv", "--target", "Churn", "--drop", "gender", typed=["yes"])
    assert (ran.exit_code, ran.blocks) == (0, [])
    assert "customerID" in ran.features
    assert "gender" not in ran.features


# ─── columns that give the answer away ───────────────────────────────────────

_TWEETS = Path(__file__).parents[2] / "examples/hate_speech_davidson/labeled_data.csv"
_VOTES = ["neither", "offensive_language", "hate_speech"]
_AWAY = "neither, offensive_language and hate_speech, because together they give class away"
_OF_VOTES = ("votes.csv", "--target", "class")


@functools.cache
def _voted() -> pd.DataFrame:
    """Tweets with the votes that their label was made from."""
    return read_table(_TWEETS).sample(1_500, random_state=0)


@pytest.fixture
def votes(desk: _Desk) -> None:
    _voted().to_csv("votes.csv", index=False)


def _copied(rows: int = 400) -> pd.DataFrame:
    """A file with a column that is only filled in later: the answer in other words."""
    frame = _churn(rows)
    return frame.assign(state=frame["Churn"].map({"Yes": "closed", "No": "open"}))


def _never(*_: Any, **__: Any) -> Any:
    raise AssertionError("nobody may look for these columns here")


@pytest.mark.usefixtures("votes")
def test_the_votes_behind_an_answer_are_out_before_the_eval_builder_is_asked(desk: _Desk) -> None:
    ran = desk(*_OF_VOTES, typed=["yes"])
    assert ran.exit_code == 0, ran.output
    assert ran.blocks[0].partition("columns ")[2] == (
        "2 of the other 6 are used. Left out: Unnamed: 0, because every row has its own; "
        f"{_AWAY}. Wrong? Type: keep neither"
    )
    assert desk.jobs == [("write", "class", ["count", "tweet"])]
    assert ran.features == ["count", "tweet"]
    assert ran.door is not None
    assert ran.door["run_record"].dropped == ("Unnamed: 0", *_VOTES)
    its = ran.door["judge"]
    assert [*its.look.dataset.features] == ["count", "tweet"]
    assert not any(vote in ran.door["data_summary"] for vote in _VOTES)
    assert not any(vote in line for vote in _VOTES for line in desk.client.sent)
    # The same rows stand on the same sides with them and without.
    kept = desk(*_OF_VOTES, "--fresh", "--drop", "none", typed=["yes"])
    assert _handed(ran)["rows"] == _handed(kept)["rows"]
    assert ran.door["dataset"].test_target.equals(kept.door and kept.door["dataset"].test_target)
    assert desk(*_OF_VOTES, "--fresh", typed=["no"]).door is None


@pytest.mark.usefixtures("votes")
@pytest.mark.parametrize(
    ("typed", "left"),
    [
        ([], _VOTES),
        (["keep neither"], _VOTES[1:]),
        (["keep offensive_language and hate_speech"], _VOTES[:1]),
        (["keep neither", "undo"], _VOTES),
        (["keep neither", "keep hate_speech", "undo"], _VOTES[1:]),
        (["keep neither", "leave out neither"], [*_VOTES[1:], "neither"]),
        (["leave out count", "keep neither"], [*_VOTES[1:], "count"]),
        (["as numbers"], [*_VOTES, "--labels-as", "numbers"]),
    ],
    ids=["yes", "one", "two", "undo", "undo one", "there and back", "after another", "numbers"],
)
def test_what_is_kept_of_them_is_the_run_with_the_flags_typed(
    desk: _Desk, typed: list[str], left: list[str]
) -> None:
    ran = desk(*_OF_VOTES, "--fresh", typed=[*typed, "yes"])
    drops = [word for x in ["Unnamed: 0", *left] for word in ("--drop", x)]
    if "--labels-as" in left:
        drops = [*drops[: 2 * len(_VOTES) + 2], *left[-2:]]
    as_typed = desk(*_OF_VOTES, "--fresh", *drops, typed=["yes"])
    mine, flags = _handed(ran), _handed(as_typed)
    for one in (mine, flags):
        one["record"]["dropped"] = {*one["record"]["dropped"]}
        # Beside a typed --drop only what stays in is looked at.
        del one["record"]["away"]
    assert mine == flags
    assert [job[0] for job in desk.jobs] in (["write"] * 2, ["write"] * 3)


@pytest.mark.usefixtures("votes")
def test_a_kept_column_is_not_proposed_or_told_again(desk: _Desk) -> None:
    ran = desk(*_OF_VOTES, typed=["keep neither", "keep everything", "yes"])
    assert [len(re.findall("give class away|gives class away", x)) for x in ran.blocks] == [1, 1, 0]
    assert "Wrong? Type: keep offensive_language" in ran.blocks[1]
    assert "All 6 others are used." in ran.blocks[2]
    assert "Still in the run" not in ran.output


@pytest.mark.usefixtures("votes")
def test_for_another_answer_they_come_back_and_are_looked_for_anew(desk: _Desk) -> None:
    ran = desk(*_OF_VOTES, typed=["leave out tweet", "predict count", "undo", "yes"])
    assert "count (whole numbers, 3 to " in ran.blocks[2] or "count (" in ran.blocks[2]
    assert desk.jobs[1][:2] == ("write", "count")
    # What was typed stays out, and what gives class away says nothing of count.
    assert desk.jobs[1][2] == ["hate_speech", "offensive_language", "neither", "class"]
    assert (ran.target, ran.features) == ("class", ["count"])


def test_a_copy_of_another_answer_is_proposed_after_a_correction(desk: _Desk) -> None:
    _copied().to_csv("copy.csv", index=False)
    ran = desk("copy.csv", "--target", "gender", typed=["predict churn", "yes"])
    assert "written another way" not in ran.blocks[0]
    assert "state, because it is Churn written another way. Wrong? Type: keep state" in ran.blocks[1]
    assert (ran.target, "state" in ran.features) == ("Churn", False)
    assert "state" in desk.jobs[0][2]
    assert "state" not in desk.jobs[1][2]
    # One that gives both answers away is out for both.
    frame = _copied()
    frame.assign(gone=frame["Churn"].map({"Yes": 1, "No": 0})).to_csv("copy.csv", index=False)
    ran = desk("copy.csv", "--target", "gone", typed=["predict churn", "yes"])
    assert "Churn and state, because each is gone written another way" in ran.blocks[0]
    assert "state and gone, because each is Churn written another way" in ran.blocks[1]
    assert (ran.target, {"state", "gone"} & {*ran.features}) == ("Churn", set())


@pytest.mark.usefixtures("votes")
@pytest.mark.parametrize("typed", [None, ()], ids=["no terminal", "--yes at one"])
def test_a_script_keeps_them_and_names_them_with_the_flag(
    desk: _Desk, typed: Sequence[str] | None
) -> None:
    yes = [] if typed is None else ["--yes"]
    ran = desk(*_OF_VOTES, *yes, "--memory", "one.db", typed=typed)
    assert ran.features == [x for x in _voted() if x != "class"]
    assert ran.door is not None
    assert ran.door["run_record"].dropped is None
    plain = desk(*_OF_VOTES, *yes, "--memory", "two.db", "--drop", "none", typed=typed)
    more = [line for line in ran.lines if line not in plain.lines]
    flags = "--drop neither --drop offensive_language --drop hate_speech"
    assert more == [
        "still in the run: Unnamed: 0 (every row has its own). To leave it out, add: "
        "--drop 'Unnamed: 0'",
        f"still in the run: {_AWAY}. With them in, every score can look better than it is. To "
        f"leave them out, add: {flags}",
    ]
    # What it says to add does it, and then there is nothing more to say.
    typed_out = desk(*_OF_VOTES, *yes, *shlex.split(flags), "--memory", "three.db", typed=typed)
    assert typed_out.features == ["Unnamed: 0", "count", "tweet"]
    assert "still in the run" not in typed_out.output


@pytest.mark.usefixtures("votes")
def test_with_drop_typed_one_line_warns_and_nothing_more_goes(desk: _Desk) -> None:
    ran = desk(*_OF_VOTES, "--drop", "count", typed=["leave out neither", "yes"])
    said = f"Still in the run: {_AWAY}. With them in, every score can look better than it is. "
    assert ran.blocks[0].endswith(
        f"{said}To leave them out, type: leave out neither, offensive_language, hate_speech"
    )
    assert "Left out: count, as you said." in ran.blocks[0]
    assert ran.blocks[1].count("Still in the run: offensive_language and hate_speech, ") == 1
    assert "neither, because with others it gives class away." in ran.blocks[1]
    assert ran.features == ["Unnamed: 0", "hate_speech", "offensive_language", "tweet"]
    script = desk(*_OF_VOTES, "--drop", "count")
    assert sum("still in the run" in line for line in script.lines) == 1


def test_drop_none_has_nobody_look_for_them(desk: _Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    _copied().to_csv("copy.csv", index=False)
    monkeypatch.setattr(giveaway, "find", _never)
    flags = ("copy.csv", "--target", "Churn", "--drop", "none")
    for ran in (desk(*flags), desk(*flags, typed=["yes"])):
        assert "state" in ran.features
        assert "way" not in ran.output.partition("your data")[0]
        assert "state alone tells" not in ran.output


_FOUND = "written another way, as your last run found"


def test_the_next_run_remembers_what_was_left_out_and_what_was_kept(desk: _Desk) -> None:
    _copied().to_csv("copy.csv", index=False)
    flags = ("copy.csv", "--target", "Churn")
    first = desk(*flags, typed=["yes"])
    assert first.features == ["gender", "tenure", "Contract", "rooms", "Charges"]
    assert _handed(desk(*flags, typed=["yes"])) == _handed(first)
    script = desk(*flags, "--memory", ".iterate/memory.db")
    way = "With it in, every score can look better than it is. To leave it out, add: --drop "
    assert script.lines[:2] == [
        "still in the run: customerID (every row has its own). To leave it out, add: --drop "
        "customerID",
        f"still in the run: state, because it is Churn written another way. {way}state",
    ]
    kept = desk(*flags, typed=["keep state", "yes"])
    assert f"state, because it is Churn {_FOUND}. Wrong? Type: keep state" in kept.blocks[0]
    assert "state" in kept.features
    again = desk(*flags, typed=["yes"])
    assert _handed(again) == _handed(kept)
    assert "6 of the other 7 are used. Left out: customerID, because" in again.blocks[0]
    assert "Still in the run" not in again.output
    assert "still in the run: state" not in desk(*flags).output
    # A yes to one answer settles nothing of another, nor does a run that nobody was asked at.
    other = desk("copy.csv", "--target", "state", typed=["yes"])
    assert "Churn, because it is state written another way. Wrong? Type: keep Churn" in (
        other.blocks[0]
    )
    fresh = desk(*flags, "--fresh")
    assert "still in the run: state, because it is Churn written another way" in fresh.output
    # One line is enough for it, and none once it is kept.
    kept = desk(*flags, "--fresh", typed=["keep state", "no"])
    assert "state alone tells" not in fresh.output + kept.output
    assert "Left out: customerID" in desk(*flags, typed=["no"]).blocks[0]


@pytest.mark.usefixtures("votes")
def test_a_script_with_drop_settles_nothing_of_the_votes(desk: _Desk) -> None:
    desk(*_OF_VOTES, "--drop", "count")
    ran = desk(*_OF_VOTES, typed=["yes"])
    assert f"count, as your last run did; {_AWAY}. Wrong?" in ran.blocks[0]
    assert ran.features == ["Unnamed: 0", "tweet"]


@pytest.mark.usefixtures("votes")
def test_a_column_nobody_was_told_of_is_brought_up_the_next_time(desk: _Desk) -> None:
    """A yes settles the columns that it was shown, and none that a run did not look for."""
    for before in (("--drop", "none"), ("--labels-as", "numbers")):
        assert "give class away" not in desk(*_OF_VOTES, *before, typed=["yes"]).output
        assert _AWAY in desk(*_OF_VOTES, typed=["no"]).blocks[0]
        assert "still in the run: neither, " in desk(*_OF_VOTES).output


def test_next_month_s_file_is_looked_at_again(desk: _Desk) -> None:
    _churn().assign(state=["open", "shut"] * 200).to_csv("copy.csv", index=False)
    flags = ("copy.csv", "--target", "Churn")
    assert desk(*flags, typed=["yes"]).exit_code == 0
    _copied().to_csv("copy.csv", index=False)
    assert "state, because it is Churn written another way." in desk(*flags, typed=["no"]).blocks[0]


def test_a_printed_flag_is_not_broken_by_the_width_of_the_screen(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module.console, "_width", 80, raising=False)
    long = {"state": "Employment Status Text", "rooms": "Number Of Rooms"}
    _copied().rename(columns=long).to_csv("copy.csv", index=False)
    ran = desk("copy.csv", "--target", "Churn")
    assert "add: --drop 'Employment Status Text'" in ran.output
    line = "predict churn, leave out Employment Status Text and Number Of Rooms"
    flags = "add: --drop 'Number Of Rooms' --drop 'Employment Status Text'"
    assert flags in desk(line, "copy.csv").output


@pytest.mark.usefixtures("votes")
def test_what_was_left_out_last_time_stays_out_after_a_look_at_another_answer(
    desk: _Desk,
) -> None:
    first = desk(*_OF_VOTES, typed=["keep neither", "yes"])
    ran = desk(*_OF_VOTES, typed=["predict count", "predict class", "yes"])
    # For the other answer they are back.
    assert "hate_speech" in next(job for job in desk.jobs if job[1] == "count")[2]
    assert ran.features == first.features == ["count", "neither", "tweet"]


@pytest.mark.parametrize(
    ("words", "typed"),
    [
        (("copy.csv",), ["keep state", "", "yes"]),
        (("predict churn, keep state", "copy.csv"), ["yes"]),
        (("copy.csv", "--target", "Churn"), ["keep state", "predict gender", "predict churn", "yes"]),
    ],
    ids=["at the first question", "in the line", "before another answer"],
)
def test_a_column_that_was_named_with_keep_is_told_and_not_proposed(
    desk: _Desk, words: tuple[str, ...], typed: list[str]
) -> None:
    _copied().to_csv("copy.csv", index=False)
    ran = desk(*words, typed=typed)
    assert ran.exit_code == 0, ran.output
    assert (ran.target, "state" in ran.features) == ("Churn", True)
    assert "Still in the run: state, because it is Churn written another way." in ran.blocks[-1]
    assert "Left out: customerID, because every row has its own. " in ran.blocks[-1]


def test_a_kept_column_that_is_left_out_again_is_no_longer_kept(desk: _Desk) -> None:
    _copied().to_csv("copy.csv", index=False)
    typed = ["keep state", "leave out state", "predict gender", "predict churn", "yes"]
    ran = desk("copy.csv", "--target", "Churn", typed=typed)
    assert (ran.target, "state" in ran.features) == ("Churn", False)


def test_read_as_labels_the_columns_are_looked_at_again(desk: _Desk) -> None:
    draw = np.random.default_rng(0)
    grade = pd.Series(draw.integers(0, 25, 3_000))
    code = grade.map(lambda n: f"c{n}").where(draw.random(3_000) > 0.004, "c1")
    more = {"age": draw.integers(18, 80, 3_000), "pay": draw.random(3_000).round(3)}
    twice = grade * 2 + 1
    pd.DataFrame({**more, "code": code, "twice": twice, "grade": grade}).to_csv(
        "grades.csv", index=False
    )
    flags = ("grades.csv", "--target", "grade", "--fresh")
    ran = desk(*flags, typed=["as labels", "yes"])
    assert "Left out: twice, because it is grade written another way." in ran.blocks[0]
    assert "Left out: twice and code, because each is grade written" in ran.blocks[1]
    as_typed = desk(*flags, "--labels-as", "classes", typed=["yes"])
    assert ran.features == as_typed.features == ["age", "pay"]
    # Everything is what is found later too, and an undo goes back over the look too.
    ran = desk(*flags, typed=["keep everything", "as labels", "yes"])
    assert ran.features == ["age", "pay", "code", "twice"]
    assert "Still in the run: twice and code, because each is grade" in ran.blocks[-1]
    assert desk(*flags, typed=["as labels", "undo", "yes"]).features == ["age", "pay", "code"]


def test_a_run_without_them_reads_the_answer_as_the_flag_says(desk: _Desk) -> None:
    frame = _churn(600)
    size = frame["rooms"].map(dict(enumerate("abcdef", 1)))
    frame.assign(size=size).to_csv("rooms.csv", index=False)
    ran = desk("rooms.csv", "--target", "rooms", "--labels-as", "numbers", typed=["yes"])
    assert "size, because it is rooms written another way" in ran.blocks[0]
    assert ran.door is not None
    assert (ran.door["dataset"].task, "size" in ran.features) == ("regression", False)


@pytest.mark.parametrize("name", ["[red]state", "account\nstate"])
def test_the_flag_a_script_prints_for_an_odd_name_can_be_copied(desk: _Desk, name: str) -> None:
    copied = _copied().drop(columns="customerID").rename(columns={"state": name})
    copied.to_csv("copy.csv", index=False)
    flags = ("copy.csv", "--target", "Churn")
    (said,) = [line for line in desk(*flags).lines if line.startswith("still in the run: ")]
    assert said.startswith(f"still in the run: {' '.join(name.split())}, because it is Churn")
    typed = read_back(said.partition("add: ")[2])
    assert typed == ["--drop", name]
    assert name not in desk(*flags, *typed).features


def test_the_flag_for_a_strong_column_with_a_line_break_can_be_copied(desk: _Desk) -> None:
    _smell().rename(columns={"smell": "its\nsmell"}).to_csv("smell.csv", index=False)
    head = "its smell alone tells nearly everything about Churn. If you only know it afterwards, "
    (said,) = [x for x in desk("smell.csv", "--target", "Churn").lines if x.startswith(head)]
    assert read_back(said.removeprefix(f"{head}add: ")) == ["--drop", "its\nsmell"]


def test_each_flag_that_a_script_is_told_names_an_odd_column_as_it_is(desk: _Desk) -> None:
    who, rate = "patient\x1b id", "pulse\x1b rate"
    odd = _visits().rename(columns={"patient_id": who, "pulse": rate})
    odd.to_csv("odd.csv", index=False)
    back = ("--target", "back")
    assert desk("odd.csv", *back, typed=["split by patient id", "yes"]).exit_code == 0
    told = {
        back: [who, who],  # the split of the last run, and a column that repeats
        ("--fresh", "predict back, split by patient id"): [who, who],
        ("--fresh", "predict back, split by patient id and pulse rate"): [who, rate, who],
        (*back, "--split-by", who, "--split-by", rate): [who, rate],
        ("--drop", "height", who): [who, who],
    }
    for words, names in told.items():
        said = _error(desk("odd.csv", *words))
        flags = re.findall(r"--(?:split-by|drop|target) (\$'.*?')", said)
        assert read_back(" ".join(flags)) == names, words


@pytest.mark.usefixtures("votes")
def test_on_a_prompt_run_the_votes_are_not_sent(desk: _Desk) -> None:
    task = ("--task", "say what kind of speech it is", *_IRONY[2:])
    ran = desk(*_OF_VOTES, *task, typed=["yes"])
    assert ran.exit_code == 0, ran.output
    assert ran.features == ["count", "tweet"]
    assert "count and tweet go to the model with every record. Left out: Unn" in ran.blocks[0]
    assert f"{_AWAY}. Wrong? Type: keep neither" in ran.blocks[0]
    assert not any(vote in line for vote in _VOTES for line in desk.client.sent)
    script = desk(*_OF_VOTES, *task, "--fresh")
    assert f"still in the run: {_AWAY}. With them in" in script.output
    assert "neither" in script.features


@pytest.mark.usefixtures("votes")
def test_a_vote_that_your_prompt_fills_in_is_told_and_stays(desk: _Desk) -> None:
    Path("mine.yaml").write_text('system: Say it.\nuser_template: "{neither}: {tweet}"\n')
    task = ("--task", "say what kind of speech it is", *_IRONY[2:], "--prompt-file", "mine.yaml")
    ran = desk(*_OF_VOTES, *task, typed=["yes"])
    assert "offensive_language and hate_speech, because together they give" in ran.blocks[0]
    assert "Still in the run: neither, because with others it gives class away" in ran.blocks[0]
    assert ran.features == ["count", "neither", "tweet"]


def test_a_table_is_not_emptied_or_turned_into_photos(desk: _Desk) -> None:
    _copied()[["customerID", "state", "Churn"]].to_csv("two.csv", index=False)
    ran = desk("two.csv", "--target", "Churn", typed=["yes"])
    said = "state, because it is Churn written another way. With it in, every score can look better"
    assert ran.blocks[0].endswith(
        f"Still in the run: {said} than it is, and no other column is left to learn from."
    )
    assert ran.features == ["state"]
    assert f"still in the run: {said}" in desk("two.csv", "--target", "Churn", "--fresh").output
    # Without both of these the photos alone would be left.
    _photo_list(desk.folder)
    knots = np.random.default_rng(0).random(60) * 90 + 20
    frame = pd.read_csv("pets.csv")[["image"]].assign(knots=knots, kmh=knots * 1.852, wind=knots * 2)
    frame.to_csv("storms.csv", index=False)
    ran = desk("storms.csv", "--target", "wind", typed=["yes"])
    assert (_family(ran), ran.features) == ("ModelTarget", ["image", "knots", "kmh"])
    assert "Still in the run: knots and kmh, because each is wind written another" in ran.blocks[0]


def test_a_column_typed_back_in_beside_photos_is_told_and_stays(desk: _Desk) -> None:
    _photo_list(desk.folder)
    frame = pd.read_csv("pets.csv")
    frame.assign(kind=frame["label"].str.upper()).to_csv("pets.csv", index=False)
    typed = ["keep camera and kind", "yes"]
    ran = desk("pets.csv", "--target", "label", typed=typed)
    assert (_family(ran), ran.features) == ("ModelTarget", ["image", "camera", "kind"])
    assert "Still in the run: kind, because it is label written another way" in ran.blocks[1]


def test_nobody_looks_for_them_beside_photos(desk: _Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    _photo_list(desk.folder)
    class_tree(desk.folder / "photos", per_class=6)
    monkeypatch.setattr(giveaway, "find", _never)
    for file in (("pets.csv", "--target", "label"), ("photos",)):
        assert _family(desk(*file, typed=["yes"])) == "DLModelTarget"


@pytest.mark.usefixtures("votes")
def test_a_line_that_names_a_vote_to_leave_out_is_not_held_against_it(desk: _Desk) -> None:
    line = "predict class, ignore neither"
    assert "Your line also names" not in desk(line, "votes.csv", typed=["no"]).output
    ran = desk(line, "votes.csv", "--drop", "count", typed=["no"])
    assert "Your line also names neither. Nothing was done with that" in ran.blocks[0]


@pytest.mark.usefixtures("no_evals")
def test_what_stays_in_is_told_where_there_are_no_evals_too(desk: _Desk) -> None:
    _copied()[["customerID", "state", "Churn"]].to_csv("two.csv", index=False)
    ran = desk("two.csv", "--target", "Churn", typed=["yes"])
    assert "Still in the run: state, because it is Churn written another way" in ran.blocks[0]


@pytest.mark.usefixtures("no_evals")
def test_what_is_proposed_after_the_split_waits_for_a_yes_too(desk: _Desk) -> None:
    _copied().drop(columns="customerID").to_csv("copy.csv", index=False)
    flags = ("copy.csv", "--target", "Churn")
    ran = desk(*flags, typed=["no"])
    assert (ran.door, "state, because it is Churn written" in ran.blocks[0]) == (None, True)
    assert "state" not in desk(*flags, typed=["yes"]).features
    assert "state" in desk(*flags, typed=["keep state", "yes"]).features


def test_a_split_of_your_own_is_looked_at_by_its_training_rows(desk: _Desk) -> None:
    frame = _copied()
    frame[:300].to_csv("fit.csv", index=False)
    # In the holdout the column says nothing.
    frame[300:].assign(state="open").to_csv("held.csv", index=False)
    ran = desk(*_SPLIT, "--target", "Churn", typed=["yes"])
    assert "state, because it is Churn written another way" in ran.blocks[0]
    frame[:300].assign(state=["open", "closed"] * 150).to_csv("fit.csv", index=False)
    frame[300:].to_csv("held.csv", index=False)
    flags = (*_SPLIT, "--target", "Churn", "--fresh")
    assert "written another way" not in desk(*flags, typed=["no"]).output


@pytest.mark.parametrize("lane", ["--code", "--spec"])
def test_the_raw_files_of_the_project(desk: _Desk, lane: str) -> None:
    churn = _TWEETS.parents[1] / "churn_tabular/data.csv"
    for file, target in ((_TWEETS, "class"), (churn, "Churn")):
        frame = read_table(file)
        frame.to_csv("raw.csv", index=False)
        ran = desk("raw.csv", "--target", target, lane, "--fresh", typed=["no"])
        said = ran.blocks[0].partition("Left out: ")[2]
        if target == "class":
            away = "neither, hate_speech and offensive_language, because together they give class"
            assert said == (
                f"Unnamed: 0, because it only numbers the rows; {away} away. Wrong? Type: keep "
                "neither"
            )
        else:
            assert said == (
                "customerID, because every row has its own. Wrong? Type: keep customerID Numbers "
                "stored as text: TotalCharges (8 training cells are blank). Nothing is changed, "
                "and the agents are told."
            )


# ─── what else is noticed ────────────────────────────────────────────────────


def _bills(rows: int = 400) -> pd.DataFrame:
    """Numbers stored as text: with blank cells, with a unit, and with words among them."""
    draw = np.random.default_rng(4)
    bill = [f"{x:.2f}" for x in 20 + 80 * draw.random(rows)]
    bill[:10] = [" "] * 10
    disk = [f"{x}GB" for x in draw.integers(1, 90, rows)]
    return _churn(rows).drop(columns="customerID").assign(bill=bill, disk=disk)


_STORED = "Numbers stored as text: bill ({} training cells are blank) and disk (in GB). "


def test_numbers_stored_as_text_are_told_and_not_changed(desk: _Desk) -> None:
    _bills().to_csv("bills.csv", index=False)
    flags = ("bills.csv", "--target", "Churn")
    ran = desk(*flags, typed=["yes"])
    assert ran.door is not None
    rows = ran.door["dataset"].train_features
    blank = int((rows["bill"] == " ").sum())
    assert 0 < blank < 10
    said = f"{_STORED.format(blank)}Nothing is changed, and the agents are told."
    assert ran.blocks[0].endswith(f"All 7 others are used. {said}")
    assert ran.output.count("Numbers stored as text") == 1
    assert set(rows["disk"].str[-2:]) == {"GB"}
    fact = f"\nData checks: {_STORED.format(blank)}Give no encoder and no imputer such"
    assert ran.door["data_summary"].count(fact) == 1
    script = desk(*flags, "--fresh")
    assert script.lines.count(said) == 1
    assert script.door is not None
    assert script.door["data_summary"].count(fact) == 1
    # Without them there is nothing to tell.
    ran = desk(*flags, "--drop", "bill", "--drop", "disk")
    assert ran.door is not None
    assert "stored as text" not in ran.output + ran.door["data_summary"]


def test_a_prompt_reads_numbers_stored_as_text_as_they_are(desk: _Desk) -> None:
    _bills().to_csv("bills.csv", index=False)
    task = ("--task", "say whether the customer leaves", *_IRONY[2:])
    ran = desk("bills.csv", "--target", "Churn", *task, typed=["yes"])
    assert ran.exit_code == 0, ran.output
    assert ran.door is not None
    assert "stored as text" not in ran.output + ran.door["data_summary"]


def test_rows_that_share_a_patient_get_a_line_with_both_scores(desk: _Desk) -> None:
    _visits().to_csv("visits.csv", index=False)
    flags = ("visits.csv", "--target", "back")
    ran = desk(*flags, typed=["yes"])
    both = (
        r"patient_id repeats: 600 rows are about 120 of them\. The first model gets f1 of no "
        r"(0\.\d\d) on one it has seen other rows of, and (0\.\d\d) on a new one\."
    )
    asks = rf"{both} Will you ask about new ones\? Type: split by patient_id$"
    (seen, new) = map(float, re.findall(asks, ran.blocks[0])[0])
    assert seen > new + 0.1
    assert ran.features == ["patient_id", "height", "pulse"]
    # A script has it as one line, and it stands where the column itself is left out.
    script = desk(*flags, "--fresh")
    said = re.compile(rf"{both} If you will ask about new ones, add: --split-by patient_id")
    assert sum(said.fullmatch(line) is not None for line in script.lines) == 1
    assert "patient_id repeats: 600 rows" in desk(*flags, "--drop", "patient_id").output
    # No agent is told of it, since the holdout is counted too.
    assert ran.door is not None
    assert "repeats" not in ran.door["data_summary"]


def test_of_your_own_split_the_shared_holdout_rows_are_counted(desk: _Desk) -> None:
    frame = _visits().sort_values("patient_id", kind="stable")
    frame[:450].to_csv("fit.csv", index=False)
    frame[450:].to_csv("held.csv", index=False)
    flags = (*_SPLIT, "--target", "back")
    assert "repeats" not in desk(*flags, typed=["no"]).output
    frame[440:].to_csv("held.csv", index=False)
    assert "patient_id repeats: 10 of your 160 holdout rows share theirs with a training row. " in (
        desk(*flags, typed=["no"]).blocks[0]
    )


def test_of_your_own_split_of_photos_the_shared_photos_are_counted(desk: _Desk) -> None:
    _photo_list(desk.folder)
    frame = pd.read_csv("pets.csv").assign(patient_id=np.arange(60) % 15)
    frame[:45].to_csv("fit.csv", index=False)
    frame[45:].to_csv("held.csv", index=False)
    ran = desk(*_SPLIT, "--target", "label", typed=["no"])
    assert "15 of your 15 holdout photos share theirs with a training photo" in ran.blocks[0]


def test_photos_of_one_patient_get_the_line_without_scores(desk: _Desk) -> None:
    _photo_list(desk.folder)
    frame = pd.read_csv("pets.csv").assign(patient_id=np.arange(60) % 15)
    frame.to_csv("pets.csv", index=False)
    ran = desk("pets.csv", "--target", "label", typed=["yes"])
    assert (_family(ran), ran.features) == ("DLModelTarget", ["image"])
    assert ran.blocks[0].endswith(
        "patient_id repeats: 60 photos are about 15 of them, so every score can be too good for a "
        "new one."
    )


def test_a_prompt_run_says_nothing_of_patients_and_dates(desk: _Desk) -> None:
    frame = _visits()
    day = pd.date_range("2024-01-01", periods=len(frame), freq="h").astype(str)
    frame.assign(day=day).to_csv("visits.csv", index=False)
    task = ("--task", "say whether they come back", *_IRONY[2:])
    ran = desk("visits.csv", "--target", "back", *task, typed=["no"])
    assert "patient_id repeats" not in ran.output
    assert "The rows follow" not in ran.output


def test_rows_in_the_order_of_time_get_a_line(desk: _Desk) -> None:
    day = pd.date_range("2024-01-01", periods=400, freq="D").strftime("%Y-%m-%d")
    frame = _churn().drop(columns="customerID").assign(day=day)
    frame.to_csv("days.csv", index=False)
    said = (
        "The rows follow day, and the holdout is drawn from all of them, so every score is likely "
        "too good for what comes next. To test on the latest ones, put the rows with the latest "
        "day in a file of their own and start with --train and --holdout."
    )
    assert desk("days.csv", "--target", "Churn", typed=["no"]).blocks[0].endswith(said)
    assert desk("days.csv", "--target", "Churn").lines.count(said) == 1
    # What it says to do needs no such line.
    frame[:300].to_csv("fit.csv", index=False)
    frame[300:].to_csv("held.csv", index=False)
    assert "The rows follow" not in desk(*_SPLIT, "--target", "Churn", typed=["no"]).output
    frame.sample(frac=1, random_state=0).to_csv("days.csv", index=False)
    assert "The rows follow" not in desk("days.csv", "--target", "Churn", typed=["no"]).output


def _smell() -> pd.DataFrame:
    """A column that decides nearly everything, and honestly: it is wrong on 1 row in 20."""
    frame, draw = _churn(1_000).drop(columns="customerID"), np.random.default_rng(6)
    smell = frame["Churn"].map({"Yes": "foul", "No": "none"})
    return frame.assign(smell=smell.where(draw.random(1_000) > 0.05, "none"))


def test_a_column_that_is_only_strong_gets_one_line_and_no_proposal(desk: _Desk) -> None:
    _smell().to_csv("smell.csv", index=False)
    flags = ("smell.csv", "--target", "Churn")
    head = "smell alone tells nearly everything about Churn. If you only know it afterwards, "
    ran = desk(*flags, typed=["leave out smell", "keep smell", "no"])
    assert f"{head}type: leave out smell" in ran.blocks[0]
    assert "Left out" not in ran.blocks[0]
    # Neither where it is out nor once a person said to keep it.
    assert head not in ran.blocks[1] + ran.blocks[2]
    script = desk(*flags)
    assert script.lines.count(f"{head}add: --drop smell") == 1
    assert "smell" in script.features
    assert head not in desk(*flags, "--drop", "none").output
    task = ("--task", "say whether the customer leaves", *_IRONY[2:])
    assert head in desk(*flags, *task, "--fresh").output


def test_a_strong_column_is_told_whatever_an_earlier_yes_settled(desk: _Desk) -> None:
    head = "smell alone tells nearly everything about Churn."
    flags = ("smell.csv", "--target", "Churn")
    _smell().assign(smell="none").to_csv("smell.csv", index=False)
    assert head not in desk(*flags, "--drop", "none", typed=["yes"]).output
    _smell().to_csv("smell.csv", index=False)
    assert head in desk(*flags, typed=["no"]).output
    assert head in desk(*flags).output


def test_a_script_does_not_repeat_what_these_rows_no_longer_show(desk: _Desk) -> None:
    _copied().to_csv("copy.csv", index=False)
    flags = ("copy.csv", "--target", "Churn")
    desk(*flags, typed=["yes"])
    _churn().assign(state=["open", "shut"] * 200).to_csv("copy.csv", index=False)
    assert "state" not in desk(*flags).output


@pytest.mark.usefixtures("no_evals")
def test_with_drop_typed_and_no_question_the_line_is_said_all_the_same(desk: _Desk) -> None:
    _copied().to_csv("copy.csv", index=False)
    ran = desk("copy.csv", "--target", "Churn", "--drop", "gender", typed=[])
    assert ran.exit_code == 0, ran.output
    assert "still in the run: state, because it is Churn written another way." in ran.output
    assert "To leave it out, add: --drop state" in ran.output


@pytest.mark.usefixtures("no_evals")
def test_without_a_question_nothing_counts_as_told(desk: _Desk) -> None:
    _copied().to_csv("copy.csv", index=False)
    assert desk("copy.csv", "--target", "Churn", "--drop", "gender", typed=[]).exit_code == 0
    ran = desk("copy.csv", "--target", "Churn", typed=["yes"])
    assert "state, because it is Churn written another way" in ran.output
    assert "state" not in ran.features


def test_a_column_kept_last_time_is_not_told_again_after_another_answer(desk: _Desk) -> None:
    _copied().to_csv("copy.csv", index=False)
    flags = ("copy.csv", "--target", "Churn")
    desk(*flags, typed=["keep state", "yes"])
    ran = desk(*flags, typed=["predict gender", "predict churn", "yes"])
    assert "state" in ran.features
    assert "Still in the run" not in ran.output


def test_a_look_that_fails_costs_its_line_and_not_the_run(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _bills(600).assign(patient_id=_visits()["patient_id"])
    frame.to_csv("bills.csv", index=False)
    flags = ("bills.csv", "--target", "Churn")
    monkeypatch.setattr(columns, "text_numbers", _never)
    monkeypatch.setattr(giveaway, "strong", _never)
    monkeypatch.setattr(giveaway, "_one_by_one", _never)
    ran = desk(*flags, typed=["yes"])
    assert (ran.exit_code, len(ran.features)) == (0, 8)
    assert "stored as text" not in ran.output
    assert "patient_id repeats: " in ran.blocks[0]
    monkeypatch.setattr(together, "owners", _never)
    assert desk(*flags, typed=["yes"]).exit_code == 0


def test_a_file_with_none_of_it_gets_no_line_more(desk: _Desk) -> None:
    _churn().drop(columns="customerID").to_csv("plain.csv", index=False)
    ran = desk("plain.csv", "--target", "Churn", typed=["no"])
    assert ran.blocks[0].endswith("columns All 5 others are used. ") or ran.blocks[0].endswith(
        "columns All 5 others are used."
    )


# ─── whole patients held back ────────────────────────────────────────────────


@pytest.fixture
def visits(desk: _Desk) -> None:
    sex = np.random.default_rng(5).choice(["f", "m"], 600)
    _visits().assign(sex=sex).to_csv("visits.csv", index=False)


_BACK = ("visits.csv", "--target", "back")


def _sides(ran: _Ran, file: str = "visits.csv", column: str = "patient_id") -> list[set[Any]]:
    """The patients of the training rows and those of the holdout, by the user's own file."""
    assert ran.door is not None, ran.output
    whose, data = pd.read_csv(file)[column], ran.door["dataset"]
    return [{*whose[side.index]} for side in (data.train_features, data.test_features)]


def _whole_ones(ran: _Ran) -> bool:
    train, held = _sides(ran)
    assert len(train | held) == 120
    return not train & held


@pytest.mark.usefixtures("visits")
@pytest.mark.parametrize("line", ["split by patient_id", "split by patient", "by patient_id"])
def test_one_line_holds_whole_patients_back_as_the_flag_does(desk: _Desk, line: str) -> None:
    ran = desk(*_BACK, "--fresh", typed=[line, "yes"])
    assert ran.exit_code == 0, ran.output
    assert _whole_ones(ran)
    assert len(_sides(ran)[1]) == 24
    assert ran.features == ["height", "pulse", "sex"]
    said = "starting over: split by patient_id, so how every try is judged is worked out anew"
    assert said in ran.lines
    now = re.compile(
        r"columns 3 of the other 4 are used\. Left out: patient_id, because the rows are split by "
        r"it\. The rows are split by patient_id: 24 of its 120 are held back whole, and no "
        r"training row is about them\. The first model gets f1_macro (0\.\d\d) on a new one, and "
        r"(0\.\d\d) on one it has seen other rows of\. Will you ask about the same ones again\? "
        r"Type: split by rows$"
    )
    (new, seen) = map(float, now.findall(ran.blocks[1])[0])
    assert seen > new + 0.1

    flag = desk(*_BACK, "--fresh", "--split-by", "patient_id", typed=["yes"])

    assert "starting over" not in flag.output
    assert _handed(flag) == _handed(ran)
    assert _handed(ran)["record"]["split_by"] == "patient_id"


@pytest.mark.usefixtures("visits")
def test_nobody_is_held_back_whole_without_the_line_or_the_flag(desk: _Desk) -> None:
    """Neither by a plain yes nor by --yes, whatever the screen says of patients."""
    for typed, flags in ((["yes"], ()), (None, ()), ((), ("--yes",))):
        ran = desk(*_BACK, "--fresh", *flags, typed=typed)
        assert "patient_id repeats: " in ran.output
        assert not _whole_ones(ran)
        assert ran.features == ["patient_id", "height", "pulse", "sex"]
        assert _handed(ran)["record"]["split_by"] == ("" if typed else None)
    assert ran.lines.count(next(x for x in ran.lines if x.endswith(" --split-by patient_id"))) == 1


@pytest.mark.usefixtures("visits")
@pytest.mark.parametrize("typed", [None, ()], ids=["no terminal", "--yes at one"])
def test_the_flag_does_it_in_a_script(desk: _Desk, typed: Sequence[str] | None) -> None:
    flags = (*(() if typed is None else ("--yes",)), "--fresh", "--split-by")
    ran = desk(*_BACK, *flags, "patient_id", typed=typed)
    assert ran.exit_code == 0, ran.output
    assert _whole_ones(ran)
    assert ran.output.count("Will you ask about the same ones again? Leave --split-by out") == 1
    assert "patient_id repeats" not in ran.output
    rows = desk(*_BACK, *flags, "rows", typed=typed)
    assert not _whole_ones(rows)
    assert _handed(rows)["record"]["split_by"] == ""


@pytest.mark.usefixtures("visits")
def test_the_flag_holds_where_the_look_at_the_columns_fails(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(frame: Any) -> Any:
        raise RuntimeError("no look")

    monkeypatch.setattr(columns, "look", fails)
    ran = desk(*_BACK, "--split-by", "patient_id")
    assert _whole_ones(ran)
    assert "patient_id" not in ran.features


@pytest.mark.usefixtures("visits")
def test_the_flag_holds_where_the_first_look_cannot_read_the_file(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = list[Any]()

    def once(path: Any, **how: Any) -> pd.DataFrame:
        asked.append(path)
        if len(asked) == 1:
            raise ValueError("not yet")
        return read_table(path, **how)

    monkeypatch.setattr(tabular, "read_table", once)
    ran = desk(*_BACK, "--split-by", "patient_id")
    assert _whole_ones(ran)
    assert "patient_id" not in ran.features


@pytest.mark.usefixtures("visits")
@pytest.mark.parametrize("back", ["split by rows", "undo", "by rows"])
def test_it_goes_back_to_single_rows(desk: _Desk, back: str) -> None:
    before = _handed(desk(*_BACK, "--fresh", typed=["yes"]))
    ran = desk(*_BACK, "--fresh", typed=["split by patient_id", back, "yes"])
    assert ran.lines[[*map(str.strip, ran.lines)].index(f"{_YES}{back}") + 1].startswith(
        "starting over: split by rows"
    )
    assert _handed(ran) == before
    assert ran.blocks[2] == ran.blocks[0]


@pytest.mark.usefixtures("visits")
def test_it_goes_together_with_the_other_changes(desk: _Desk) -> None:
    alone = desk(*_BACK, "--fresh", typed=["split by patient_id", "yes"])
    typed = ["split by patient_id", "leave out height", "keep patient_id", "leave out patient_id"]
    ran = desk(*_BACK, "--fresh", typed=[*typed, "yes"])
    assert ran.features == ["pulse", "sex"]
    assert _sides(ran) == _sides(alone)
    assert "starting over: without height" in ran.lines
    said = "No model sees patient_id where the rows are split by it. To have it in the run, type: "
    assert f"{said}split by rows, keep patient_id" in ran.lines
    assert "patient_id is left out already." in ran.lines
    assert ran.blocks[-1].count("Wrong? Type: keep height") == 1

    ran = desk(*_BACK, "--fresh", typed=["leave out sex, split by patient", "undo", "no"])
    assert "starting over: split by patient_id and without sex, so how" in ran.output
    assert "starting over: split by rows and with sex" in ran.output

    # What was left out before stays out after it.
    typed = ["leave out patient_id", "split by patient_id", "split by rows", "yes"]
    ran = desk(*_BACK, "--fresh", typed=typed)
    assert ran.features == ["height", "pulse", "sex"]
    assert not _whole_ones(ran)

    # It holds for another answer too, and one can still be what the rows were split by.
    ran = desk(*_BACK, "--fresh", typed=["split by patient_id", "predict pulse", "yes"])
    assert (ran.target, _whole_ones(ran)) == ("pulse", True)
    ran = desk(*_BACK, "--fresh", typed=["split by patient_id", "predict patient_id", "yes"])
    assert (ran.target, _whole_ones(ran)) == ("patient_id", False)


def test_with_whole_ones_held_back_the_screen_goes_by_the_columns_that_are_left(
    desk: _Desk,
) -> None:
    said = [f"visit {n} went as the ones before it did" for n in range(600)]
    _visits()[["patient_id", "back"]].assign(note=said).to_csv("visits.csv", index=False)
    ran = desk(*_BACK, typed=["split by patient_id", "hm hm", "no"])
    assert "long texts" not in ran.blocks[0]
    assert "note holds long texts, and this run builds a model for tables." in ran.blocks[1]


@pytest.mark.usefixtures("visits")
def test_what_to_type_is_not_broken_by_the_width_of_the_screen(desk: _Desk) -> None:
    ran = desk(*_BACK, typed=["split by patient_id", "no"])
    ways = ("Will you ask about new ones? Type: split by patient_id",)
    ways += ("Will you ask about the same ones again? Type: split by rows",)
    for block, way in zip(ran.blocks, ways, strict=True):
        for width in (80, 100, 120):
            narrow = Console(width=width, file=io.StringIO())
            for part in cli_module._screen_parts([("columns", [block])], width):
                narrow.print(part)
            assert way in map(str.strip, narrow.file.getvalue().splitlines())  # type: ignore[attr-defined]


@pytest.mark.usefixtures("visits")
def test_help_names_the_line_that_goes_back(desk: _Desk) -> None:
    ran = desk(*_BACK, typed=["help", "split by patient_id", "help", "no"])
    first, then = (line for line in ran.lines if line.startswith("Of the columns: "))
    assert "split by" not in first
    assert then.endswith(", split by rows.")


@pytest.mark.usefixtures("visits")
def test_no_word_on_the_rows_that_are_held_back_now_goes_along(desk: _Desk) -> None:
    """The agent saw some of the rows that are the holdout after the line."""
    seen: list[Any] = []
    write = desk.agent.write

    def writes(self: Any, look: evals.Look, code: evals.Evals, told: Any = None) -> evals.Evals:
        seen.append((look.dataset, told))
        return write(self, look, code, told)

    desk.agent.write = writes
    typed = ["back = no must not get worse", "split by patient_id", "yes"]
    ran = desk(*_BACK, typed=typed)
    assert "is worked out anew, without what you typed about it" in ran.output
    (before, _), (after, told) = seen
    assert told is None
    held = {*_handed(ran)["holdout"].splitlines()}
    assert held
    assert {*before.train_features.index} & {*after.test_features.index}
    assert not {*after.train_features.index} & {*after.test_features.index}
    assert ran.door is not None
    assert not ran.door["judge"].evals.bars

    # Nor do the evals of an earlier run by rows, and those of this one come back.
    seen.clear()
    desk(*_BACK, "--fresh", typed=["yes"])
    ran = desk(*_BACK, "--split-by", "patient_id", typed=["yes"])
    assert len(seen) == 2
    assert desk(*_BACK, typed=["yes"]).door is not None
    assert len(seen) == 2


def test_a_column_that_gives_the_answer_away_stays_out_of_such_a_run(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _visits()
    frame.assign(state=frame["back"].map({"yes": "shut", "no": "open"})).to_csv(
        "visits.csv", index=False
    )
    asked: list[Any] = []
    find = giveaway.find
    monkeypatch.setattr(giveaway, "find", lambda data: asked.append(data) or find(data))
    ran = desk(*_BACK, "--fresh", typed=["split by patient_id", "yes"])
    assert ran.features == ["height", "pulse"]
    assert _whole_ones(ran)
    assert ran.door is not None
    # It is looked for anew, on the rows that are learned from now.
    assert [*asked[-1].train_target.index] == [*ran.door["dataset"].train_target.index]
    ran = desk(*_BACK, "--fresh", typed=["keep state", "split by patient_id", "yes"])
    assert (ran.features, _whole_ones(ran)) == (["height", "pulse", "state"], True)
    # With --drop none is proposed, so one that is out is a person's word.
    typed = ["leave out state", "split by patient_id", "yes"]
    assert desk(*_BACK, "--fresh", "--drop", "height", typed=typed).features == ["pulse"]


def _told_by_the_height() -> None:
    """25 patients of fifty visits, each with a label and a height of their own: by rows a height
    gives the label away."""
    rng, who = np.random.default_rng(0), np.repeat(np.arange(25), 50)
    sick = np.where(rng.random(25) < 0.5, "yes", "no")[who]
    frame = pd.DataFrame({"patient_id": who, "height": rng.normal(170, 10, 25).round(2)[who]})
    frame["pulse"] = rng.normal(size=len(who)).round(3) + (sick == "yes")
    frame["state"] = np.where(sick == "yes", "shut", "open")
    frame.assign(sex=rng.choice(["f", "m"], len(who)), back=sick).to_csv("visits.csv", index=False)


def test_what_only_tells_which_patient_it_is_comes_back_with_whole_ones(desk: _Desk) -> None:
    _told_by_the_height()
    typed = ["leave out sex", "split by patient_id", "yes"]
    ran = desk(*_BACK, "--fresh", typed=typed)
    assert "patient_id and height, because each gives back away" in ran.blocks[1]
    assert "starting over: split by patient_id, so how every try" in ran.output
    assert ran.features == ["height", "pulse"]
    assert "Left out: patient_id, because the rows are split by it; sex, as you said; " in (
        ran.blocks[2]
    )
    assert "state, because it is back written another way" in ran.blocks[2]
    # Back by rows they are found again, and what a person kept stays in either way.
    typed = ["split by patient_id", "split by rows", "keep height", "split by patient_id", "yes"]
    ran = desk(*_BACK, "--fresh", typed=typed)
    assert "patient_id and height, because each gives back away" in ran.blocks[2]
    assert ran.features == ["height", "pulse", "sex"]

    # A run by rows says nothing of the next one, which is split by whole ones: with the flag, by
    # a line at the first question, or because a script was.
    first = desk(*_BACK, "--fresh", typed=["leave out sex", "yes"])
    assert first.features == ["pulse"]
    ran = desk(*_BACK, "--split-by", "patient_id", typed=["no"])
    assert "patient_id, because the rows are split by it; sex, as your last run did; state, " in (
        ran.blocks[0]
    )
    assert "height" not in ran.blocks[0]
    desk.agent.picks = ("back", "")
    ran = desk("who comes", "visits.csv", typed=["split by patient_id", "", "no"])
    assert "height" not in ran.blocks[0]
    desk(*_BACK, "--split-by", "patient_id")
    ran = desk(*_BACK, typed=["yes"])
    assert ran.features == ["height", "pulse"]
    assert "sex, as your last run did" in ran.blocks[0]


@pytest.mark.parametrize(
    "typed",
    [
        ["leave out height", "split by patient_id"],
        ["leave out height, split by patient_id"],
        ["keep height", "leave out height", "split by patient_id"],
        ["leave out height", "split by patient_id", "split by rows", "split by patient_id"],
    ],
    ids=["out already", "on one line", "kept first", "there and back"],
)
def test_what_you_left_out_stays_out_when_the_split_changes(desk: _Desk, typed: list[str]) -> None:
    """Code proposes it by rows and would not by patients, so it is out by your word alone."""
    _told_by_the_height()
    ran = desk(*_BACK, "--fresh", typed=[*typed, "yes"])
    assert _sides(ran)[0].isdisjoint(_sides(ran)[1])
    assert ran.features == ["pulse", "sex"]
    assert "height, as you said" in ran.blocks[-1]


def test_what_you_left_out_stays_out_in_the_next_run_and_for_another_answer(desk: _Desk) -> None:
    _told_by_the_height()
    desk(*_BACK, typed=["keep height", "leave out height", "yes"])
    for flags, typed in ((("--split-by", "patient_id"), []), ((), ["split by rows"])):
        assert "height" not in desk(*_BACK, *flags, typed=[*typed, "yes"]).features
    ran = desk(*_BACK, "--fresh", typed=["leave out height", "predict pulse", "yes"])
    # What gives the first answer away is no reason any more. Your word is.
    assert ran.features == ["patient_id", "state", "sex", "back"]


@pytest.mark.usefixtures("visits")
def test_the_split_column_that_you_left_out_stays_out_by_rows(desk: _Desk) -> None:
    typed = ["split by patient_id", "leave out patient_id", "split by rows", "yes"]
    ran = desk(*_BACK, "--fresh", typed=typed)
    assert not _whole_ones(ran)
    assert ran.features == ["height", "pulse", "sex"]
    # On one line it counts in either order.
    for line in ("leave out patient_id, split by rows", "split by rows, leave out patient_id"):
        ran = desk(*_BACK, "--fresh", typed=["split by patient_id", line, "yes"])
        assert ran.features == ["height", "pulse", "sex"]
        assert "Left out: patient_id, as you said." in ran.blocks[-1]
    # What is typed at the first question counts too.
    desk.agent.picks = ("back", "")
    typed = ["split by patient_id", "leave out patient_id", "split by rows", "", "yes"]
    assert "patient_id" not in desk("visits.csv", "--fresh", typed=typed).features


def test_a_column_is_not_said_to_be_out_and_in(desk: _Desk) -> None:
    """By rows the number and the height of a patient give the label away, and you kept both."""
    _told_by_the_height()
    typed = ["keep patient_id, height", "split by patient_id", "yes"]
    ran = desk(*_BACK, typed=typed)
    assert "Left out: patient_id, because the rows are split by it; " in ran.blocks[-1]
    assert "Still in the run" not in ran.blocks[-1]
    assert ran.features == ["height", "pulse", "sex"]
    again = desk(*_BACK, typed=["split by rows", "yes"])
    assert "patient_id, because the rows are split by it, as in your last run;" in again.blocks[0]
    # The height is still one that you kept, and so is the number.
    assert "Left out: state, because it is back written another way." in again.blocks[1]
    assert {"height", "patient_id"} <= {*again.features}


@pytest.mark.parametrize("evals", [True, False], ids=["evals", "no evals"])
def test_what_was_so_already_when_you_typed_it_holds_for_the_next_run(
    desk: _Desk, request: pytest.FixtureRequest, evals: bool
) -> None:
    """No start over comes of such a line, so nothing but the yes carries it on."""
    _told_by_the_height()
    if not evals:
        request.getfixturevalue("no_evals")
    typed = ["split by patient_id", "leave out patient_id", "keep height", "yes"]
    ran = desk(*_BACK, typed=typed)
    assert "patient_id is left out already." in ran.output
    assert "height is used already." in ran.output
    assert ran.features == ["height", "pulse", "sex"]
    # By rows both give the label away, and only one of them is one you kept.
    again = desk(*_BACK, typed=["split by rows", "yes"])
    assert again.features == ["height", "pulse", "sex"]
    assert not _sides(again)[0].isdisjoint(_sides(again)[1])


@pytest.mark.parametrize("line", ["split by rows, keep all", "keep every column and split by rows"])
def test_a_line_that_keeps_every_column_keeps_what_is_found_after_it_too(
    desk: _Desk, line: str
) -> None:
    _told_by_the_height()
    ran = desk(*_BACK, typed=["split by patient_id", line, "yes"])
    every = ["patient_id", "height", "pulse", "state", "sex"]
    assert ran.features == every
    assert "Left out" not in ran.blocks[-1]
    assert desk(*_BACK, typed=["yes"]).features == every


def test_keep_all_holds_from_the_first_question_on_and_beside_other_wishes(desk: _Desk) -> None:
    _told_by_the_height()
    ran = desk(*_BACK, "--fresh", typed=["keep all, split by patient_id", "yes"])
    assert _sides(ran)[0].isdisjoint(_sides(ran)[1])
    assert ran.features == ["height", "pulse", "state", "sex"]
    ran = desk(*_BACK, "--fresh", typed=["leave out sex, keep all", "yes"])
    assert ran.features == ["patient_id", "height", "pulse", "state"]
    desk.agent.picks = ("back", "")
    ran = desk("visits.csv", "--fresh", typed=["keep all", "", "yes"])
    assert ran.features == ["patient_id", "height", "pulse", "state", "sex"]
    assert "Still in the run: " in ran.blocks[0]


def test_keep_all_holds_where_nothing_else_is_out(desk: _Desk) -> None:
    _told_by_the_height()
    every = ["patient_id", "height", "pulse", "state", "sex"]
    typed = ["keep state, split by patient_id", "keep all", "split by rows", "yes"]
    ran = desk(*_BACK, "--fresh", typed=typed)
    assert "Every other column is used already." in ran.output
    assert ran.features == desk(*_BACK, typed=["yes"]).features == every
    flags = ("--split-by", "patient_id", "--drop", "none")
    desk(*_BACK, "--fresh", *flags, typed=["keep all", "yes"])
    assert desk(*_BACK, typed=["yes"]).features == every[1:]
    desk.agent.picks = ("back", "")
    typed = ["split by patient_id", "keep all", "", "yes"]
    assert desk("visits.csv", "--fresh", typed=typed).features == every[1:]


def test_what_you_keep_after_drop_none_holds_for_the_next_run(desk: _Desk) -> None:
    _told_by_the_height()
    flags = ("--drop", "none", "--split-by", "patient_id")
    desk(*_BACK, *flags, typed=["keep height", "leave out patient_id", "yes"])
    again = desk(*_BACK, typed=["split by rows", "yes"])
    assert again.features == ["height", "pulse", "sex"]
    # You kept it before anything spoke against it, so now you are told.
    assert "Still in the run: height, because it gives back away" in again.blocks[1]


@pytest.mark.parametrize("evals", [True, False], ids=["evals", "no evals"])
def test_an_undo_takes_back_a_line_that_was_so_already(
    desk: _Desk, request: pytest.FixtureRequest, evals: bool
) -> None:
    _told_by_the_height()
    if not evals:
        request.getfixturevalue("no_evals")
    typed = ["split by patient_id", "keep height", "undo", "yes"]
    ran = desk(*_BACK, typed=typed)
    assert "Noted: your last line does not count." in ran.lines
    assert _sides(ran)[0].isdisjoint(_sides(ran)[1])
    assert desk(*_BACK, typed=["split by rows", "yes"]).features == ["pulse", "sex"]
    # The last line goes first, whatever it was about.
    lines = ["main is recall", "keep height"]
    for two in (lines, lines[::-1]) if evals else ():
        ran = desk(*_BACK, "--fresh", typed=["split by patient_id", *two, "undo", "yes"])
        assert ran.door is not None
        assert ("recall" in ran.door["judge"].evals.main) is (two == lines)
        assert (["height", ""] in _all_of_the_record(ran)["away"]) is (two != lines)
    # Behind a start over the undo is of that one.
    typed = ["keep pulse", "leave out sex", "undo", "yes"]
    assert desk(*_BACK, "--fresh", typed=typed).features == ["pulse", "sex"]


def test_an_undo_in_front_takes_back_a_line_that_was_so_already(desk: _Desk) -> None:
    _told_by_the_height()
    desk.agent.picks = ("back", "")
    ran = desk("visits.csv", "--fresh", typed=["keep height", "undo", "", "yes"])
    assert "Noted: your last line does not count." in ran.lines
    assert ran.features == ["pulse", "sex"]
    typed = ["keep height", "", "yes"]
    assert desk("visits.csv", "--fresh", typed=typed).features == ["height", "pulse", "sex"]


def test_a_line_that_is_refused_keeps_nothing(desk: _Desk) -> None:
    _told_by_the_height()
    typed = ["split by patient_id", "keep all, split by foo", "split by rows", "yes"]
    ran = desk(*_BACK, "--fresh", typed=typed)
    assert "There is no column 'foo'." in ran.output
    assert ran.features == ["pulse", "sex"]


def test_keep_all_is_about_the_column_you_predicted_too(desk: _Desk) -> None:
    _told_by_the_height()
    ran = desk(*_BACK, "--fresh", typed=["keep all", "predict state", "yes"])
    assert ran.features == ["patient_id", "height", "pulse", "sex", "back"]


@pytest.mark.usefixtures("no_evals")
def test_a_yes_in_front_keeps_nothing_that_was_found_after_it(desk: _Desk) -> None:
    _told_by_the_height()
    desk.agent.picks = ("back", "")
    ran = desk("visits.csv", "--drop", "sex", typed=[""])
    assert (ran.blocks, ran.features) == ([], ["patient_id", "height", "pulse", "state"])
    again = desk(*_BACK, typed=["yes"])
    assert again.features == ["pulse"]
    assert "Left out: sex, as your last run did; " in again.blocks[0]
    # Your own word before that yes counts.
    desk("visits.csv", "--fresh", "--drop", "sex", typed=["keep height", ""])
    assert desk(*_BACK, typed=["yes"]).features == ["height", "pulse"]


def test_a_run_that_asked_nothing_is_not_remembered_as_your_yes(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    _told_by_the_height()
    kept = desk(*_BACK, typed=["keep all", "yes"]).features
    assert len(kept) == 5

    def fails(*_: Any) -> Any:
        raise MemoryError("too many rows")

    with monkeypatch.context() as now:
        now.setattr(evals, "look_at", fails)
        quiet = desk(*_BACK, typed=[])
        assert (quiet.blocks, quiet.features) == ([], kept)
        record = _handed(quiet)["record"]
        assert [record[x] for x in ("dropped", "away", "split_by")] == [None, None, None]
    assert desk(*_BACK, typed=["yes"]).features == kept


@pytest.mark.usefixtures("visits")
def test_a_split_that_the_same_line_takes_back_is_not_said_to_be(desk: _Desk) -> None:
    ran = desk(*_BACK, "--fresh", typed=["split by patient_id, keep patient_id", "yes"])
    said = "Nothing changed. No model sees patient_id where the rows are split by it."
    assert any(line.startswith(said) for line in ran.lines)
    assert not _whole_ones(ran)


@pytest.mark.usefixtures("visits")
def test_a_split_in_the_first_line_is_answered(desk: _Desk) -> None:
    also = "Your line also speaks of a split by patient_id. Nothing was done with that; "
    script = desk("predict back, split by patient_id", "visits.csv", "--fresh")
    assert f"{also}for the split, add: --split-by patient_id" in script.lines
    assert not _whole_ones(script)
    asked = desk("predict back, split by patient_id", "visits.csv", "--fresh", typed=["yes"])
    assert f"{also}for the split, type: split by patient_id" in asked.blocks[0]
    assert not _whole_ones(asked)
    both = desk("predict back, split by patient_id, leave out sex", "visits.csv", "--fresh")
    assert "names sex and speaks of a split by patient_id. Nothing was done with" in both.output
    for line in ("predict back, split by shop", "predict back, split by time"):
        ran = desk(line, "visits.csv", "--fresh")
        said = "Your line also speaks of a split. Nothing was done with that; for one by a column, "
        assert f"{said}add: --split-by NAME" in ran.lines
        assert f"{said}type: split by NAME" in desk(line, *_BACK[:1], typed=["no"]).blocks[0]
    assert "speaks of" not in desk("predict back, split by rows", "visits.csv", "--fresh").output
    # Where it is done, or cannot be, nothing else is offered.
    done = ("split by patient_id", *_BACK, "--split-by", "patient_id", "--fresh")
    assert "speaks of" not in desk(*done).output
    never = desk("predict back, split by sex", "visits.csv", "--fresh").output
    assert "the split cannot be: only 2 values of 'sex' stand on more than one row" in never
    assert "--split-by sex" not in never


@pytest.mark.usefixtures("visits")
def test_two_columns_to_split_by_are_told_to_be_one_at_a_time(desk: _Desk) -> None:
    both = f"{columns.ONE_SPLIT}: --split-by patient_id or --split-by pulse"
    for flags in (
        ("--split-by", "patient_id", "--split-by", "pulse"),
        ("--split-by", "patient_id and pulse"),
    ):
        ran = desk(*_BACK, *flags)
        assert (ran.exit_code, ran.door) == (2, None)
        assert both in _error(ran)
    same = desk(*_BACK, "--split-by", "patient_id", "--split-by", "patient_id")
    assert _whole_ones(same)
    # No flag is offered that would be refused, and the column it goes by already is no second.
    ran = desk(*_BACK, "--split-by", "patient_id", "--split-by", "back")
    assert f"{columns.ONE_SPLIT}: --split-by patient_id" in _error(ran)
    assert "--split-by back" not in _error(ran)
    ran = desk(*_BACK, *_A_TASK, "--split-by", "patient_id", "--split-by", "pulse")
    assert "a prompt run compares its prompts on single rows" in _error(ran)
    line = ("predict back, split by patient_id and pulse", "visits.csv", "--split-by", "patient_id")
    assert "speaks of a split by pulse. Nothing was done with that; " in desk(*line).output
    line = "predict back, split by patient_id and pulse"
    said = "Your line also speaks of a split by patient_id and pulse. Nothing was done with that; "
    ran = desk(line, "visits.csv", "--fresh")
    assert said in ran.output
    assert "add: --split-by patient_id   or: --split-by pulse" in ran.output
    asked = desk(line, "visits.csv", "--fresh", typed=["split by patient_id and pulse", "yes"])
    assert "type: split by patient_id or: split by pulse" in asked.blocks[0]
    assert f"{columns.ONE_SPLIT}. Type: split by patient_id" in asked.output
    assert not _whole_ones(asked)


@pytest.mark.usefixtures("visits")
def test_a_split_by_nothing_is_offered_no_flag_where_no_column_can_do_it(desk: _Desk) -> None:
    frame = pd.read_csv("visits.csv")
    frame[:450].to_csv("one.csv", index=False)
    frame[450:].to_csv("two.csv", index=False)
    ran = desk("predict back, split by time", "--train", "one.csv", "--holdout", "two.csv")
    assert "Your line also speaks of a split. Nothing was done with that; the split cannot be: " in (
        ran.output
    )
    assert "It works with --data" in ran.output
    assert "--split-by" not in ran.output
    _photo_list(desk.folder)
    pd.read_csv("pets.csv")[["image", "label"]].to_csv("bare.csv", index=False)
    for file in ("pets.csv", "bare.csv"):
        ran = desk("predict label, split by time", file, "--fresh")
        assert "the split cannot be: a photo run compares its networks on single" in ran.output
        assert "--split-by" not in ran.output


def test_ids_that_are_not_there_are_not_counted_as_patients(desk: _Desk) -> None:
    frame = _visits().assign(patient_id=lambda x: "P" + x["patient_id"].astype(str))
    frame.loc[::10, "patient_id"] = None
    frame.to_csv("visits.csv", index=False)
    known = frame["patient_id"].nunique()
    ran = desk(*_BACK, "--fresh", typed=["split by patient_id", "yes"])
    assert f"patient_id repeats: 540 rows are about {known} of them." in ran.blocks[0]
    held = _sides(ran)[1] - {np.nan}
    assert f"split by patient_id: {len(held)} of its {known} are held back whole" in ran.blocks[1]
    none = "Rows that name none: 60. Each can be about one on the other side."
    assert none in ran.blocks[1]


@pytest.mark.usefixtures("visits")
@pytest.mark.parametrize(
    ("line", "said"),
    [
        ("split by sex", "I cannot split by sex: only 2 values of 'sex' stand on more than one"),
        ("split by back", "I cannot split by back: 'back' is the column to predict, so no split"),
        ("split by doctor", "There is no column 'doctor'. The columns: patient_id, height, pulse"),
        ("split by rows", "The rows are split one by one already."),
    ],
)
def test_a_split_that_cannot_be_is_refused_at_the_question_and_nothing_is_lost(
    desk: _Desk, line: str, said: str
) -> None:
    mine = "back = no must not get worse"
    before = desk(*_BACK, "--fresh", typed=[mine, "yes"])
    ran = desk(*_BACK, "--fresh", typed=[mine, line, "yes"])
    assert said in ran.output
    assert "starting over" not in ran.output
    assert _handed(ran) == _handed(before)


def test_a_label_that_only_one_patient_has_is_refused_there_and_not_offered(desk: _Desk) -> None:
    frame = _visits()
    frame.loc[frame["patient_id"] == 1003, "back"] = "never"
    frame.to_csv("visits.csv", index=False)
    ran = desk(*_BACK, typed=["split by patient_id", "yes"])
    said = "I cannot split by patient_id: only 1 of patient_id has back = never, so a split that "
    assert said in ran.output
    assert not _whole_ones(ran)
    assert "patient_id repeats: 600 rows" in ran.output
    assert "Type: split by" not in ran.output
    script = desk(*_BACK, "--split-by", "patient_id", "--fresh")
    assert (script.exit_code, script.door) == (2, None)
    assert "--split-by: only 1 of patient_id has back = never" in _error(script)
    assert "--split-by" not in desk(*_BACK, "--fresh").output


_A_TASK = ("--task", "say whether they come back", *_IRONY[2:])


def _runs_without_whole_ones(folder: Path) -> dict[str, tuple[str, ...]]:
    """Runs whose rows nothing holds back whole, each on rows of patients."""
    frame = _visits().sort_values("patient_id", kind="stable")
    frame[:450].to_csv("fit.csv", index=False)
    frame[440:].to_csv("held.csv", index=False)
    _photo_list(folder)
    pets = pd.read_csv("pets.csv").drop(columns="camera").assign(patient_id=np.arange(60) % 15)
    pets.to_csv("pets.csv", index=False)
    return {
        "own split": (*_SPLIT, "--target", "back"),
        "prompt": (*_BACK, *_A_TASK),
        "photos": ("pets.csv", "--target", "label"),
    }


@pytest.mark.usefixtures("visits")
@pytest.mark.parametrize(
    ("run", "why"),
    [
        ("own split", "the rows stay on the side where your two files have them. It works with "),
        ("prompt", "a prompt run compares its prompts on single rows. It works on a table alone"),
        ("photos", "a photo run compares its networks on single photos. It works on a table alone"),
    ],
)
def test_where_nothing_would_go_by_whole_ones_the_line_and_the_flag_are_refused(
    desk: _Desk, run: str, why: str
) -> None:
    words = _runs_without_whole_ones(desk.folder)[run]
    before = desk(*words, "--fresh", typed=["yes"])
    assert before.exit_code == 0, before.output
    assert "split by" not in before.output
    ran = desk(*words, "--fresh", typed=["split by patient_id", "yes"])
    assert f"I cannot split by patient_id: {why}" in ran.output
    assert _handed(ran) == _handed(before)
    desk.jobs.clear()
    flag = desk(*words[:-2] if run == "own split" else words, "--split-by", "patient_id")
    assert (flag.exit_code, flag.door, desk.jobs) == (2, None, [])
    assert f"--split-by: {why}" in _error(flag)
    assert "--split-by" not in desk(*words, "--fresh").output


@pytest.mark.usefixtures("visits")
@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (("--split-by", "sex"), "--split-by: only 2 values of 'sex' stand on more than one row"),
        (("--split-by", "patient"), "--split-by: there is no column 'patient' in visits.csv. Did"),
        (("--target", "back", "--split-by", "back"), "--target and --split-by both name 'back'"),
    ],
)
def test_a_flag_that_cannot_be_is_refused_before_the_model_is_asked(
    desk: _Desk, flags: tuple[str, ...], said: str
) -> None:
    for typed in (None, ["yes", "yes"]):
        ran = desk("visits.csv", *flags, typed=typed)
        assert (ran.exit_code, ran.door, desk.jobs) == (2, None, [])
        assert said in _error(ran)


def test_a_wrong_guess_at_the_target_is_not_held_against_the_split(desk: _Desk) -> None:
    tip = np.where(np.arange(600) % 7, np.arange(600) / 10, np.nan)
    _visits().rename(columns={"back": "again"}).assign(tip=tip).to_csv("visits.csv", index=False)
    ran = desk("visits.csv", "--split-by", "patient_id")
    assert (ran.exit_code, ran.door) == (2, None)
    commands = [line for line in ran.lines if line.startswith("  iterate run ")]
    assert commands[0].endswith("--split-by patient_id --target again")


def test_a_folder_has_no_column_to_split_by(desk: _Desk) -> None:
    class_tree(desk.folder / "pets", per_class=8)
    ran = desk("pets", "--split-by", "patient_id")
    assert ran.exit_code == 2
    assert "--split-by names a column of a CSV, and a folder of images has none." in _error(ran)


def test_the_rows_are_told_apart_by_the_names_that_the_file_gives_them(desk: _Desk) -> None:
    """Its header is one name short, so the first column names the rows. Two can have one name."""
    frame = _visits().sample(frac=1, random_state=3)
    frame.to_csv("visits.csv", index_label=False)
    ran = desk(*_BACK, typed=["split by patient_id", "yes"])
    assert _whole_ones(ran)
    assert "patient_id repeats: 600 rows" in ran.blocks[0]
    frame.set_axis([7, 7, *range(10, 608)]).to_csv("visits.csv", index_label=False)
    ran = desk(*_BACK, "--fresh", typed=["split by patient_id", "yes"])
    assert ran.door is not None
    data = ran.door["dataset"]
    whose = frame["patient_id"].to_numpy()
    train, held = ({*whose[side.index]} for side in (data.train_features, data.test_features))
    assert (len(held), train & held) == (24, set())
    assert "24 of its 120 are held back whole" in ran.blocks[1]


def test_whose_a_row_is_can_stand_inside_an_id(desk: _Desk) -> None:
    frame = _visits()
    each = frame.groupby("patient_id").cumcount().astype(str)
    storm = "hig_" + frame["patient_id"].astype(str)
    frame.assign(**{"Image ID": storm + "_" + each}).drop(columns="patient_id").to_csv(
        "storms.csv", index=False
    )
    flags = ("storms.csv", "--target", "back")
    ran = desk(*flags, typed=["no"])
    offer = "Will you ask about new ones? Type: split by the start of Image ID"
    assert ran.blocks[0].endswith(offer)
    # The id is proposed to be left out, and is read for the split all the same.
    assert "Left out: Image ID, because every row has its own." in ran.blocks[0]
    ran = desk(*flags, typed=["split by the start of Image ID", "yes"])
    assert ran.door is not None
    data = ran.door["dataset"]
    train, held = ({*storm[x.index]} for x in (data.train_features, data.test_features))
    assert (len(held), train & held) == (24, set())
    assert ran.features == ["height", "pulse"]
    assert "The rows are split by the start of Image ID: 24 of its 120 are held" in ran.blocks[1]
    script = desk(*flags, "--fresh")
    assert "If you will ask about new ones, add: --split-by 'Image ID'" in script.output
    script = desk(*flags, "--split-by", "Image ID", "--fresh")
    assert script.features == ["height", "pulse"]
    assert "still in the run" not in script.output


@pytest.mark.usefixtures("visits")
def test_the_agents_are_told_of_such_a_split_alone(desk: _Desk) -> None:
    def told(*flags: str) -> str:
        ran = desk(*_BACK, *flags)
        assert ran.door is not None, ran.output
        return str(ran.door["data_summary"])

    fact = "Data checks: Rows that share patient_id belong together, and there is no column for it."
    assert "belong together" not in told()
    whole = told("--split-by", "patient_id")
    assert whole.count(fact) == 1
    assert "VAL marks whole ones" in whole


@pytest.mark.usefixtures("visits")
def test_the_line_in_front_and_the_flag_there(desk: _Desk) -> None:
    desk.agent.picks = ("back", "it says who came back")
    ran = desk("visits.csv", typed=["split by sex", "split by patient_id", "", "yes"])
    assert "I cannot split by sex: only 2 values" in ran.output
    assert "Noted: split by patient_id." in ran.lines
    assert (ran.target, _whole_ones(ran)) == ("back", True)
    desk.jobs.clear()
    ran = desk("visits.csv", "--split-by", "patient_id", "--fresh", typed=["", "yes"])
    assert desk.jobs[0] == ("pick", "", ["height", "pulse", "back", "sex"])
    assert _whole_ones(ran)
    # Where no evals can be made, what was typed there still waits for the yes.
    assert "Left out: patient_id, because the rows are split by it" in ran.blocks[0]


@pytest.mark.usefixtures("visits", "no_evals")
def test_a_remembered_split_waits_for_a_yes_where_there_are_no_evals(desk: _Desk) -> None:
    desk(*_BACK, "--split-by", "patient_id")
    ran = desk(*_BACK, typed=["yes"])
    assert "Left out: patient_id, because the rows are split by it" in ran.blocks[0]
    assert _whole_ones(ran)
    assert desk(*_BACK, typed=["split by rows", "yes"]).features[0] == "patient_id"


@pytest.mark.usefixtures("visits", "no_evals")
def test_the_split_column_stays_out_by_rows_where_there_are_no_evals_too(desk: _Desk) -> None:
    typed = ["split by patient_id", "leave out patient_id", "split by rows", "yes"]
    ran = desk("predict back", "visits.csv", "--fresh", typed=typed)
    assert (len(ran.blocks), ran.features) == (3, ["height", "pulse", "sex"])


@pytest.mark.usefixtures("visits")
def test_the_next_run_is_split_as_you_said_and_a_script_is_not(desk: _Desk) -> None:
    first = desk(*_BACK, typed=["split by patient_id", "yes"])
    again = desk(*_BACK, typed=["yes"])
    assert _handed(again) == _handed(first)
    assert "because the rows are split by it, as in your last run." in again.blocks[0]
    script = desk(*_BACK)
    assert (_whole_ones(script), _handed(script)["record"]["split_by"]) == (False, None)
    # It is told how, and so is one that stops.
    stops = desk("visits.csv")
    commands = [line for line in stops.lines if line.startswith("  iterate run ")]
    assert commands[0].endswith("--target back --split-by patient_id")
    # A prompt run on the file settles nothing of it.
    desk(*_BACK, *_A_TASK, typed=["leave out sex", "yes"])
    assert _whole_ones(desk(*_BACK, typed=["split by rows", "yes"])) is False
    after = desk(*_BACK, typed=["yes"])
    assert not _whole_ones(after)
    assert "patient_id" in after.features
    # A flag counts as said too, also without --drop.
    desk(*_BACK, "--split-by", "patient_id")
    assert _whole_ones(desk(*_BACK, typed=["yes"]))
    assert not _whole_ones(desk(*_BACK, "--split-by", "rows", typed=["yes"]))


def test_a_script_is_told_that_the_last_run_was_split_by_another_column(desk: _Desk) -> None:
    """No name says that a store is one a model can be asked about for the first time."""
    _visits().rename(columns={"patient_id": "store_id"}).to_csv("visits.csv", index=False)
    desk(*_BACK, typed=["split by store_id", "yes"])
    said = (
        "your last run was split by store_id, and this one by single rows. To hold whole ones back "
        "again, add: --split-by store_id"
    )
    ran = desk(*_BACK)
    assert ran.lines.count(said) == 1
    assert "store_id" in ran.features
    for flags in (("--split-by", "rows"), ("--split-by", "store_id"), ("--fresh",)):
        assert "your last run was split" not in desk(*_BACK, *flags).output


@pytest.mark.usefixtures("visits")
def test_a_script_that_stops_offers_the_last_split_only_where_it_can_be(desk: _Desk) -> None:
    desk(*_BACK, typed=["split by patient_id", "yes"])

    def offered(*flags: str) -> list[str]:
        ran = desk("visits.csv", *flags)
        return [line for line in ran.lines if line.startswith("  iterate run ")]

    assert offered()[0].endswith("--target back --split-by patient_id")
    rows = offered("--split-by", "rows")
    assert rows
    assert not any("--split-by patient_id" in line for line in rows)
    frame = pd.read_csv("visits.csv")
    frame.assign(patient_id=np.arange(600) * 7 + 5).to_csv("visits.csv", index=False)
    assert offered()
    assert not any("--split-by" in line for line in offered())


@pytest.mark.usefixtures("visits")
def test_a_prompt_run_between_two_runs_on_a_table_forgets_no_split(desk: _Desk) -> None:
    desk(*_BACK, typed=["split by patient_id", "yes"])
    ran = desk(*_BACK, *_A_TASK, typed=["keep sex", "leave out sex", "yes"])
    assert ran.exit_code == 0, ran.output
    assert "your last run was split" not in ran.output
    assert _whole_ones(desk(*_BACK, typed=["yes"]))


@pytest.mark.usefixtures("visits")
def test_a_split_that_the_file_no_longer_allows_is_told_and_not_made(desk: _Desk) -> None:
    desk(*_BACK, typed=["split by patient_id", "yes"])
    frame = pd.read_csv("visits.csv")
    frame.assign(patient_id=np.arange(600) * 7 + 5).to_csv("visits.csv", index=False)
    ran = desk(*_BACK, typed=["yes"])
    assert ran.exit_code == 0, ran.output
    said = "your last run was split by patient_id, which cannot be done here: no value of "
    assert said in ran.output
    assert _handed(ran)["record"]["split_by"] == ""


# ─── the next run ────────────────────────────────────────────────────────────


def test_the_next_run_remembers_the_target_and_the_columns(desk: _Desk) -> None:
    first = desk("churn.csv", typed=["", "drop all bars", "leave out gender", "yes"])
    assert first.exit_code == 0, first.output
    desk.jobs.clear()

    second = desk("churn.csv", typed=["yes"])

    assert second.exit_code == 0, second.output
    assert desk.jobs == []
    assert _handed(second) == _handed(first)
    assert "because your run of " in second.blocks[0]
    assert "gender, as your last run did" in second.blocks[0]
    assert "with your changes" in second.output
    script = desk("churn.csv")
    assert (script.exit_code, script.door) == (2, None)
    commands = [line for line in script.lines if line.startswith("  iterate run ")]
    assert commands[0].endswith("--target Churn --drop customerID --drop gender")
    assert "--drop" not in commands[1]
    assert "better left out" not in script.output


def test_what_the_last_run_left_out_is_in_no_command_that_cannot_be(desk: _Desk) -> None:
    """The last run left pulse out, and beside the patient it is all there is to learn from."""
    _visits()[["patient_id", "pulse", "back"]].to_csv("visits.csv", index=False)
    desk("visits.csv", "--target", "back", typed=["leave out pulse", "yes"])
    script = desk("visits.csv", "--split-by", "patient_id")
    assert "cannot be predicted" not in script.output
    first = _commands(script)[0]
    assert ("back" in first, "--drop" in first) == (True, False)
    assert desk(*first).target == "back"


def test_what_to_leave_out_is_told_of_the_column_as_a_shell_reads_it(desk: _Desk) -> None:
    _churn().rename(columns={"Churn": "has churned"}).to_csv("churn.csv", index=False)
    script = desk("churn.csv")
    assert "For --target 'has churned', better left out: customerID" in script.lines[-1]


def test_a_column_that_was_kept_is_not_proposed_again(desk: _Desk) -> None:
    desk("churn.csv", "--target", "Churn", typed=["keep customerID", "yes"])
    again = desk("churn.csv", "--target", "Churn", typed=["yes"])
    assert "All 6 others are used." in again.blocks[0]
    fresh = desk("churn.csv", "--target", "Churn", "--fresh", typed=["yes"])
    assert "Left out: customerID" in fresh.blocks[0]


def test_a_run_nobody_was_asked_at_does_not_count_as_a_choice(desk: _Desk) -> None:
    """A script leaves nothing out, and so did every run before this version."""
    assert desk("churn.csv", "--target", "Churn").exit_code == 0
    ran = desk("churn.csv", "--target", "Churn", typed=["yes"])
    assert "Left out: customerID, because every row has its own." in ran.blocks[0]


def test_your_line_goes_over_the_last_run(desk: _Desk) -> None:
    desk("churn.csv", "--target", "rooms", typed=["yes"])
    ran = desk("predict churn", "churn.csv", typed=["yes"])
    assert ran.target == "Churn"
    assert "Another one? Type: predict rooms" in ran.blocks[0]


def test_a_last_target_that_cannot_be_predicted_now_is_not_offered(desk: _Desk) -> None:
    desk("churn.csv", "--target", "Churn", typed=["yes"])
    desk.agent.picks = ("Charges", "")
    ran = desk("what will they pay", "churn.csv", "--metric", "rmse", typed=["no"])
    assert "I would predict Charges." in ran.lines
    assert "Churn" not in ran.output


def test_a_column_with_the_name_of_an_answer_is_offered_with_its_verb(desk: _Desk) -> None:
    _churn().rename(columns={"Churn": "y"}).to_csv("y.csv", index=False)
    desk("y.csv", "--target", "y", typed=["yes"])
    desk.agent.picks = ("rooms", "")
    line = "how many rooms will they need"
    ran = desk(line, "y.csv", typed=["y", "yes"])
    assert " predicted y. For that one, type: predict y\n" in ran.output
    assert ran.target == "rooms"
    assert desk(line, "y.csv", "--fresh", typed=["predict y", "yes"]).target == "y"


def test_a_run_from_your_own_model_goes_by_no_last_run(desk: _Desk) -> None:
    Path("mine.py").write_text(
        "import pandas as pd\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "rows = pd.read_csv('churn.csv')\n"
        "model = LogisticRegression(max_iter=500)\n"
        "model.fit(rows[['tenure']], rows['Churn'])\n"
    )
    flags = ("churn.csv", "--target", "Churn")
    desk(*flags, typed=["leave out gender", "yes"])
    ran = desk(*flags, "--spec", "--source", "mine.py", typed=["no"])
    assert "Left out: customerID, because every row has its own." in ran.blocks[0]


@pytest.mark.parametrize("answer", ["", "Churn"])
def test_a_new_line_is_asked_about_and_the_last_target_is_offered(desk: _Desk, answer: str) -> None:
    desk("churn.csv", "--target", "Churn", typed=["leave out gender", "yes"])
    desk.jobs.clear()
    desk.agent.picks = ("Charges", "what a customer pays")
    line = "how much a new customer will pay"
    script = desk(line, "churn.csv")
    assert (script.exit_code, script.door, desk.jobs) == (2, None, [])
    (command,) = [command for command in _commands(script) if "Churn" in command]
    assert command[-4:] == ["--drop", "customerID", "--drop", "gender"]
    ran = desk(line, "churn.csv", typed=[answer, "yes"])
    assert desk.jobs[0][:2] == ("pick", line)
    at = ran.lines.index("I would predict Charges: what a customer pays.")
    assert ran.lines[at + 1].endswith(" predicted Churn. For that one, type: predict Churn")
    # The columns that were left out for it go with it, and with no other.
    assert (ran.target, "gender" in ran.features) == (answer or "Charges", not answer)
    if not answer:
        assert "Another one? Type: predict Churn" in ran.blocks[0]


def test_a_sure_name_does_not_go_over_what_you_chose_before(desk: _Desk) -> None:
    _churn().assign(label=["a", "b"] * 200).to_csv("two.csv", index=False)
    desk("two.csv", "--target", "Churn", typed=["yes"])
    desk.agent.picks = None
    ran = desk("who is about to go", "two.csv", typed=["Churn", "yes"])
    assert "I would predict label: a column with that name is usually the answer." in ran.lines
    assert ran.target == "Churn"
    # The same column needs no question.
    desk("two.csv", "--target", "label", typed=["yes"])
    assert _ENTER.strip() not in desk("who is about to go", "two.csv", typed=["yes"]).output


def test_another_task_on_the_same_file_is_asked_about(desk: _Desk) -> None:
    frame = _tweets().rename(columns={"label": "irony"})
    frame.to_csv("tweets.csv", index=False)
    assert desk("tweets.csv", "--target", "irony", *_IRONY, typed=["yes"]).exit_code == 0
    desk.agent.picks = ("lang", "the language")
    task = ("--task", "say what tongue it is written in", *_IRONY[2:])
    assert desk("tweets.csv", *task, typed=["", "yes"]).target == "lang"


def test_what_was_left_out_for_one_target_stays_in_for_another(desk: _Desk) -> None:
    desk("churn.csv", "--target", "Churn", typed=["leave out gender", "yes"])
    ran = desk("churn.csv", "--target", "tenure", typed=["yes"])
    assert ran.features == ["gender", "Contract", "rooms", "Charges", "Churn"]


def test_the_last_target_does_not_come_back_where_it_is_dropped_now(desk: _Desk) -> None:
    desk("churn.csv", "--target", "gender", typed=["yes"])
    ran = desk("churn.csv", "--drop", "gender", typed=["", "yes"])
    assert (ran.target, "gender" in ran.features) == ("Churn", False)


# ─── a list of photos, a prompt run, a file of texts ─────────────────────────


def _family(ran: _Ran) -> str:
    assert ran.door is not None, ran.output
    return type(ran.door["target"]).__name__


def test_a_photo_list_with_a_column_too_many_becomes_a_photo_run_with_a_yes(desk: _Desk) -> None:
    _photo_list(desk.folder)
    ran = desk("pets.csv", "--target", "label", typed=["yes"])
    assert (_family(ran), ran.features) == ("DLModelTarget", ["image"])
    assert "Left out: camera, because a photo run learns from the photos alone." in ran.blocks[0]
    script = desk("pets.csv", "--target", "label")
    assert (_family(script), script.features) == ("ModelTarget", ["image", "camera"])
    (said,) = [line for line in script.lines if "--drop" in line]
    unseen = "The photos are not looked at, only the names of their files. For a photo run"
    assert said == f"{unseen} add: --drop camera"
    kept = desk("pets.csv", "--target", "label", typed=["keep camera", "yes"])
    assert _family(kept) == "ModelTarget"
    assert "photos are not looked at" not in kept.blocks[0]
    assert "The photos are not looked at, only the names of their files." in kept.blocks[1]
    flagged = desk("pets.csv", "--target", "label", "--drop", "camera")
    assert _family(flagged) == "DLModelTarget"
    assert "photos are not looked at" not in flagged.output


def test_without_torch_a_photo_list_is_a_table_and_says_so(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    monkeypatch.setattr(deps, "ensure_torch", lambda *, consent: "")
    _photo_list(desk.folder)
    flags = ("pets.csv", "--target", "label")
    unseen = "The photos are not looked at, only the names of their files. For a photo run"
    ran = desk(*flags, typed=["yes"])
    assert (_family(ran), ran.features) == ("ModelTarget", ["image", "camera"])
    assert ran.blocks[0].endswith(f"All 2 others are used. {unseen} start again with --install")
    script = desk(*flags)
    (said,) = [line for line in script.lines if "--drop" in line]
    assert said == f"{unseen} add: --install --drop camera"
    assert _family(desk(*flags, "--install", "--drop", "camera")) == "DLModelTarget"


def test_a_table_with_a_photo_in_it_stays_a_table(desk: _Desk) -> None:
    _photo_list(desk.folder)
    frame = pd.read_csv("pets.csv")
    draw = np.random.default_rng(0)
    frame.insert(0, "weight", draw.random(len(frame)))
    # One column of measurements is what a list of photos can have.
    frame.to_csv("pets.csv", index=False)
    assert _family(desk("pets.csv", "--target", "label", typed=["yes"])) == "DLModelTarget"
    frame.insert(0, "length", draw.random(len(frame)))
    frame.to_csv("pets.csv", index=False)
    ran = desk("pets.csv", "--target", "label", typed=["yes"])
    assert (_family(ran), len(ran.features)) == ("ModelTarget", 4)


@pytest.mark.parametrize(
    ("consent", "typed", "installs", "family"),
    [
        (True, ["no"], 0, None),
        (True, ["keep camera", "yes"], 0, "ModelTarget"),
        (True, ["yes", "yes"], 1, "DLModelTarget"),
        (False, ["yes"], 0, "ModelTarget"),
        (True, ["predict camera", "no"], 0, None),
        (True, ["keep camera", "leave out camera", "no"], 0, None),
        (True, ["predict camera", "undo", "yes", "yes"], 1, "DLModelTarget"),
    ],
    ids=["no", "a table then", "yes", "may not install", "another", "there and back", "undone"],
)
def test_torch_is_installed_for_a_proposed_photo_run_only_after_a_yes(
    desk: _Desk,
    monkeypatch: pytest.MonkeyPatch,
    consent: bool,
    typed: list[str],
    installs: int,
    family: str | None,
) -> None:
    done: list[bool] = []
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    monkeypatch.setattr(deps, "ensure_torch", lambda *, consent: done.append(consent) or "")
    _photo_list(desk.folder)
    flag = "--install" if consent else "--no-install"
    ran = desk("pets.csv", "--target", "label", flag, typed=typed)
    assert len(done) == installs
    assert (None if ran.door is None else _family(ran)) == family


def test_a_yes_to_the_install_is_given_once_and_for_these_columns(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[bool] = []
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    monkeypatch.setattr(deps, "ensure_torch", lambda *, consent: done.append(consent) or "")
    _photo_list(desk.folder)
    flags = ("pets.csv", "--target", "label", "--install")
    # All of this table was typed, and the photo run it becomes was not.
    ran = desk(*flags, "--drop", "none", typed=["leave out camera", "no"])
    assert (ran.door, done) == (None, [])
    monkeypatch.setattr(evals, "look_by_names", None)
    ran = desk(*flags, typed=["yes"])
    assert (_family(ran), done, len(ran.blocks)) == ("DLModelTarget", [True], 1)
    # The next run knows of that yes.
    assert _handed(ran)["record"]["dropped"] is not None


def test_a_prompt_run_settles_its_columns_first(desk: _Desk) -> None:
    _tweets().to_csv("tweets.csv", index=False)
    ran = desk("tweets.csv", *_IRONY, typed=["yes"])
    assert (ran.target, ran.features) == ("label", ["tweet", "lang"])
    assert ran.blocks == [
        "predicts label (ironic or not ironic), because a column with that name is usually the "
        "answer. Another one? Type: predict lang columns tweet and lang go to the model with every "
        "record. Left out: tweet_id, because it only numbers the rows. Wrong? Type: keep tweet_id"
    ]
    assert ran.output.index("the run predicts label") < ran.output.index("sample check")
    # The labels of a file can be its answers.
    label = [f"it is about {word}" for word in ("sun", "rain", "snow", "wind", "fog", "ice")]
    _tweets().assign(label=label * 50).to_csv("tweets.csv", index=False)
    (said,) = [x for x in desk("tweets.csv", *_IRONY, typed=["no"]).lines if "Ctrl-C" in x]
    assert "it is about" not in said


def test_a_prompt_run_says_that_its_kept_answers_are_asked_for_again(desk: _Desk) -> None:
    _tweets().to_csv("tweets.csv", index=False)
    note = "Answers kept from a run with other columns do not count here, so the model is asked"
    flags = ("tweets.csv", "--target", "label", *_IRONY)
    assert note not in desk(*flags, typed=["no"]).output
    (desk.folder / ".iterate").mkdir(exist_ok=True)
    (desk.folder / ".iterate" / "prompt-answers.db").touch()
    assert note in desk(*flags, typed=["no"]).output
    assert note not in desk(*flags, "--drop", "none", typed=["no"]).output


def test_kept_answers_are_compared_with_the_columns_on_the_screen(desk: _Desk) -> None:
    _tweets().to_csv("tweets.csv", index=False)
    flags = ("tweets.csv", "--target", "label", *_IRONY)
    assert desk(*flags, typed=["yes"]).exit_code == 0
    (desk.folder / ".iterate" / "prompt-answers.db").touch()
    ran = desk(*flags, typed=["leave out lang", "undo", "no"])
    note = "Answers kept from a run with other columns do not count here"
    assert [note in block for block in ran.blocks] == [False, True, False]


def test_a_column_your_prompt_fills_in_cannot_be_left_out(desk: _Desk) -> None:
    _tweets().to_csv("tweets.csv", index=False)
    Path("mine.yaml").write_text('system: Say it.\nuser_template: "{tweet_id}: {tweet}"\n')
    flags = ("tweets.csv", "--target", "label", *_IRONY, "--prompt-file", "mine.yaml")
    ran = desk(*flags, typed=["leave out tweet_id", "leave out lang", "yes"])
    assert "Left out" not in ran.blocks[0]
    assert "mine.yaml fills in {tweet_id} from the column 'tweet_id'" in ran.output
    assert ran.features == ["tweet_id", "tweet"]
    assert desk(*flags, "--drop", "tweet_id").exit_code == 2


def test_a_file_of_texts_alone_says_how_to_start_a_prompt_run(desk: _Desk) -> None:
    _tweets()[["tweet", "label"]].to_csv("texts.csv", index=False)
    said = "tweet holds long texts, and this run builds a model for tables. For a prompt"
    assert said in desk("texts.csv", "--target", "label", typed=["yes"]).blocks[0]
    script = desk("texts.csv", "--target", "label")
    assert sum(said in line for line in script.lines) == 1
    assert said not in desk("churn.csv", "--target", "Churn").output
    assert said not in desk("texts.csv", "--target", "label", *_IRONY).output


def test_a_wish_about_a_column_that_only_a_model_reads_gets_the_words_for_it(desk: _Desk) -> None:
    typed = ["I would rather not judge people by their gender", "please do not use gender", "yes"]
    ran = desk("churn.csv", "--target", "Churn", typed=typed)
    assert "To leave a column out of the run, type: leave out gender" in ran.output
    assert "gender" not in ran.features


def test_help_names_lines_about_the_columns_that_work_as_they_stand(desk: _Desk) -> None:
    flags = ("churn.csv", "--target", "Churn")
    ran = desk(*flags, typed=["help", "no"])
    (said,) = [line for line in ran.lines if line.startswith("Of the columns: ")]
    lines = said.removeprefix("Of the columns: ").rstrip(".").split(", ")
    assert lines == ["predict Charges", "leave out gender", "keep customerID"]
    for line in lines:
        assert "starting over" in desk(*flags, typed=[line, "no"]).output


# ─── a left-out column reaches nobody ────────────────────────────────────────


@pytest.mark.parametrize("lane", ["--code", "--spec"])
def test_no_model_and_no_file_of_the_run_holds_a_left_out_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    from tests.unit.test_cli_eval_builder import _Agent as _Playing
    from tests.unit.test_cli_run_evals import _terminal

    monkeypatch.setattr(factory, "harness_refusal", lambda *args, **kwargs: None)
    searched: list[str] = []
    monkeypatch.setattr(
        _Papers, "search", lambda self, query, *, limit=5: searched.append(query) or []
    )
    draw = np.random.default_rng(0)
    frame = _churn(1_200).rename(columns={"gender": "secret_kind", "Churn": "y"})
    frame["secret_kind"] = draw.choice(["Zebra", "Okapi"], len(frame))
    frame.to_csv(tmp_path / "d.csv", index=False)
    _terminal(monkeypatch)

    models = _Asked(*(["sklearn.svm.SVC"] if lane == "--spec" else [[_ALL_NO]]))
    agent = _Playing(_goes_by_the_kind)
    agent.cell = "print(train.secret_kind.value_counts())" if lane == "--code" else ""
    monkeypatch.setattr(eval_builder, "EvalBuilder", agent.hired)
    flags = ("--data", "d.csv", "--target", "y", lane, "--notebooks", "all")
    result = _through(tmp_path, monkeypatch, models, *flags)

    assert result.exit_code == 0, result.output
    # It looked at the column, wrote of it, and is not asked again.
    assert [job[0] for job in agent.jobs] == ["write"]
    assert "the kind decides" in result.output
    assert models.asked
    said = json.dumps(models.asked) + " ".join(searched)
    words = ("secret_kind", "Zebra", "Okapi", "customerID", str(frame["customerID"][0]))
    assert [word for word in words if word in said] == []
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    held = {path.name: path.read_text() for path in folder.rglob("*") if path.is_file()}
    assert "eval_builder.ipynb" not in held
    (name,) = [name for name in held if name.endswith(".ipynb")]
    cells = nbformat.reads(held.pop(name), as_version=4).cells
    loads = [cell.source for cell in cells if "secret_kind" in cell.source]
    # The notebook of --spec reads the user's own file again, and has to leave them out there.
    assert len(loads) == (1 if lane == "--spec" else 0)
    assert all("drop=['customerID', 'secret_kind']" in source for source in loads)
    assert [name for name, text in held.items() if any(word in text for word in words)] == []
    # The next run reads its evals there.
    with contextlib.closing(sqlite3.connect(tmp_path / ".iterate" / "memory.db")) as db:
        (kept,) = db.execute("SELECT evals_json FROM run_evals").fetchall()
    assert [word for word in words if word in kept[0]] == []


def _goes_by_the_kind(look: evals.Look, code: evals.Evals) -> evals.Evals:
    rule = 'secret_kind == "Zebra"'
    group = evals.Group(rule, "No", name="the Zebra ones", by="agent")
    notes = evals.Notes("gpt-6-luna", "sort by secret_kind", seen=(f"{rule}: 66 to 30",))
    of = {"mistake": "missed", "why": "the kind decides, says secret_kind"}
    return evals.by_agent(code, look, [group], notes, **of)  # type: ignore[arg-type]


_ALL_NO = "X_holdout.assign(p='No')['p'].to_csv('predictions.csv', index=False, header=False)"


def _through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, models: Any, *flags: str) -> Any:
    """A whole run at a terminal that has the column of kinds left out at the question."""
    from tests.unit import test_cli_run_evals as runs

    invoke = runs.runner.invoke

    def without_the_flag(app_: Any, argv: list[str], **how: Any) -> Any:
        at = argv.index("--drop")
        return invoke(app_, [*argv[:at], *argv[at + 2 :]], **how)

    monkeypatch.setattr(runs.runner, "invoke", without_the_flag)
    typed = "drop group 1\nleave out secret_kind\nyes\n"
    return _whole(tmp_path, monkeypatch, models, *flags, typed=typed)


def _visits_by_name() -> pd.DataFrame:
    """Visits with a name for each patient that stands nowhere else in what a run writes. The
    pulse decides the most, so that a try can win."""
    frame = _visits(0.3).rename(columns={"back": "y"})
    return frame.assign(patient_id="PATIENT-" + frame["patient_id"].astype(str))


_FITS = "LogisticRegression().fit(X_train[~VAL][['pulse']], y_train[~VAL])"
_LEARNS = [
    "VAL.sum()",
    "from sklearn.linear_model import LogisticRegression\nX_train['pulse'] *= 2",
    f"model = {_FITS}\nprint('val', model.score(X_train[VAL][['pulse']], y_train[VAL]))",
    "pd.Series(model.predict(X_holdout[['pulse']]))"
    ".to_csv('predictions.csv', index=False, header=False)",
]


@pytest.mark.parametrize("lane", ["--code", "--spec"])
@pytest.mark.parametrize("how", ["typed", "the flag"])
def test_a_whole_run_by_patients_names_none_and_its_notebook_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str, how: str
) -> None:
    from iterate.adapters.compute.kernel import LocalKernel

    monkeypatch.setattr(factory, "harness_refusal", lambda *args, **kwargs: None)
    frame = _visits_by_name()
    frame.to_csv(tmp_path / "d.csv", index=False)
    typed = "split by patient_id\nyes\n" if how == "typed" else None
    if typed:
        from tests.unit.test_cli_run_evals import _terminal

        _terminal(monkeypatch)
    models = _Asked("sklearn.linear_model.LogisticRegression" if lane == "--spec" else _LEARNS)
    monkeypatch.setattr(cli_module, "_eval_builder", lambda *args, **kwargs: None)
    flags = ("--data", "d.csv", lane, *(() if typed else ("--split-by", "patient_id")))
    result = _whole(tmp_path, monkeypatch, models, *flags, typed=typed)

    assert result.exit_code == 0, result.output
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    held = {path.name: path.read_text() for path in folder.rglob("*") if path.suffix != ".joblib"}
    best = json.loads(held["best.json"])
    assert (best["split_by"], best["score"] is not None) == ("patient_id", True)
    db = (tmp_path / ".iterate" / "memory.db").read_bytes()
    everything = [json.dumps(models.asked), result.output, str(db), *held.values()]
    assert not any("PATIENT-" in text for text in everything)
    # The Coder's session has the rows to validate on, and --spec has no session.
    asked = " ".join(text for _, text in models.asked)
    assert ("VAL" in asked) == (lane == "--code")
    assert "Rows that share patient_id belong together" in asked

    notebook = nbformat.reads(held["best.ipynb"], as_version=4)
    assert "**Split by patient_id:**" in notebook.cells[0].source
    cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    if lane == "--code":
        kernel = LocalKernel()
        kernel.start({p.name: p.read_bytes() for p in folder.iterdir() if p.suffix != ".ipynb"})
        try:
            for cell in cells:
                ran = kernel.run_cell(cell, timeout=60)
                assert ran.ok, ran.error
            assert kernel.read_output("predictions.csv") is not None
        finally:
            kernel.close()
        return
    # This one reads the user's own file again, which no cell of a run may.
    names: dict[str, Any] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in cells:
            exec(cell, names)
    train, holdout = ({*frame["patient_id"][names[x].index]} for x in ("X_train", "X_holdout"))
    assert (len(train), len(holdout), train & holdout) == (96, 24, set())


@pytest.mark.parametrize("lane", ["--code", "--spec"])
def test_what_a_run_leaves_says_the_column_and_whose_the_rows_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    """The notebook of a try that was thrown out does too."""
    monkeypatch.setattr(factory, "harness_refusal", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli_module, "_eval_builder", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli_module, "_thrown_out", lambda result, judge: result.history[:1])
    frame = _visits_by_name()
    each = frame.groupby("patient_id").cumcount().astype(str)
    frame["Image ID"] = frame.pop("patient_id") + "_" + each
    frame.to_csv(tmp_path / "d.csv", index=False)
    models = _Asked("sklearn.linear_model.LogisticRegression" if lane == "--spec" else _LEARNS)
    flags = ("--data", "d.csv", lane, "--split-by", "Image ID")
    result = _whole(tmp_path, monkeypatch, models, *flags)
    assert result.exit_code == 0, result.output
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    assert json.loads((folder / "best.json").read_text())["split_by"] == "Image ID"
    for name in ("best.ipynb", "thrown-out.ipynb"):
        node = nbformat.read(folder / name, as_version=4)
        assert "**Split by the start of Image ID:**" in node.cells[0].source
        if lane == "--spec":
            assert "split_by='Image ID'" in "".join(cell.source for cell in node.cells)


@pytest.mark.usefixtures("visits")
def test_the_notebooks_written_while_the_run_goes_say_the_split(desk: _Desk) -> None:
    door = desk(*_BACK, "--split-by", "patient_id").door
    assert door is not None
    scores = Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=100)
    result = ExperimentResult(experiment_id="r", metrics=scores)
    spec = {"model": "sklearn.linear_model.LogisticRegression", "params": {}}
    said = Candidate(description="a try", changes=spec, rationale="r")
    tried = Experiment(target="back", hypothesis="h", iteration=1, candidate=said, result=result)
    best = desk.folder / ".iterate" / "runs" / "r" / "best.ipynb"
    for hook, its in (("on_experiment", "experiment"), ("on_best_moved", "best")):
        more = {"is_best": True} if its == "experiment" else {}
        door[hook](**{its: tried}, baseline=result, run_id="r", **more)
        node = nbformat.read(best, as_version=4)
        assert "**Split by patient_id:**" in node.cells[0].source
        assert "split_by='patient_id'" in "".join(cell.source for cell in node.cells)
        best.unlink()


# ─── the line editor ─────────────────────────────────────────────────────────


def test_enter_alone_is_an_answer_only_where_it_may_be_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Keys:
        def isatty(self) -> bool:
            return True

    keys, lines = _Keys(), ["", "", "tenure"]
    monkeypatch.setattr(sys, "__stdin__", keys)
    monkeypatch.setattr(sys, "stdin", keys)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda question: lines.pop(0))
    assert cli_module._a_line("which", empty=True) == ""
    assert cli_module._a_line("which") == "tenure"


def test_the_help_names_the_line_the_file_and_the_flag() -> None:
    shown = CliRunner(env={"COLUMNS": "200"}).invoke(app, ["run", "--help"])
    assert shown.exit_code == 0
    assert "[WHAT TO PREDICT, FILE OR LINK]" in shown.output
    assert "--drop" in shown.output


def test_a_correction_leaves_the_choice_before_it_as_it_was() -> None:
    choice = columns.choose(columns.look(_churn()), "predict churn")
    new = cli_module._as_asked(choice, columns.Correction("tenure", ("gender",), "numbers"), "")
    assert (new.target, new.drop, new.labels_as, new.by) == (
        "tenure",
        ("gender",),
        "numbers",
        "you",
    )
    assert (choice.target, choice.by) == ("Churn", "line")
