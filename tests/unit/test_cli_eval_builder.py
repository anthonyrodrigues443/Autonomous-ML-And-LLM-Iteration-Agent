"""The Eval Builder inside `iterate run`: when it is asked, what its evals look like at the
pause, what a typed line has it do, and that a run goes on without it. The agent plays from a
script here; its own work has its tests in test_eval_builder."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import re
import select
import sqlite3
import sys
from typing import TYPE_CHECKING, Any, ClassVar

import nbformat
import pytest
import typer

from iterate import cli as cli_module
from iterate.core import eval_builder, eval_cells, evals, interactive, operating
from iterate.core.eval_words import Reading
from iterate.schemas.llm import ChatResponse, Message, ToolCall, ToolSpec
from tests.unit import test_cli_run_evals_end as end
from tests.unit.evals_fixtures import frame, leavers, sides
from tests.unit.test_cli_run import _Models, _submits
from tests.unit.test_cli_run_evals import _everything, _Roles, _terminal, _yes_and_no
from tests.unit.test_cli_run_evals import _run as _whole
from tests.unit.test_evals_pause import _heads, _pause, _run, _three, db

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

__all__ = ["db"]

pytestmark = [pytest.mark.unit, pytest.mark.eval_builder]

_BY = "by the Eval Builder (gpt-6-luna) in 9 s, 2 calls, $0.002"
_ASKED = (
    "asking the Eval Builder (gpt-6-luna) how every try should be judged. This can take 3 minutes."
)
_WEIGHS = "the Eval Builder (gpt-6-luna) weighs that"
_READS = "the Eval Builder (gpt-6-luna) reads that"
_USE = "I use it to visit everyone it marks"


class _Client:
    """A model that costs a tenth of a cent a call."""

    model = "gpt-6-luna"

    def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        usage = {"prompt_tokens": 10_000, "completion_tokens": 0, "total_tokens": 10_000}
        return ChatResponse(model=self.model, content="", usage=usage)


class _Agent:
    """The Eval Builder, with what each of its jobs gives back, or raises, in this order. A
    job makes two calls and takes nine seconds."""

    def __init__(self, *plays: Any) -> None:
        self.plays = [*plays]
        self.jobs: list[tuple[Any, ...]] = []
        # What it runs in its own Python before it writes its evals.
        self.cell = ""
        # The calls of each job that got an answer, and how many more got none.
        self.steps: tuple[str, ...] = ("looked at Contract", "picked 4 groups")
        self.lost = 0
        price = operating.HarnessPrice.priced(0.1, 0.4, source="x", read_on="2026-12-27")
        harness = operating.Harness("openai", "openai", "gpt-6-luna", price)
        self.tally = operating.OperatingTally(harness)
        client = operating.RoleClient(_Client(), operating.EVAL_BUILDER, self.tally)
        self.builder = cli_module._Builder(client, self.tally, None)

    def hired(self, client: Any, *, python: Any = None, say: Any = None) -> _Hired:
        return _Hired(self, client, python, say or (lambda line: None))


class _Hired:
    def __init__(self, agent: _Agent, client: Any, python: Any, say: Callable[[str], None]) -> None:
        self._agent, self._client, self._python, self._say = agent, client, python, say
        self.calls, self.seconds = 0, 0.0

    def _job(self, *job: Any) -> Any:
        self._agent.jobs.append(job)
        for line in self._agent.steps:
            self._client.chat([], tools=[_LOOKS_AT])
            self.calls, self.seconds = self.calls + 1, self.seconds + 4.5
            self._say(line)
        self.calls += self._agent.lost
        play = self._agent.plays.pop(0)
        if isinstance(play, BaseException):
            raise play
        return play

    def write(self, seen: evals.Look, code: evals.Evals, told: Any = None) -> evals.Evals:
        if self._agent.cell:
            self._python.run(self._agent.cell, 20.0)
        play = self._job("write", told)
        return play(seen, code) if callable(play) else play

    def decide(self, now: evals.Evals, seen: evals.Look, use: str = "") -> evals.Evals:
        play = self._job("decide", use)
        return play(now, seen) if callable(play) else play

    def read(self, typed: str, now: evals.Evals, seen: evals.Look) -> Reading:
        play = self._job("read", typed)
        return play(now, seen) if callable(play) else play

    def look_again(
        self, question: str, now: evals.Evals, seen: evals.Look, *, before: Sequence[str]
    ) -> str:
        answer = str(self._job("look again", question, *before))
        self.tested = (*answer.replace("- ", "").splitlines(), f"asked {question}: too few rows")
        return answer


@pytest.fixture
def hire(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _Agent]:
    """An Eval Builder that plays these answers."""

    def hired(*plays: Any) -> _Agent:
        agent = _Agent(*plays)
        monkeypatch.setattr(eval_builder, "EvalBuilder", agent.hired)
        return agent

    return hired


def _writes(seen: evals.Look, code: evals.Evals) -> evals.Evals:
    """Evals of its own: a miss is worse, and the groups code found in another order."""
    means = tuple(evals.Meaning(x, f"people who {x}") for x in seen.labels)
    notes = evals.Notes("gpt-6-luna", "call them", "agent", means, ("tenure over 10: 66 to 30",))
    groups = [dataclasses.replace(group, by="agent") for group in reversed(code.groups)]
    groups.sort(key=lambda group: seen.labels.index(group.label))
    if seen.pair is None:
        return evals.by_agent(code, seen, groups, notes)
    return evals.by_agent(
        code, seen, groups, notes, mistake="missed", why="a customer who goes is gone"
    )


def _visits(now: evals.Evals, seen: evals.Look) -> evals.Evals:
    """A false alarm is worse, for what the user said they use it for."""
    told = evals.with_mistake(now, seen, "false alarm", "you drive there for nothing", "agent")
    notes = dataclasses.replace(now.notes or evals.Notes(), use=_USE, use_by="you")
    return dataclasses.replace(told, notes=notes)


def _alarms(now: evals.Evals, seen: evals.Look) -> evals.Evals:
    return evals.with_mistake(now, seen, "false alarm", "nobody comes back for that", "agent")


def _reads(line: str, said: str = "") -> Callable[[evals.Evals, evals.Look], Reading]:
    def read(now: evals.Evals, seen: evals.Look) -> Reading:
        new = evals.read_line(line, now, seen)
        assert isinstance(new, evals.Evals)
        return Reading(new, said)

    return read


def _lines(output: str) -> list[str]:
    """What the screen says, without the evals themselves and with each answer on a line of
    its own."""
    question = "yes to start, no to stop, or type a change (--yes skips this): "
    said, shown = [], False
    for line in output.splitlines():
        shown = line.startswith("How every try") or (shown and not line.startswith("yes to start"))
        if line.strip() and not shown:
            said.append(line.removeprefix(question).strip())
    return said


# ─── its evals, or code's ────────────────────────────────────────────────────


def test_its_evals_are_the_first_screen(hire: Callable[..., _Agent]) -> None:
    agent = hire(_writes)
    paused = _pause(leavers(), "yes", builder=agent.builder)

    assert paused.judge is not None
    assert paused.judge.evals == _writes(leavers(), evals.by_code(leavers()))
    assert _heads(paused.output) == [_BY]
    rows = "looking at your 5,634 training rows to work out how every try will be judged"
    assert _lines(paused.output) == [rows, _ASKED, "looked at Contract", "picked 4 groups", "yes"]
    assert "I read Churn = 1 as: people who 1; 0 as: people who 0." in paused.output
    assert "a customer who goes is gone" in paused.output
    assert agent.jobs == [("write", None)]


def test_where_nobody_is_asked_its_screen_names_nothing_to_type(
    hire: Callable[..., _Agent],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = leavers()
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(evals, "look_at", lambda *_: seen)
    how = {"metric": None, "average": None, "yes": True, "memory": None}
    cli_module._settle_evals(seen.dataset, **how, builder=hire(_writes).builder)
    shown = capsys.readouterr().out
    assert "a customer who goes is gone" in shown
    assert "ype: " not in shown


@pytest.mark.parametrize(
    ("fails", "why"),
    [
        (eval_builder.Stopped("Ollama did not answer in 90 s"), "Ollama did not answer in 90 s"),
        (KeyError("rule"), "KeyError: 'rule'"),
        # Evals whose screen cannot be drawn.
        (lambda seen, code: dataclasses.replace(code, bars=(None,)), None),
    ],
    ids=["stopped", "a bug", "no screen"],
)
def test_where_it_fails_code_s_evals_stand_and_the_run_goes_on(
    hire: Callable[..., _Agent], fails: Any, why: str | None
) -> None:
    agent = hire(fails)
    paused = _pause(leavers(), "yes", builder=agent.builder)

    assert paused.judge is not None
    assert paused.judge.evals == evals.by_code(leavers())
    (head,) = _heads(paused.output)
    assert re.fullmatch(r"worked out by code in \d+ s from 5,634 training rows", head)
    said = r"the Eval Builder stopped after 9 s, 2 calls, \$0\.\d+ \((.+)\): these evals are code's"
    (told,) = (found[1] for line in _lines(paused.output) if (found := re.fullmatch(said, line)))
    assert told == why or why is None


@pytest.mark.parametrize("stops", [False, True])
def test_its_python_is_closed_when_it_is_done(
    hire: Callable[..., _Agent], monkeypatch: pytest.MonkeyPatch, stops: bool
) -> None:
    closed: list[Any] = []

    class _Cells:
        def __init__(self, seen: evals.Look, kernel: Any) -> None:
            self.kernel = kernel

        def close(self) -> None:
            closed.append(self.kernel)

    monkeypatch.setattr(eval_cells, "Cells", _Cells)
    agent = hire(eval_builder.Stopped("it took over 3 minutes") if stops else _writes)
    agent.builder._kernel = lambda: None
    _pause(leavers(), "yes", builder=agent.builder)
    assert closed == [agent.builder._kernel]
    assert (agent.builder.cells is None) is stops


def test_ctrl_c_while_it_works_starts_nothing_and_says_what_it_cost(
    hire: Callable[..., _Agent],
) -> None:
    agent = hire(KeyboardInterrupt())
    paused = _pause(leavers(), "yes", builder=agent.builder)
    assert (paused.judge, _heads(paused.output)) == (None, [])
    assert paused.exit_code == 130


@pytest.mark.parametrize(
    ("typed", "lost", "line"),
    [
        ((), 0, "no run started. The Eval Builder made 2 calls, $0.002"),
        ((_USE,), 0, "no run started. The Eval Builder made 4 calls, $0.004"),
        # A provider can charge for a call that was cut off, and does not say how much.
        (
            (),
            1,
            "no run started. The Eval Builder made 3 calls, 1 of them with no answer,"
            " at least $0.002",
        ),
        (
            (_USE,),
            1,
            "no run started. The Eval Builder made 6 calls, 2 of them with no answer,"
            " at least $0.004",
        ),
    ],
)
def test_a_no_says_what_its_calls_came_to(
    hire: Callable[..., _Agent],
    capsys: pytest.CaptureFixture[str],
    typed: tuple[str, ...],
    lost: int,
    line: str,
) -> None:
    agent = hire(_writes, _visits)
    agent.lost = lost
    assert _pause(leavers(), *typed, "no", builder=agent.builder).exit_code == 1
    agent.builder.no_run()
    assert " ".join(capsys.readouterr().out.split()) == line


def test_a_call_that_was_cut_off_is_counted_too(
    hire: Callable[..., _Agent], capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-C while its first answer is on the way. A provider may charge for that call."""
    agent = hire(KeyboardInterrupt())
    agent.steps, agent.lost = (), 1
    assert _pause(leavers(), "yes", builder=agent.builder).exit_code == 130
    agent.builder.no_run()
    line = "no run started. The Eval Builder made 1 call, with no answer"
    assert capsys.readouterr().out == f"{line}\n"


def test_a_no_says_of_no_call_where_it_was_not_asked(
    hire: Callable[..., _Agent], capsys: pytest.CaptureFixture[str]
) -> None:
    hire().builder.no_run()
    assert capsys.readouterr().out == "no run started\n"


def _free_text() -> evals.Look:
    said = [f"answer {n}" for n in range(300)]
    return evals.look_at(sides(said[:200], said[190:]))


@pytest.mark.parametrize("seen", [_free_text, _three], ids=["free text", "no answers of the base"])
def test_nobody_is_asked_where_there_is_nothing_to_go_by(
    hire: Callable[..., _Agent], seen: Callable[[], evals.Look]
) -> None:
    agent = hire()
    typed = ("I keep an eye on the old ones", "start over", "yes")
    paused = _pause(seen(), *typed, builder=agent.builder)
    assert paused.judge is not None
    assert (agent.jobs, agent.builder.reader(paused.judge)) == ([], None)
    assert not any("Eval Builder" in line for line in _lines(paused.output))


# ─── what a typed line has it do ─────────────────────────────────────────────


def test_what_the_answers_are_used_for_is_weighed(hire: Callable[..., _Agent]) -> None:
    agent = hire(_writes, _visits)
    paused = _pause(leavers(), _USE, "yes", builder=agent.builder)

    assert agent.jobs == [("write", None), ("decide", _USE)]
    assert _lines(paused.output)[4:] == [
        _USE,
        _WEIGHS,
        "I read that as: main is precision of Churn = 1. The worse mistake is then to say 1 where"
        " Churn = 0: you drive there for nothing.   (undo takes it back)",
        "yes",
    ]
    assert _heads(paused.output) == [_BY, f"{_BY}, with your changes"]
    assert f"You said: {_USE}." in paused.output
    assert paused.judge is not None
    assert paused.judge.evals.main == "precision of 1"


def test_a_use_that_changes_nothing_says_so(hire: Callable[..., _Agent]) -> None:
    def still(now: evals.Evals, seen: evals.Look) -> evals.Evals:
        return evals.with_mistake(now, seen, "missed", "you never call the ones it misses", "agent")

    paused = _pause(leavers(), _USE, "yes", builder=hire(_writes, still).builder)
    assert (
        "I read that as: the worse mistake is still to say 0 where Churn = 1: you never call the"
        " ones it misses.   (undo takes it back)"
    ) in _lines(paused.output)


def test_a_use_beats_a_typed_metric(hire: Callable[..., _Agent]) -> None:
    """The user's newer word: `--metric` holds the score against the agent, not against them."""
    agent = hire(_writes, _visits)
    paused = _pause(leavers(), _USE, "yes", metric="accuracy", builder=agent.builder)
    assert paused.judge is not None
    assert paused.judge.evals.main == "precision of 1"


@pytest.mark.parametrize("fails", [True, False], ids=["it stopped", "there is none"])
def test_a_use_nobody_can_weigh_names_three_lines_that_work(
    hire: Callable[..., _Agent], fails: bool
) -> None:
    agent = hire(_writes, eval_builder.Stopped("it took over 3 minutes"))
    builder = agent.builder if fails else None
    paused = _pause(leavers(), _USE, "yes", builder=builder)

    why = "The Eval Builder stopped (it took over 3 minutes)."
    line = next(x for x in _lines(paused.output) if "Type one of these: " in x)
    told, ways = line.split(" Type one of these: ")
    assert told == (why if fails else "No model can weigh that here.")
    assert paused.judge is not None
    now = paused.judge.evals
    picked = [evals.read_line(way, now, leavers()) for way in ways.split(", ")]
    mains = [getattr(new, "main", new) for new in picked]
    assert mains == ["f1 of 1", "precision of 1", "f1_macro"]
    assert len(_heads(paused.output)) == 1


def test_what_a_label_means_has_the_worse_mistake_weighed_again(
    hire: Callable[..., _Agent],
) -> None:
    agent = hire(_writes, _alarms)
    paused = _pause(leavers(), "Churn = 1 means left this month", "yes", builder=agent.builder)

    assert agent.jobs[1:] == [("decide", "")]
    assert (
        "I read that as: Churn = 1 means left this month. Main is precision of Churn = 1. The worse"
        " mistake is then to say 1 where Churn = 0: nobody comes back for that.   (undo takes it"
        " back)"
    ) in _lines(paused.output)
    assert paused.judge is not None
    assert paused.judge.evals.main == "precision of 1"
    assert paused.output.count("You said Churn = 1 means: left this month.") == 1


@pytest.mark.parametrize("line", ["main is recall of 1", "the other mistake is worse"])
def test_a_meaning_moves_no_main_score_the_user_picked(
    hire: Callable[..., _Agent], line: str
) -> None:
    agent = hire(_writes)
    typed = (line, "1 means left this month", "yes")
    paused = _pause(leavers(), *typed, builder=agent.builder)
    assert [job for job, _ in agent.jobs] == ["write"]
    assert paused.judge is not None
    assert paused.judge.evals.main in ("recall of 1", "precision of 1")


def test_a_meaning_stands_where_the_weighing_fails(hire: Callable[..., _Agent]) -> None:
    agent = hire(_writes, RuntimeError("no route to host"))
    paused = _pause(leavers(), "1 means left this month", "yes", builder=agent.builder)

    said = "The Eval Builder stopped (RuntimeError: no route to host). The main score stays."
    assert said in _lines(paused.output)
    assert "You said Churn = 1 means: left this month." in paused.output
    assert paused.judge is not None
    assert paused.judge.evals.main == "f1 of 1"


def test_own_words_change_the_evals_at_once(hire: Callable[..., _Agent]) -> None:
    told = "Those are the ones on a monthly plan."
    agent = hire(_writes, _reads("group 4 must not get worse", told))
    typed = "the monthly people should never do worse"
    paused = _pause(leavers(), typed, "yes", builder=agent.builder)

    assert agent.jobs[1:] == [("read", typed)]
    assert _lines(paused.output)[4:] == [
        typed,
        _READS,
        "I read that as: group 4 must not get worse.   (undo takes it back)",
        told,
        "yes",
    ]
    assert paused.judge is not None
    (bar,) = (bar for bar in paused.judge.evals.bars if bar.by == "you")
    assert bar.on == paused.judge.evals.groups[3].on


def test_an_answer_to_a_question_changes_nothing(hire: Callable[..., _Agent]) -> None:
    agent = hire(_writes, Reading(said="Group 1 holds 583 rows."))
    paused = _pause(leavers(), "how big is group 1?", "yes", builder=agent.builder)
    assert _lines(paused.output)[-2:] == ["Group 1 holds 583 rows.", "yes"]
    assert len(_heads(paused.output)) == 1


def test_words_on_the_mistakes_that_change_nothing_get_the_lines_that_would(
    hire: Callable[..., _Agent],
) -> None:
    agent = hire(_writes, Reading(said="Both cost you.", on_a_mistake=True))
    paused = _pause(leavers(), "we get paid per right answer", "yes", builder=agent.builder)
    assert _lines(paused.output)[-2:] == [
        "Both cost you. I could not tell which mistake that calls worse. Type one of these: to say"
        " 0 where Churn = 1 is worse, to say 1 where Churn = 0 is worse, both are as bad",
        "yes",
    ]


@pytest.mark.parametrize(
    ("play", "why"),
    [
        (
            Reading(said="You named group 3, and I read group 4.", read=False),
            "You named group 3, and I read group 4. ",
        ),
        (
            eval_builder.Stopped("Ollama did not answer in 90 s"),
            "The Eval Builder stopped (Ollama did not answer in 90 s). ",
        ),
        (ZeroDivisionError("a bug"), "The Eval Builder stopped (ZeroDivisionError: a bug). "),
    ],
    ids=["another group", "stopped", "a bug"],
)
def test_own_words_nobody_could_read_say_why_and_what_works(
    hire: Callable[..., _Agent], play: Any, why: str
) -> None:
    agent = hire(_writes, play)
    paused = _pause(leavers(), "do the thing with group 3", "yes", builder=agent.builder)
    line = next(x for x in _lines(paused.output) if x.startswith("I could not read that. "))
    assert line.startswith(f"I could not read that. {why}I can read: yes, no, group ")
    assert paused.judge is not None
    assert paused.judge.evals == _writes(leavers(), evals.by_code(leavers()))


# ─── undo, a start over, and the next run ────────────────────────────────────


def test_a_start_over_brings_its_first_evals_back_unasked(hire: Callable[..., _Agent]) -> None:
    agent = hire(_writes, _visits)
    typed = (_USE, "drop group 1", "start over", "undo", "undo", "undo", "undo", "yes")
    paused = _pause(leavers(), *typed, builder=agent.builder)

    mine = f"{_BY}, with your changes"
    assert _heads(paused.output) == [_BY, mine, mine, _BY, mine, mine, _BY]
    # A line code reads is not read back.
    assert paused.output.count("I read that as: ") == 1
    assert _lines(paused.output)[-2:] == ["There is nothing to undo.", "yes"]
    assert [job for job, _ in agent.jobs] == ["write", "decide"]
    assert paused.judge is not None
    assert paused.judge.evals == _writes(leavers(), evals.by_code(leavers()))


@pytest.mark.parametrize("again", [True, False], ids=["it answers", "it fails again"])
def test_a_start_over_after_a_failure_asks_it_again(
    hire: Callable[..., _Agent], monkeypatch: pytest.MonkeyPatch, again: bool
) -> None:
    fails = eval_builder.Stopped("Ollama did not answer in 150 s")
    agent = hire(fails, _writes if again else fails)
    # The jobs done when what was typed ahead was dropped.
    dropped: list[int] = []
    forgets = lambda *_: dropped.append(len(agent.jobs)) or []  # noqa: E731
    monkeypatch.setattr(cli_module, "_forget_typed_ahead", forgets)
    paused = _pause(leavers(), "drop group 1", "start over", "yes", builder=agent.builder)

    assert agent.jobs == [("write", None)] * 2
    assert dropped == [1, 2]
    assert paused.judge is not None
    code = evals.by_code(leavers())
    assert paused.judge.evals == (_writes(leavers(), code) if again else code)
    assert (_heads(paused.output)[-1] == _BY) is again


def test_the_next_run_brings_them_back_without_asking(
    hire: Callable[..., _Agent], db: Path
) -> None:
    first = hire(_writes, _visits)
    kept = _run(db, leavers(), _USE, "drop group 1", builder=first.builder)

    agent = hire(_writes)
    typed = ("start over", "undo", "drop group 1", "undo", "yes")
    paused = _pause(leavers(), *typed, db=db, builder=agent.builder)
    mine, run_of = " with your changes", r", as in your run of \w+ \d+"
    back = rf"by the Eval Builder \(gpt-6-luna\){mine}{run_of}"
    heads = _heads(paused.output)
    assert [bool(re.fullmatch(back, head)) for head in heads] == [True, False, True, False, True]
    assert heads[1] == _BY
    # A change of today is no change of that run's.
    assert re.fullmatch(rf"by the Eval Builder \(gpt-6-luna\){run_of},{mine}", heads[3])
    assert agent.jobs == [("write", None)]
    assert paused.judge is not None
    assert paused.judge.evals == kept.evals


def test_a_run_with_nothing_typed_comes_back_as_its_own(
    hire: Callable[..., _Agent], db: Path
) -> None:
    kept = _run(db, leavers(), builder=hire(_writes).builder)
    paused = _pause(leavers(), "yes", db=db, builder=hire().builder)
    (head,) = _heads(paused.output)
    assert re.fullmatch(r"by the Eval Builder \(gpt-6-luna\), as in your run of \w+ \d+", head)
    assert paused.judge is not None
    assert paused.judge.evals == kept.evals


def test_evals_of_its_own_stay_its_own_beside_a_smaller_holdout(
    hire: Callable[..., _Agent], db: Path
) -> None:
    """Some of its groups have too few rows there to be scored."""
    kept = _run(db, leavers(), builder=hire(_writes).builder)
    paused = _pause(leavers(held=300), "yes", db=db, builder=hire().builder)
    assert paused.judge is not None
    assert 0 < len(paused.judge.evals.groups) < len(kept.evals.groups)
    (head,) = _heads(paused.output)
    assert re.fullmatch(r"by the Eval Builder \(gpt-6-luna\), as in your run of \w+ \d+", head)


def test_what_was_typed_on_code_s_evals_is_laid_over_its_own(
    hire: Callable[..., _Agent], db: Path
) -> None:
    """The last run had no agent. What the user said a label means is told to this one."""
    typed = ("1 means left this month", "Churn = 0 must not get worse")
    _run(db, leavers(), *typed)

    agent = hire(_writes)
    typed = ("start over", "undo", "drop group 1", "undo", "yes")
    paused = _pause(leavers(), *typed, db=db, builder=agent.builder)
    mine = re.escape(_BY) + r", with your changes of \w+ \d+"
    heads = _heads(paused.output)
    assert re.fullmatch(mine, heads[0])
    assert heads == [heads[0], _BY, heads[0], f"{_BY}, with your changes", heads[0]]
    ((job, told),) = agent.jobs
    assert job == "write"
    assert told.means == (evals.Meaning("1", "left this month", "you"),)
    assert paused.judge is not None
    assert ("", "0") in {bar.on for bar in paused.judge.evals.bars}


# ─── keys pressed too early ──────────────────────────────────────────────────


def test_a_yes_typed_before_its_answer_starts_nothing(
    hire: Callable[..., _Agent], monkeypatch: pytest.MonkeyPatch
) -> None:
    """What was typed ahead is dropped before the first question, after each of its jobs and
    after a line that changed nothing, never behind a change that code made: pasted lines come
    in one after the other."""
    dropped: list[int] = []
    asked: list[str] = []
    prompt = typer.prompt

    def asks(*args: Any, **kwargs: Any) -> str:
        said = str(prompt(*args, **kwargs))
        asked.append(said)
        return said

    monkeypatch.setattr(typer, "prompt", asks)
    forgets = lambda *_: dropped.append(len(asked)) or []  # noqa: E731
    monkeypatch.setattr(cli_module, "_forget_typed_ahead", forgets)
    agent = hire(_writes, _visits, Reading(said="No."), _alarms)
    typed = (_USE, "drop group 1", "is that so?", "undo", "1 means left", "watch tenure over 60")
    _pause(leavers(), *typed, "group 9 must not get worse", "yes", builder=agent.builder)
    assert len(asked) == 8
    assert [*dict.fromkeys(dropped)] == [0, 1, 3, 5, 7]


def test_the_lines_typed_too_early_are_gone_and_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pty = pytest.importorskip("pty")
    ours, theirs = pty.openpty()
    with os.fdopen(ours, "wb", 0) as keys, os.fdopen(theirs) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        keys.write(b"group 1 must not get worse\n\n\x1b[A yes\nexport KAGGLE_API_TOKEN=KGAT_right0\nhalf a li")
        assert select.select([stdin], [], [], 5)[0]
        cli_module._forget_typed_ahead()
        assert not select.select([stdin], [], [], 0)[0]
        keys.write(b"ne\n")
        assert stdin.readline() == "ne\n"
    assert capsys.readouterr().out.splitlines() == [
        "Typed too early, so it does not count: group 1 must not get worse",
        "Typed too early, so it does not count: [A yes",
        "Typed too early, so it does not count",
    ]


def test_a_line_that_counts_all_the_same_is_given_back(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pty = pytest.importorskip("pty")
    ours, theirs = pty.openpty()
    with os.fdopen(ours, "wb", 0) as keys, os.fdopen(theirs) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        keys.write(b"1 means asleep\nyes\n2 means he can die\n")
        assert select.select([stdin], [], [], 5)[0]
        kept = cli_module._forget_typed_ahead(lambda line: " means " in line)
    assert kept == ["1 means asleep", "2 means he can die"]
    assert capsys.readouterr().out.splitlines() == ["Typed too early, so it does not count: yes"]


def test_where_nothing_can_be_dropped_nothing_happens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no termios, and what waits in a pipe was not typed."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("yes\n"))
    cli_module._forget_typed_ahead()
    assert sys.stdin.read() == "yes\n"

    out, into = os.pipe()
    with os.fdopen(into, "wb", 0) as pipe, os.fdopen(out) as stdin:
        pipe.write(b"yes\n")
        monkeypatch.setattr(sys, "stdin", stdin)
        cli_module._forget_typed_ahead()
        assert stdin.readline() == "yes\n"


# ─── whole runs ──────────────────────────────────────────────────────────────

_LOOKS_AT = ToolSpec(name="look_at_column", description="d", parameters={"type": "object"})


class _Asked(_Roles):
    """The models of a run, one of which the Eval Builder asks too."""

    _SAYS: ClassVar[dict[str, dict[str, Any]]] = {**_Roles._SAYS, "look_at_column": {}}


def _the_run(tmp_path: Path) -> Path:
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    return folder


def test_a_run_keeps_what_it_ran_and_what_it_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hire: Callable[..., _Agent]
) -> None:
    hire(_writes).cell = "print(train.shape)"
    files = _yes_and_no(tmp_path)
    result = _whole(tmp_path, monkeypatch, _Asked([_submits("said")]), *files)

    assert result.exit_code == 0, result.output
    # Said once, before the first of them runs.
    assert result.output.count("cells are ") == 1
    folder = _the_run(tmp_path)
    notebook = nbformat.read(folder / "eval_builder.ipynb", as_version=4)
    ran = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert ran[-1].source == "print(train.shape)"
    assert ran[-1].outputs[0].text == "(400, 8)\n"
    assert "eval_builder.ipynb" in result.output
    kept = json.loads((folder / "evals.json").read_text())
    assert (kept["by"], kept["eval_builder"]["model"]) == ("agent", "gpt-6-luna")
    with contextlib.closing(sqlite3.connect(tmp_path / ".iterate" / "memory.db")) as db_:
        rows = [*db_.execute("SELECT iteration, role, calls FROM operating_usage")]
    # Before the first try, like the other work of the start.
    assert (0, "eval builder", 2) in rows


def test_a_typed_stop_keeps_its_notebook_too(tmp_path: Path, hire: Callable[..., _Agent]) -> None:
    hire(_writes).cell = "print(train.shape)"
    ran = end._play(tmp_path / "run", "same", "same", person=_Turns("stop"), models=_SortsAChange)
    assert ran.exit_code == 0, ran.output
    assert "print(train.shape)" in ran.files["eval_builder.ipynb"]


def test_a_run_that_keeps_no_notebook_keeps_none_of_its(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hire: Callable[..., _Agent]
) -> None:
    hire(_writes).cell = "print(train.shape)"
    files = _yes_and_no(tmp_path)
    models = _Asked([_submits("said")])
    result = _whole(tmp_path, monkeypatch, models, *files, "--notebooks", "none")

    assert result.exit_code == 0, result.output
    assert not [*_the_run(tmp_path).glob("*.ipynb")]
    assert "eval_builder.ipynb" not in result.output


def test_where_code_s_evals_stand_its_notebook_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hire: Callable[..., _Agent]
) -> None:
    hire(eval_builder.Stopped("it took over 3 minutes")).cell = "print(train.shape)"
    files = _yes_and_no(tmp_path)
    result = _whole(tmp_path, monkeypatch, _Asked([_submits("said")]), *files)

    assert result.exit_code == 0, result.output
    assert "eval_builder.ipynb" not in result.output
    assert json.loads((_the_run(tmp_path) / "evals.json").read_text())["by"] == "code"


@pytest.mark.parametrize(("flags", "asked"), [((), 0), (("--fresh",), 1)])
def test_a_run_that_starts_afresh_asks_it_anew(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hire: Callable[..., _Agent],
    flags: tuple[str, ...],
    asked: int,
) -> None:
    files = _yes_and_no(tmp_path)
    hire(_writes)
    assert _whole(tmp_path, monkeypatch, _Asked([_submits("said")]), *files).exit_code == 0

    agent = hire(_writes)
    again = _whole(tmp_path, monkeypatch, _Asked([_submits("said")]), *files, *flags)
    assert again.exit_code == 0, again.output
    assert len(agent.jobs) == asked
    assert ("as in your run of" in again.output) == (not asked)


def test_a_no_leaves_nothing_behind_but_what_it_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hire: Callable[..., _Agent]
) -> None:
    hire(_writes).cell = "print(train.shape)"
    _terminal(monkeypatch)
    files = _yes_and_no(tmp_path)
    before = _everything(tmp_path)
    models = _Asked([_submits("said")])
    result = _whole(tmp_path, monkeypatch, models, *files, typed="no\n")

    assert result.exit_code == 1
    assert result.output.splitlines()[-1] == (
        "no run started. The Eval Builder made 2 calls, no API fees"
    )
    left = {name for name in _everything(tmp_path) if not name.startswith("kernel-")}
    assert left == {*before}


# ─── who asks it, and what its Python may open ───────────────────────────────


@pytest.fixture
def asked_for(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """What each call for an Eval Builder said its Python may not open."""
    found: list[Any] = []

    def none(client: Any, tally: Any, *, protected: Any) -> None:
        found.append(protected)

    monkeypatch.setattr(cli_module, "_eval_builder", none)
    return found


def test_its_python_may_not_open_the_files_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked_for: list[Any]
) -> None:
    files = _yes_and_no(tmp_path)
    result = _whole(tmp_path, monkeypatch, _Asked([_submits("said")]), *files)

    assert result.exit_code == 0, result.output
    (protected,) = asked_for
    kept = tmp_path / ".iterate"
    assert {kept, kept / "memory.db", tmp_path / "held.csv", tmp_path / "train.csv"} <= {*protected}


def test_a_run_without_code_gives_it_no_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked_for: list[Any]
) -> None:
    frame(400).to_csv(tmp_path / "all.csv", index=False)
    models = _Asked("sklearn.linear_model.LogisticRegression")
    result = _whole(tmp_path, monkeypatch, models, "--data", "all.csv", "--spec")
    assert result.exit_code == 0, result.output
    assert asked_for == [None]


def test_a_run_in_the_cloud_gives_it_no_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked_for: list[Any]
) -> None:
    """Its cells would run on this machine."""
    _terminal(monkeypatch)
    monkeypatch.setenv("E2B_API_KEY", "a-key-of-a-test")
    models, files = _Asked([_submits("said")]), _yes_and_no(tmp_path)
    result = _whole(tmp_path, monkeypatch, models, *files, "--compute", "e2b", typed="no\n")
    assert result.exit_code == 1, result.output
    assert asked_for == [None]


def test_its_python_is_confined(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from iterate.adapters.compute import kernel

    made: list[Any] = []
    monkeypatch.setattr(kernel, "LocalKernel", lambda **given: made.append(given))
    tally = _Agent().tally
    builder = cli_module._eval_builder(_Client(), tally, protected=(tmp_path / "held.csv",))
    assert builder is not None
    assert builder._kernel is not None
    builder._kernel()
    ((name, confinement),) = made[0].items()
    assert (name, confinement.protected) == ("confinement", (tmp_path / "held.csv",))
    assert (confinement.reads, confinement.weights, confinement.files) == ((), None, ())
    without = cli_module._eval_builder(_Client(), tally, protected=None)
    assert without is not None
    assert without._kernel is None


# ─── the agent itself, inside a run ──────────────────────────────────────────


class _Thinks(_Roles):
    """A model that does the whole job of the Eval Builder too: it looks with a cell, then
    writes the lines it is asked for."""

    _LINES: ClassVar[dict[str, str]] = {
        "THE VALUES OF y": "A: they took the offer\nB: they turned it down",
        "THE TWO MISTAKES": (
            "they use it to: call the ones who will take it\n"
            "real no, said yes: a call for nothing\n"
            "real yes, said no: a sale is lost\n"
            "worse mistake: real yes, said no, because a lost sale costs more than a call"
        ),
        "Now pick the groups": "watch: group 1",
        "THE RULES": "one row is: a customer",
    }

    def __init__(self, *sessions: Any) -> None:
        super().__init__(*sessions)
        self._cell = True

    def chat(
        self, messages: list[Message], *, tools: list[ToolSpec] | None = None, **sent: Any
    ) -> ChatResponse:
        usage = {"prompt_tokens": 900, "completion_tokens": 50, "total_tokens": 950}
        if tools is None:
            (lines,) = [x for head, x in self._LINES.items() if head in str(messages[-1].content)]
            return ChatResponse(model=self.model, content=lines, usage=usage)
        if tools[0].name != "look_at_column":
            return super().chat(messages, tools=tools, **sent)
        name, given = ("run_cell", {"code": "print(len(train))"}) if self._cell else ("", {})
        self._cell = False
        call = ToolCall(id="1", name=name or "write_evals", arguments=given)
        return ChatResponse(model=self.model, tool_calls=[call], usage=usage)


def test_the_agent_itself_writes_the_evals_of_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, files = _Thinks([_submits("said")]), _yes_and_no(tmp_path)
    result = _whole(tmp_path, monkeypatch, models, *files)

    assert result.exit_code == 0, result.output
    assert re.search(
        r"by the Eval Builder \(fake\) in \d+ s, \d+ calls, no API fees", result.output
    )
    assert re.search(r"main +f1 of y = yes\n", result.output)
    assert "a lost sale costs more than a call" in result.output
    folder = _the_run(tmp_path)
    kept = json.loads((folder / "evals.json").read_text())
    assert (kept["by"], kept["main"], kept["worse_mistake"]) == ("agent", "f1 of yes", "missed")
    means = {label["label"]: label["means"] for label in kept["eval_builder"]["labels"]}
    assert means == {"yes": "they took the offer", "no": "they turned it down"}
    assert "print(len(train))" in (folder / "eval_builder.ipynb").read_text()


def test_a_model_that_only_talks_nonsense_stops_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Rambles(_Thinks):
        _LINES: ClassVar[dict[str, str]] = dict.fromkeys(_Thinks._LINES, "As an AI, I cannot.")

    models, files = _Rambles([_submits("said")]), _yes_and_no(tmp_path)
    result = _whole(tmp_path, monkeypatch, models, *files)
    assert result.exit_code == 0, result.output
    assert "Traceback" not in result.output
    assert (_the_run(tmp_path) / "evals.json").exists()


# ─── while the run goes ──────────────────────────────────────────────────────


class _Turns(end._Person):
    """Someone who types the next of these lines after each try."""

    def __init__(self, *lines: str) -> None:
        super().__init__("yes")
        self._lines = [*lines]

    def _opened(self, chat: interactive.RunController) -> interactive.RunController:
        def types(event: str, _: dict[str, object]) -> None:
            if event == "score" and self._lines:
                chat.submit_line(self._lines.pop(0))

        chat.on_event = types
        self._chats.append(chat)
        return chat


class _SortsAChange(_Models):
    """Sorts every typed line as a change of the evals, where it is offered that kind."""

    _SAYS: ClassVar[dict[str, dict[str, Any]]] = {
        **_Models._SAYS,
        "look_at_column": {},
        "route_message": {"kind": "evals"},
    }


def test_own_words_while_the_run_goes_count_after_a_yes(
    tmp_path: Path, hire: Callable[..., _Agent]
) -> None:
    """The first try is the best until the bar its user asks for throws it out."""
    words = "the ones who say no on a yearly plan must not pay for this"
    agent = hire(lambda seen, code: code, _reads("group 2 must not get worse"))
    person = _Turns(words, "yes")
    ran = end._play(tmp_path / "run", "bold", "same", "same", person=person, models=_SortsAChange)

    assert agent.jobs[1:] == [("read", words)]
    said = " ".join(ran.output.split())
    assert (
        "I read that as: group 2 (y = no where plan is year) must not get worse. Try 1 would be"
        " thrown out, and the base would be the best again. yes or no:"
    ) in said
    assert "Done. Every try was judged again. Try 1 is thrown out" in said
    assert ran.last[0].startswith("no try was kept.")
    # Nothing of its own goes to the screen while the run has it.
    assert "reads that" not in ran.output


def test_own_words_it_cannot_read_while_the_run_goes_say_why_and_go_on_as_a_hint(
    tmp_path: Path, hire: Callable[..., _Agent]
) -> None:
    words = "the ones who say no on a yearly plan must not pay for this"
    gone = eval_builder.Stopped("gpt-6-luna did not answer in 90 s")
    hire(lambda seen, code: code, gone)
    ran = end._play(tmp_path / "run", "same", "same", person=_Turns(words), models=_SortsAChange)

    said = " ".join(ran.output.split())
    why = "The Eval Builder stopped (gpt-6-luna did not answer in 90 s). It goes on as a hint."
    assert why in said
    assert "Traceback" not in said


def test_without_an_eval_builder_no_line_is_sorted_as_a_change(tmp_path: Path) -> None:
    def none(*args: Any, **kwargs: Any) -> None:
        return None

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(cli_module, "_eval_builder", none)
        ran = end._play(
            tmp_path / "run", "same", "same", person=_Turns("keep the yearly ones"), models=_Models
        )
    sorts = [sent for tool, sent in ran.asked if tool == "route_message"]
    assert len(sorts) == 1
    assert "how the tries are JUDGED" not in sorts[0]


# ─── its look while the run goes ─────────────────────────────────────────────


def test_its_look_while_the_run_goes_says_what_it_does_and_counts_under_its_name(
    hire: Callable[..., _Agent], caplog: pytest.LogCaptureFixture
) -> None:
    agent = hire("- a fact")
    judge = evals.Judge(evals.by_code(leavers()), leavers())
    look = agent.builder.looker(judge)
    assert look is not None

    with caplog.at_level("INFO"):
        assert look("what sets them apart?", judge.evals, judge.look) == "- a fact"

    assert agent.jobs == [("look again", "what sets them apart?")]
    assert caplog.messages == [
        "the Eval Builder (gpt-6-luna) looks at the data again. This can take 3 minutes.",
        "the Eval Builder looked at Contract",
        "the Eval Builder picked 4 groups",
    ]
    assert agent.tally.by_role()[operating.EVAL_BUILDER].calls == 2


def test_a_second_look_is_told_all_that_the_first_one_tested(hire: Callable[..., _Agent]) -> None:
    """Also a group that was too small to judge, which the Supervisor does not hear of."""
    agent = hire("- a fact\n- another", eval_builder.Stopped("down"), "- a third")
    judge = evals.Judge(evals.by_code(leavers()), leavers())
    look = agent.builder.looker(judge)
    assert look is not None

    for question in ("one?", "two?", "three?"):
        look(question, judge.evals, judge.look)

    assert agent.jobs == [
        ("look again", "one?"),
        ("look again", "two?", "a fact", "another", "asked one?: too few rows"),
        ("look again", "three?", "a fact", "another", "asked one?: too few rows"),
    ]


def test_a_look_that_stops_says_why_and_brings_nothing(
    hire: Callable[..., _Agent], caplog: pytest.LogCaptureFixture
) -> None:
    agent = hire(eval_builder.Stopped("it took over 3 minutes"))
    judge = evals.Judge(evals.by_code(leavers()), leavers())
    look = agent.builder.looker(judge)
    assert look is not None

    with caplog.at_level("INFO"):
        assert look("what?", judge.evals, judge.look) == ""

    assert caplog.messages[-1] == "The Eval Builder stopped (it took over 3 minutes)."


def test_nothing_looks_again_with_no_evals_or_too_few_rows(hire: Callable[..., _Agent]) -> None:
    few = evals.look_at(sides(["yes", "no"] * 25, ["yes", "no"] * 35, b=range))
    assert eval_builder.can_ask(few)

    assert hire().builder.looker(None) is None
    assert hire().builder.looker(evals.Judge(evals.by_code(few), few)) is None
