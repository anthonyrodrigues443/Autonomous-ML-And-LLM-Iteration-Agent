"""Bars and groups typed while the run goes: when the loop reads them, what they do to the
finished tries, the best, the memory and the next brief, and what the person reads back."""

from __future__ import annotations

import contextlib
import json
import logging
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from sklearn.metrics import f1_score

from iterate.core import codegen, evals
from iterate.core.agent_loop import _answered, _make_interpreter, _TypedBars
from iterate.core.eval_words import Reading
from iterate.core.interactive import RunController
from iterate.core.memory import InMemoryMemory, SqliteMemory, saved_evals
from iterate.core.prompt_runtime import NO_REPLY
from iterate.core.terminator import Composite, MaxIterations, Patience
from tests.unit import evals_fixtures as fx
from tests.unit.test_agent_loop import (
    _WHO_PAID,
    _CarryingCoder,
    _finds,
    _judged_loop,
    _KeptTarget,
    _one_bar,
    _RoutingSupervisor,
    _yes_no,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from iterate.core.coder import CodingResult
    from iterate.core.supervisor import SupervisorDecision
    from iterate.schemas.experiment import ExperimentResult

pytestmark = pytest.mark.unit

# Over a base of (60, 60) the first scores highest and gets 40 more of the "no" wrong, the
# second still beats the base, and the third does not.
_LOSES_NO, _WINS, _MISSES = (80, 100), (62, 60), (60, 61)
_NO = "y = no must not get worse"
_BROKE = "finds clearly fewer with y = no than the base"


class _Typist(_RoutingSupervisor):
    """Someone types ``types[n]`` while try n is planned. The loop reads it before the try after
    it, or at the end."""

    def __init__(
        self,
        decisions: list[SupervisorDecision],
        *,
        types: dict[int, Sequence[str]],
        controller: RunController,
        free: Sequence[str],
        early: Sequence[str] = (),
    ) -> None:
        super().__init__(decisions)
        self.types, self.controller, self.free = types, controller, free
        # Typed while a model reads the first of ``free``.
        self.early = [*early]
        self.offered: list[dict[str, bool]] = []

    def decide(self, **given: Any) -> SupervisorDecision:
        decision = super().decide(**given)
        for line in self.types.get(len(self.seen_carried), ()):
            self.controller.submit_line(line)
        return decision

    def route_message(self, text: str, *, live_session: bool, **offered: bool) -> str:
        self.offered.append(offered)
        kind = super().route_message(text, live_session=live_session)
        while text in self.free and self.early:
            self.controller.submit_line(self.early.pop(0))
        return "evals" if text in self.free else kind


def _typed(
    types: dict[int, Sequence[str]],
    *tries: tuple[int, int],
    judge: evals.Judge | None = None,
    free: Sequence[str] = (),
    early: Sequence[str] = (),
    **given: Any,
) -> SimpleNamespace:
    """A run of these tries with lines typed into it: how it went, and what was said back."""
    said: list[str] = []
    controller = RunController(reply=said.append)
    judge = judge or _one_bar()
    typist = partial(_Typist, types=types, controller=controller, free=free, early=early)
    result, supervisor, coders = _judged_loop(
        judge, *tries, supervisor=typist, controller=controller, **given
    )
    return SimpleNamespace(
        result=result,
        best=result.best and result.best.iteration,
        carried=[one and one.iteration for one in supervisor.seen_carried],
        coders=coders,
        judge=judge,
        controller=controller,
        supervisor=supervisor,
        said=[line for line in said if not line.startswith("queued")],
    )


# ─── a line code can read counts at once ─────────────────────────────────────


def test_a_typed_bar_judges_the_finished_tries_and_the_ones_to_come(tmp_path: Path) -> None:
    """The first try is the best until the bar throws it out. The second scores lower and wins."""
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        run = _typed({1: [_NO]}, _LOSES_NO, _WINS, _LOSES_NO, memory=memory)
        recorded = memory.history("tabular-model", run.result.run_id)

    assert run.said == [
        f"Done: {_NO}. Every try was judged again. Try 1 is thrown out, and the base is the best "
        "again. Up to 2 more tries can come. (undo takes it back)"
    ]
    assert run.best == 2
    # The next brief and the next session start from the base again.
    assert run.carried == [None, None, 2]
    assert run.coders[1].started_from is None
    # What the Supervisor and later runs read says so too, in the order of the tries.
    assert [exp.iteration for exp in recorded] == [1, 2, 3]
    marks = [exp.candidate.changes.get("failed_eval") for exp in recorded]
    assert marks == [_BROKE, None, _BROKE]
    assert run.supervisor.routed == []
    _, kept = saved_evals(tmp_path / "memory.db", "") or (None, {})
    assert run.judge.evals.read(kept) == run.judge.evals
    assert evals.Bar("no", by="you") in run.judge.evals.bars


class _SomeLost(_KeptTarget):
    """Passes that can lack answers, weighed as a prompt's are: on the records both have."""

    def paired_scores(
        self, result: ExperimentResult, bar: ExperimentResult
    ) -> tuple[float, float] | None:
        said = [evals.answers_of(one) for one in (result, bar)]
        both = evals.answered(*said)  # type: ignore[arg-type]
        if both.all():
            return None
        truth = _yes_no().test_target.astype(str).to_numpy()[both]
        new, old = (f1_score(truth, one[both], pos_label="yes") for one in said)  # type: ignore[index]
        return float(new), float(old)


def test_a_try_with_lost_records_is_weighed_against_the_best_that_stands_now() -> None:
    """The second try lost to the first on what both have. The bar throws the first one out."""
    result = _finds(60, 52)
    said = evals.answers_of(result)
    assert said is not None
    # "no" in both tries, and rightly.
    said[np.flatnonzero(_yes_no().test_target == "no")[-20:]] = NO_REPLY
    kept = {codegen.ANSWERS_JSON: json.dumps([*said])}
    lost = result.model_copy(update={"artifacts": result.artifacts | kept})
    sessions = iter([_CarryingCoder(_finds(*_LOSES_NO)), _CarryingCoder(lost)])

    run = _typed(
        {2: [_NO]},
        *(_LOSES_NO, (60, 52)),
        target=_SomeLost(),
        make_coder=lambda: next(sessions),
    )

    assert "Try 1 is thrown out, and try 2 is the best now." in run.said[0]
    assert run.best == 2


def test_an_earlier_try_can_be_the_best_again() -> None:
    run = _typed({2: [_NO]}, _WINS, _LOSES_NO, _MISSES)

    assert "Try 2 is thrown out, and try 1 is the best now." in run.said[0]
    assert run.carried == [None, 1, 1]
    assert run.coders[2].started_from == pytest.approx(124 / 222)
    assert run.best == 1


def test_undo_takes_a_typed_bar_back(tmp_path: Path) -> None:
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        run = _typed({1: [_NO], 2: ["undo"]}, _LOSES_NO, _MISSES, _MISSES, memory=memory)
        recorded = memory.history("tabular-model", run.result.run_id)

    assert run.said[1] == (
        "Done: drop the bar on y = no. Every try was judged again. Try 1 counts again, and try 1 "
        "is the best now. Up to 1 more try can come."
    )
    assert run.carried == [None, None, 1]
    assert run.best == 1
    assert [exp.candidate.changes.get("failed_eval") for exp in recorded] == [None] * 3
    assert run.judge.evals == _one_bar().evals


def test_a_dropped_bar_lets_a_thrown_out_try_win() -> None:
    run = _typed({1: ["drop the bar on y = yes"]}, (45, 0), _WINS)

    assert run.said == [
        "Done: drop the bar on y = yes. Every try was judged again. Try 1 counts again, and try 1 "
        "is the best now. Up to 1 more try can come. (undo takes it back)"
    ]
    assert run.best == 1


@pytest.mark.parametrize(
    ("line", "says"),
    [
        ("main is f1_macro", "The main score stays while a run goes, for every try was picked by"),
        ("start over", "The main score stays while a run goes, for every try was picked by"),
        ("group 4 must not get worse", "There is no group 4 on this screen"),
        ("undo", "There is nothing to undo."),
    ],
)
def test_a_line_that_changes_nothing_is_answered_and_not_handed_on(line: str, says: str) -> None:
    run = _typed({1: [line, "prefer smaller models"]}, _LOSES_NO, _WINS)

    assert run.said[0].startswith(says)
    assert run.said[1:] == ["folding into the next experiment's brief"]
    assert run.supervisor.routed == ["prefer smaller models"]
    assert run.supervisor.seen_guidance == [None, "prefer smaller models"]
    assert run.best == 1
    assert run.judge.evals == _one_bar().evals


def test_the_same_bar_typed_twice_changes_nothing() -> None:
    run = _typed({1: [_NO, _NO]}, _LOSES_NO, _WINS)

    assert run.said[1:] == ["That changes nothing."]


def _on_churn(*, kept: bool = True, metric: str = "f1 of 1", **given: Any) -> _TypedBars:
    """Typed into a run on a table with four groups, before its first try."""
    look = fx.leavers()
    start = fx.base(look.dataset, metric)
    if not kept:
        start = start.model_copy(update={"artifacts": {}})
    return _TypedBars(
        fx.judged(evals.by_code(look, metric), look, start),
        [],
        start,
        memory=InMemoryMemory(),
        run_id="r",
        best=lambda: None,
        move_the_best=lambda best: None,
        left=lambda: None,
        **given,
    )


def test_a_group_is_named_in_words_beside_its_number() -> None:
    """The list of the pause is out of sight by then."""
    line = "group 4 must not get worse"
    named = "group 4 (Churn = 0 where Contract is Month-to-month) must not get worse"
    nothing = "No try has finished yet, so nothing moves."

    assert _on_churn().read(line) == f"Done: {named}. {nothing} (undo takes it back)"
    asked = _on_churn(read_words=_reads(line))
    assert (
        asked.understand("keep the monthly ones")
        == f"I read that as: {named}. {nothing} yes or no:"
    )


def test_what_was_not_done_can_be_typed_as_it_stands() -> None:
    """The next run can number its groups in another way."""
    asked = _on_churn(read_words=_reads("group 4 must not get worse"))
    asked.understand("keep the monthly ones")
    begins = "Not done, for no yes came. At your next run, type it before you say yes: "
    assert asked.not_done() == (
        f"{begins}Churn = 0 where Contract is Month-to-month must not get worse"
    )

    two = _on_churn(read_words=_reads("group 4 must not get worse", "drop the bar on Churn = 1"))
    two.understand("keep the monthly ones, and forget the leavers")
    said, _, lines = two.not_done().partition(": ")
    assert said.endswith("At your next run, type these, one at a time, before you say yes")
    look, later = fx.leavers(), evals.by_code(fx.leavers())
    for line in lines.split("   then: "):
        now = evals.read_reply(line, later, look)
        assert isinstance(now, evals.Evals), line
        later = now
    assert two.waits is not None
    assert later.bars == two.waits.bars


def test_undo_names_the_bar_of_code_that_is_on_again() -> None:
    bars = _on_churn()

    assert bars.read("drop the bar on Churn = 1") is not None
    assert bars.judge.evals.bars == ()
    assert (bars.read("undo") or "").startswith("Done: Churn = 1 must not get worse. ")


@pytest.mark.parametrize("line", ["Churn = 1 must not get worse", "drop the bar on Churn = 1"])
def test_undo_says_what_the_bar_of_code_that_is_on_again_lets_through(line: str) -> None:
    bars = _on_churn(metric="precision of 1")
    before = bars.judge.evals

    assert (bars.read(line) or "").startswith(f"Done: {line}. ")
    assert (bars.read("undo") or "").startswith(
        "Done: code's own bar on Churn = 1 is back, and a try may find fewer there if it saves at "
        "least as many false alarms. No try"
    )
    assert bars.judge.evals == before


def test_a_group_to_watch_decides_nothing() -> None:
    bars = _on_churn()

    assert bars.read("watch Churn = 1 where SeniorCitizen is 1") == (
        "Done: watch Churn = 1 where SeniorCitizen is 1. That decides nothing; the table at the "
        "end shows it. (undo takes it back)"
    )
    assert bars.judge.said_of_changes == ""
    assert bars.read("undo") == "Done: drop group 5 (Churn = 1 where SeniorCitizen is 1)."
    assert len(bars.judge.evals.groups) == 4


def test_without_the_answers_of_the_base_a_group_can_still_be_watched() -> None:
    bars = _on_churn(kept=False)

    assert bars.read("group 4 must not get worse") == (
        "The answers of the base were not kept, so no bar can hold a try here."
    )
    assert bars.read("watch Churn = 1 where SeniorCitizen is 1").startswith("Done: watch")
    assert len(bars.judge.evals.groups) == 5


def test_a_bar_typed_during_a_session_holds_the_try_that_runs() -> None:
    said: list[str] = []
    controller = RunController(reply=said.append)

    class _Kernel:
        def keepalive(self) -> None:
            pass

    class _Session:
        """Reads what was typed between two of its cells."""

        def run(self, **given: Any) -> CodingResult:
            from iterate.core.coder import CodingResult

            controller.submit_line(_NO)
            controller.checkpoint(_Kernel())
            return CodingResult(result=_finds(*_LOSES_NO), cells=[], predictions_sha256=None)

    result, *_ = _judged_loop(
        _one_bar(),
        _LOSES_NO,
        supervisor=_RoutingSupervisor,
        controller=controller,
        make_coder=_Session,
    )

    assert "No try has finished yet, so nothing moves." in said[-1]
    assert result.history[0].candidate.changes["failed_eval"] == _BROKE
    assert result.best is None


@pytest.mark.parametrize(
    ("typed", "hears"),
    [
        ([_NO], "or finds clearly fewer of the rows that really have y = no than the plain first"),
        (["drop all bars"], "Nothing throws a try out any more."),
        ([_NO, "undo"], None),
    ],
    ids=["a new bar", "none left", "taken back"],
)
def test_the_session_at_work_hears_what_a_typed_line_does_to_the_bars(
    typed: list[str], hears: str | None
) -> None:
    """Its brief holds the line on what throws a try out as it was when it began."""
    controller = RunController(reply=lambda _: None)
    heard: list[str] = []

    class _Kernel:
        def keepalive(self) -> None:
            pass

    class _Session:
        def run(self, **given: Any) -> CodingResult:
            from iterate.core.coder import CodingResult

            for line in typed:
                controller.submit_line(line)
            controller.checkpoint(_Kernel())
            heard.extend(controller.take_session_notes())
            return CodingResult(result=_finds(*_LOSES_NO), cells=[], predictions_sha256=None)

    _judged_loop(
        _one_bar(),
        _LOSES_NO,
        supervisor=_RoutingSupervisor,
        controller=controller,
        make_coder=_Session,
    )

    assert len(heard) == (hears is not None)
    if hears is not None:
        # Its brief still holds the old line, so this one says that it takes its place.
        assert heard[0].startswith(
            "The bars changed. This takes the place of what your brief says throws a try out: "
        )
        assert hears in heard[0]


def test_a_typed_stop_sees_the_best_of_now() -> None:
    seen: list[Any] = []

    class _Watcher(InMemoryMemory):
        def finish_run(self, run_id: str, stopped_because: str) -> None:
            seen.append(controller.snapshot().best)  # type: ignore[misc,attr-defined]

    controller = RunController()
    controller.submit_line("prefer smaller models")
    typist = partial(_Typist, types={1: [_NO]}, controller=controller, free=())
    _judged_loop(
        _one_bar(), _LOSES_NO, _MISSES, supervisor=typist, controller=controller, memory=_Watcher()
    )

    assert seen == [None]


def test_without_the_answers_of_the_base_no_bar_is_promised() -> None:
    class _Forgets(_KeptTarget):
        def baseline(self) -> ExperimentResult:
            return super().baseline().model_copy(update={"artifacts": {}})

    run = _typed({1: [_NO]}, _LOSES_NO, _WINS, target=_Forgets())

    assert run.said == ["The answers of the base were not kept, so no bar can hold a try here."]
    assert run.judge.evals == _one_bar().evals


# ─── when the run would end ──────────────────────────────────────────────────


def test_a_run_gets_its_patience_back_where_the_best_moved() -> None:
    """The third try is the first one under the new bar, so a fourth may still come."""
    tries = [_LOSES_NO, _MISSES, _MISSES, _MISSES, _MISSES]
    end = Composite(MaxIterations(9), Patience(2))

    run = _typed({2: [_NO]}, *tries, terminator=end)

    assert run.result.stopped_because == "patience"
    assert len(run.result.history) == 4


@pytest.mark.parametrize(
    ("line", "ran"), [(_NO, 5), ("drop all bars", 3), ("y = yes must not get worse", 3)]
)
def test_a_line_typed_during_the_last_try_still_counts(line: str, ran: int) -> None:
    """The run would end after its third try. It goes on only where the line moved the best."""
    tries = [_LOSES_NO, *[_MISSES] * 4]
    end = Composite(MaxIterations(9), Patience(2))

    run = _typed({3: ["prefer smaller models", line]}, *tries, terminator=end)

    assert len(run.result.history) == ran
    assert run.result.stopped_because == "patience"
    (done,) = (reply for reply in run.said if reply.startswith("Done: "))
    assert ("That was the last try." in done) == (ran == 3)
    assert ("(undo takes it back)" in done) == (ran > 3)
    late = "the run is over, so this came too late: prefer smaller models"
    assert (late in run.said) == (ran == 3)
    # What a full screen leaves behind is said by the run's last line only.
    assert (late in run.controller.last_words) == (ran == 3)
    assert bool(run.controller.last_words) == (ran == 3)
    # Where the run goes on, the other line reaches the next brief.
    assert run.supervisor.seen_guidance[3:] == (["prefer smaller models", None] if ran > 3 else [])


def test_a_run_that_has_another_reason_to_end_ends() -> None:
    end = Composite(Patience(2), MaxIterations(3))

    run = _typed({3: [_NO]}, _LOSES_NO, _MISSES, _MISSES, terminator=end)

    assert run.result.stopped_because == "patience"
    assert run.best is None


def test_the_most_tries_hold_whatever_is_typed() -> None:
    end = Composite(MaxIterations(2), Patience(1))

    run = _typed({2: [_NO]}, _LOSES_NO, _MISSES, terminator=end)

    assert run.result.stopped_because == "max_iterations"
    assert run.best is None
    assert run.said == [
        f"Done: {_NO}. Every try was judged again. Try 1 is thrown out, and the base is the best "
        "again. That was the last try."
    ]
    assert run.judge.said_of_changes == (
        "You changed the bars after try 2. Every try here is judged by the new ones."
    )


# ─── what is typed as the run ends ───────────────────────────────────────────


def _late(line: str) -> str:
    return f"the run is over, so this came too late: {line}"


def test_a_bar_typed_just_before_ctrl_c_counts() -> None:
    said: list[str] = []
    controller = RunController(reply=said.append)

    class _CutOff:
        def run(self, **given: Any) -> CodingResult:
            controller.submit_line("prefer smaller models")
            controller.submit_line(_NO)
            said.clear()
            raise KeyboardInterrupt

    judge, sessions = _one_bar(), iter([_CarryingCoder(_finds(*_LOSES_NO)), _CutOff()])
    given = {"supervisor": _RoutingSupervisor, "controller": controller}
    result, *_ = _judged_loop(judge, _LOSES_NO, _WINS, make_coder=lambda: next(sessions), **given)

    assert result.stopped_because == "interrupted"
    assert said == [
        f"Done: {_NO}. Every try was judged again. Try 1 is thrown out, and the base is the best "
        "again. That was the last try.",
        _late("prefer smaller models"),
    ]
    assert result.best is None
    assert evals.Bar("no", by="you") in judge.evals.bars


def test_a_bar_typed_before_a_run_that_finished_no_try_moves_nothing() -> None:
    said: list[str] = []
    controller = RunController(reply=said.append)

    class _CutOff:
        def run(self, **given: Any) -> CodingResult:
            controller.submit_line(_NO)
            said.clear()
            raise KeyboardInterrupt

    result, *_ = _judged_loop(_one_bar(), _WINS, make_coder=_CutOff, controller=controller)

    assert result.stopped_because == "interrupted"
    assert said == [f"Done: {_NO}. No try has finished yet, so nothing moves."]


def test_ctrl_c_while_the_tries_are_judged_again_waits_for_all_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Else the table, the files and the memory could name different tries as the best."""
    said: list[str] = []
    controller = RunController(reply=said.append)

    def press() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(evals, "write_again", lambda *_: controller.after_the_move(press))
    judge, typist = _one_bar(), partial(_Typist, types={1: [_NO]}, controller=controller, free=())
    result, *_ = _judged_loop(judge, _LOSES_NO, _WINS, supervisor=typist, controller=controller)

    assert result.stopped_because == "interrupted"
    assert len(result.history) == 1
    assert said[-1].startswith(f"Done: {_NO}. Every try was judged again. Try 1 is thrown out")
    assert result.best is None
    assert controller.last_words == []


def test_code_reads_no_line_once_the_end_is_written() -> None:
    """The run can be cut off between two lines of one batch."""
    read: list[str] = []
    said: list[str] = []
    controller = RunController()
    lines = [_NO]

    def take(line: str) -> str:
        read.append(line)
        return "Done."

    assert _answered(take, lines, 0, controller, said.append)
    assert (read, said, lines) == ([_NO], ["Done."], [])
    controller.close()
    lines.append(_NO)
    assert not _answered(take, lines, 0, controller, said.append)
    assert (read, said, lines) == ([_NO], ["Done."], [_NO])


def test_an_answer_that_comes_after_the_end_is_not_shown() -> None:
    """The table is on the screen by then."""
    said: list[str] = []
    controller = RunController(reply=said.append)

    def answers(*_: Any, **__: Any) -> str:
        controller.close()
        return "two tries so far"

    supervisor = SimpleNamespace(route_message=lambda *_, **__: "question", answer=answers)
    controller.interpreter = _make_interpreter(
        controller=controller,
        supervisor=supervisor,  # type: ignore[arg-type]
        experiments=[],
        baseline=fx.base(fx.leavers().dataset, "f1 of 1"),
        data_summary="d",
    )
    controller.submit_line("how many tries so far?")
    said.clear()
    controller.checkpoint(None)

    assert said == [_late("how many tries so far?")]


@pytest.mark.parametrize("ends_before_a_try", [False, True], ids=["after a try", "before a try"])
def test_a_run_without_evals_names_what_it_no_longer_read(ends_before_a_try: bool) -> None:
    said: list[str] = []
    controller = RunController(reply=said.append)
    given: dict[str, Any] = {}
    if ends_before_a_try:
        controller.submit_line("prefer smaller models")
        given["tuning_check"] = lambda: "the tuning budget is spent"
    types = {1: ["prefer smaller models"]}
    typist = partial(_Typist, types=types, controller=controller, free=())

    result, *_ = _judged_loop(None, _WINS, supervisor=typist, controller=controller, **given)

    assert len(result.history) == (0 if ends_before_a_try else 1)
    assert said[-1] == _late("prefer smaller models")
    assert controller.over


# ─── free words wait for a yes ───────────────────────────────────────────────

_FREE = "nobody who stays should pay for this"
_ASKED = (
    f"I read that as: {_NO}. Try 1 would be thrown out, and the base would be the best again. "
    "yes or no:"
)


def _reads(*lines: str) -> Callable[[str, evals.Evals, evals.Look], Reading]:
    """A model that makes these lines of any words."""

    def read(typed: str, now: evals.Evals, look: evals.Look) -> Reading:
        changed: evals.Evals | None = None
        for line in lines or (_NO,):
            answer = evals.read_line(line, changed or now, look)
            changed = answer if isinstance(answer, evals.Evals) else changed
        return Reading(changed)

    return read


@pytest.mark.parametrize("yes", ["yes", "Y.", " yes "])
def test_free_words_count_after_a_yes(yes: str) -> None:
    given = {"free": [_FREE], "read_words": _reads()}
    run = _typed({1: [_FREE], 2: [yes]}, _LOSES_NO, _MISSES, _WINS, **given)

    assert run.said == [
        _ASKED,
        "Done. Every try was judged again. Try 1 is thrown out, and the base is the best again. Up "
        "to 1 more try can come.",
    ]
    # Until the yes the first try stays the best.
    assert run.carried == [None, 1, None]
    assert run.best == 3
    assert run.supervisor.routed == [_FREE]


@pytest.mark.parametrize("while_it_reads", [False, True], ids=["with it", "while it reads"])
def test_a_yes_typed_before_the_question_counts_for_nothing(while_it_reads: bool) -> None:
    typed = {1: [_FREE] if while_it_reads else [_FREE, "yes"], 2: ["Yes."]}
    given = {"free": [_FREE], "read_words": _reads(), "early": ["yes"][:while_it_reads]}
    run = _typed(typed, _LOSES_NO, _MISSES, _WINS, **given)

    assert run.said == [
        _ASKED,
        "Your yes came before that question, so it does not count. yes or no:",
        "Done. Every try was judged again. Try 1 is thrown out, and the base is the best again. Up "
        "to 1 more try can come.",
    ]
    assert run.carried == [None, 1, None]
    assert run.supervisor.routed == [_FREE]


@pytest.mark.parametrize("no", ["No, never mind", "nope", "forget it.", "not now", "don't"])
def test_a_no_in_other_words_reaches_no_coder(no: str) -> None:
    given = {"free": [_FREE], "read_words": _reads()}
    run = _typed({1: [_FREE], 2: [no]}, _LOSES_NO, _MISSES, _WINS, **given)

    assert run.said == [_ASKED, "Nothing changed."]
    assert run.supervisor.routed == [_FREE]


def test_what_else_is_typed_while_it_reads_goes_its_way() -> None:
    given = {"free": [_FREE], "read_words": _reads(), "early": ["prefer smaller models"]}
    run = _typed({1: [_FREE], 2: ["yes"]}, _LOSES_NO, _MISSES, _WINS, **given)

    assert run.supervisor.routed == [_FREE, "prefer smaller models"]
    assert run.said[0] == _ASKED
    assert run.said[-1].startswith("Done. Every try was judged again. Try 1 is thrown out")


def test_a_no_leaves_all_as_it_was() -> None:
    given = {"free": [_FREE], "read_words": _reads()}
    run = _typed({1: [_FREE], 2: ["no", "yes"]}, _LOSES_NO, _MISSES, _MISSES, **given)

    assert run.said[:2] == [_ASKED, "Nothing changed."]
    # The yes after it answers nothing, and goes the way of any other line.
    assert run.supervisor.routed == [_FREE, "yes"]
    assert run.best == 1
    assert run.judge.evals == _one_bar().evals


def test_another_line_leaves_the_question_open() -> None:
    given = {"free": [_FREE], "read_words": _reads()}
    run = _typed(
        {1: [_FREE], 2: ["prefer smaller models", "yes"]}, _LOSES_NO, _MISSES, _WINS, **given
    )

    assert run.supervisor.routed == [_FREE, "prefer smaller models"]
    assert run.said[-1].startswith("Done. Every try was judged again. Try 1 is thrown out")


def test_another_change_closes_the_question() -> None:
    """The yes would take that change back unasked."""
    given = {"free": [_FREE], "read_words": _reads()}
    run = _typed({1: [_FREE, "drop all bars", "yes"]}, _LOSES_NO, _MISSES, **given)

    assert run.supervisor.routed == [_FREE, "yes"]
    assert run.judge.evals.bars == ()
    assert run.said[1].endswith(f" The change before it was not done: {_NO}. (undo takes it back)")


def test_other_free_words_close_the_question_too() -> None:
    more = "forget about all of those limits"

    def read(typed: str, now: evals.Evals, look: evals.Look) -> Reading:
        return _reads("drop all bars" if typed == more else _NO)(typed, now, look)

    given = {"free": [_FREE, more], "read_words": read}
    run = _typed({1: [_FREE, _FREE, more, "yes"], 2: ["yes"]}, _LOSES_NO, _MISSES, _WINS, **given)

    # The same change asked twice takes nothing's place.
    assert run.said[:2] == [_ASKED, _ASKED]
    assert run.said[2].endswith(f" The change before it was not done: {_NO}. yes or no:")
    assert run.judge.evals.bars == ()


@pytest.mark.parametrize("nearly", ["ok", "Yes please!", "start", "yes?", "y ?"])
def test_a_word_that_is_nearly_a_yes_is_told_which_one_counts(nearly: str) -> None:
    given = {"free": [_FREE], "read_words": _reads()}
    run = _typed({1: [_FREE], 2: [nearly, "yes"]}, _LOSES_NO, _MISSES, _WINS, **given)

    assert run.said[:2] == [_ASKED, "To do it, type: yes"]
    assert run.said[2].startswith("Done. Every try was judged again.")
    assert run.supervisor.routed == [_FREE]


def test_such_a_word_with_no_question_open_goes_its_way() -> None:
    run = _typed({1: ["ok"]}, _LOSES_NO, _MISSES)

    assert run.supervisor.routed == ["ok"]


def test_without_a_yes_the_change_is_named_and_not_done() -> None:
    given = {"free": [_FREE], "read_words": _reads()}
    run = _typed({1: [_FREE]}, _LOSES_NO, _MISSES, **given)

    assert run.said == [
        _ASKED,
        f"Not done, for no yes came. At your next run, type it before you say yes: {_NO}",
    ]
    assert run.best == 1
    assert run.judge.evals == _one_bar().evals


def test_a_run_that_is_cut_off_names_no_change_that_waited() -> None:
    """Its table is out before the loop comes to its own end."""
    said: list[str] = []
    controller = RunController(reply=said.append)
    controller.on_stop_now = controller.close

    class _CutOff(_CarryingCoder):
        def run(self, **given: Any) -> CodingResult:
            controller.submit_line("stop")
            return super().run(**given)

    sessions = iter([_CarryingCoder(_finds(*_LOSES_NO)), _CutOff(_finds(*_WINS))])
    typist = partial(_Typist, types={1: [_FREE]}, controller=controller, free=[_FREE])
    given = {"make_coder": lambda: next(sessions), "read_words": _reads()}
    _judged_loop(_one_bar(), _LOSES_NO, _WINS, supervisor=typist, controller=controller, **given)

    assert _ASKED in said
    assert not any("Not done" in line for line in said)


def test_free_words_change_no_main_score_while_the_run_goes() -> None:
    given = {"free": [_FREE], "read_words": _reads("main is f1_macro")}
    run = _typed({1: [_FREE, "yes"]}, _LOSES_NO, _MISSES, **given)

    assert run.said[0].startswith("The main score stays while a run goes")
    assert run.supervisor.routed == [_FREE, "yes"]
    assert run.judge.evals == _one_bar().evals


def _fails(*_: object) -> Reading:
    raise RuntimeError("the model is gone")


@pytest.mark.parametrize("read", [_reads("not a line"), _fails], ids=["nothing", "an error"])
def test_free_words_no_change_was_read_from_reach_the_next_brief(read: Any) -> None:
    run = _typed({1: [_FREE]}, _LOSES_NO, _MISSES, free=[_FREE], read_words=read)

    assert run.said == [
        "I found no bar and no group in that. It goes on as a hint.",
        "folding into the next experiment's brief",
    ]
    assert run.supervisor.seen_guidance == [None, _FREE]
    assert run.judge.evals == _one_bar().evals


def test_why_free_words_change_nothing_is_told() -> None:
    few = "The holdout has 5 rows where kind is van, and a bar needs 30."
    given = {"free": [_FREE], "read_words": lambda *_: Reading(said=few, read=False)}
    run = _typed({1: [_FREE]}, _LOSES_NO, _MISSES, **given)

    assert run.said == [
        f"{few} It goes on as a hint.",
        "folding into the next experiment's brief",
    ]
    assert run.supervisor.seen_guidance == [None, _FREE]


def test_a_question_taken_for_a_change_gets_its_answer() -> None:
    asked = "is try 1 better than the base on the ones who stay?"
    given = {"free": [asked], "read_words": lambda *_: Reading(said="It asks something.")}
    run = _typed({1: [asked]}, _LOSES_NO, _MISSES, **given)

    assert run.said == ["(questions are not supported on this run)"]
    assert run.supervisor.seen_guidance == [None, None]


@pytest.mark.parametrize("read", [None, _reads()], ids=["no reader", "a reader"])
def test_the_supervisor_is_told_of_that_kind_of_line_only_where_it_can_be_read(read: Any) -> None:
    run = _typed({1: ["prefer smaller models"]}, _LOSES_NO, _MISSES, read_words=read)

    assert run.supervisor.offered == [{} if read is None else {"evals": True}]


# ─── what hangs on the best ──────────────────────────────────────────────────


def test_the_notebook_of_the_best_follows_it() -> None:
    moved: list[Any] = []

    def on_best_moved(*, best: Any, baseline: Any, run_id: str) -> None:
        moved.append((best and best.iteration, baseline.metrics.primary_value, bool(run_id)))

    types = {1: [_NO], 2: ["drop the bar on y = yes", "undo"], 3: ["undo"]}
    _typed(types, _LOSES_NO, _MISSES, _MISSES, _MISSES, on_best_moved=on_best_moved)

    assert moved == [(None, pytest.approx(120 / 220), True), (1, pytest.approx(120 / 220), True)]


def _boom(*_: object, **__: object) -> None:
    raise RuntimeError("boom")


def test_a_step_that_fails_after_a_typed_bar_costs_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(InMemoryMemory, "rewrite", _boom)
    with caplog.at_level(logging.WARNING):
        run = _typed({1: [_NO]}, _LOSES_NO, _WINS, on_best_moved=_boom)

    assert run.best == 2
    assert run.said[0].startswith(f"Done: {_NO}. Every try was judged again.")
    assert [record.getMessage() for record in caplog.records] == [
        "agent loop: on_best_moved hook failed",
        "evals: the agents go on reading the old marks of the tries (RuntimeError: boom)",
    ]


def test_a_bar_that_cannot_be_judged_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evals.Judge, "again", _boom)
    run = _typed({1: [_NO]}, _LOSES_NO, _WINS)

    assert run.supervisor.seen_guidance == [None, _NO]
    assert run.best == 1
    assert run.judge.evals == _one_bar().evals


# ─── the line to type, said while it can be typed ────────────────────────────


def _said(caplog: pytest.LogCaptureFixture, *tries: tuple[int, int], **given: Any) -> list[str]:
    with caplog.at_level(logging.INFO, logger="iterate.core.evals"):
        _judged_loop(_one_bar(), *(tries or _WHO_PAID), **given)
    said = [record.getMessage() for record in caplog.records if record.name.endswith("evals")]
    return [line for line in said if "ype: " in line]


def test_a_new_best_names_the_line_that_takes_it_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The third try gives up as many beside the second, which no bar would have kept from it.
    assert _said(caplog, controller=RunController()) == [
        "evals: Not fine with you? Type: y = no must not get worse"
    ]


def test_a_thrown_out_try_names_its_bar_only_where_it_scored_higher(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="iterate.core.evals"):
        _judged_loop(_one_bar(), (45, 0), _WINS, (40, 160), controller=RunController())
    said = [record.getMessage() for record in caplog.records]
    assert [line for line in said if "ype: " in line] == [
        "evals: To let it win, type: drop the bar on y = yes"
    ]


def test_nobody_is_told_to_type_where_nobody_can(caplog: pytest.LogCaptureFixture) -> None:
    closed = RunController()
    closed.close_input()

    assert _said(caplog) == []
    assert _said(caplog, controller=closed) == []


@pytest.mark.parametrize("last", [_LOSES_NO, (45, 0)], ids=["a new best", "a thrown out try"])
def test_nothing_to_type_is_named_after_the_last_try(
    last: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    assert _said(caplog, last, controller=RunController()) == []
    assert len(_said(caplog, last, _MISSES, controller=RunController())) == 1


def test_a_line_that_would_let_another_try_win_names_that_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="iterate.core.evals"):
        run = _typed({1: [_NO], 3: ["drop the bar on y = no"]}, _LOSES_NO, (75, 95), *[_WINS] * 2)

    said = [record.getMessage() for record in caplog.records]
    assert "evals: To let try 1 win, type: drop the bar on y = no" in said
    assert run.best == 1
