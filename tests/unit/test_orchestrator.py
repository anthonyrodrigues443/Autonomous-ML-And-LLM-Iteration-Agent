"""Tests for the Orchestrator — the agentic loop driver, with fakes only.

Live end-to-end (real LLM + real ModelTarget) is deliberately deferred to Day 6;
here we keep the loop logic deterministic and fast.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any

import pytest

from iterate.adapters.compute.local import LocalExecutor
from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.orchestrator import Orchestrator, RunResult
from iterate.core.proposer import ProposerError
from iterate.core.terminator import Composite, LoopState, MaxIterations, Patience, Terminator
from iterate.schemas.experiment import Candidate, ExperimentResult, Metrics
from tests.unit.test_agent_loop import (
    _FAILS,
    _WHO_PAID,
    _WHO_PAID_SAID,
    _f1s,
    _finds,
    _from_the_look_to_the_files,
    _one_bar,
)

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.core.evals import Judge


class _FakeTarget:
    """A `BenchmarkTarget` that returns canned baseline + per-model results."""

    def __init__(
        self,
        *,
        baseline_score: float | None = 0.70,
        results: dict[str, float | None] | None = None,
        direction: str = "maximize",
        name: str = "fake-target",
    ) -> None:
        self.name = name
        self._baseline_score = baseline_score
        self._results = results or {}
        self._direction = direction

    def _result(self, experiment_id: str, score: float | None) -> ExperimentResult:
        if score is None:
            return ExperimentResult(experiment_id=experiment_id, error="canned failure")
        return ExperimentResult(
            experiment_id=experiment_id,
            metrics=Metrics(
                values={"f1": score},
                primary="f1",
                direction=self._direction,
                n_samples=100,
            ),
        )

    def baseline(self) -> ExperimentResult:
        return self._result("baseline", self._baseline_score)

    def run(self, candidate: Candidate) -> ExperimentResult:
        model = candidate.changes.get("model", "")
        return self._result(candidate.id, self._results.get(model))


class _FakeProposer:
    """A Proposer that emits a preset Candidate sequence; records calls."""

    def __init__(
        self,
        candidates: list[Candidate] | None = None,
        *,
        always_error: bool = False,
    ) -> None:
        self._candidates = list(candidates or [])
        self._always_error = always_error
        self.calls: list[dict[str, Any]] = []

    def propose(
        self,
        *,
        data_summary: str,
        baseline: ExperimentResult,
        current_model: str,
        history: list[Any],
    ) -> Candidate:
        n = len(self.calls) + 1
        self.calls.append(
            {
                "data_summary": data_summary,
                "baseline": baseline,
                "current_model": current_model,
                "history": list(history),
            }
        )
        if self._always_error:
            raise ProposerError(f"fake error at call {n}")
        if not self._candidates:
            raise ProposerError("no more canned candidates")
        return self._candidates.pop(0)


def _cand(model: str) -> Candidate:
    return Candidate(description=f"try {model}", changes={"model": model}, rationale="test")


def _orch(
    target: _FakeTarget,
    proposer: _FakeProposer,
    terminator: Terminator,
    memory: InMemoryMemory | None = None,
    wall: object = None,
) -> Orchestrator:
    return Orchestrator(
        target,  # type: ignore[arg-type]
        proposer,  # type: ignore[arg-type]
        LocalExecutor(),
        terminator,
        memory or InMemoryMemory(),
        data_summary="x",
        baseline_model="base.Model",
        wall=wall,  # type: ignore[arg-type]
    )


def test_runs_through_iterations_and_returns_best() -> None:
    target = _FakeTarget(baseline_score=0.70, results={"a.A": 0.72, "b.B": 0.75, "c.C": 0.73})
    proposer = _FakeProposer([_cand("a.A"), _cand("b.B"), _cand("c.C")])
    res = _orch(target, proposer, MaxIterations(3)).run()
    assert isinstance(res, RunResult)
    assert res.stopped_because == "max_iterations"
    assert len(res.history) == 3
    assert res.best is not None
    assert res.best.candidate.changes["model"] == "b.B"
    assert res.best.result is not None
    assert res.best.result.metrics is not None
    assert res.best.result.metrics.primary_value == pytest.approx(0.75)


def test_stops_at_patience_after_no_improvement() -> None:
    target = _FakeTarget(baseline_score=0.70, results={"a.A": 0.65, "b.B": 0.65})
    proposer = _FakeProposer([_cand("a.A"), _cand("b.B")])
    res = _orch(target, proposer, Composite(MaxIterations(10), Patience(2))).run()
    assert res.stopped_because == "patience"
    assert len(res.history) == 2
    assert res.best is None


def test_proposer_error_counts_toward_patience_no_history_entry() -> None:
    target = _FakeTarget()
    proposer = _FakeProposer(always_error=True)
    res = _orch(target, proposer, Composite(MaxIterations(10), Patience(2))).run()
    assert res.stopped_because == "patience"
    assert len(res.history) == 0
    assert res.best is None
    assert len(proposer.calls) == 2


def test_a_server_that_is_gone_costs_the_try_and_not_the_run() -> None:
    class Gone(_FakeProposer):
        def propose(self, **asked: Any) -> Candidate:
            found = super().propose(**asked)
            if len(self.calls) == 2:
                raise ConnectionError("the server closed the connection")
            return found

    target = _FakeTarget(baseline_score=0.70, results={"a.A": 0.72, "c.C": 0.75})
    memory = InMemoryMemory()
    proposer = Gone([_cand("a.A"), _cand("b.B"), _cand("c.C")])
    res = _orch(target, proposer, MaxIterations(3), memory).run()
    assert res.stopped_because == "max_iterations"
    assert [e.candidate.changes["model"] for e in res.history] == ["a.A", "c.C"]
    assert res.best is res.history[-1]
    (failed,) = memory.proposer_failures("fake-target")
    assert failed.error == "the server closed the connection"


def test_best_is_none_when_all_proposals_fail() -> None:
    target = _FakeTarget(baseline_score=0.70, results={"a.A": None, "b.B": None})
    proposer = _FakeProposer([_cand("a.A"), _cand("b.B")])
    res = _orch(target, proposer, MaxIterations(2)).run()
    assert res.stopped_because == "max_iterations"
    assert len(res.history) == 2
    assert all(exp.status == "failed" for exp in res.history)
    assert res.best is None


def test_current_model_updates_to_best() -> None:
    target = _FakeTarget(baseline_score=0.70, results={"a.A": 0.72, "b.B": 0.71})
    proposer = _FakeProposer([_cand("a.A"), _cand("b.B")])
    _orch(target, proposer, MaxIterations(2)).run()
    assert proposer.calls[0]["current_model"] == "base.Model"
    assert proposer.calls[1]["current_model"] == "a.A"


def test_minimize_direction_picks_lower_score() -> None:
    target = _FakeTarget(
        baseline_score=0.5,
        results={"a.A": 0.4, "b.B": 0.3, "c.C": 0.45},
        direction="minimize",
    )
    proposer = _FakeProposer([_cand("a.A"), _cand("b.B"), _cand("c.C")])
    res = _orch(target, proposer, MaxIterations(3)).run()
    assert res.best is not None
    assert res.best.candidate.changes["model"] == "b.B"
    assert res.best.result is not None
    assert res.best.result.metrics is not None
    assert res.best.result.metrics.primary_value == pytest.approx(0.3)


def test_history_grows_for_each_proposer_call() -> None:
    target = _FakeTarget(results={"a.A": 0.72, "b.B": 0.71})
    proposer = _FakeProposer([_cand("a.A"), _cand("b.B")])
    _orch(target, proposer, MaxIterations(2)).run()
    assert len(proposer.calls[0]["history"]) == 0
    assert len(proposer.calls[1]["history"]) == 1


def test_baseline_failure_returns_no_iterations() -> None:
    target = _FakeTarget(baseline_score=None)
    proposer = _FakeProposer([_cand("a.A")])
    res = _orch(target, proposer, MaxIterations(10)).run()
    assert res.stopped_because == "baseline_failed"
    assert res.history == []
    assert res.best is None
    assert len(proposer.calls) == 0


def test_orchestrator_propagates_terminator_reason() -> None:
    """The Orchestrator returns whatever stop reason the Terminator gave."""

    class _CustomReason:
        def update_and_check(self, state: LoopState) -> str | None:
            return "custom-stop"

    target = _FakeTarget(results={"a.A": 0.72})
    proposer = _FakeProposer([_cand("a.A")])
    res = _orch(target, proposer, _CustomReason()).run()
    assert res.stopped_because == "custom-stop"


def test_proposer_error_records_structured_failure_in_memory() -> None:
    target = _FakeTarget()
    proposer = _FakeProposer(always_error=True)
    memory = InMemoryMemory()
    _orch(target, proposer, Composite(MaxIterations(10), Patience(2)), memory).run()

    failures = memory.proposer_failures(target.name)
    assert len(failures) == 2
    assert failures[0].iteration == 1
    assert failures[0].current_model == "base.Model"
    assert "fake error" in failures[0].error
    assert failures[1].iteration == 2


def test_the_next_runs_proposer_never_sees_an_earlier_runs_experiments() -> None:
    target = _FakeTarget(baseline_score=0.70, results={"a.A": 0.72, "b.B": 0.73})
    memory = InMemoryMemory()

    proposer_1 = _FakeProposer([_cand("a.A")])
    _orch(target, proposer_1, MaxIterations(1), memory).run()

    proposer_2 = _FakeProposer([_cand("b.B")])
    _orch(target, proposer_2, MaxIterations(1), memory).run()

    assert proposer_2.calls[0]["history"] == []


def test_baseline_candidate_routes_through_executor_run() -> None:
    """When baseline_candidate is given, the baseline measurement uses it."""
    target = _FakeTarget(baseline_score=0.70, results={"reconstructed.M": 0.74, "a.A": 0.72})
    proposer = _FakeProposer([_cand("a.A")])
    seed = _cand("reconstructed.M")

    orch = Orchestrator(
        target,  # type: ignore[arg-type]
        proposer,  # type: ignore[arg-type]
        LocalExecutor(),
        MaxIterations(1),
        InMemoryMemory(),
        data_summary="x",
        baseline_model="reconstructed.M",
        baseline_candidate=seed,
    )
    res = orch.run()

    # Baseline came from running `seed`, not from target.baseline()
    assert res.baseline.metrics is not None
    assert res.baseline.metrics.primary_value == pytest.approx(0.74)


# ─── the serving budget is a wall on the spec lane too (Sprint 5 Day 3) ─────


def test_a_spec_winner_over_the_serving_budget_is_stamped_and_never_the_best() -> None:
    from iterate.core import serving

    def linear(_experiment: object) -> serving.ServingFacts:
        return serving.facts_from_code(None, "LogisticRegression()", n_features=3)

    prices = serving.load_prices()
    chosen = serving.profile(linear(None), 1000, prices).chosen
    assert chosen is not None
    price = chosen.usd_per_month
    target = _FakeTarget(baseline_score=0.70, results={"a.A": 0.72, "b.B": 0.75})
    proposer = _FakeProposer([_cand("a.A"), _cand("b.B")])
    wall = serving.Wall(requests_per_hour=1000, prices=prices, budget=price - 1, facts_of=linear)
    res = _orch(target, proposer, MaxIterations(2), wall=wall).run()
    assert res.best is None  # both beat the baseline, neither can be served
    assert [e.candidate.changes["over_budget"] for e in res.history] == [round(price, 2)] * 2
    assert [r.kind for r in wall.refused] == ["trained", "trained"]
    wall.budget = price + 1
    target = _FakeTarget(baseline_score=0.70, results={"a.A": 0.72})
    res = _orch(target, _FakeProposer([_cand("a.A")]), MaxIterations(1), wall=wall).run()
    assert res.best is not None
    assert "over_budget" not in res.best.candidate.changes


# ─── a try that breaks a bar is recorded and never wins (v0.8 Day 2) ─────────


class _KeptTarget:
    """A base that finds 60 of the 100 with y = yes and says yes to 60 of the other 300, an f1
    of 0.5455, and a try for each model name."""

    name = "fake-target"

    def __init__(self, tries: dict[str, tuple[int, int]]) -> None:
        self._tries = tries

    def baseline(self) -> ExperimentResult:
        return _finds(60, 60)

    def run(self, candidate: Candidate) -> ExperimentResult:
        return _finds(*self._tries[candidate.changes["model"]])


def _judged(
    judge: Judge | None, *tries: tuple[int, int], **given: Any
) -> tuple[RunResult, _FakeProposer]:
    """A run whose tries, of the models m.1, m.2 and on, find these numbers of rows."""
    named = {f"m.{n}": found for n, found in enumerate(tries, 1)}
    proposer = _FakeProposer([_cand(name) for name in named])
    parts: dict[str, Any] = {
        "terminator": MaxIterations(len(tries)),
        "memory": InMemoryMemory(),
    }
    result = Orchestrator(
        _KeptTarget(named),
        proposer,  # type: ignore[arg-type]
        LocalExecutor(),
        data_summary="x",
        baseline_model="base.Model",
        judge=judge,
        **(parts | given),
    ).run()
    return result, proposer


@pytest.mark.parametrize("before", [[(60, 40)], []], ids=["after a best", "with no best"])
def test_a_try_that_breaks_a_bar_is_never_the_best(
    before: list[tuple[int, int]], tmp_path: Path
) -> None:
    """The last two tries lose 15 and 10 of the 60 the base finds and score highest."""
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        result, proposer = _judged(
            _one_bar(),
            *before,
            (45, 0),
            (50, 0),
            memory=memory,
            terminator=Composite(MaxIterations(9), Patience(2)),
        )
        recorded = memory.history("fake-target", result.run_id)

    assert result.best is (result.history[0] if before else None)
    # Neither counts as a gain, and the next one is proposed from the model that was kept.
    assert result.stopped_because == "patience"
    assert proposer.calls[-1]["current_model"] == ("m.1" if before else "base.Model")
    assert _f1s(recorded)[-2:] == pytest.approx([90 / 145, 100 / 150])
    broke = "finds clearly fewer with y = yes than the base"
    marks = [exp.candidate.changes.get("failed_eval") for exp in recorded]
    assert marks == [None] * len(before) + [broke, broke]


def test_the_next_best_that_passes_wins() -> None:
    """The first try scores 0.6207 and is thrown out, so 0.6 has only the base to beat."""
    result, proposer = _judged(_one_bar(), (45, 0), (60, 40), (60, 50))

    assert _f1s(result.history) == pytest.approx([90 / 145, 120 / 200, 120 / 210])
    assert result.best is result.history[1]
    assert [call["current_model"] for call in proposer.calls] == ["base.Model", "base.Model", "m.2"]


def test_a_try_that_reaches_your_number_wins() -> None:
    """At least 70 of 100 were asked for and the base finds 60. The highest score finds 69."""
    result, proposer = _judged(
        _one_bar(at_least=0.7), (60, 20), (75, 150), (69, 0), (75, 120), (75, 150)
    )

    assert _f1s(result.history) == pytest.approx(
        [120 / 180, 150 / 325, 138 / 169, 150 / 295, 150 / 325]
    )
    # Both that reach it score under the base's 0.5455.
    models = [call["current_model"] for call in proposer.calls]
    assert models == ["base.Model", "base.Model", "m.2", "m.2", "m.4"]
    assert result.best is result.history[3]
    broke = result.history[2].candidate.changes["failed_eval"]
    assert broke == "finds under 70 of 100 with y = yes"


def test_a_try_that_reaches_your_number_still_has_to_fit_the_serving_budget() -> None:
    from tests.unit.test_agent_loop import _linear_wall

    _, price = _linear_wall(None)
    wall, _ = _linear_wall(price - 1)

    result, _ = _judged(_one_bar(at_least=0.7), (75, 150), wall=wall)

    assert "reached_eval" in result.history[0].candidate.changes
    assert result.best is None


@pytest.mark.parametrize(("breaks", "won", "lines"), _FAILS)
def test_a_judge_that_fails_stops_nothing(
    breaks: str,
    won: int,
    lines: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    result, said = _from_the_look_to_the_files(
        lambda judge, memory: _judged(judge, (45, 0), (60, 40), memory=memory)[0],
        breaks,
        tmp_path,
        monkeypatch,
        caplog,
    )

    assert said == lines
    assert result.stopped_because == "max_iterations"
    assert result.best is result.history[won - 1]
    assert (tmp_path / "leaderboard.csv").exists()


def test_who_paid_is_said_at_a_new_best(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="iterate.core.evals"):
        result, _ = _judged(_one_bar(), *_WHO_PAID)

    assert result.best is result.history[2]
    said = [record.getMessage() for record in caplog.records if record.name.endswith("evals")]
    assert said == _WHO_PAID_SAID


def test_a_start_that_fails_halfway_holds_no_try(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A run from another model asks the first one too, for the bars. Where that fails the run
    says no bar holds a try, so none is thrown out."""

    def boom(*_: object, **__: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("iterate.targets.model.ModelTarget.answer", boom)
    judge = _one_bar()
    judge.other_start = True

    with caplog.at_level(logging.INFO, logger="iterate.core.evals"):
        result, _ = _judged(judge, (45, 0))

    said = [record.getMessage() for record in caplog.records if record.name.endswith("evals")]
    assert said[0] == "evals: no bar holds a try in this run (RuntimeError: boom)"
    assert result.best is result.history[0]
    assert "failed_eval" not in result.history[0].candidate.changes
