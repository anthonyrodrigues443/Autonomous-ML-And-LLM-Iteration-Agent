"""Tests for the Terminator protocol + concretes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from iterate.core.terminator import (
    Composite,
    Deadline,
    LoopState,
    MaxIterations,
    Patience,
    Plateau,
    Terminator,
    TuningBudget,
    default_terminator,
)
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.core.terminator import AttemptOutcome


def _state(
    *,
    iteration: int = 1,
    outcome: AttemptOutcome = "no_improvement",
    elapsed_seconds: float = 0.0,
    last_experiment: Experiment | None = None,
) -> LoopState:
    baseline = ExperimentResult(
        experiment_id="baseline",
        metrics=Metrics(values={"f1": 0.70}, primary="f1", direction="maximize", n_samples=100),
    )
    return LoopState(
        iteration=iteration,
        baseline=baseline,
        best=None,
        last_experiment=last_experiment,
        last_attempt_outcome=outcome,
        elapsed_seconds=elapsed_seconds,
    )


def _experiment(score: float) -> Experiment:
    candidate = Candidate(description="x", changes={"model": "m"}, rationale="r")
    result = ExperimentResult(
        experiment_id="x",
        metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize", n_samples=100),
    )
    return Experiment(
        candidate=candidate, target="t", hypothesis="x", status="completed", result=result
    )


# ─── MaxIterations ─────────────────────────────────────────────────────────


def test_max_iterations_fires_at_exactly_n() -> None:
    t = MaxIterations(3)
    assert t.update_and_check(_state(iteration=1)) is None
    assert t.update_and_check(_state(iteration=2)) is None
    assert t.update_and_check(_state(iteration=3)) == "max_iterations"


def test_max_iterations_rejects_zero() -> None:
    with pytest.raises(ValueError, match="n must"):
        MaxIterations(0)


# ─── Patience ──────────────────────────────────────────────────────────────


def test_patience_counts_no_improvement_and_proposer_error() -> None:
    t = Patience(2)
    assert t.update_and_check(_state(iteration=1, outcome="no_improvement")) is None
    assert t.update_and_check(_state(iteration=2, outcome="proposer_error")) == "patience"


def test_patience_resets_on_improvement() -> None:
    t = Patience(2)
    t.update_and_check(_state(iteration=1, outcome="no_improvement"))
    t.update_and_check(_state(iteration=2, outcome="improved"))
    assert t.update_and_check(_state(iteration=3, outcome="no_improvement")) is None
    assert t.update_and_check(_state(iteration=4, outcome="no_improvement")) == "patience"


def test_patience_rejects_zero() -> None:
    with pytest.raises(ValueError, match="k must"):
        Patience(0)


def test_patience_restarts_after_it_ran_out() -> None:
    t = Patience(2)
    t.update_and_check(_state(iteration=1))
    assert t.update_and_check(_state(iteration=2)) == "patience"
    t.restart()
    assert t.update_and_check(_state(iteration=3)) is None
    assert t.update_and_check(_state(iteration=4)) == "patience"


# ─── Deadline ──────────────────────────────────────────────────────────────


def test_deadline_fires_when_budget_reached() -> None:
    t = Deadline(seconds=1.0)
    assert t.update_and_check(_state(elapsed_seconds=0.5)) is None
    assert t.update_and_check(_state(elapsed_seconds=1.0)) == "deadline"


def test_deadline_rejects_non_positive() -> None:
    with pytest.raises(ValueError, match="seconds must"):
        Deadline(0)


# ─── Plateau ───────────────────────────────────────────────────────────────


def test_plateau_needs_window_filled_then_fires_on_tight_spread() -> None:
    t = Plateau(window=3, epsilon=0.01)
    assert (
        t.update_and_check(_state(outcome="improved", last_experiment=_experiment(0.700))) is None
    )
    assert (
        t.update_and_check(_state(outcome="no_improvement", last_experiment=_experiment(0.701)))
        is None
    )
    # 3rd succeeded score fills the window; spread 0.002 < epsilon 0.01 → plateau.
    assert (
        t.update_and_check(_state(outcome="no_improvement", last_experiment=_experiment(0.702)))
        == "plateau"
    )


def test_plateau_does_not_fire_with_wide_spread() -> None:
    t = Plateau(window=2, epsilon=0.01)
    t.update_and_check(_state(outcome="improved", last_experiment=_experiment(0.70)))
    assert t.update_and_check(_state(outcome="improved", last_experiment=_experiment(0.80))) is None


def test_plateau_ignores_proposer_error_and_failed_results() -> None:
    t = Plateau(window=2, epsilon=0.01)
    t.update_and_check(_state(outcome="improved", last_experiment=_experiment(0.70)))
    # Proposer error — last_experiment is None; should be ignored, window not advanced.
    assert t.update_and_check(_state(outcome="proposer_error", last_experiment=None)) is None
    # A succeeded score of 0.705 (window now has [0.70, 0.705], spread 0.005 < 0.01).
    assert (
        t.update_and_check(_state(outcome="improved", last_experiment=_experiment(0.705)))
        == "plateau"
    )


def test_plateau_rejects_invalid_args() -> None:
    with pytest.raises(ValueError, match="window must"):
        Plateau(window=1, epsilon=0.01)
    with pytest.raises(ValueError, match="epsilon must"):
        Plateau(window=2, epsilon=-0.1)


# ─── Composite ─────────────────────────────────────────────────────────────


def test_composite_returns_first_fired_reason() -> None:
    c = Composite(MaxIterations(1), Patience(5))
    # MaxIterations fires at iteration 1; Patience hasn't accumulated enough.
    assert c.update_and_check(_state(iteration=1, outcome="no_improvement")) == "max_iterations"


class _Spy:
    def __init__(self) -> None:
        self.calls = 0

    def update_and_check(self, state: LoopState) -> str | None:
        self.calls += 1
        return None


def test_composite_calls_all_children_even_after_early_fire() -> None:
    spy = _Spy()
    c = Composite(MaxIterations(1), spy)
    c.update_and_check(_state(iteration=1))
    assert spy.calls == 1  # the spy was still called even though MaxIterations fired


def test_composite_counts_what_is_left() -> None:
    t = Composite(MaxIterations(9), Patience(2), MaxIterations(3))
    assert [t.left(done) for done in range(5)] == [3, 2, 1, 0, 0]
    assert Composite(Patience(2)).left(1) is None


def test_composite_restarts_patience_and_nothing_else() -> None:
    t = Composite(MaxIterations(4), Patience(2))
    t.update_and_check(_state(iteration=1))
    t.restart()
    assert t.update_and_check(_state(iteration=2)) is None
    assert t.update_and_check(_state(iteration=3)) == "patience"
    t.restart()
    assert t.update_and_check(_state(iteration=4)) == "max_iterations"


def test_composite_rejects_empty() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Composite()


# ─── Factory + Protocol conformance ────────────────────────────────────────


def test_default_terminator_composes_max_iter_and_patience() -> None:
    t = default_terminator(max_iterations=5, patience=2)
    t.update_and_check(_state(iteration=1, outcome="no_improvement"))
    assert t.update_and_check(_state(iteration=2, outcome="no_improvement")) == "patience"


def test_default_terminator_optionally_includes_deadline() -> None:
    t = default_terminator(max_iterations=10, patience=10, deadline_seconds=1.0)
    assert t.update_and_check(_state(iteration=1, elapsed_seconds=1.5)) == "deadline"


def test_all_concretes_satisfy_the_protocol() -> None:
    assert isinstance(MaxIterations(1), Terminator)
    assert isinstance(Patience(1), Terminator)
    assert isinstance(Deadline(1.0), Terminator)
    assert isinstance(Plateau(2, 0.01), Terminator)
    assert isinstance(Composite(MaxIterations(1)), Terminator)
    assert isinstance(TuningBudget(lambda: None), Terminator)


# ─── TuningBudget ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("reason", [None, "tuning_budget", "provider_spend_limit"])
def test_tuning_budget_says_what_the_ledger_says(reason: str | None) -> None:
    asked: list[int] = []

    def stop_reason() -> str | None:
        asked.append(1)
        return reason

    t = TuningBudget(stop_reason)

    assert t.update_and_check(_state(iteration=1)) == reason
    assert t.update_and_check(_state(iteration=2)) == reason
    assert len(asked) == 2  # read afresh every iteration, never remembered


def test_default_terminator_adds_the_tuning_budget_only_when_given() -> None:
    t = default_terminator(max_iterations=10, patience=10, tuning=lambda: "tuning_budget")
    assert t.update_and_check(_state(iteration=1, outcome="improved")) == "tuning_budget"

    t = default_terminator(max_iterations=10, patience=10)
    assert t.update_and_check(_state(iteration=1, outcome="improved")) is None


@pytest.mark.parametrize(
    ("max_iterations", "patience"),
    [(1, 10), (10, 1), (1, 1)],
)
def test_the_tuning_budget_names_a_stop_patience_or_the_last_iteration_also_makes(
    max_iterations: int, patience: int
) -> None:
    """A session the budget cut counts as a miss, so patience or max_iterations can fire
    on the same iteration: the money's stop keeps the label, and the others still count."""
    t = default_terminator(
        max_iterations=max_iterations, patience=patience, tuning=lambda: "tuning_budget"
    )
    assert t.update_and_check(_state(iteration=1, outcome="no_improvement")) == "tuning_budget"


def test_the_other_stops_still_count_while_the_budget_holds() -> None:
    t = default_terminator(max_iterations=2, patience=10, tuning=lambda: None)
    assert t.update_and_check(_state(iteration=1)) is None
    assert t.update_and_check(_state(iteration=2)) == "max_iterations"


def _ledger(tmp_path: Path, *, cap: float | None) -> object:
    import uuid

    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import SpendLedger

    # A token of its own: this process keeps what it knows of a run by its token.
    return SpendLedger.open(
        AnswerCache(tmp_path / "answers.db"),
        uuid.uuid4().hex,
        provider="groq",
        model="qwen/qwen3.8-27b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=1.0,
        prices_read_on="2026-09-30",
        budget_usd=cap,
        cap_usd=cap,
        reserve_usd=0.0,
        call_usd=0.001,
    )


def test_the_run_stops_for_the_tuning_budget_when_another_experiment_cannot_be_paid(
    tmp_path: Path,
) -> None:
    from iterate.core.spend import SpendLedger

    ledger = _ledger(tmp_path, cap=1.0)
    assert isinstance(ledger, SpendLedger)
    ledger.set_pass_size(100)
    t = default_terminator(max_iterations=10, patience=10, tuning=ledger.stop_reason)
    # 100 calls at $0.001 fit under $1 with nothing spent.
    assert t.update_and_check(_state(iteration=1, outcome="improved")) is None

    ledger.record("groq|api.groq.com/openai/v1", "qwen/qwen3.8-27b", 950_000, 0)
    # $0.95 spent, at $0.95 a call measured: one more experiment is far past the cap.
    assert t.update_and_check(_state(iteration=2, outcome="improved")) == "tuning_budget"
    assert ledger.stopped() is not None


def test_the_run_stops_for_the_providers_spend_limit(tmp_path: Path) -> None:
    from iterate.core.spend import SpendLedger

    ledger = _ledger(tmp_path, cap=None)
    assert isinstance(ledger, SpendLedger)
    t = default_terminator(max_iterations=10, patience=10, tuning=ledger.stop_reason)
    assert t.update_and_check(_state(iteration=1, outcome="improved")) is None

    ledger.stop("provider_spend_limit", "the provider says this account's spend limit is reached")
    assert t.update_and_check(_state(iteration=2, outcome="improved")) == "provider_spend_limit"
