"""Tests for the supervised agent loop (Supervisor + Coder), with fakes."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import io
import json
import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml
from rich.console import Console

from iterate import cli
from iterate.core import codegen, dossier
from iterate.core.agent_loop import _own_code, _winning_code, run_supervised
from iterate.core.coder import Cell, CodingResult
from iterate.core.critic import Verdict
from iterate.core.evals import Bar, Evals, Judge, Look
from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.prompting import Prompt
from iterate.core.supervisor import SupervisorDecision
from iterate.core.terminator import Composite, MaxIterations, Patience
from iterate.deliver import prompt_record
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from tests.unit import evals_fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.memory import Memory
    from iterate.core.orchestrator import RunResult

pytestmark = pytest.mark.unit


def _result(score: float) -> ExperimentResult:
    return ExperimentResult(
        experiment_id="x",
        metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize", n_samples=100),
    )


class _FakeTarget:
    name = "tabular-model"

    def baseline(self) -> ExperimentResult:
        return _result(0.50)  # the bar to beat

    def run(self, candidate: object) -> ExperimentResult:  # pragma: no cover - unused
        raise NotImplementedError


class _FakeSupervisor:
    def __init__(self, decisions: list[SupervisorDecision]) -> None:
        self._decisions = list(decisions)
        self.seen_history_lens: list[int] = []
        self.seen_carried: list[object] = []

    def decide(
        self, *, data_summary: str, baseline: object, history: list,
        carried_best: object = None, found: str = "",
    ) -> SupervisorDecision:
        self.seen_history_lens.append(len(history))
        self.seen_carried.append(carried_best)
        return self._decisions.pop(0)


class _FakeCoder:
    def __init__(self, result: ExperimentResult, predictions_sha256: str | None = None) -> None:
        self._result = result
        self._digest = predictions_sha256
        self.seen_kwargs: list[dict] = []

    def run(
        self, *, dataset: object, brief: str, experiment_id: str,
        starting_code: str | None = None, starting_score: float | None = None,
        brief_markers: object = None, seen_digests: frozenset | None = None,
    ) -> CodingResult:
        self.seen_kwargs.append(
            {"brief_markers": brief_markers, "seen_digests": seen_digests}
        )
        cells = [
            Cell("# preamble", "loaded", "", None, "preamble"),
            Cell("model.fit(); to_csv('predictions.csv')", "ok", "", None, "agent"),
        ]
        return CodingResult(result=self._result, cells=cells, predictions_sha256=self._digest)


def _loop(supervisor: object, coders: list[_FakeCoder], terminator: object,
          on_experiment=None, summarizer=None, memory=None, controller=None, wall=None,
          critic=None):
    it = iter(coders)
    return run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=supervisor,  # type: ignore[arg-type]
        make_coder=lambda: next(it),  # type: ignore[arg-type,return-value]
        terminator=terminator,  # type: ignore[arg-type]
        memory=memory if memory is not None else InMemoryMemory(),
        data_summary="d",
        summarizer=summarizer,
        critic=critic,
        on_experiment=on_experiment,
        controller=controller,
        wall=wall,
    )


@pytest.mark.parametrize(
    ("target", "told"), [("tabular-model", [0.50, 0.50, 0.60]), ("prompt", [None, None, 0.60])]
)
def test_while_a_table_has_no_best_a_try_is_held_against_the_base(
    monkeypatch: pytest.MonkeyPatch, target: str, told: list[float | None]
) -> None:
    """The Critic called a first try a suspicious gain that had lost to the base."""
    monkeypatch.setattr(_FakeTarget, "name", target)
    held: list[float | None] = []

    class _Holds:
        def review(self, experiment: Experiment, *, previous_best: float | None) -> Verdict:
            held.append(previous_best)
            return Verdict()

    sup = _FakeSupervisor([SupervisorDecision(False, t, f"try {t}") for t in "abc"])
    coders = [_FakeCoder(_result(score)) for score in (0.40, 0.60, 0.61)]
    _loop(sup, coders, MaxIterations(3), critic=_Holds())
    assert held == told


def test_loop_runs_experiments_and_tracks_best() -> None:
    sup = _FakeSupervisor(
        [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
    )
    result = _loop(sup, [_FakeCoder(_result(0.60)), _FakeCoder(_result(0.55))], MaxIterations(2))
    assert result.stopped_because == "max_iterations"
    assert len(result.history) == 2
    # each experiment reaches the supervisor exactly once (memory only, no double-count)
    assert sup.seen_history_lens == [0, 1]
    # the loop's carried best is handed to the supervisor for brief grounding
    assert sup.seen_carried[0] is None
    assert sup.seen_carried[1] is result.history[0]
    assert result.best is not None
    assert result.best.result.metrics.primary_value == 0.60  # the better of the two, beats baseline
    # the session cells are stored on the candidate for the notebook
    assert result.best.candidate.changes["cells"][0]["source"] == "preamble"


class _ExplodingCoder:
    def run(self, **kwargs: object) -> CodingResult:
        raise TimeoutError("backend timed out after retries")


def test_a_crashing_coder_fails_the_iteration_not_the_run() -> None:
    sup = _FakeSupervisor(
        [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
    )
    result = _loop(
        sup, [_ExplodingCoder(), _FakeCoder(_result(0.60))], MaxIterations(2)  # type: ignore[list-item]
    )
    # iteration 1 exploded mid-experiment; the loop survived and iteration 2 scored
    assert result.stopped_because == "max_iterations"
    assert result.best is not None
    assert result.best.result.metrics.primary_value == 0.60


class _InterruptingSupervisor:
    """Briefs once, then raises Ctrl-C on the next decision — like a user hitting
    Ctrl-C after the first experiment finished."""

    def __init__(self, first: SupervisorDecision) -> None:
        self._first = first
        self._calls = 0

    def decide(
        self, *, data_summary: str, baseline: object, history: list,
        carried_best: object = None,
    ) -> SupervisorDecision:
        self._calls += 1
        if self._calls == 1:
            return self._first
        raise KeyboardInterrupt


@pytest.mark.parametrize("reader", ["summarizer", "critic"])
def test_a_ctrl_c_while_a_finished_try_is_read_keeps_the_try(
    reader: str, caplog: pytest.LogCaptureFixture
) -> None:
    class _Pressed:
        def summarize(self, experiment: Experiment) -> None:
            raise KeyboardInterrupt

        def review(self, experiment: Experiment, *, previous_best: float | None) -> None:
            raise KeyboardInterrupt

    mem = InMemoryMemory()
    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")] * 3)
    coders = [_FakeCoder(_result(0.60)), _FakeCoder(_result(0.61))]
    result = _loop(sup, coders, MaxIterations(3), memory=mem, **{reader: _Pressed()})

    assert result.stopped_because == "interrupted"
    assert [e.result.metrics.primary_value for e in result.history] == [0.60]
    assert result.best is result.history[0]
    assert [e.id for e in mem.history("tabular-model")] == [result.best.id]
    unread = "iteration 1 is done and kept, though the Critic had not read it"
    assert (unread in caplog.text) is (reader == "critic")


@pytest.mark.parametrize("reader", ["summarizer", "critic"])
def test_a_typed_stop_while_a_finished_try_is_read_finds_its_score(reader: str) -> None:
    """It ends the run at once from what stands there, which is no best yet."""
    from iterate.core.critic import Verdict
    from iterate.core.interactive import RunController

    ctrl, found = RunController(), []

    class _Typed:
        def summarize(self, experiment: Experiment) -> None:
            assert ctrl.snapshot is not None
            found.append(ctrl.snapshot())

        def review(self, experiment: Experiment, *, previous_best: float | None) -> Verdict:
            self.summarize(experiment)
            return Verdict()

    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    coders = [_FakeCoder(_result(0.60))]
    result = _loop(sup, coders, MaxIterations(1), controller=ctrl, **{reader: _Typed()})

    at_the_stop: Any = found[0]
    assert [e.result.metrics.primary_value for e in at_the_stop.history] == [0.60]
    assert at_the_stop.best is None
    assert result.best is result.history[0]
    assert len(result.history) == 1


def test_ctrl_c_finalizes_the_run_and_keeps_what_it_earned() -> None:
    mem = InMemoryMemory()
    sup = _InterruptingSupervisor(SupervisorDecision(False, "a", "try a"))
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(5), memory=mem)
    # the interrupt exits cleanly, not as a stack trace
    assert result.stopped_because == "interrupted"
    # the one experiment that finished before Ctrl-C is kept, with its best tracked
    assert len(result.history) == 1
    assert result.best is not None
    assert result.best.result.metrics.primary_value == 0.60
    # memory is finalized (not left dangling) so the run reads as "interrupted" on disk
    assert mem._runs[result.run_id]["stopped_because"] == "interrupted"


def test_a_prompt_run_hands_the_supervisor_this_run_alone() -> None:
    """The prompt dead-lever guard counts this run's losses: an earlier run memory files
    under the same name reaches neither this_run nor the history."""
    mem = InMemoryMemory()
    earlier = mem.start_run(_FakeTarget.name, _result(0.50))
    mem.record(
        earlier,
        Experiment(
            candidate=Candidate(description="few-shot", changes={"code": "x"}, rationale="r"),
            target=_FakeTarget.name,
            hypothesis="next: few-shot: add three examples",
            status="completed",
            result=_result(0.40),
        ),
    )
    seen: list[dict[str, object]] = []

    class _Seeing:
        def decide(self, **kw: object) -> SupervisorDecision:
            seen.append(kw)
            return SupervisorDecision(False, "few-shot", "next: few-shot: add three examples")

    coders = iter([_FakeCoder(_result(0.60)), _FakeCoder(_result(0.55))])
    result = run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Seeing(),  # type: ignore[arg-type]
        make_coder=lambda: next(coders),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(2),
        memory=mem,
        data_summary="d",
        family="prompt",
    )
    assert [kw["this_run"] for kw in seen] == [[], result.history[:1]]
    assert [e.id for e in seen[1]["history"]] == [result.history[0].id]  # type: ignore[attr-defined]


def test_ctrl_c_during_the_very_first_decision_still_finalizes() -> None:
    # Ctrl-C before any experiment finished: empty history, run still finalized.
    mem = InMemoryMemory()
    sup = _InterruptingSupervisor(SupervisorDecision(False, "a", "try a"))
    sup._calls = 1  # force the next decide() to interrupt immediately
    result = _loop(sup, [], MaxIterations(5), memory=mem)
    assert result.stopped_because == "interrupted"
    assert result.history == []
    assert result.best is None
    assert mem._runs[result.run_id]["stopped_because"] == "interrupted"


def test_on_experiment_hook_fires_per_finished_experiment() -> None:
    sup = _FakeSupervisor(
        [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
    )
    seen: list[tuple[bool, str]] = []

    def hook(*, experiment, baseline, is_best, run_id) -> None:  # type: ignore[no-untyped-def]
        assert baseline.metrics is not None  # the bar is handed along
        seen.append((is_best, run_id))

    _loop(sup, [_FakeCoder(_result(0.60)), _FakeCoder(_result(0.55))], MaxIterations(2), hook)
    # called once per experiment, the moment it finished; only the winner is best
    assert [b for b, _ in seen] == [True, False]
    assert len({rid for _, rid in seen}) == 1  # both carry the same run id


def test_a_failing_on_experiment_hook_does_not_kill_the_run() -> None:
    sup = _FakeSupervisor(
        [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
    )

    def hook(**kwargs) -> None:  # type: ignore[no-untyped-def]
        raise OSError("disk full")  # a deliverable write failing mid-run

    result = _loop(sup, [_FakeCoder(_result(0.60)), _FakeCoder(_result(0.55))], MaxIterations(2), hook)
    assert result.stopped_because == "max_iterations"  # the run survived both failures
    assert len(result.history) == 2


def test_summarizer_digest_is_attached_to_recorded_experiments() -> None:
    from iterate.core.memory import InMemoryMemory
    from iterate.schemas.experiment import ExperimentDigest

    class _FakeSummarizer:
        def __init__(self) -> None:
            self.seen = 0

        def summarize(self, experiment) -> ExperimentDigest:  # type: ignore[no-untyped-def]
            self.seen += 1
            return ExperimentDigest(techniques=["OneHotEncoder"], score=0.60,
                                    takeaway="try target encoding")

    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    summ = _FakeSummarizer()
    mem = InMemoryMemory()
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1),
                   summarizer=summ, memory=mem)
    assert summ.seen == 1  # the finished experiment was summarized once
    assert result.best is not None
    assert result.best.digest is not None
    assert result.best.digest.takeaway == "try target encoding"
    # and it persisted into memory, so the NEXT supervisor would read it
    assert mem.history("tabular-model")[0].digest is not None


def test_a_failing_summarizer_does_not_kill_the_run() -> None:
    class _BoomSummarizer:
        def summarize(self, experiment) -> object:  # type: ignore[no-untyped-def]
            raise RuntimeError("summarizer exploded")

    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), summarizer=_BoomSummarizer())
    assert result.best is not None  # run survived; experiment recorded without a digest
    assert result.best.digest is None


def test_a_stop_the_code_makes_ends_the_loop_at_once_under_its_own_reason() -> None:
    mem = InMemoryMemory()
    sup = _FakeSupervisor(
        [SupervisorDecision(True, "over the serving budget", "", stopped_because="over_budget")]
    )
    result = _loop(sup, [], MaxIterations(5), memory=mem)
    assert result.stopped_because == "over_budget"
    assert result.history == []
    assert result.best is None
    assert mem._runs[result.run_id]["stopped_because"] == "over_budget"


def test_a_stop_cannot_be_made_without_the_harness_naming_why() -> None:
    with pytest.raises(ValueError, match="stopped_because"):
        SupervisorDecision(True, "", "")
    with pytest.raises(ValueError, match="stopped_because"):
        SupervisorDecision(stop=True, title="t", brief="next: x")


def _exp_with_cells(cells: list[Cell]) -> Experiment:
    return Experiment(
        candidate=Candidate(
            description="d",
            changes={"cells": [c.__dict__ for c in cells]},
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        result=_result(0.6),
    )


def test_winning_code_concatenates_successful_staged_cells() -> None:
    # a staged session: prepare -> (errored attempt) -> model -> submit.
    # carry-forward keeps the successful cells in order and drops the errored one.
    best = _exp_with_cells(
        [
            Cell("# preamble", "", "", None, "preamble"),
            Cell("X_tr = prepare(X_train)", "shape (100, 8)", "", None, "agent"),
            Cell("model.fit(broken)", "", "", "NameError: broken", "agent"),
            Cell("print(validation_f1)", "0.61", "", None, "agent"),
            Cell("write_predictions()", "wrote 100", "", None, "agent"),
        ]
    )
    code = _winning_code(best)
    assert code is not None
    assert "X_tr = prepare(X_train)" in code
    assert "write_predictions()" in code
    assert "model.fit(broken)" not in code  # the errored cell is dropped
    assert "# preamble" not in code  # only agent cells carry forward
    # order preserved: prepare before submit
    assert code.index("X_tr = prepare") < code.index("write_predictions")


def test_winning_code_leaves_out_a_cell_that_was_stopped_or_ended_python() -> None:
    best = _exp_with_cells(
        [
            Cell("X_tr = prepare(X_train)", "shape (100, 8)", "", None, "agent"),
            Cell("search.fit(X_tr, y_tr)", "", "", None, "agent", timed_out=True),
            Cell("svm.fit(X_tr, y_tr)", "", "", None, "agent", timed_out=True, ended=True),
            Cell("write_predictions()", "wrote 100", "", None, "agent"),
        ]
    )
    best.candidate.changes["cells"] = [
        {**cell, "timed_out": cell["code"].endswith("fit(X_tr, y_tr)")}
        for cell in best.candidate.changes["cells"]
    ]
    assert _winning_code(best) == "X_tr = prepare(X_train)\n\nwrite_predictions()"


@pytest.mark.parametrize("how", [{"timed_out": True}, {"error": "NameError: pred_final"}])
def test_winning_code_keeps_what_made_the_answers_of_a_cell_that_did_not_end_well(
    how: dict[str, Any],
) -> None:
    """Up to the write: not the search behind it, nor the line that failed."""
    pipeline = "forest.fit(X_tr, y_tr)\nforest.write()\nsearch.fit(X_tr, y_tr)"
    best = _exp_with_cells(
        [
            Cell("X_tr = prepare(X_train)\n", "shape (100, 8)", "", None, "agent"),
            Cell("boost.fit(X_tr, y_tr)", "", "", None, "agent", timed_out=True),
            replace(Cell(pipeline, "", "", None, "agent", counts=2), **how),
        ]
    )
    assert _winning_code(best) == (
        "X_tr = prepare(X_train)\n\n\nforest.fit(X_tr, y_tr)\nforest.write()"
    )


def test_an_own_network_goes_on_with_what_counts_of_its_cells() -> None:
    fails = "NAME = 'efficientnet_b0'\nprint(nope)"
    best = _exp_with_cells(
        [
            Cell("print(nope)", "", "", "NameError: nope", "agent"),
            Cell(fails, "", "", "NameError: nope", "agent", counts=1),
            Cell("train(epochs=30)", "", "", None, "agent", timed_out=True),
            Cell("net = train(epochs=3)", "val 0.95", "", None, "agent"),
        ]
    )
    best.candidate.changes["recipe"] = {"model": "efficientnet_b0", "image_size": 64}
    cells: Any = best.candidate.changes["cells"]
    ran = "NAME = 'efficientnet_b0'\n\nnet = train(epochs=3)"
    submit = Cell("submit_probabilities(probs(net), model=NAME)", "", "", None, "agent")
    best.candidate.changes["cells"] = [*cells, submit.__dict__]
    assert _own_code(best) == f"{ran}\n\n{submit.code}"

    then_more = replace(submit, code=f"{submit.code}\ntrain(epochs=9)", timed_out=True, counts=1)
    best.candidate.changes["cells"] = [*cells, then_more.__dict__]
    assert _own_code(best) == f"{ran}\n\n{submit.code}"


def test_a_statement_that_did_not_run_to_its_end_is_handed_on_with_a_word_on_it() -> None:
    loop = "net = Net()\nfor epoch in range(30):\n    train(net)\nprint('done')"
    cut = Cell(loop, "", "", None, "agent", timed_out=True, counts=3).__dict__ | {"half_done": True}
    best = _exp_with_cells([Cell("submit(net)", "", "", None, "agent")])
    cells: Any = best.candidate.changes["cells"]
    best.candidate.changes["cells"] = [cut, *cells]
    assert _winning_code(best) == (
        "net = Net()\nfor epoch in range(30):\n    train(net)\n"
        "# That did not run to its end. What it had made by then is used below.\n\nsubmit(net)"
    )


def test_winning_code_is_none_without_a_best() -> None:
    assert _winning_code(None) is None


def test_loop_hands_every_prior_digest_and_brief_markers_to_the_next_session() -> None:
    # EVERY prior submission's hash + the brief's lever markers reach the next
    # coder, powering the in-session no-op gates — a run wasted 4 iterations on
    # sibling duplicates when only the best's digest was checked.
    sup = _FakeSupervisor([
        SupervisorDecision(False, "a", "try a"),
        SupervisorDecision(False, "b", "next: imbalance-or-threshold: set class_weight."),
        SupervisorDecision(False, "c", "try c"),
    ])
    coder1 = _FakeCoder(_result(0.60), predictions_sha256="digest-one")
    coder2 = _FakeCoder(_result(0.55), predictions_sha256="digest-two")  # NOT the best
    coder3 = _FakeCoder(_result(0.50))
    _loop(sup, [coder1, coder2, coder3], MaxIterations(3))
    # iteration 1: nothing submitted yet; brief names no lever class
    assert coder1.seen_kwargs[0] == {"brief_markers": (), "seen_digests": frozenset()}
    # iteration 2: the first digest is handed over; the named class maps to markers
    kwargs = coder2.seen_kwargs[0]
    assert kwargs["seen_digests"] == frozenset({"digest-one"})
    assert "class_weight" in kwargs["brief_markers"]
    # iteration 3: BOTH prior digests, including the non-best sibling's
    assert coder3.seen_kwargs[0]["seen_digests"] == frozenset({"digest-one", "digest-two"})


def test_a_duplicate_submission_is_stamped_on_the_recorded_experiment() -> None:
    # the loop knows the digest matched an earlier submission; the stamp is what the
    # supervisor's history renders as "duplicate — no new information".
    sup = _FakeSupervisor(
        [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
    )
    coder1 = _FakeCoder(_result(0.60), predictions_sha256="same-bytes")
    coder2 = _FakeCoder(_result(0.60), predictions_sha256="same-bytes")
    result = _loop(sup, [coder1, coder2], MaxIterations(2))
    assert "duplicate_submission" not in result.history[0].candidate.changes
    assert result.history[1].candidate.changes["duplicate_submission"] is True


def test_an_unexecuted_commissioned_lever_is_stamped_on_the_experiment() -> None:
    # run 13 i3/i6: the brief commissioned a lever that never ran successfully; the
    # recorded score is the carried pipeline's and must be labeled as such.
    class _SkippingCoder:
        def run(self, *, dataset, brief, experiment_id, starting_code=None, starting_score=None,
                brief_markers=None, seen_digests=None):
            cells = [
                Cell("# preamble", "loaded", "", None, "preamble"),
                Cell("model = HGB().fit(Xa, ya)  # rebuild only", "ok", "", None, "agent"),
                Cell("to_csv('predictions.csv')", "wrote", "", None, "agent"),
            ]
            return CodingResult(result=_result(0.60), cells=cells)

    sup = _FakeSupervisor([
        SupervisorDecision(False, "w", "next: imbalance-or-threshold: set class_weight balanced.")
    ])
    result = _loop(sup, [_SkippingCoder()], MaxIterations(1))  # type: ignore[list-item]
    assert result.history[0].candidate.changes["lever_unmeasured"] is True


def test_an_executed_lever_is_not_stamped() -> None:
    class _ComplyingCoder:
        def run(self, *, dataset, brief, experiment_id, starting_code=None, starting_score=None,
                brief_markers=None, seen_digests=None):
            cells = [
                Cell("# preamble", "loaded", "", None, "preamble"),
                Cell("model = HGB(class_weight='balanced').fit(Xa, ya)", "ok", "", None, "agent"),
                Cell("to_csv('predictions.csv')", "wrote", "", None, "agent"),
            ]
            return CodingResult(result=_result(0.60), cells=cells)

    sup = _FakeSupervisor([
        SupervisorDecision(False, "w", "next: imbalance-or-threshold: set class_weight balanced.")
    ])
    result = _loop(sup, [_ComplyingCoder()], MaxIterations(1))  # type: ignore[list-item]
    assert "lever_unmeasured" not in result.history[0].candidate.changes


def test_fabricated_helped_claims_about_an_unexecuted_lever_are_dropped() -> None:
    # run 16 i4: class_weight never reached a constructor, yet the digest claimed an
    # "implied weighting" win — which re-queued the dead lever via the knowledge
    # channel. The machine verdict overrides the narrative.
    from iterate.schemas.experiment import ExperimentDigest

    class _FabricatingSummarizer:
        def summarize(self, experiment):  # type: ignore[no-untyped-def]
            return ExperimentDigest(
                techniques=["HistGradientBoosting"], score=0.6254,
                what_helped=["implied class_weight weighting improved from 0.5568",
                             "target encoding of the Contract column: small gain"],
                what_hurt=[], data_insights=[], takeaway="t",
            )

    class _SkippingCoder:
        def run(self, *, dataset, brief, experiment_id, starting_code=None, starting_score=None,
                brief_markers=None, seen_digests=None):
            cells = [
                Cell("# preamble", "loaded", "", None, "preamble"),
                Cell("model = HGB().fit(Xa, ya)  # never applies the lever", "ok", "", None, "agent"),
                Cell("to_csv('predictions.csv')", "wrote", "", None, "agent"),
            ]
            return CodingResult(result=_result(0.6254), cells=cells)

    sup = _FakeSupervisor([
        SupervisorDecision(False, "w", "next: imbalance-or-threshold: set class_weight balanced.")
    ])
    result = _loop(sup, [_SkippingCoder()], MaxIterations(1), summarizer=_FabricatingSummarizer())  # type: ignore[list-item]
    exp = result.history[0]
    assert exp.candidate.changes["lever_unmeasured"] is True
    assert exp.digest is not None
    # the fabricated lever claim is gone; the unrelated claim survives
    assert exp.digest.what_helped == ["target encoding of the Contract column: small gain"]


def test_a_duplicate_submissions_helped_claims_are_stripped() -> None:
    # run 17 i9: a byte-dup's Findings claimed a settled optimization as the
    # session's own win. Nothing raised a score on an identical submission.
    from iterate.schemas.experiment import ExperimentDigest

    class _MisattributingSummarizer:
        def summarize(self, experiment):  # type: ignore[no-untyped-def]
            return ExperimentDigest(
                techniques=["HistGradientBoosting"], score=0.6311,
                what_helped=["grid search: 0.6387 -> 0.6625"],
                what_hurt=["min_samples_leaf tuning: val 0.6534, below best"],
                data_insights=[], takeaway="t",
            )

    sup = _FakeSupervisor(
        [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
    )
    coder1 = _FakeCoder(_result(0.6311), predictions_sha256="same-bytes")
    coder2 = _FakeCoder(_result(0.6311), predictions_sha256="same-bytes")
    result = _loop(sup, [coder1, coder2], MaxIterations(2), summarizer=_MisattributingSummarizer())
    dup = result.history[1]
    assert dup.candidate.changes["duplicate_submission"] is True
    assert dup.digest is not None
    assert dup.digest.what_helped == []  # the misattributed win is gone
    assert dup.digest.what_hurt == ["min_samples_leaf tuning: val 0.6534, below best"]  # the loss survives


def test_a_floor_banked_experiment_records_the_fallback_code_in_its_fingerprint() -> None:
    # the recorded changes["code"] feeds the lever ledger, the technique scoreboard,
    # and the grounded brief — when the score came from the harness floor, the
    # score-bearing fallback pipeline must be in it, not the dead-end cells alone.
    class _RescuedCoder:
        def run(self, *, dataset, brief, experiment_id, starting_code=None, starting_score=None,
                brief_markers=None, seen_digests=None):
            cells = [
                Cell("# preamble", "loaded", "", None, "preamble"),
                Cell("GridSearchCV(...)  # never submitted", "", "", "timeout", "agent"),
                Cell("hgb_floor_submit()", "banked", "", None, "fallback"),
            ]
            return CodingResult(result=_result(0.58), cells=cells)

    sup = _FakeSupervisor([SupervisorDecision(False, "tuning", "try tuning")])
    result = _loop(sup, [_RescuedCoder()], MaxIterations(1))  # type: ignore[list-item]
    assert result.best is not None
    code = result.best.candidate.changes["code"]
    assert "hgb_floor_submit()" in code  # the pipeline that actually scored
    assert "GridSearchCV" in code  # what the agent tried stays visible too


def test_a_cell_that_timed_out_or_ended_python_is_stored_with_its_mark_and_counted() -> None:
    class _SlowCoder:
        def run(self, **_: object) -> CodingResult:
            cells = [
                Cell("# preamble", "loaded", "", None, "preamble"),
                Cell("GridSearchCV(...).fit(X_tr, y_tr)", "", "", None, "agent", timed_out=True),
                Cell("svm.fit(X_tr)", "", "", None, "agent", timed_out=True, ended=True),
                Cell("model.fit(broken)", "", "", "NameError: broken", "agent"),
                Cell("to_csv('predictions.csv')", "wrote", "", None, "agent"),
            ]
            return CodingResult(result=_result(0.58), cells=cells)

    sup = _FakeSupervisor([SupervisorDecision(False, "tuning", "try tuning")])
    exp = _loop(sup, [_SlowCoder()], MaxIterations(1)).history[0]  # type: ignore[list-item]

    marks = [(c["timed_out"], c["ended"]) for c in exp.candidate.changes["cells"]]
    assert marks == [(False, False), (True, False), (True, True), (False, False), (False, False)]
    assert dossier.build(exp).render().endswith(
        "session: 4 cells, 1 errored, 1 timed out, 1 ended Python"
    )


def test_winning_code_keeps_a_fallback_floor_submit() -> None:
    # a session whose submission came from the harness fallback: the fallback cell IS
    # the pipeline that produced the recorded score, so it carries forward too.
    best = _exp_with_cells(
        [
            Cell("# preamble", "", "", None, "preamble"),
            Cell("X_tr = prepare(X_train)", "shape (100, 8)", "", None, "agent"),
            Cell("model.fit(broken)", "", "", "NameError: broken", "agent"),
            Cell("hgb_floor_submit()", "banked", "", None, "fallback"),
        ]
    )
    code = _winning_code(best)
    assert code is not None
    assert "hgb_floor_submit()" in code
    assert "model.fit(broken)" not in code  # errored agent cell still dropped


# ─── Interactive controller wiring (v0.3) ────────────────────────────────────


class _GuidedSupervisor(_FakeSupervisor):
    """A fake that also records the interactive kwargs the loop passes."""

    def __init__(self, decisions: list[SupervisorDecision]) -> None:
        super().__init__(decisions)
        self.seen_guidance: list[str | None] = []
        self.seen_rules: list[tuple] = []

    def decide(
        self, *, data_summary: str, baseline: object, history: list,
        carried_best: object = None, user_guidance: str | None = None,
        standing_rules: tuple = (), found: str = "",
    ) -> SupervisorDecision:
        self.seen_guidance.append(user_guidance)
        self.seen_rules.append(tuple(standing_rules))
        return super().decide(
            data_summary=data_summary, baseline=baseline, history=history,
            carried_best=carried_best,
        )


def test_a_typed_message_becomes_guidance_and_is_stamped() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()
    ctrl.submit_line("prefer smaller models")
    sup = _GuidedSupervisor([SupervisorDecision(False, "a", "try a")])
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), controller=ctrl)
    # no route_message on the fake supervisor -> the interpreter defaults to a steer
    assert sup.seen_guidance == ["prefer smaller models"]
    assert result.history[0].candidate.changes["user_guidance"] == "prefer smaller models"


def test_stop_before_planning_ends_the_run_and_finalizes_memory() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()
    ctrl.submit_line("stop")
    mem = InMemoryMemory()
    sup = _FakeSupervisor([])  # must never be consulted
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(3), memory=mem, controller=ctrl)
    assert result.stopped_because == "stopped-by-user"
    assert result.history == []
    assert result.run_id is not None
    assert mem._runs[result.run_id]["stopped_because"] == "stopped-by-user"


def test_paused_time_is_excluded_from_the_deadline_clock() -> None:
    from iterate.core.interactive import RunController

    class _SpyTerminator:
        def __init__(self) -> None:
            self.elapsed: list[float] = []

        def update_and_check(self, state) -> str:
            self.elapsed.append(state.elapsed_seconds)
            return "spied"

    ctrl = RunController()
    ctrl.paused_seconds_total = 3600.0  # pretend an hour of pause already accrued
    spy = _SpyTerminator()
    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    _loop(sup, [_FakeCoder(_result(0.60))], spy, controller=ctrl)
    # real elapsed is milliseconds; the paused credit dominates and the clamp holds
    assert spy.elapsed == [0.0]


class _QASupervisor(_FakeSupervisor):
    """Routes every line as a question and records what context answer() saw."""

    def __init__(self, decisions: list[SupervisorDecision]) -> None:
        super().__init__(decisions)
        self.answered_over: list[int] = []
        self.seen_summaries: list[str] = []
        self.seen_live: list[object] = []

    def decide(self, *, earlier_runs: str = "", **kwargs: object) -> SupervisorDecision:
        return super().decide(**kwargs)  # type: ignore[arg-type]

    def route_message(self, text: str, *, live_session: bool) -> str:
        return "question"

    def answer(
        self, question: str, *, history: list, baseline: object,
        data_summary: str = "", live_session: object = None,
    ) -> str:
        self.answered_over.append(len(history))
        self.seen_summaries.append(data_summary)
        self.seen_live.append(live_session)
        return "answered"


def test_questions_are_answered_from_the_current_run_only() -> None:
    from iterate.core.interactive import RunController

    # An earlier run on the same target sits in memory; its experiments must be
    # invisible to Q&A about THIS run.
    mem = InMemoryMemory()
    old_run = mem.start_run("tabular-model", _result(0.50))
    old_exp = Experiment(
        candidate=Candidate(description="old", changes={"code": "x"}, rationale="r"),
        target="tabular-model", hypothesis="h", status="completed", iteration=3,
        result=_result(0.55),
    )
    mem.record(old_run, old_exp)
    mem.finish_run(old_run, "max_iterations")

    ctrl = RunController()
    ctrl.submit_line("why did iteration 3 fail?")
    sup = _QASupervisor([SupervisorDecision(False, "a", "try a")])
    _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), memory=mem, controller=ctrl)
    assert sup.answered_over == [0]  # the current run had no experiments yet


def test_stop_during_an_iteration_wins_the_stop_reason() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()

    def hook(**kwargs) -> None:  # type: ignore[no-untyped-def]
        ctrl.submit_line("stop")  # the user stops while the iteration finishes

    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), hook, controller=ctrl)
    # MaxIterations(1) would also fire here; the user's stop outranks its label
    assert result.stopped_because == "stopped-by-user"


def test_two_messages_in_one_window_both_reach_the_brief() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()
    first = "use a much smaller learning rate for the gradient boosting model " * 3
    ctrl.submit_line(first)
    ctrl.submit_line("and never touch the test split")
    sup = _GuidedSupervisor([SupervisorDecision(False, "a", "try a")])
    _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), controller=ctrl)
    (guidance,) = sup.seen_guidance
    assert guidance is not None
    assert "never touch the test split" in guidance


def test_brief_and_score_events_are_emitted_for_the_ui() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()
    events: list[tuple[str, dict]] = []
    ctrl.on_event = lambda kind, payload: events.append((kind, payload))
    sup = _FakeSupervisor([SupervisorDecision(False, "class weights", "next: balance")])
    _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), controller=ctrl)
    kinds = [k for k, _ in events]
    assert kinds == ["brief", "score"]
    brief = dict(events[0][1])
    assert brief["iteration"] == 1
    assert brief["title"] == "class weights"
    score = dict(events[1][1])
    assert score["score"] == 0.60
    assert score["is_best"] is True


def test_questions_get_the_dataset_profile_even_with_no_experiments() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()
    ctrl.submit_line("how many numeric and categorical columns?")
    sup = _QASupervisor([SupervisorDecision(False, "a", "try a")])
    _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), controller=ctrl)
    assert sup.answered_over == [0]  # no experiments yet, and that is fine now:
    assert sup.seen_summaries == ["d"]  # the profile still grounds the answer


def test_snapshot_reflects_finished_work_for_the_hard_quit() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()
    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), controller=ctrl)
    assert callable(ctrl.snapshot)
    snap = ctrl.snapshot()
    assert snap.stopped_because == "stopped-by-user"
    assert len(snap.history) == 1
    assert snap.best is not None
    assert snap.best.result.metrics.primary_value == 0.60


_ONE = SupervisorDecision(False, "a", "try a")
_COMES_BACK = "that session broke before it was done. This goes into the next brief again: {}"
_IS_DROPPED = "that session broke too, so this is dropped. Type it again if you still want it: {}"


def _hinted(
    *coders: object, hint: str = "prefer smaller models", **typed_in: str
) -> tuple[_GuidedSupervisor, list[str]]:
    """A run with one hint typed before its first try. ``typed_in``: what is typed while a try
    runs, as ``in_2="..."``. Returns its Supervisor and what the run said of the hints after a
    session."""
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController(reply=said.append)
    ctrl.submit_line(hint)
    sup = _GuidedSupervisor([_ONE] * len(coders))

    class _Typed:
        def __init__(self, number: int, coder: Any) -> None:
            self._line, self._coder = typed_in.get(f"in_{number}"), coder

        def run(self, **kwargs: Any) -> Any:
            if self._line:
                ctrl.submit_line(self._line)
            return self._coder.run(**kwargs)

    tries = MaxIterations(len(coders))
    played = [_Typed(number, coder) for number, coder in enumerate(coders, 1)]
    _loop(sup, played, tries, controller=ctrl)  # type: ignore[arg-type]
    return sup, [line for line in said if "that session broke" in line]


def test_a_coder_that_cannot_be_built_costs_its_try_and_not_the_run() -> None:
    built = iter([None, _FakeCoder(_result(0.60))])

    def make_coder() -> object:
        if (coder := next(built)) is None:
            raise ValueError("no kernel here")
        return coder

    result = run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_FakeSupervisor([_ONE, _ONE]),  # type: ignore[arg-type]
        make_coder=make_coder,  # type: ignore[arg-type]
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
    )
    assert [one.iteration for one in result.history] == [2]


def test_a_hint_comes_back_once_when_its_session_breaks_and_the_user_is_told() -> None:
    sup, said = _hinted(_ExplodingCoder(), _FakeCoder(_result(0.60)), _FakeCoder(_result(0.61)))

    assert sup.seen_guidance == ["prefer smaller models", "prefer smaller models", None]
    assert said == [_COMES_BACK.format("prefer smaller models")]


def test_a_hint_that_breaks_two_sessions_does_not_come_back_a_second_time() -> None:
    sup, said = _hinted(_ExplodingCoder(), _ExplodingCoder(), _FakeCoder(_result(0.60)))

    assert sup.seen_guidance == ["prefer smaller models", "prefer smaller models", None]
    assert said == [line.format("prefer smaller models") for line in (_COMES_BACK, _IS_DROPPED)]


def test_of_two_hints_the_run_says_which_comes_back_and_which_is_dropped() -> None:
    broken = _ExplodingCoder()
    sup, said = _hinted(broken, broken, _FakeCoder(_result(0.60)), in_1="drop the town column")

    assert sup.seen_guidance == [
        "prefer smaller models",
        "prefer smaller models; drop the town column",
        "drop the town column",
    ]
    assert said == [
        _COMES_BACK.format("prefer smaller models"),
        _COMES_BACK.format("drop the town column"),
        _IS_DROPPED.format("prefer smaller models"),
    ]


@pytest.mark.parametrize("second", [_ExplodingCoder(), _FakeCoder(_result(0.60))])
def test_a_hint_typed_again_later_gets_its_second_go_again(second: object) -> None:
    """Whether its last session broke, and so dropped it, or was done with it."""
    hint = "prefer smaller models"
    coders = [_ExplodingCoder(), second, _ExplodingCoder(), _FakeCoder(_result(0.61))]
    sup, said = _hinted(*coders, in_2=hint)

    assert sup.seen_guidance[2:] == [hint, hint]
    assert said[-1] == _COMES_BACK.format(hint)


def test_a_hint_is_shown_without_the_mark_that_was_put_in_front_of_it() -> None:
    from iterate.core import vision_levers as vl

    mark, _ = vl.ask_note("unfreeze the last block")
    assert mark.startswith("[ask: ")
    assert vl.as_typed(f"{mark} unfreeze the last block") == "unfreeze the last block"
    assert vl.as_typed("use columns [a, b] only") == "use columns [a, b] only"


def test_no_next_brief_is_promised_when_the_last_try_breaks() -> None:
    _, said = _hinted(_ExplodingCoder())

    assert said == [
        "that session broke before it was done, and the run is over. This may not have been tried: "
        "prefer smaller models"
    ]


def test_a_session_that_breaks_with_no_hint_behind_it_says_nothing_of_one() -> None:
    from iterate.core.interactive import RunController

    said: list[str] = []
    sup = _GuidedSupervisor([_ONE, _ONE])
    coders = [_ExplodingCoder(), _FakeCoder(_result(0.60))]
    ctrl = RunController(reply=said.append)
    _loop(sup, coders, MaxIterations(2), controller=ctrl)  # type: ignore[arg-type]

    assert sup.seen_guidance == [None, None]
    assert said == []


def test_a_rule_typed_between_two_tries_is_for_every_brief_from_there_on() -> None:
    from iterate.core.interactive import RunController

    class _Rules(_GuidedSupervisor):
        def route_message(self, text: str, *, live_session: bool) -> str:
            return "rule"

    said: list[str] = []
    ctrl = RunController(reply=said.append)
    ctrl.submit_line("never use lightgbm")
    sup = _Rules([_ONE, _ONE])
    coders = [_FakeCoder(_result(0.60)), _FakeCoder(_result(0.61))]
    _loop(sup, coders, MaxIterations(2), controller=ctrl)

    assert sup.seen_rules == [("never use lightgbm",)] * 2
    assert said[-1] == (
        "standing rule added. Every brief and every coding session from here on carries it."
    )
    # No session ran, so none is told of it as a hint too.
    assert ctrl.take_session_notes() == []


# ─── the paper search and what it brought ────────────────────────────────────


class _Searches:
    """A Researcher whose passes return these findings in turn."""

    def __init__(self, *passes: object) -> None:
        self._passes = list(passes)

    def research(self, **kwargs: object) -> object:
        return self._passes.pop(0)


@pytest.mark.parametrize(
    ("queries", "papers", "ideas", "line"),
    [
        (
            [],
            0,
            0,
            "agent loop: researched 0 papers: the model wrote no search, so this try goes on"
            " without",
        ),
        (
            ["a", "b", "c"],
            0,
            0,
            "agent loop: researched 0 papers: no source gave one, so this try goes on without",
        ),
        (["a", "b", "c"], 4, 0, "agent loop: researched 4 papers -> 0 suggestions"),
        (["a", "b", "c"], 4, 1, "agent loop: researched 4 papers -> 1 suggestions"),
    ],
)
def test_a_try_says_what_its_paper_search_brought(
    queries: list[str], papers: int, ideas: int, line: str, caplog: pytest.LogCaptureFixture
) -> None:
    from iterate.core.researcher import Findings, Suggestion

    found = Findings(
        suggestions=[Suggestion("target encoding", "16 categoricals", "doi:10.1/x")] * ideas,
        queries=queries,
        papers_seen=papers,
    )
    sup = _InspectingSupervisor([_ONE, _ONE])
    with caplog.at_level("INFO", logger="iterate.core.agent_loop"):
        run_supervised(
            target=_FakeTarget(),  # type: ignore[arg-type]
            dataset=object(),  # type: ignore[arg-type]
            supervisor=sup,  # type: ignore[arg-type]
            make_coder=lambda: _FakeCoder(_result(0.60)),  # type: ignore[arg-type,return-value]
            terminator=MaxIterations(2),
            memory=InMemoryMemory(),
            data_summary="d",
            researcher=_Searches(found),  # type: ignore[arg-type]
        )

    said = [r.getMessage() for r in caplog.records if "research" in r.getMessage()]
    assert said == [line]


def test_a_second_photo_search_keeps_the_ideas_of_the_first() -> None:
    """Both networks stand on the line the real Supervisor briefs from, and its literature block
    holds the new search alone."""
    from iterate.core.researcher import Findings, Suggestion
    from iterate.core.supervisor import Supervisor
    from iterate.schemas.llm import ChatResponse, ToolCall

    recipe = {"backbone": "simple_cnn", "image_size": 64, "unfreeze": "all", "epochs": 20}

    class _Photos(_FakeTarget):
        name = "vision-model"

        def baseline(self) -> ExperimentResult:
            return _result(0.50).model_copy(
                update={"artifacts": {"recipe.json": json.dumps(recipe)}}
            )

        def meta_json(self) -> bytes:
            return b'{"image_size": 64}'

    class _Model:
        model = "fake"

        def __init__(self) -> None:
            self.read: list[str] = []

        def chat(self, messages: list[Any], **kwargs: object) -> ChatResponse:
            self.read.append("\n".join(m.content or "" for m in messages))
            plan = {
                "stop": False,
                "title": "t",
                "brief": "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs",
                "want_research": True,
            }
            return ChatResponse(
                model="fake", tool_calls=[ToolCall(id="1", name="plan_next", arguments=plan)]
            )

    class _Session(_FakeCoder):
        def run(self, **kwargs: object) -> CodingResult:  # type: ignore[override]
            cells = [Cell("r = fit(backbone='resnet18')", "", "", None, "agent")]
            return CodingResult(result=self._result, cells=cells)

    def names(network: str, doi: str) -> Findings:
        idea = Suggestion(f"fine-tune timm {network} on all layers", "small and strong", doi)
        return Findings(suggestions=[idea], papers_seen=4)

    model = _Model()
    run_supervised(
        target=_Photos(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=Supervisor(model, metric="f1", family="vision", image_size=64),  # type: ignore[arg-type]
        make_coder=lambda: _Session(_result(0.60)),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
        researcher=_Searches(  # type: ignore[arg-type]
            names("efficientnet_b0", "doi:10.1/one"), names("mobilenetv3_large_100", "doi:10.1/two")
        ),
        family="vision",
    )

    first, second = model.read
    assert "because a literature finding names efficientnet_b0)" in first
    assert "because a literature finding names efficientnet_b0 and mobilenetv3_large_100)" in second
    assert "doi:10.1/two" in second
    assert "doi:10.1/one" not in second


# ─── the free inspect step (carry-in 5) ───────────────────────────────────────


class _InspectingSupervisor(_FakeSupervisor):
    """Records what reached each decide(), and asks to look before deciding."""

    def __init__(self, decisions: list[SupervisorDecision]) -> None:
        super().__init__(decisions)
        self.seen_inspection: list[str] = []

    def decide(  # type: ignore[override]
        self, *, data_summary: str, baseline: object, history: list,
        carried_best: object = None, inspection: str = "", **kwargs: object,
    ) -> SupervisorDecision:
        self.seen_inspection.append(inspection)
        return super().decide(
            data_summary=data_summary, baseline=baseline, history=history,
            carried_best=carried_best,
        )


class _InspectingCoder(_FakeCoder):
    """One instance serves every session in these tests, so the counts are totals.

    An inspection takes its own `make_coder()` — the coder owns a kernel, and the
    inspect session starts and closes one — so a per-iteration fake would run dry
    exactly when the step is exercised.
    """

    def __init__(self, result: ExperimentResult, findings: str = "- rows 1000") -> None:
        super().__init__(result)
        self._findings = findings
        self.inspections = 0

    def inspect(self, *, dataset: object, brief: str = "", experiment_id: str = "i") -> str:
        self.inspections += 1
        return self._findings


def _loop_shared(supervisor: object, coder: object, terminator: object):
    from iterate.core.agent_loop import run_supervised

    return run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=supervisor,  # type: ignore[arg-type]
        make_coder=lambda: coder,  # type: ignore[arg-type,return-value]
        terminator=terminator,  # type: ignore[arg-type]
        memory=InMemoryMemory(),
        data_summary="d",
    )


def test_an_inspection_reaches_the_next_decision() -> None:
    sup = _InspectingSupervisor(
        [
            SupervisorDecision(False, "a", "try a", want_inspect=True),
            SupervisorDecision(False, "b", "try b"),
        ]
    )
    coder = _InspectingCoder(_result(0.60))

    _loop_shared(sup, coder, MaxIterations(2))

    assert sup.seen_inspection[0] == ""  # nothing asked for yet
    assert "rows 1000" in sup.seen_inspection[1]
    assert coder.inspections == 1


def test_an_inspection_is_logged_as_unscored_never_free(caplog: pytest.LogCaptureFixture) -> None:
    """On a paid target its calls spend the tuning budget."""
    sup = _InspectingSupervisor(
        [
            SupervisorDecision(False, "a", "try a", want_inspect=True),
            SupervisorDecision(False, "b", "try b"),
        ]
    )

    with caplog.at_level("INFO", logger="iterate.core.agent_loop"):
        _loop_shared(sup, _InspectingCoder(_result(0.60)), MaxIterations(2))

    assert "agent loop: inspected the data -> 1 facts (unscored)" in caplog.text


def test_an_inspection_costs_neither_an_iteration_nor_patience() -> None:
    """The whole point of the step: exploration stops costing a scored iteration.
    Two scored experiments run under MaxIterations(2) with an inspection between
    them, and the run still ends on max_iterations rather than one short."""
    from iterate.core.terminator import Composite, Patience

    sup = _InspectingSupervisor(
        [
            SupervisorDecision(False, "a", "try a", want_inspect=True),
            SupervisorDecision(False, "b", "try b"),
        ]
    )
    coder = _InspectingCoder(_result(0.60))

    result = _loop_shared(sup, coder, Composite(MaxIterations(2), Patience(2)))

    assert result.stopped_because == "max_iterations"
    assert len(result.history) == 2  # the inspection is not one of them
    assert coder.inspections == 1


def test_the_inspect_budget_is_capped() -> None:
    """A supervisor that keeps asking cannot spend the run on looking."""
    sup = _InspectingSupervisor(
        [SupervisorDecision(False, f"d{i}", "b", want_inspect=True) for i in range(4)]
    )
    coder = _InspectingCoder(_result(0.60))

    _loop_shared(sup, coder, MaxIterations(4))

    assert coder.inspections == 2  # max_inspect_calls


def test_an_empty_inspection_is_not_carried_into_the_prompt() -> None:
    """A step that found nothing must not add an empty block to a planning prompt
    the June revert showed is sensitive to density."""
    sup = _InspectingSupervisor(
        [
            SupervisorDecision(False, "a", "try a", want_inspect=True),
            SupervisorDecision(False, "b", "try b"),
        ]
    )
    coder = _InspectingCoder(_result(0.60), findings="")

    _loop_shared(sup, coder, MaxIterations(2))

    assert sup.seen_inspection == ["", ""]
    assert coder.inspections == 1  # it ran; it just found nothing worth carrying


def test_a_table_experiment_records_no_recipe_it_started_from() -> None:
    """`started_from` is the image family's: the other two hand their session no recipe,
    and their recorded experiments must not grow a key for one."""
    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1))
    assert "started_from" not in result.history[0].candidate.changes


# ─── the serving budget is a wall (Sprint 5 Day 3) ──────────────────────────


def _linear_wall(budget: float | None):
    """A wall that reads every experiment as a linear pipeline on the shipped table."""
    from iterate.core import serving

    def linear(_experiment):
        return serving.facts_from_code(None, "LogisticRegression()", n_features=3)

    prices = serving.load_prices()
    price = serving.profile(linear(None), 1000, prices).chosen.usd_per_month
    wall = serving.Wall(requests_per_hour=1000, prices=prices, budget=budget, facts_of=linear)
    return wall, price


def test_an_experiment_over_the_serving_budget_is_stamped_and_never_the_best() -> None:
    wall, price = _linear_wall(None)
    wall.budget = price - 1
    sup = _FakeSupervisor(
        [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
    )
    result = _loop(
        sup, [_FakeCoder(_result(0.60)), _FakeCoder(_result(0.70))], MaxIterations(2), wall=wall
    )
    assert result.best is None  # both beat the baseline, neither can be served
    assert [e.candidate.changes["over_budget"] for e in result.history] == [round(price, 2)] * 2
    # Named as the run names them, at the budget they were judged under.
    assert [(r.what, r.usd_per_month, r.budget, r.kind) for r in wall.refused] == [
        ("a", price, price - 1, "trained"),
        ("b", price, price - 1, "trained"),
    ]


def test_an_experiment_within_the_budget_is_not_stamped_and_can_be_the_best() -> None:
    wall, price = _linear_wall(None)
    wall.budget = price + 1
    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    result = _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), wall=wall)
    assert result.best is not None
    assert "over_budget" not in result.best.candidate.changes
    assert wall.refused == []


def test_a_typed_budget_moves_the_wall_and_is_never_a_steer() -> None:
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController(reply=said.append)
    wall, _ = _linear_wall(None)
    ctrl.submit_line("budget $1,200 a month")
    sup = _GuidedSupervisor([SupervisorDecision(False, "a", "try a")])
    _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), controller=ctrl, wall=wall)
    assert wall.budget == 1200.0
    assert sup.seen_guidance == [None]
    assert (
        "serving budget is now $1,200 a month at 1,000 requests an hour; it holds from the "
        "next brief on, and nothing already recorded is re-judged"
    ) in said


def test_no_budget_lifts_the_wall_and_a_zero_leaves_it_where_it_was() -> None:
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController(reply=said.append)
    wall, _ = _linear_wall(50.0)
    ctrl.submit_line("budget 0")
    ctrl.submit_line("no budget")
    sup = _GuidedSupervisor([SupervisorDecision(False, "a", "try a")])
    _loop(sup, [_FakeCoder(_result(0.60))], MaxIterations(1), controller=ctrl, wall=wall)
    assert wall.budget is None
    assert sup.seen_guidance == [None]
    assert (
        'a budget is dollars a month above zero, e.g. "budget $80"; the wall is unchanged'
    ) in said
    assert "the serving budget is lifted; from here on nothing is refused for its price" in said


@pytest.mark.parametrize(
    ("line", "budget"),
    [
        ("budget $80", 80.0),
        ("Budget: 80", 80.0),
        ("serving budget is $120/month", 120.0),
        ("budget 1,500 dollars a month.", 1500.0),
        ("budget to 42.5", 42.5),
    ],
)
def test_the_shapes_a_typed_budget_takes(line: str, budget: float) -> None:
    from iterate.core.agent_loop import _move_the_wall

    wall, _ = _linear_wall(None)
    assert _move_the_wall(line, wall) is not None
    assert wall.budget == budget


@pytest.mark.parametrize(
    "line",
    [
        "the budget for epochs is 6",
        "prefer smaller models",
        "budget",
        "no budget for that",
        "budget 1,,5",
    ],
)
def test_a_line_that_is_not_a_budget_leaves_the_wall_and_goes_to_the_supervisor(line: str) -> None:
    from iterate.core.agent_loop import _move_the_wall

    wall, _ = _linear_wall(50.0)
    assert _move_the_wall(line, wall) is None
    assert wall.budget == 50.0


# ─── the Researcher and the Pricer go back and forth (v0.7 Day 4) ────────────


_OVER = SupervisorDecision(
    stop=True, title="over the serving budget", brief="", stopped_because="over_budget"
)
_OWN = SupervisorDecision(False, "efficientnet_b0", "next: own-model: write torch code for efficientnet_b0")


class _WalledSupervisor(_FakeSupervisor):
    """Plays the real Supervisor's side of the wall: its over-budget stop leaves the
    network the split refused on the wall, and every decide records the extras it saw."""

    def __init__(
        self, decisions: list[SupervisorDecision], wall: object, network: str = "convnext_tiny"
    ) -> None:
        super().__init__(decisions)
        self._wall = wall
        self._network = network
        self.seen_extra: list[dict[str, object]] = []

    def decide(  # type: ignore[override]
        self, *, data_summary: str, baseline: object, history: list,
        carried_best: object = None, **extra: object,
    ) -> SupervisorDecision:
        self.seen_extra.append(dict(extra))
        decision = super().decide(
            data_summary=data_summary, baseline=baseline, history=history,
            carried_best=carried_best,
        )
        if decision.stopped_because == "over_budget":
            self._wall.record_refusal(  # type: ignore[attr-defined]
                f"keep the recipe and swap the backbone to {self._network}",
                37.0,
                "off the line",
                network=self._network,
            )
        return decision


class _RoundTripResearcher:
    """The iteration's own pass finds nothing; each budget round answers from a script,
    an empty string being a round that names nothing."""

    def __init__(self, rounds: list[str]) -> None:
        self._rounds = list(rounds)
        self.calls: list[dict[str, object]] = []

    def research(
        self, *, profile: str, tried: list[str] | tuple[str, ...] = (),
        ruled_out: list[str] | tuple[str, ...] = (), round: int = 1, **kwargs: object,
    ) -> object:
        from iterate.core.researcher import Findings, Suggestion

        self.calls.append(
            {"profile": profile, "tried": list(tried), "ruled_out": list(ruled_out), "round": round}
        )
        if round == 1 or not self._rounds:
            return Findings()
        technique = self._rounds.pop(0)
        if not technique:
            return Findings(papers_seen=8)
        return Findings(
            suggestions=[Suggestion(technique, "small and strong on satellite tiles", "doi:10.1/x")],
            papers_seen=8,
        )


def _walled_loop(
    supervisor: object, coders: list[_FakeCoder], terminator: object, *, wall: object,
    researcher: object = None, controller: object = None, memory: object = None,
    max_budget_rounds: int = 2, max_research_calls: int = 3,
):
    it = iter(coders)
    return run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=supervisor,  # type: ignore[arg-type]
        make_coder=lambda: next(it),  # type: ignore[arg-type,return-value]
        terminator=terminator,  # type: ignore[arg-type]
        memory=memory if memory is not None else InMemoryMemory(),  # type: ignore[arg-type]
        data_summary="d",
        researcher=researcher,  # type: ignore[arg-type]
        controller=controller,  # type: ignore[arg-type]
        wall=wall,  # type: ignore[arg-type]
        max_budget_rounds=max_budget_rounds,
        max_research_calls=max_research_calls,
    )


def _answering(*lines: str):
    """A controller whose user types ``lines`` the moment the run asks for a budget."""
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController()

    def reply(text: str) -> None:
        said.append(text)
        if text.startswith("over the serving budget"):
            for line in lines:
                ctrl.submit_line(line)

    ctrl.bind_reply(reply)
    return ctrl, said


def _asks(said: list[str]) -> list[str]:
    return [s for s in said if s.startswith("over the serving budget")]


def test_a_round_that_names_a_new_model_re_decides_the_same_iteration() -> None:
    from iterate.core.terminator import Composite, Patience

    wall, _ = _linear_wall(20.0)
    mem = InMemoryMemory()
    sup = _WalledSupervisor([_OVER, _OWN], wall)
    researcher = _RoundTripResearcher(["fine-tune efficientnet_b0 with pretrained weights"])
    result = _walled_loop(
        sup, [_FakeCoder(_result(0.60))], Composite(MaxIterations(1), Patience(1)),
        wall=wall, researcher=researcher, memory=mem,
    )
    assert result.stopped_because == "max_iterations"
    (experiment,) = result.history
    assert experiment.iteration == 1
    assert sup.seen_history_lens == [0, 0]  # decided twice inside iteration 1
    assert experiment.candidate.changes["research_rounds"] == 1
    assert [c["round"] for c in researcher.calls] == [1, 2]
    assert researcher.calls[1]["ruled_out"] == ["convnext_tiny"]
    assert "$" not in repr(researcher.calls)
    assert "efficientnet_b0" in str(sup.seen_extra[1]["research"])
    assert sup.seen_extra[1]["known_findings"] == sup.seen_extra[1]["research"]
    assert mem.proposer_failures("tabular-model") == []


def test_the_ideas_of_a_budget_round_are_kept_in_memory_too(tmp_path: Path) -> None:
    import json
    import sqlite3

    from iterate.core.memory import SqliteMemory

    wall, _ = _linear_wall(20.0)
    named = "fine-tune efficientnet_b0 with pretrained weights"
    _walled_loop(
        _WalledSupervisor([_OVER, _OWN], wall), [_FakeCoder(_result(0.60))], MaxIterations(1),
        wall=wall, researcher=_RoundTripResearcher([named]),
        memory=SqliteMemory(tmp_path / "m.db"),
    )
    with sqlite3.connect(tmp_path / "m.db") as db:
        ((kept,),) = db.execute("SELECT research_json FROM run_research").fetchall()
    assert [idea["technique"] for idea in json.loads(kept)["ideas"]] == [named]


def test_a_scripted_run_stops_over_budget_when_the_researcher_runs_dry() -> None:
    wall, _ = _linear_wall(20.0)
    mem = InMemoryMemory()
    sup = _WalledSupervisor([_OVER], wall)
    researcher = _RoundTripResearcher(["", ""])
    result = _walled_loop(
        sup, [], MaxIterations(5), wall=wall, researcher=researcher, memory=mem
    )
    assert result.stopped_because == "over_budget"
    assert result.history == []
    assert [c["round"] for c in researcher.calls] == [1, 2, 3]
    assert sup.seen_history_lens == [0]  # a dry round never re-decides
    assert mem._runs[result.run_id]["stopped_because"] == "over_budget"
    assert mem.proposer_failures("tabular-model") == []


def test_a_round_naming_only_a_refused_network_is_dry() -> None:
    wall, _ = _linear_wall(20.0)
    sup = _WalledSupervisor([_OVER], wall, network="efficientnet_b0")
    researcher = _RoundTripResearcher(["efficientnet_b0", "efficientnet_b0 again"])
    result = _walled_loop(sup, [], MaxIterations(5), wall=wall, researcher=researcher)
    assert result.stopped_because == "over_budget"
    assert [c["ruled_out"] for c in researcher.calls[1:]] == [["efficientnet_b0"]] * 2
    assert sup.seen_history_lens == [0]


def test_the_budget_rounds_are_capped_apart_from_the_research_calls() -> None:
    wall, _ = _linear_wall(20.0)
    researcher = _RoundTripResearcher(["", "", ""])
    _walled_loop(
        _WalledSupervisor([_OVER], wall), [], MaxIterations(5), wall=wall,
        researcher=researcher, max_research_calls=1,
    )
    assert [c["round"] for c in researcher.calls] == [1, 2, 3]  # the one pass, then two rounds

    researcher = _RoundTripResearcher(["", "", ""])
    _walled_loop(
        _WalledSupervisor([_OVER], wall), [], MaxIterations(5), wall=wall,
        researcher=researcher, max_budget_rounds=1,
    )
    assert [c["round"] for c in researcher.calls] == [1, 2]


def test_a_stop_the_model_sends_never_starts_a_round_trip_or_ends_the_run() -> None:
    """The model's plan_next has no stop field. One that sends stop=true and nothing else
    anyway fails each iteration as a supervisor failure, after that one call, and patience
    ends the run."""
    from iterate.core.supervisor import Supervisor
    from iterate.core.terminator import Composite, Patience
    from iterate.schemas.llm import ChatResponse, ToolCall

    class _OnlyStops:
        calls = 0

        def chat(self, messages: object, **kw: object) -> ChatResponse:
            self.calls += 1
            call = ToolCall(id=str(self.calls), name="plan_next", arguments={"stop": True})
            return ChatResponse(model="m", tool_calls=[call])

    wall, _ = _linear_wall(20.0)
    mem = InMemoryMemory()
    client = _OnlyStops()
    researcher = _RoundTripResearcher(["efficientnet_b0"])
    result = _walled_loop(
        Supervisor(client, metric="f1", wall=wall),  # type: ignore[arg-type]
        [],
        Composite(MaxIterations(5), Patience(3)),
        wall=wall,
        researcher=researcher,
        memory=mem,
    )
    assert result.stopped_because == "patience"
    assert result.history == []
    assert [c["round"] for c in researcher.calls] == [1]
    assert client.calls == 3  # one per iteration: no retry loop inside an iteration
    assert [
        (f.iteration, f.current_model, f.error) for f in mem.proposer_failures("tabular-model")
    ] == [(i, "supervisor", "plan_next returned no brief") for i in (1, 2, 3)]


@pytest.mark.parametrize(
    ("line", "budget"),
    [("budget $80", 80.0), ("no budget", None), ("budget $20", 20.0)],
)
def test_a_dry_interactive_run_waits_for_the_user_to_move_the_wall(
    line: str, budget: float | None
) -> None:
    wall, _ = _linear_wall(20.0)
    ctrl, said = _answering(line)
    mem = InMemoryMemory()
    sup = _WalledSupervisor([_OVER, SupervisorDecision(False, "a", "try a")], wall)
    result = _walled_loop(
        sup, [_FakeCoder(_result(0.60))], MaxIterations(1), wall=wall, controller=ctrl,
        memory=mem,
    )
    assert len(_asks(said)) == 1
    assert wall.budget == budget
    assert wall.moves == 1  # the same number still moves it, and ends the wait
    assert result.stopped_because == "max_iterations"
    assert [e.iteration for e in result.history] == [1]
    assert sup.seen_history_lens == [0, 0]
    assert "research_rounds" not in result.history[0].candidate.changes
    assert mem.proposer_failures("tabular-model") == []


def test_stop_typed_at_the_budget_ask_ends_the_run_as_the_users() -> None:
    wall, _ = _linear_wall(20.0)
    ctrl, said = _answering("stop")
    mem = InMemoryMemory()
    result = _walled_loop(
        _WalledSupervisor([_OVER], wall), [], MaxIterations(3), wall=wall, controller=ctrl,
        memory=mem,
    )
    assert len(_asks(said)) == 1
    assert result.stopped_because == "stopped-by-user"
    assert result.history == []
    assert wall.budget == 20.0
    assert mem._runs[result.run_id]["stopped_because"] == "stopped-by-user"


def test_the_wait_for_a_budget_never_burns_the_deadline() -> None:
    import threading

    from iterate.core.interactive import RunController
    from iterate.core.terminator import Composite, Deadline

    wall, _ = _linear_wall(20.0)
    ctrl = RunController()

    def reply(text: str) -> None:
        if text.startswith("over the serving budget"):
            threading.Timer(0.5, lambda: ctrl.submit_line("budget $80")).start()

    ctrl.bind_reply(reply)
    sup = _WalledSupervisor([_OVER, SupervisorDecision(False, "a", "try a")], wall)
    result = _walled_loop(
        sup, [_FakeCoder(_result(0.60))], Composite(Deadline(0.3), MaxIterations(1)),
        wall=wall, controller=ctrl,
    )
    assert ctrl.paused_seconds_total >= 0.4
    assert result.stopped_because == "max_iterations"  # "deadline" had the wait counted


def test_what_the_user_types_during_the_wait_reaches_the_brief_it_ends_in() -> None:
    wall, _ = _linear_wall(20.0)
    ctrl, _ = _answering("prefer a small network", "budget $80")
    sup = _WalledSupervisor([_OVER, SupervisorDecision(False, "a", "try a")], wall)
    result = _walled_loop(
        sup, [_FakeCoder(_result(0.60))], MaxIterations(1), wall=wall, controller=ctrl
    )
    assert "user_guidance" not in sup.seen_extra[0]
    assert sup.seen_extra[1]["user_guidance"] == "prefer a small network"
    assert result.history[0].candidate.changes["user_guidance"] == "prefer a small network"


def test_the_budget_typed_at_the_ask_is_the_one_the_next_experiment_is_held_to() -> None:
    wall, price = _linear_wall(20.0)
    ctrl, _ = _answering("budget $5")  # under the linear pipeline's price
    sup = _WalledSupervisor([_OVER, SupervisorDecision(False, "a", "try a")], wall)
    result = _walled_loop(
        sup, [_FakeCoder(_result(0.60))], MaxIterations(1), wall=wall, controller=ctrl
    )
    assert result.history[0].candidate.changes["over_budget"] == round(price, 2)
    assert result.best is None


def test_dry_rounds_come_before_the_wait_and_start_again_once_the_wall_moves() -> None:
    wall, _ = _linear_wall(20.0)
    ctrl, said = _answering("budget $25")
    sup = _WalledSupervisor([_OVER, _OVER, SupervisorDecision(False, "a", "try a")], wall)
    researcher = _RoundTripResearcher(["", "", "", "fine-tune efficientnet_b0"])
    result = _walled_loop(
        sup, [_FakeCoder(_result(0.60))], MaxIterations(1), wall=wall, controller=ctrl,
        researcher=researcher,
    )
    (ask,) = _asks(said)
    assert "The Researcher was asked twice more, and nothing it named fits." in ask
    # two dry rounds under $20; then, under $25, a dry round and one that names a model
    assert [c["round"] for c in researcher.calls] == [1, 2, 3, 2, 3]
    assert result.history[0].candidate.changes["research_rounds"] == 2
    assert sup.seen_history_lens == [0, 0, 0]


def test_the_ask_lists_what_this_budget_refused_cheapest_first_in_one_plain_paragraph() -> None:
    from iterate.core import serving
    from iterate.core.agent_loop import _over_budget_ask

    wall = serving.Wall(requests_per_hour=400_000, prices=serving.load_prices(), budget=20.0)
    wall.record_refusal("keep the recipe and swap the backbone to convnext_tiny", 37.0, "off the line")
    wall.record_refusal("keep the best and train at 128 px", 24.53, "off the line")
    wall.record_refusal("an older refusal", 12.0, "trained", budget=10.0)
    ask = _over_budget_ask(wall, 2)
    assert ask == (
        "over the serving budget ($20 a month at 400,000 requests an hour): keep the best "
        "and train at 128 px ($25); keep the recipe and swap the backbone to convnext_tiny "
        "($37). The Researcher was asked twice more, and nothing it named fits. Type "
        '"budget $N" to raise it, "no budget" to lift it, or "stop" to end the run; the '
        "clocks are suspended while this waits."
    )
    assert "\n" not in ask
    assert "[" not in ask


def test_the_ask_caps_its_list_and_says_when_nothing_was_looked_for() -> None:
    from iterate.core import serving
    from iterate.core.agent_loop import _over_budget_ask

    wall = serving.Wall(requests_per_hour=1_000, prices=serving.load_prices(), budget=36.8)
    for i in range(7):
        wall.record_refusal(f"entry {i}", 40.0 + i, "off the line")
    ask = _over_budget_ask(wall, 0)
    assert ask.startswith("over the serving budget ($36.80 a month at 1,000 requests an hour)")
    assert "entry 4 ($44); and 2 more." in ask
    assert "entry 5" not in ask
    assert "No other models were looked for." in ask


def test_every_typed_budget_moves_the_wall_even_to_the_number_it_had() -> None:
    from iterate.core.agent_loop import _move_the_wall

    wall, _ = _linear_wall(20.0)
    _move_the_wall("budget $20", wall)
    assert (wall.budget, wall.moves) == (20.0, 1)
    _move_the_wall("no budget", wall)
    assert (wall.budget, wall.moves) == (None, 2)
    _move_the_wall("budget 0", wall)  # refused: the wall is where it was
    _move_the_wall("prefer smaller models", wall)
    assert (wall.budget, wall.moves) == (None, 2)


def test_a_price_the_pricer_could_not_finish_never_crashes_the_ask() -> None:
    from iterate.core import serving
    from iterate.core.agent_loop import _over_budget_ask

    wall = serving.Wall(requests_per_hour=1_000, prices=serving.load_prices(), budget=20.0)
    wall.record_refusal("write torch code for vit_base_patch16_224", float("nan"), "off the line")
    wall.record_refusal("keep the best and train at 128 px", 24.53, "off the line")
    ask = _over_budget_ask(wall, 1)
    assert (
        ": keep the best and train at 128 px ($25); write torch code for vit_base_patch16_224 "
        "(not priced). The Researcher was asked once more, and nothing it named fits."
    ) in ask



# ─── what the integration check added (v0.7 Day 4) ───────────────────────────


def test_a_round_naming_only_a_model_already_tried_is_dry() -> None:
    wall, _ = _linear_wall(20.0)
    sup = _WalledSupervisor([_OWN, _OVER], wall)
    researcher = _RoundTripResearcher(["", "fine-tune efficientnet_b0", "efficientnet_b0 again"])
    result = _walled_loop(
        sup, [_FakeCoder(_result(0.60))], MaxIterations(5), wall=wall, researcher=researcher
    )
    assert result.stopped_because == "over_budget"
    assert len(result.history) == 1
    assert sup.seen_history_lens == [0, 1]  # iteration 2 never re-decided


def test_the_supervisor_reads_this_rounds_findings_and_the_ladder_reads_them_all() -> None:
    from iterate.core.researcher import Findings, Suggestion

    class _Earlier(_RoundTripResearcher):
        def research(self, **kw: object) -> object:  # type: ignore[override]
            if kw.get("round", 1) == 1:
                self.calls.append(dict(kw))
                return Findings(
                    suggestions=[Suggestion("fine-tune convnext_large", "big", "doi:10.1/b")],
                    papers_seen=4,
                )
            return super().research(**kw)  # type: ignore[arg-type]

    wall, _ = _linear_wall(20.0)
    sup = _WalledSupervisor([_OVER, _OWN], wall)
    researcher = _Earlier(["fine-tune efficientnet_b0 with pretrained weights"])
    _walled_loop(
        sup, [_FakeCoder(_result(0.60))], MaxIterations(1), wall=wall, researcher=researcher
    )
    redecided = sup.seen_extra[1]
    assert "efficientnet_b0" in str(redecided["research"])
    assert "convnext_large" not in str(redecided["research"])
    assert "convnext_large" in str(redecided["known_findings"])
    assert "efficientnet_b0" in str(redecided["known_findings"])


def test_the_ask_rounds_to_the_dollar_and_lists_an_unpriced_refusal_last() -> None:
    from iterate.core.agent_loop import _over_budget_ask

    wall, _ = _linear_wall(20.0)
    wall.record_refusal("own model: google/vit-base-patch16-224", None, "off the line")
    wall.record_refusal("swap the backbone to convnext_tiny", 36.79, "off the line")
    wall.record_refusal("train at 128 px", 24.4, "off the line")
    ask = _over_budget_ask(wall, 2)
    assert (
        "train at 128 px ($24); swap the backbone to convnext_tiny ($37); "
        "own model: google/vit-base-patch16-224 (not priced)"
    ) in ask


def test_a_failed_re_decide_keeps_the_findings_the_round_found() -> None:
    from iterate.core.agent_loop import _decide_within_the_wall
    from iterate.core.supervisor import SupervisorError

    wall, _ = _linear_wall(20.0)
    calls = {"n": 0}

    def decide(**extra: object) -> SupervisorDecision:
        calls["n"] += 1
        if calls["n"] == 1:
            wall.record_refusal("swap to convnext_tiny", 37.0, "off the line", network="convnext_tiny")
            return _OVER
        raise SupervisorError("model replied without calling plan_next")

    researcher = _RoundTripResearcher(["fine-tune efficientnet_b0 with pretrained weights"])
    with pytest.raises(SupervisorError) as raised:
        _decide_within_the_wall(
            decide, {}, [], wall=wall, researcher=researcher, controller=None,  # type: ignore[arg-type]
            profile="d", this_run=[], findings=None, max_rounds=2, iteration=1,
        )
    assert raised.value.findings is not None
    assert "efficientnet_b0" in raised.value.findings.render()


def test_a_run_whose_input_has_closed_stops_instead_of_waiting_for_ever() -> None:
    from iterate.core.agent_loop import _decide_within_the_wall
    from iterate.core.interactive import RunController

    wall, _ = _linear_wall(20.0)
    ctrl = RunController()
    ctrl.close_input()
    decision, _, _ = _decide_within_the_wall(
        lambda **extra: _OVER, {}, [], wall=wall, researcher=None, controller=ctrl,
        profile="d", this_run=[], findings=None, max_rounds=2, iteration=1,
    )
    assert decision.stopped_because == "over_budget"
    assert ctrl.wait_until(lambda: False, ask="?") == 0.0


def test_a_stop_typed_during_the_rounds_ends_them_before_the_next_ask() -> None:
    from iterate.core.agent_loop import _decide_within_the_wall
    from iterate.core.interactive import RunController

    wall, _ = _linear_wall(20.0)
    ctrl = RunController()
    ctrl.request_graceful_stop()
    researcher = _RoundTripResearcher(["fine-tune efficientnet_b0"])
    decision, _, _ = _decide_within_the_wall(
        lambda **extra: _OVER, {}, [], wall=wall, researcher=researcher, controller=ctrl,  # type: ignore[arg-type]
        profile="d", this_run=[], findings=None, max_rounds=2, iteration=1,
    )
    assert decision.stopped_because == "stopped-by-user"
    assert researcher.calls == []


def test_a_pass_that_lost_records_is_compared_on_the_records_both_have() -> None:
    """The ruler is the target's paired score when it gives one; the stored scores
    stand when it gives none."""
    from iterate.core.agent_loop import _improves

    def scored(value: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": value}, primary="f1", direction="maximize"),
        )

    baseline = scored(0.8)
    assert not _improves(scored(0.7), None, baseline, "maximize")
    assert _improves(scored(0.7), None, baseline, "maximize", lambda a, b: (0.9, 0.8))
    assert not _improves(scored(0.9), None, baseline, "maximize", lambda a, b: (0.7, 0.8))
    assert _improves(scored(0.9), None, baseline, "maximize", lambda a, b: None)
    nan = float("nan")
    assert not _improves(scored(0.9), None, baseline, "maximize", lambda a, b: (nan, nan))


def test_the_loop_weighs_a_pass_by_the_targets_paired_score() -> None:
    """A prompt target that lost records scores the two passes on the records both
    have; the loop takes that ruler over the stored scores."""

    class _PairingTarget(_FakeTarget):
        def paired_scores(
            self, result: ExperimentResult, bar: ExperimentResult
        ) -> tuple[float, float]:
            return (0.9, 0.5)

    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    coders = iter([_FakeCoder(_result(0.40))])
    result = run_supervised(
        target=_PairingTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=sup,  # type: ignore[arg-type]
        make_coder=lambda: next(coders),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(1),  # type: ignore[arg-type]
        memory=InMemoryMemory(),
        data_summary="d",
    )
    # Stored, 0.40 loses to the baseline's 0.50; on the common records it wins.
    assert result.best is not None
    assert result.best.result.metrics.primary_value == 0.40


def test_the_loop_records_the_common_records_comparison_on_the_experiment() -> None:
    from iterate.core.agent_loop import COMPARED_ON_COMMON

    class _PairingTarget(_FakeTarget):
        def paired_scores(
            self, result: ExperimentResult, bar: ExperimentResult
        ) -> tuple[float, float]:
            return (0.61234, 0.5)

    coders = iter([_FakeCoder(_result(0.40))])
    result = run_supervised(
        target=_PairingTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_FakeSupervisor([SupervisorDecision(False, "a", "try a")]),  # type: ignore[arg-type]
        make_coder=lambda: next(coders),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(1),  # type: ignore[arg-type]
        memory=InMemoryMemory(),
        data_summary="d",
    )
    assert result.history[0].candidate.changes[COMPARED_ON_COMMON] == [0.6123, 0.5]


# ─── a baseline the tuning spend stopped (v0.7 Day 7) ────────────────────


class _UnscoredBaseline(_FakeTarget):
    def __init__(self, error: str) -> None:
        self._error = error

    def baseline(self) -> ExperimentResult:
        return ExperimentResult(experiment_id="baseline", error=self._error)


def _baseline_only(target: object, tuning_stop: object) -> RunResult:
    class _Untouched:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"nothing runs after a failed baseline, got {name}")

    return run_supervised(
        target=target,  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Untouched(),  # type: ignore[arg-type]
        make_coder=_Untouched,  # type: ignore[arg-type]
        terminator=MaxIterations(3),
        memory=InMemoryMemory(),
        data_summary="d",
        tuning_stop=tuning_stop,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("reason", ["tuning_budget", "provider_spend_limit"])
def test_a_baseline_the_spend_stopped_says_what_stopped_it(reason: str) -> None:
    target = _UnscoredBaseline("not scored: the tuning budget of $0.01 cannot pay for this pass")

    result = _baseline_only(target, lambda: reason)

    assert result.stopped_because == reason
    assert result.history == []


def test_a_baseline_that_failed_for_another_reason_still_reads_baseline_failed() -> None:
    target = _UnscoredBaseline("every record came back unusable")

    assert _baseline_only(target, lambda: None).stopped_because == "baseline_failed"
    assert _baseline_only(target, None).stopped_because == "baseline_failed"


def test_the_spend_is_not_read_when_the_baseline_scored() -> None:
    """At the baseline the ledger is read only to name a failure; the terminator reads it
    from then on."""

    def never() -> str | None:
        raise AssertionError("read at a baseline that scored")

    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    it = iter([_FakeCoder(_result(0.60))])
    result = run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=sup,  # type: ignore[arg-type]
        make_coder=lambda: next(it),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(1),
        memory=InMemoryMemory(),
        data_summary="d",
        tuning_stop=never,
    )
    assert result.stopped_because == "max_iterations"


def test_a_budget_the_baseline_left_short_of_one_experiment_starts_no_session() -> None:
    """The terminator first weighs the spend after an experiment; the check after a scored
    baseline ends the run before the Researcher, the Supervisor or a session is asked."""

    class _Untouched:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"no session starts on a spent budget, got {name}")

    memory = InMemoryMemory()
    result = run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Untouched(),  # type: ignore[arg-type]
        make_coder=_Untouched,  # type: ignore[arg-type]
        researcher=_Untouched(),  # type: ignore[arg-type]
        terminator=MaxIterations(3),
        memory=memory,
        data_summary="d",
        tuning_stop=lambda: None,
        tuning_check=lambda: "tuning_budget",
    )

    assert result.stopped_because == "tuning_budget"
    assert (result.history, result.best) == ([], None)
    assert result.baseline.succeeded
    assert result.run_id is not None
    assert memory._runs[result.run_id]["stopped_because"] == "tuning_budget"


def test_a_budget_with_room_after_the_baseline_runs_the_loop_and_is_weighed_once() -> None:
    weighed: list[int] = []

    def check() -> str | None:
        weighed.append(1)
        return None

    sup = _FakeSupervisor([SupervisorDecision(False, "a", "try a")])
    it = iter([_FakeCoder(_result(0.60))])
    result = run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=sup,  # type: ignore[arg-type]
        make_coder=lambda: next(it),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(1),
        memory=InMemoryMemory(),
        data_summary="d",
        tuning_check=check,
    )

    assert result.stopped_because == "max_iterations"
    assert len(result.history) == 1
    assert weighed == [1]


def test_a_failed_baseline_is_never_weighed_for_the_next_experiment() -> None:
    """Only a stop the run holds names a failed baseline: a prediction would blame the
    budget for an outage."""

    def never() -> str | None:
        raise AssertionError("weighed after a failed baseline")

    target = _UnscoredBaseline("the provider did not answer 10 of 10 records")
    result = run_supervised(
        target=target,  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=object(),  # type: ignore[arg-type]
        make_coder=object,  # type: ignore[arg-type]
        terminator=MaxIterations(3),
        memory=InMemoryMemory(),
        data_summary="d",
        tuning_stop=lambda: None,
        tuning_check=never,
    )

    assert result.stopped_because == "baseline_failed"


class _Spend:
    """A tuning budget as the loop sees it: each session spends ``per``, and the budget
    stops the run when what is left cannot pay for another."""

    def __init__(self, budget: float, per: float, *, code: str = "tuning_budget") -> None:
        self.budget, self.per, self.spent, self.code = budget, per, 0.0, code
        self.checks = 0

    def stop(self) -> str | None:
        self.checks += 1
        return self.code if self.spent + self.per > self.budget else None

    def raise_to(self, budget: float) -> tuple[bool, str]:
        if budget <= self.budget:
            return False, f"the tuning budget is ${self.budget:g} and can only go up"
        self.budget = budget
        return True, f"tuning budget is now ${budget:g}"

    def top_up(self) -> object:
        from iterate.core.agent_loop import TuningTopUp

        return TuningTopUp(raise_to=self.raise_to, ask=lambda: "the tuning budget is spent")


def _typing_at_the_tuning_ask(*answers: str | tuple[str, ...]):
    """A controller whose user answers each time the run asks for more money: the
    first ask gets the first answer, and so on; once they run out, the user types stop,
    so no test can wait for ever."""
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController()
    left = list(answers)

    def reply(text: str) -> None:
        said.append(text)
        # An ask, or a refused raise, which keeps the run waiting without asking again.
        if text.startswith("the tuning budget is spent") or "can only go up" in text:
            answer = left.pop(0) if left else "stop"
            for line in (answer,) if isinstance(answer, str) else answer:
                ctrl.submit_line(line)

    ctrl.bind_reply(reply)
    return ctrl, said


def _spending_loop(
    spend: _Spend,
    scores: list[float],
    terminator: object,
    *,
    controller: object = None,
    check_after_baseline: bool = False,
) -> RunResult:
    from iterate.core.terminator import TuningBudget

    coders = iter(
        [_FakeCoder(_result(s), predictions_sha256=f"d{i}") for i, s in enumerate(scores)]
    )

    def make_coder() -> _FakeCoder:
        spend.spent += spend.per
        return next(coders)

    decisions = [SupervisorDecision(False, f"t{i}", f"try {i}") for i in range(len(scores))]
    return run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_FakeSupervisor(decisions),  # type: ignore[arg-type]
        make_coder=make_coder,  # type: ignore[arg-type]
        terminator=terminator if terminator is not None else TuningBudget(spend.stop),  # type: ignore[arg-type]
        memory=InMemoryMemory(),
        data_summary="d",
        controller=controller,  # type: ignore[arg-type]
        tuning_check=spend.stop if check_after_baseline else None,
        tuning_top_up=spend.top_up(),  # type: ignore[arg-type]
    )


def _spend_and_cap(spend: _Spend, most: int) -> object:
    from iterate.core.terminator import Composite, TuningBudget

    return Composite(TuningBudget(spend.stop), MaxIterations(most))


def test_an_interactive_run_out_of_tuning_budget_goes_on_from_where_it_is_once_raised() -> None:
    spend = _Spend(budget=1.0, per=1.0)
    ctrl, said = _typing_at_the_tuning_ask("tuning $3")

    result = _spending_loop(spend, [0.60, 0.70, 0.65], _spend_and_cap(spend, 5), controller=ctrl)

    assert [e.iteration for e in result.history] == [1, 2, 3]
    assert result.best is not None
    assert result.best.iteration == 2
    # Asked once when $1 ran out and once when $3 did, and stopped at the second.
    assert said.count("the tuning budget is spent") == 2
    assert result.stopped_because == "stopped-by-user"
    assert spend.budget == 3.0
    assert "tuning budget is now $3" in said


def test_a_scripted_run_out_of_tuning_budget_stops_with_its_best_and_never_asks() -> None:
    spend = _Spend(budget=1.0, per=1.0)

    result = _spending_loop(spend, [0.60, 0.70], _spend_and_cap(spend, 5))

    assert result.stopped_because == "tuning_budget"
    assert [e.iteration for e in result.history] == [1]
    assert result.best is not None
    assert result.best.iteration == 1


def test_a_run_whose_input_closed_stops_on_the_tuning_budget_instead_of_waiting() -> None:
    from iterate.core.interactive import RunController

    spend = _Spend(budget=1.0, per=1.0)
    ctrl = RunController()
    ctrl.close_input()

    result = _spending_loop(spend, [0.60, 0.70], _spend_and_cap(spend, 5), controller=ctrl)

    assert result.stopped_because == "tuning_budget"
    assert len(result.history) == 1


def test_stop_typed_at_the_tuning_ask_ends_the_run_as_the_users() -> None:
    spend = _Spend(budget=1.0, per=1.0)
    ctrl, _ = _typing_at_the_tuning_ask("stop")

    result = _spending_loop(spend, [0.60, 0.70], _spend_and_cap(spend, 5), controller=ctrl)

    assert result.stopped_because == "stopped-by-user"
    assert len(result.history) == 1
    assert spend.budget == 1.0


def test_a_lower_tuning_budget_is_refused_and_the_run_still_waits() -> None:
    spend = _Spend(budget=1.0, per=1.0)
    ctrl, said = _typing_at_the_tuning_ask("tuning $0.50", "tuning budget $2")

    result = _spending_loop(spend, [0.60, 0.70], _spend_and_cap(spend, 2), controller=ctrl)

    assert "the tuning budget is $1 and can only go up" in said
    assert spend.budget == 2.0
    assert len(result.history) == 2
    # The cap and the budget end it on the same check: no second ask, the budget's label.
    assert said.count("the tuning budget is spent") == 1
    assert result.stopped_because == "tuning_budget"


def test_no_ask_when_another_terminator_ends_the_run_on_the_same_check() -> None:
    spend = _Spend(budget=1.0, per=1.0)
    ctrl, said = _typing_at_the_tuning_ask("tuning $3")

    result = _spending_loop(spend, [0.60, 0.70], _spend_and_cap(spend, 1), controller=ctrl)

    assert result.stopped_because == "tuning_budget"
    assert "the tuning budget is spent" not in said
    assert spend.budget == 1.0


def test_a_provider_spend_limit_is_never_waited_on() -> None:
    spend = _Spend(budget=1.0, per=1.0, code="provider_spend_limit")
    ctrl, said = _typing_at_the_tuning_ask("tuning $3")

    result = _spending_loop(spend, [0.60, 0.70], _spend_and_cap(spend, 5), controller=ctrl)

    assert result.stopped_because == "provider_spend_limit"
    assert "the tuning budget is spent" not in said


def test_a_budget_the_baseline_left_short_is_raised_and_the_first_session_starts() -> None:
    spend = _Spend(budget=1.0, per=1.0)
    spend.spent = 0.5  # the baseline
    ctrl, said = _typing_at_the_tuning_ask("tuning $2")

    result = _spending_loop(
        spend, [0.60], _spend_and_cap(spend, 1), controller=ctrl, check_after_baseline=True
    )

    assert spend.budget == 2.0
    assert [e.iteration for e in result.history] == [1]
    assert said.count("the tuning budget is spent") == 1
    assert result.stopped_because == "tuning_budget"


def test_a_budget_the_baseline_left_short_in_a_scripted_run_starts_no_session() -> None:
    spend = _Spend(budget=1.0, per=1.0)
    spend.spent = 0.5

    result = _spending_loop(spend, [0.60], _spend_and_cap(spend, 1), check_after_baseline=True)

    assert result.stopped_because == "tuning_budget"
    assert result.history == []


def test_a_tuning_line_typed_while_the_run_runs_raises_it_at_once() -> None:
    from iterate.core.agent_loop import TuningTopUp, _make_interpreter
    from iterate.core.interactive import RunController

    spend = _Spend(budget=1.0, per=1.0)
    top_up = TuningTopUp(raise_to=spend.raise_to, ask=lambda: "")
    said: list[str] = []
    ctrl = RunController(reply=said.append)
    interpret = _make_interpreter(
        controller=ctrl,
        supervisor=object(),  # type: ignore[arg-type]
        experiments=[],
        baseline=_result(0.5),
        data_summary="d",
        tuning=top_up,
    )

    interpret(["tuning $4", "Tuning budget is $5.50.", "budget $80"], False)

    assert spend.budget == 5.5
    assert top_up.moves == 2
    assert said[:2] == ["tuning budget is now $4", "tuning budget is now $5.5"]
    # A serving budget line is never the tuning budget.
    assert said[2] != "tuning budget is now $80"


def test_a_raise_that_still_cannot_pay_for_an_experiment_asks_again_before_a_session() -> None:
    """The ledger weighs the spend again after a raise; one still short starts nothing."""
    from iterate.core.agent_loop import TuningTopUp

    spend = _Spend(budget=1.0, per=1.0)
    started: list[int] = []
    ctrl, said = _typing_at_the_tuning_ask("tuning $1.50", "tuning $3")
    top_up = TuningTopUp(
        raise_to=spend.raise_to, ask=lambda: "the tuning budget is spent", short=spend.stop
    )
    coders = iter([_FakeCoder(_result(0.60), "d0"), _FakeCoder(_result(0.70), "d1")])

    def make_coder() -> _FakeCoder:
        started.append(said.count("the tuning budget is spent"))
        spend.spent += spend.per
        return next(coders)

    result = run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_FakeSupervisor(  # type: ignore[arg-type]
            [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
        ),
        make_coder=make_coder,  # type: ignore[arg-type]
        terminator=_spend_and_cap(spend, 2),  # type: ignore[arg-type]
        memory=InMemoryMemory(),
        data_summary="d",
        controller=ctrl,
        tuning_top_up=top_up,
    )

    # $1.50 is still short of one more experiment at $1, so the run asked again before
    # the second session, and started it only once $3 was typed.
    assert said.count("the tuning budget is spent") == 2
    assert started == [0, 2]
    assert spend.budget == 3.0
    assert len(result.history) == 2


def test_a_refused_lower_budget_alone_keeps_the_run_waiting() -> None:
    spend = _Spend(budget=1.0, per=1.0)
    started: list[int] = []
    ctrl, said = _typing_at_the_tuning_ask("tuning $0.50", "tuning $2")
    coders = iter([_FakeCoder(_result(0.60), "d0"), _FakeCoder(_result(0.70), "d1")])
    # The refusal is answered, not a second ask: one ask in all.

    def make_coder() -> _FakeCoder:
        started.append(said.count("the tuning budget is spent"))
        spend.spent += spend.per
        return next(coders)

    run_supervised(
        target=_FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_FakeSupervisor(  # type: ignore[arg-type]
            [SupervisorDecision(False, "a", "try a"), SupervisorDecision(False, "b", "try b")]
        ),
        make_coder=make_coder,  # type: ignore[arg-type]
        terminator=_spend_and_cap(spend, 2),  # type: ignore[arg-type]
        memory=InMemoryMemory(),
        data_summary="d",
        controller=ctrl,
        tuning_top_up=spend.top_up(),  # type: ignore[arg-type]
    )

    assert "the tuning budget is $1 and can only go up" in said
    # The refused line did not end the wait: no session started until $2 was typed.
    assert said.count("the tuning budget is spent") == 1
    assert started == [0, 1]
    assert spend.budget == 2.0


def test_a_refused_raise_is_not_counted_as_a_move() -> None:
    from iterate.core.agent_loop import TuningTopUp

    top_up = TuningTopUp(raise_to=lambda b: (False, "no"), ask=lambda: "")

    assert top_up.read("tuning $5") == "no"
    assert top_up.moves == 0
    assert top_up.read("budget $5") is None


# ─── a try that breaks a bar is recorded and never wins (v0.8 Day 2) ─────────


@functools.cache
def _yes_no() -> TabularDataset:
    """A holdout of 100 rows with y = yes and 300 with y = no."""
    return fx.sides(["yes"] * 30 + ["no"] * 90, ["yes"] * 100 + ["no"] * 300)


def _finds(yes: int, wrong: int) -> ExperimentResult:
    """A scored try that finds ``yes`` of the 100 and says yes to ``wrong`` of the 300. Its f1
    is 2 * yes / (100 + yes + wrong)."""
    truth = _yes_no().test_target.astype(str)
    nth = truth.groupby(truth.to_numpy()).cumcount()
    answers = np.where(nth < truth.map({"yes": yes, "no": wrong}), "yes", "no")
    result = fx.tried(_yes_no(), list(answers), "f1 of yes").result
    assert result is not None
    return result


def _one_bar(at_least: float | None = None) -> Judge:
    """A bar on y = yes: code's own, or with the number a user typed."""
    bar = Bar("yes") if at_least is None else Bar("yes", floor=at_least, by="you")
    return Judge(Evals("f1 of yes", (bar,)), Look(_yes_no()))


def _f1s(history: list[Experiment]) -> list[float]:
    results = [exp.result for exp in history]
    return [result.metrics.primary_value for result in results if result and result.metrics]


class _KeptTarget(_FakeTarget):
    """Its base finds 60 of the 100 and says yes to 60 of the 300: an f1 of 0.5455."""

    def baseline(self) -> ExperimentResult:
        return _finds(60, 60)


class _CarryingCoder(_FakeCoder):
    """Keeps the score of the try it was handed to start from."""

    started_from: float | None = None

    def run(self, *, starting_score: float | None = None, **given: Any) -> CodingResult:
        self.started_from = starting_score
        return super().run(**given)


def _judged_loop(
    judge: Judge | None,
    *tries: tuple[int, int],
    supervisor: Callable[[list[SupervisorDecision]], Any] = _FakeSupervisor,
    **given: Any,
) -> tuple[RunResult, Any, list[_CarryingCoder]]:
    """A run whose tries find these numbers of rows, each held to the judge's bars."""
    coders = [_CarryingCoder(_finds(*found)) for found in tries]
    sessions = iter(coders)
    planner = supervisor(
        [SupervisorDecision(False, f"try {n}", "next: a try") for n in range(1, len(tries) + 1)]
    )
    parts: dict[str, Any] = {
        "target": _KeptTarget(),
        "make_coder": lambda: next(sessions),
        "terminator": MaxIterations(len(tries)),
        "memory": InMemoryMemory(),
    }
    result = run_supervised(
        dataset=object(),  # type: ignore[arg-type]
        supervisor=planner,
        data_summary="d",
        judge=judge,
        **(parts | given),
    )
    return result, planner, coders


@pytest.mark.parametrize("before", [[(60, 40)], []], ids=["after a best", "with no best"])
def test_a_try_that_breaks_a_bar_is_never_the_best(
    before: list[tuple[int, int]], tmp_path: Path
) -> None:
    """The last two tries lose 15 and 10 of the 60 the base finds and score highest."""
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        result, supervisor, coders = _judged_loop(
            _one_bar(),
            *before,
            (45, 0),
            (50, 0),
            memory=memory,
            terminator=Composite(MaxIterations(9), Patience(2)),
        )
        recorded = memory.history("tabular-model", result.run_id)

    best = result.history[0] if before else None
    assert result.best is best
    # Neither counts as a gain, and the next brief and session start from the try that was kept.
    assert result.stopped_because == "patience"
    assert supervisor.seen_carried[-1] is best
    assert coders[-1].started_from == (0.6 if before else None)
    assert _f1s(recorded)[-2:] == pytest.approx([90 / 145, 100 / 150])
    broke = "finds clearly fewer with y = yes than the base"
    marks = [exp.candidate.changes.get("failed_eval") for exp in recorded]
    assert marks == [None] * len(before) + [broke, broke]


def test_the_next_best_that_passes_wins() -> None:
    """The first try scores 0.6207 and is thrown out, so 0.6 has only the base to beat."""
    result, supervisor, _ = _judged_loop(_one_bar(), (45, 0), (60, 40), (60, 50))

    _, passed, _ = result.history
    assert _f1s(result.history) == pytest.approx([90 / 145, 120 / 200, 120 / 210])
    assert result.best is passed
    assert supervisor.seen_carried == [None, None, passed]


def test_a_try_that_reaches_your_number_wins() -> None:
    """At least 70 of 100 were asked for and the base finds 60. The highest score finds 69."""
    result, supervisor, _ = _judged_loop(
        _one_bar(at_least=0.7), (60, 20), (75, 150), (69, 0), (75, 120), (75, 150)
    )

    _, first, highest, second, _ = result.history
    assert _f1s(result.history) == pytest.approx(
        [120 / 180, 150 / 325, 138 / 169, 150 / 295, 150 / 325]
    )
    # Both that reach it score under the base's 0.5455.
    assert supervisor.seen_carried == [None, None, first, first, second]
    assert result.best is second
    assert highest.candidate.changes["failed_eval"] == "finds under 70 of 100 with y = yes"


@pytest.mark.parametrize("no", ["the Critic", "the serving budget"])
def test_a_try_that_reaches_your_number_still_has_to_pass_the_rest(no: str) -> None:
    leak = SimpleNamespace(review=lambda *_, **__: Verdict(leak=True, reason="it read the holdout"))
    _, price = _linear_wall(None)
    given = {"critic": leak} if no == "the Critic" else {"wall": _linear_wall(price - 1)[0]}

    result, *_ = _judged_loop(_one_bar(at_least=0.7), (75, 150), **given)

    assert "reached_eval" in result.history[0].candidate.changes
    assert result.best is None


# Where a step can fail, the try that then wins, and what the run says. The first of the two
# tries scores highest and breaks the bar, so it wins wherever the failure leaves no bar.
_FAILS = [
    pytest.param(
        "iterate.core.evals.look_at",
        1,
        [
            "the evals could not be worked out (RuntimeError: boom), so only the main score "
            "decides in this run"
        ],
        id="the look",
    ),
    pytest.param(
        "iterate.core.evals.Judge.start",
        1,
        ["evals: no bar holds a try in this run (RuntimeError: boom)"],
        id="the start of the judge",
    ),
    pytest.param(
        "iterate.core.memory.SqliteMemory.keep_evals",
        2,
        ["evals: they are not kept for your next run (RuntimeError: boom)"],
        id="keeping them",
    ),
    pytest.param(
        "iterate.core.evals.Judge.stamp",
        1,
        [f"evals: iteration {n} is held to no bar (RuntimeError: boom)" for n in (1, 2)],
        id="the stamp",
    ),
    pytest.param(
        "iterate.core.evals.Judge.who_paid",
        2,
        ["evals: what iteration 2 gives up is not known (RuntimeError: boom)"],
        id="who paid",
    ),
    pytest.param(
        "iterate.deliver.cases.build",
        2,
        ["how each try did on the groups could not be worked out: boom"],
        id="the table",
    ),
]


def _from_the_look_to_the_files(
    loop: Callable[[Judge | None, Memory], RunResult],
    breaks: str,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> tuple[RunResult, list[str]]:
    """A run as the command drives it, with the step ``breaks`` failing: its result, and what
    the screen and the log say of the failure."""

    def boom(*_: object, **__: object) -> None:
        raise RuntimeError("boom")

    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=200))
    monkeypatch.setattr("iterate.core.evals.look_at", Look)
    monkeypatch.setattr(breaks, boom)
    dataset, metric = _yes_no(), "f1 of yes"
    with (
        caplog.at_level(logging.INFO, logger="iterate.core.evals"),
        contextlib.closing(SqliteMemory(folder / "memory.db")) as memory,
    ):
        judge = cli._settle_evals(dataset, metric=metric, average=None, yes=True, memory=None)
        result = loop(judge, memory)
        cli._leaderboard(result, dataset, metric, folder, prompt=False, judge=judge)
    said = [*out.getvalue().splitlines(), *(record.getMessage() for record in caplog.records)]
    return result, [line for line in said if "boom" in line]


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
        lambda judge, memory: _judged_loop(judge, (45, 0), (60, 40), memory=memory)[0],
        breaks,
        tmp_path,
        monkeypatch,
        caplog,
    )

    assert said == lines
    assert result.stopped_because == "max_iterations"
    assert result.best is result.history[won - 1]
    assert (tmp_path / "leaderboard.csv").exists()


# Tries whose first three are each a new best, over a base of (60, 60), and what the log says.
# The second gives up nothing beside the first, and the third nothing beside the base.
_WHO_PAID = [(80, 100), (80, 40), (95, 62), (90, 90), (45, 0)]
_WHO_PAID_SAID = [
    "evals: Better than the base: 20 more of the 100 with y = yes.",
    "evals: Worse than the base: 40 fewer of the 300 with y = no.",
    "evals: Better than try 2: 15 more of the 100 with y = yes.",
    "evals: Worse than try 2: 22 fewer of the 300 with y = no.",
    "evals: iteration 5 is thrown out: it finds clearly fewer with y = yes than the base",
]


def test_who_paid_is_said_at_a_new_best(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="iterate.core.evals"):
        result, *_ = _judged_loop(_one_bar(), *_WHO_PAID)

    assert result.best is result.history[2]
    said = [record.getMessage() for record in caplog.records if record.name.endswith("evals")]
    assert said == _WHO_PAID_SAID


class _RoutingSupervisor(_GuidedSupervisor):
    """Keeps every typed line it is asked to route."""

    def __init__(self, decisions: list[SupervisorDecision]) -> None:
        super().__init__(decisions)
        self.routed: list[str] = []

    def route_message(self, text: str, *, live_session: bool) -> str:
        self.routed.append(text)
        return "steer_now"


def test_a_typed_line_the_judge_cannot_read_is_still_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iterate.core.interactive import RunController

    def boom(*_: object) -> bool:
        raise RuntimeError("boom")

    monkeypatch.setattr(Judge, "read", boom)
    ctrl = RunController()
    ctrl.submit_line("prefer smaller models")

    result, supervisor, _ = _judged_loop(
        _one_bar(), (60, 40), supervisor=_GuidedSupervisor, controller=ctrl
    )

    assert supervisor.seen_guidance == ["prefer smaller models"]
    assert result.best is result.history[0]


def test_a_switch_that_breaks_a_bar_does_not_move_the_run() -> None:
    """It scores highest on the holdout, and is asked no training row after it."""
    from tests.unit.test_switch_loop import HOLDOUT, A, B, FakeHooks, _prompt_json, _switcher

    def asked(yes: int, wrong: int) -> ExperimentResult:
        result = _finds(yes, wrong)
        result.artifacts[codegen.PROMPT_JSON] = _prompt_json(Prompt("tuned", "{input}"))
        return result

    class _Hooks(FakeHooks):
        def holdout(self, *args: Any, **given: Any) -> ExperimentResult:
            super().holdout(*args, **given)
            return asked(45, 0)

    hooks = _Hooks({B.name: 0.0})
    switcher = _switcher(hooks)
    result = run_supervised(
        target=_KeptTarget(),
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_FakeSupervisor([SupervisorDecision(False, "a", "b")]),  # type: ignore[arg-type]
        make_coder=lambda: _FakeCoder(asked(60, 40)),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
        switcher=switcher,
        judge=_one_bar(),
    )

    session, switch = result.history
    assert _f1s(result.history) == pytest.approx([0.6, 90 / 145])
    assert result.best is session
    row = switch.candidate.changes["switch"]
    assert (row["outcome"], row["why"]) == (
        "stayed",
        "it finds clearly fewer with y = yes than the base",
    )
    assert hooks.asked == [("holdout", B.name, HOLDOUT)]
    assert switcher.at == A


def _versions(*found: tuple[int, int]) -> list[dict[str, Any]]:
    """The versions in the prompts.yaml of a run whose prompts find these numbers of rows."""
    history = _judged_loop(_one_bar(), *found)[0].history
    for exp in history:
        assert exp.result is not None
        exp.result.artifacts[codegen.PROMPT_JSON] = '{"system": "s", "user_template": "{input}"}'
    text = prompt_record.build(
        task="Say yes or no.",
        metric="f1 of yes",
        direction="maximize",
        model_under_test="gemma4:12b",
        baseline_prompt=Prompt("Say yes or no.", "{input}"),
        baseline_score=120 / 220,
        history=history,
    )
    versions: list[dict[str, Any]] = yaml.safe_load(text)["versions"]
    return versions


def test_a_prompt_that_broke_a_bar_is_never_marked_best() -> None:
    marks = [
        (version["version"], version["best"], version.get("failed_eval"))
        for version in _versions((60, 40), (45, 0))
    ]

    assert marks == [
        ("v0", False, None),
        ("v1", True, None),
        ("v2", False, "finds clearly fewer with y = yes than the base"),
    ]


def test_a_version_that_broke_a_bar_is_known_again() -> None:
    """Given back to a run without its user_template, it is a version of an earlier run and
    not the user's own prompt, which would put its holdout score in front of the model."""
    _, version = _versions((45, 0))
    del version["user_template"]

    assert cli._earlier_versions([version]) == [version]


# ─── what is asked between the baseline and the first try (v0.8) ─────────────


class _Elapsed:
    """Ends the run after its first try and keeps the working time it was told."""

    def __init__(self) -> None:
        self.seconds: list[float] = []

    def update_and_check(self, state: Any) -> str:
        self.seconds.append(state.elapsed_seconds)
        return "told"


def test_what_is_asked_before_the_first_try_is_kept_and_is_no_working_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It takes ten minutes, and --until counts none of them, as it counts none of the baseline."""
    judge, now, order = _one_bar(), [100.0], list[str]()
    monkeypatch.setattr("iterate.core.agent_loop.perf_counter", lambda: now[0])

    def asks() -> None:
        order.append("asked")
        now[0] += 600
        judge.evals = dataclasses.replace(judge.evals, why="found since")

    class _Plans(_FakeSupervisor):
        def decide(self, **given: Any) -> SupervisorDecision:
            order.append("planned")
            now[0] += 7
            return super().decide(**given)

    clock = _Elapsed()
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        more = {"memory": memory, "terminator": clock, "before_the_first_try": asks}
        result, *_ = _judged_loop(judge, (60, 40), supervisor=_Plans, **more)
        (kept,) = memory._conn.execute("SELECT evals_json FROM run_evals").fetchone()
    assert order == ["asked", "planned"]
    assert clock.seconds == [7.0]
    assert json.loads(kept)["why"] == "found since"
    assert len(result.history) == 1


def test_a_provider_that_takes_no_more_calls_before_the_first_try_ends_the_run() -> None:
    """Every call of a try would be turned away, and the agents' calls before it are paid for."""
    stop = "provider_spend_limit"
    result, supervisor, coders = _judged_loop(
        _one_bar(), (60, 40), before_the_first_try=lambda: stop
    )
    assert (result.stopped_because, result.history, result.best) == (stop, [], None)
    assert supervisor.seen_carried == []
    assert [coder.started_from for coder in coders] == [None]


def test_nothing_is_asked_where_the_user_has_asked_for_the_end() -> None:
    from iterate.core.interactive import RunController

    chat = RunController()
    chat.request_graceful_stop()
    asked: list[str] = []
    more = {"controller": chat, "before_the_first_try": lambda: asked.append("asked")}
    result, *_ = _judged_loop(_one_bar(), (60, 40), **more)
    assert (asked, result.stopped_because) == ([], "stopped-by-user")


def test_a_ctrl_c_while_it_is_asked_ends_the_run_as_one_in_a_try_does() -> None:
    def pressed() -> None:
        raise KeyboardInterrupt

    result, supervisor, _ = _judged_loop(_one_bar(), (60, 40), before_the_first_try=pressed)
    assert (result.stopped_because, result.history) == ("interrupted", [])
    assert supervisor.seen_carried == []
