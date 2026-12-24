"""Every line that prints a score's name beside its number: a plain name reads as it always
did, and a name with a label in it gets room around the equals sign, never `1=0.6169`."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import agent_loop, code_proposer, proposer, supervisor
from iterate.core import vision_levers as vl
from iterate.core.memory import EarlierRun, SqliteMemory
from iterate.core.terminator import MaxIterations
from iterate.deliver import int8
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from tests.unit.test_cli_run import _plain, _stub_run_orchestrator, _write_tiny_csv, app, runner
from tests.unit.test_orchestrator import _cand, _FakeProposer, _FakeTarget, _orch
from tests.unit.test_vision_roles import RECIPE, fit_cell
from tests.unit.test_vision_session import _scored, _session

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.unit,
    pytest.mark.parametrize(
        ("metric", "equals", "beside"),
        [("f1", "f1=", "f1 "), ("f1 of 1", "f1 of 1 = ", "f1 of 1 = ")],
        ids=["plain", "with a label"],
    ),
]


def _result(metric: str, score: float) -> ExperimentResult:
    metrics = Metrics(values={metric: score}, primary=metric, direction="maximize", n_samples=9)
    return ExperimentResult(experiment_id="e", metrics=metrics)


def _tried(metric: str, score: float, hypothesis: str = "h") -> Experiment:
    return Experiment(
        candidate=Candidate(description="t", changes={"model": "m"}, rationale="r"),
        target="t",
        hypothesis=hypothesis,
        status="completed",
        result=_result(metric, score),
    )


def _earlier(metric: str, score: float) -> EarlierRun:
    return EarlierRun(
        run_id="abcdef0123",
        target_name="t",
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        record=None,
        baseline=_result(metric, 0.5),
        experiments=(_tried(metric, score),),
    )


def test_a_lever_that_lost_twice(metric: str, equals: str, beside: str) -> None:
    best = _tried(metric, 0.8, "so far: x. next: read: look at rows.")
    lost = [_tried(metric, score, f"so far: x. next: few-shot: {score}.") for score in (0.78, 0.77)]
    said = supervisor._prompt_dead_lever_reason(
        "so far: x. next: few-shot: c.",
        [best, *lost],
        best,
        baseline_score=0.5,
        metric=metric,
    )
    assert f"this run: {beside}0.7800 then 0.7700" in str(said)


def test_a_switch(metric: str, equals: str, beside: str) -> None:
    switch = {"to": {"name": "a"}, "from": {"name": "b"}, "holdout": [0.8, 0.7]}
    said = supervisor._switch_line({**switch, "outcome": "switched"}, metric)
    assert f": {beside}0.8000 on the holdout against" in said


def test_the_history_each_planner_reads(metric: str, equals: str, beside: str) -> None:
    history = [_tried(metric, 0.6169)]
    for planner in (supervisor, proposer, code_proposer):
        said = "\n".join(planner._format_history(history, metric))
        assert said.endswith(f"-> {equals}0.6169"), planner.__name__


def test_an_earlier_run(metric: str, equals: str, beside: str) -> None:
    won, lost = _earlier(metric, 0.6169), _earlier(metric, 0.4)
    assert f"its baseline: {equals}0.5000" in supervisor._earlier_record(won, "tabular")
    said = supervisor._earlier_outcome(won, metric)
    assert f"best {beside}0.6169 on that run's data" in said
    said = supervisor._earlier_outcome(lost, metric)
    assert said == f"nothing beat its baseline, {beside}0.5000 on that run's data"


def test_a_fit_on_photos(metric: str, equals: str, beside: str) -> None:
    recipe = {**RECIPE, "epochs": 3}
    cell, *_ = fit_cell(recipe, [0.9, 0.95, 0.96], 0.97, planned=3, secs=9, start=RECIPE)
    assert f"val {beside}0.9700" in vl.evidence([cell], metric)


def test_the_int8_copy(metric: str, equals: str, beside: str) -> None:
    said = int8.judge(metric, {metric: 0.9}, {metric: 0.895}, holdout=5000).words
    assert said.startswith(f"{beside}0.8950 on the CPU")


def test_a_second_submission_on_photos(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], metric: str, equals: str, beside: str
) -> None:
    session = _session(tmp_path)
    session.metric = metric
    session.submit(_scored(session, 0.9573, lr=0.001))
    session.submit(_scored(session, 0.9313, lr=0.002))
    said = f"KEPT the earlier submission: its val {beside}0.9573 is not beaten by 0.9313"
    assert said in capsys.readouterr().out


def test_the_log_of_each_loop(
    caplog: pytest.LogCaptureFixture, metric: str, equals: str, beside: str
) -> None:
    class Named(_FakeTarget):
        def _result(self, experiment_id: str, score: float | None) -> ExperimentResult:
            return _result(metric, score or 0.0)

    nowhere: dict[str, Any] = dict.fromkeys(
        ("won", "best", "paired", "filed_as", "controller", "on_experiment")
    )
    with caplog.at_level(logging.INFO):
        agent_loop._settle(
            _tried(metric, 0.6169),
            title="t",
            baseline=_result(metric, 0.5),
            memory=SimpleNamespace(record=lambda *_: None),  # type: ignore[arg-type]
            run_id="r",
            iteration=1,
            **nowhere,
        )
        target = Named(results={"a.A": 0.6169})
        _orch(target, _FakeProposer([_cand("a.A")]), MaxIterations(1)).run()
    said = [record.getMessage() for record in caplog.records]
    assert f"agent loop: iteration 1 't' -> {equals}0.6169" in said
    assert f"orchestrator: iteration 1 a.A -> {equals}0.6169" in said


def test_a_baseline_from_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str, equals: str, beside: str
) -> None:
    data, db = tmp_path / "d.csv", tmp_path / "memory.db"
    _write_tiny_csv(data)
    memory = SqliteMemory(db)
    run_id = memory.start_run("tabular-model", _result(metric, 0.6))
    memory.record(run_id, _tried(metric, 0.79))
    memory.finish_run(run_id, "max_iterations")
    memory.close()
    _stub_run_orchestrator(monkeypatch)

    flags = ["--target", "churn", "--metric", "f1", "--spec", "--memory", str(db)]
    result = runner.invoke(app, ["run", "--data", str(data), *flags])

    assert result.exit_code == 0, result.output
    said = " ".join(_plain(result.output).split())
    assert f"baseline from memory: t ({equals}0.7900 on that run's data)" in said
