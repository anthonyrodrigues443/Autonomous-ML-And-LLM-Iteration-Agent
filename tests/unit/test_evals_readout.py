"""Reading a run out of a memory database written by any version."""

from __future__ import annotations

import contextlib
import itertools
import json
import sqlite3
from typing import TYPE_CHECKING, Any, Literal

import pytest

from evals.readout import UnreadableRunError, read
from iterate.core.memory import SqliteMemory
from iterate.core.supervisor import best_of_run
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_SCHEMA = """
CREATE TABLE runs (
    id TEXT PRIMARY KEY, target_name TEXT NOT NULL, baseline_json TEXT NOT NULL,
    started_at TEXT NOT NULL, finished_at TEXT, stopped_because TEXT
);
CREATE TABLE experiments (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, target_name TEXT NOT NULL,
    experiment_json TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def _metrics(value: float, *, primary: str = "f1", direction: str = "maximize") -> dict[str, Any]:
    return {"values": {primary: value}, "primary": primary, "direction": direction}


def _write_db(
    path: Path,
    *,
    baseline: dict[str, Any] | None,
    experiments: list[dict[str, Any]],
    stopped_because: str = "patience",
) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA)
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
        (
            "run-1",
            "tabular-model",
            json.dumps({"experiment_id": "baseline", "metrics": baseline}),
            "2026-08-08T10:00:00+00:00",
            "2026-08-08T11:00:00+00:00",
            stopped_because,
        ),
    )
    for index, payload in enumerate(experiments):
        conn.execute(
            "INSERT INTO experiments VALUES (?, ?, ?, ?, ?)",
            (
                f"exp-{index}",
                "run-1",
                "tabular-model",
                json.dumps(payload),
                f"2026-08-08T10:{index:02d}:00+00:00",
            ),
        )
    conn.commit()
    conn.close()
    return path


def _experiment(
    score: float | None,
    *,
    iteration: int = 1,
    rejected: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    changes: dict[str, Any] = {"model": "sklearn.ensemble.RandomForestClassifier"}
    if rejected:
        changes["critic_rejected"] = "fitted the scaler on the holdout"
    payload: dict[str, Any] = {
        "id": f"exp-{iteration}",
        "iteration": iteration,
        "status": "completed" if score is not None else "failed",
        "candidate": {"description": "try a forest", "changes": changes},
        "result": (
            {"experiment_id": f"exp-{iteration}", "metrics": _metrics(score)}
            if score is not None
            else {"experiment_id": f"exp-{iteration}", "error": "kernel died"}
        ),
    }
    payload.update(extra or {})
    return payload


def test_reads_baseline_and_best(tmp_path: Path) -> None:
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.60),
        experiments=[_experiment(0.62, iteration=1), _experiment(0.67, iteration=2)],
    )

    (run,) = read(db)

    assert run.baseline == pytest.approx(0.60)
    assert run.best == pytest.approx(0.67)
    assert run.metric == "f1"
    assert run.direction == "maximize"
    assert run.n_experiments == 2
    assert run.stopped_because == "patience"


def test_a_database_written_by_an_older_version_still_reads(tmp_path: Path) -> None:
    """The whole reason this module avoids the pydantic models.

    An experiment carrying fields the current schema does not know about — and
    missing ones it does — must still be readable, because that is exactly what a
    v0.1 database looks like to v0.5 code. Parsing through `extra="forbid"` models
    would raise here and make cross-version comparison impossible.
    """
    ancient = {
        "id": "exp-1",
        "iteration": 1,
        "status": "completed",
        "candidate": {"description": "old", "changes": {"model": "x"}},
        "result": {"experiment_id": "exp-1", "metrics": _metrics(0.71)},
        "a_field_removed_in_v0_2": "still here",
        "another_one": {"nested": True},
    }
    db = _write_db(tmp_path / "memory.db", baseline=_metrics(0.60), experiments=[ancient])

    (run,) = read(db)

    assert run.best == pytest.approx(0.71)


def test_a_rejected_score_cannot_become_the_best(tmp_path: Path) -> None:
    """A leak the Critic caught is not a result. Banking it in the measurement tool
    would reintroduce the exact bug the Critic exists to prevent."""
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.60),
        experiments=[
            _experiment(0.81, iteration=1, rejected=True),
            _experiment(0.64, iteration=2),
        ],
    )

    (run,) = read(db)

    assert run.best == pytest.approx(0.64)
    assert run.n_rejected == 1


def test_best_is_none_when_nothing_beat_the_baseline(tmp_path: Path) -> None:
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.60),
        experiments=[_experiment(0.55, iteration=1), _experiment(0.58, iteration=2)],
    )

    (run,) = read(db)

    assert run.best is None


def test_a_minimising_metric_takes_the_lowest_score(tmp_path: Path) -> None:
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(400.0, primary="rmse", direction="minimize"),
        experiments=[
            {
                "id": "exp-1",
                "iteration": 1,
                "status": "completed",
                "candidate": {"description": "ridge", "changes": {"model": "x"}},
                "result": {
                    "experiment_id": "exp-1",
                    "metrics": _metrics(380.0, primary="rmse", direction="minimize"),
                },
            },
            {
                "id": "exp-2",
                "iteration": 2,
                "status": "completed",
                "candidate": {"description": "boosted", "changes": {"model": "y"}},
                "result": {
                    "experiment_id": "exp-2",
                    "metrics": _metrics(321.56, primary="rmse", direction="minimize"),
                },
            },
        ],
    )

    (run,) = read(db)

    assert run.direction == "minimize"
    assert run.best == pytest.approx(321.56)


def test_failed_experiments_are_counted_not_scored(tmp_path: Path) -> None:
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.60),
        experiments=[_experiment(None, iteration=1), _experiment(0.63, iteration=2)],
    )

    (run,) = read(db)

    assert run.n_failed == 1
    assert run.best == pytest.approx(0.63)


def test_a_run_that_died_before_its_baseline_reads_as_no_baseline(tmp_path: Path) -> None:
    db = _write_db(tmp_path / "memory.db", baseline=None, experiments=[])

    (run,) = read(db)

    assert run.baseline is None
    assert run.best is None


def test_a_database_that_is_not_a_memory_db_raises(tmp_path: Path) -> None:
    path = tmp_path / "other.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE something_else (id TEXT)")
    conn.commit()
    conn.close()

    with pytest.raises(UnreadableRunError):
        read(path)


# ─── the marks a run's bars leave (v0.8 Day 2) ───────────────────────────────


def _marked(score: float, iteration: int, **marks: Any) -> dict[str, Any]:
    payload = _experiment(score, iteration=iteration)
    payload["candidate"]["changes"].update(marks)
    return payload


@pytest.mark.parametrize(("kept", "best"), [(0.64, 0.64), (0.58, None)])
def test_a_thrown_out_score_cannot_become_the_best(
    tmp_path: Path, kept: float, best: float | None
) -> None:
    broke = "finds clearly fewer with y = yes than the base"
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.60),
        experiments=[_marked(0.71, 1, failed_eval=broke), _experiment(kept, iteration=2)],
    )

    (run,) = read(db)

    assert run.best == best
    assert [row.thrown_out for row in run.experiments] == [True, False]


def test_a_score_that_reached_your_number_is_the_best_under_the_baseline(tmp_path: Path) -> None:
    reached = "finds at least 70 of 100 with y = yes, which the base does not"
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.55),
        experiments=[
            _marked(0.46, 1, reached_eval=reached),
            _marked(0.67, 2, failed_eval="finds under 70 of 100 with y = yes"),
            _marked(0.51, 3, reached_eval=reached),
        ],
    )

    (run,) = read(db)

    assert run.best == pytest.approx(0.51)
    assert [row.reached for row in run.experiments] == [True, False, True]


_REACHED = {"reached_eval": "finds at least 70 of 100 with y = yes, which the base does not"}
_TOO_DEAR = {"over_budget": 147.0}


@pytest.mark.parametrize(
    ("tries", "best"),
    [
        ([(0.51, {}), (0.46, _REACHED)], 0.46),
        ([(0.46, _REACHED), (0.51, {})], 0.51),
        ([(0.46, _REACHED), (0.58, _TOO_DEAR)], 0.46),
        ([(0.58, _REACHED | _TOO_DEAR)], None),
    ],
    ids=["a loss before it", "a gain on it", "too dear after it", "too dear itself"],
)
def test_a_number_you_typed_counts_from_the_try_that_reached_it(
    tmp_path: Path, tries: list[tuple[float, dict[str, Any]]], best: float | None
) -> None:
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.55),
        experiments=[_marked(score, n, **marks) for n, (score, marks) in enumerate(tries, 1)],
    )

    (run,) = read(db)

    assert run.best == best


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_the_best_is_the_try_the_run_kept(
    tmp_path: Path, direction: Literal["maximize", "minimize"]
) -> None:
    """Up to three of these tries in every order, over a baseline of 0.5, beside the winner
    `best_of_run` finds, which the tests of the loop hold to the loop's own."""

    def scored(value: float) -> ExperimentResult:
        metrics = Metrics(values={"f1": value}, primary="f1", direction=direction)
        return ExperimentResult(experiment_id="e", metrics=metrics)

    def tried(value: float, marks: dict[str, Any]) -> Experiment:
        changes = {"code": "x = 1", **marks}
        return Experiment(
            candidate=Candidate(description="a try", changes=changes, rationale="r"),
            target="tabular-model",
            hypothesis="h",
            status="completed",
            result=scored(value),
        )

    broke = {"failed_eval": "finds clearly fewer with y = yes than the base"}
    scores = [
        *((0.48, {}), (0.52, {}), (0.45, _REACHED), (0.55, _REACHED)),
        *((0.30, broke), (0.70, broke), (0.25, _TOO_DEAR), (0.75, _TOO_DEAR)),
    ]
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        for many in (1, 2, 3):
            for tries in itertools.permutations(scores, many):
                run_id = memory.start_run("tabular-model", scored(0.5))
                for score, marks in tries:
                    memory.record(run_id, tried(score, marks))
        runs = memory.earlier_runs("tabular-model")
        kept = {run.run_id: best_of_run(run.experiments, run.baseline) for run in runs}

    found = {run.run_id: run.best for run in read(tmp_path / "memory.db")}

    assert len(found) == 8 + 8 * 7 + 8 * 7 * 6
    for run_id, won in kept.items():
        metrics = won.result.metrics if won is not None and won.result is not None else None
        assert found[run_id] == (metrics.primary_value if metrics is not None else None)


@pytest.mark.parametrize(
    "changes",
    [{}, None, "a note", ["a", "list"]],
    ids=["no marks", "no changes", "a note", "a list"],
)
def test_a_database_without_the_marks_reads_as_before(tmp_path: Path, changes: Any) -> None:
    """Neither try beat its baseline, and neither is marked."""
    old = _experiment(0.58, iteration=1)
    old["candidate"]["changes"] = changes
    db = _write_db(
        tmp_path / "memory.db",
        baseline=_metrics(0.60),
        experiments=[old, _experiment(0.55, iteration=2)],
    )

    (run,) = read(db)

    assert run.best is None
    assert [(row.score, row.thrown_out, row.reached) for row in run.experiments] == [
        (0.58, False, False),
        (0.55, False, False),
    ]
