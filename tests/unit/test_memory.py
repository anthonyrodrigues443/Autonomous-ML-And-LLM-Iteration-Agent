"""Tests for the Memory protocol + InMemoryMemory + SqliteMemory.

The shared tests are parameterized over both backends — they must behave
identically. Sqlite-specific tests verify on-disk persistence + roundtrip.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core.memory import (
    InMemoryMemory,
    LastRun,
    Memory,
    ProposerFailure,
    RunRecord,
    SqliteMemory,
    cannot_keep,
    record_stop,
    saved_columns,
    saved_evals,
    saved_split,
)
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

if TYPE_CHECKING:
    from pathlib import Path


def _baseline(score: float = 0.70) -> ExperimentResult:
    return ExperimentResult(
        experiment_id="baseline",
        metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize", n_samples=100),
    )


def _experiment(model: str, score: float | None = None) -> Experiment:
    candidate = Candidate(description=f"try {model}", changes={"model": model}, rationale="r")
    if score is None:
        return Experiment(
            candidate=candidate,
            target="t",
            hypothesis="x",
            status="failed",
            result=ExperimentResult(experiment_id="x", error="boom"),
        )
    result = ExperimentResult(
        experiment_id="x",
        metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize", n_samples=100),
    )
    return Experiment(
        candidate=candidate,
        target="t",
        hypothesis="x",
        status="completed",
        result=result,
    )


@pytest.fixture(params=["in-memory", "sqlite"])
def memory(request: pytest.FixtureRequest, tmp_path: Path) -> Memory:
    if request.param == "in-memory":
        return InMemoryMemory()
    return SqliteMemory(tmp_path / "memory.db")


# ─── Shared behavior (both backends) ─────────────────────────────────────


def test_implementations_satisfy_the_memory_protocol(tmp_path: Path) -> None:
    assert isinstance(InMemoryMemory(), Memory)
    assert isinstance(SqliteMemory(tmp_path / "memory.db"), Memory)


def test_records_and_returns_experiments_in_order(memory: Memory) -> None:
    run_id = memory.start_run("t", _baseline())
    memory.record(run_id, _experiment("a.A", 0.72))
    memory.record(run_id, _experiment("b.B", 0.75))

    history = memory.history("t")

    assert len(history) == 2
    assert history[0].candidate.changes["model"] == "a.A"
    assert history[1].candidate.changes["model"] == "b.B"


def test_history_scoped_by_target_name(memory: Memory) -> None:
    run_a = memory.start_run("target-a", _baseline())
    run_b = memory.start_run("target-b", _baseline())
    memory.record(run_a, _experiment("a.A", 0.7))
    memory.record(run_b, _experiment("b.B", 0.8))

    assert [e.candidate.changes["model"] for e in memory.history("target-a")] == ["a.A"]
    assert [e.candidate.changes["model"] for e in memory.history("target-b")] == ["b.B"]


def test_proposer_failures_kept_separate_from_history(memory: Memory) -> None:
    run_id = memory.start_run("t", _baseline())
    memory.record_proposer_failure(run_id, iteration=1, current_model="m", error="boom")

    assert memory.history("t") == []
    failures = memory.proposer_failures("t")
    assert len(failures) == 1
    assert failures[0].iteration == 1
    assert failures[0].current_model == "m"
    assert failures[0].error == "boom"
    assert isinstance(failures[0], ProposerFailure)


def test_history_accumulates_across_runs_on_same_target(memory: Memory) -> None:
    run_1 = memory.start_run("t", _baseline())
    memory.record(run_1, _experiment("a.A", 0.7))
    memory.finish_run(run_1, "max_iterations")

    run_2 = memory.start_run("t", _baseline())
    memory.record(run_2, _experiment("b.B", 0.8))

    history = memory.history("t")
    assert [e.candidate.changes["model"] for e in history] == ["a.A", "b.B"]


def test_finish_run_is_callable(memory: Memory) -> None:
    run_id = memory.start_run("t", _baseline())
    memory.finish_run(run_id, "max_iterations")  # no exception


def test_unknown_run_id_raises(memory: Memory) -> None:
    with pytest.raises(ValueError, match="unknown run_id"):
        memory.record("does-not-exist", _experiment("a.A", 0.7))


def test_a_rewritten_experiment_keeps_its_place(memory: Memory) -> None:
    run_id = memory.start_run("t", _baseline())
    # The base a prompt run stood on is filed under another name.
    first, second = _experiment("a.A", 0.7), _experiment("b.B", 0.8)
    memory.record(run_id, first, target_name="elsewhere")
    memory.record(run_id, second)
    changed = first.model_copy(deep=True)
    changed.candidate.changes["failed_eval"] = "it broke a bar"

    memory.rewrite(run_id, changed)

    assert memory.history("elsewhere", run_id) == [changed]
    assert memory.history("t", run_id) == [second]


def test_an_experiment_the_run_never_recorded_is_not_rewritten(memory: Memory) -> None:
    run_id, other = (memory.start_run("t", _baseline()) for _ in range(2))
    kept = _experiment("a.A", 0.7)
    memory.record(run_id, kept)

    for run, one in ((run_id, _experiment("a.A", 0.7)), (other, kept)):
        with pytest.raises(ValueError, match="recorded no experiment"):
            memory.rewrite(run, one)

    assert memory.history("t") == [kept]


# ─── Sqlite-specific ─────────────────────────────────────────────────────


def test_sqlite_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"

    first = SqliteMemory(path)
    run_id = first.start_run("t", _baseline())
    first.record(run_id, _experiment("xgboost.XGBClassifier", 0.78))
    first.finish_run(run_id, "max_iterations")
    first.close()

    second = SqliteMemory(path)
    history = second.history("t")
    assert len(history) == 1
    assert history[0].candidate.changes["model"] == "xgboost.XGBClassifier"


def test_sqlite_keeps_the_order_and_the_hour_of_a_rewritten_experiment(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    memory = SqliteMemory(path)
    run_id = memory.start_run("t", _baseline())
    tries = [_experiment(name, 0.7) for name in ("a.A", "b.B", "c.C")]
    for one in tries:
        memory.record(run_id, one)

    def hours() -> list[tuple[str, str]]:
        with sqlite3.connect(path) as db:
            return db.execute("SELECT id, created_at FROM experiments ORDER BY rowid").fetchall()

    before = hours()
    tries[0].candidate.changes["failed_eval"] = "it broke a bar"
    memory.rewrite(run_id, tries[0])
    memory.close()

    assert hours() == before
    assert SqliteMemory(path).history("t") == tries


def test_sqlite_creates_parent_dir_and_schema_on_first_use(tmp_path: Path) -> None:
    nested = tmp_path / "sub" / "deeper" / "memory.db"
    memory = SqliteMemory(nested)

    assert nested.exists()
    run_id = memory.start_run("t", _baseline())  # would fail without schema
    memory.record(run_id, _experiment("a.A", 0.7))
    assert len(memory.history("t")) == 1


def test_sqlite_roundtrip_preserves_experiment_shape(tmp_path: Path) -> None:
    memory = SqliteMemory(tmp_path / "memory.db")
    run_id = memory.start_run("t", _baseline())
    original = _experiment("xgboost.XGBClassifier", 0.78)
    memory.record(run_id, original)

    loaded = memory.history("t")[0]
    assert loaded.id == original.id
    assert loaded.candidate.changes == original.candidate.changes
    assert loaded.candidate.rationale == original.candidate.rationale
    assert loaded.result is not None
    assert loaded.result.metrics is not None
    assert loaded.result.metrics.primary_value == pytest.approx(0.78)
    assert loaded.status == "completed"


def test_sqlite_roundtrips_the_experiment_digest(tmp_path: Path) -> None:
    from iterate.schemas.experiment import ExperimentDigest

    memory = SqliteMemory(tmp_path / "memory.db")
    run_id = memory.start_run("t", _baseline())
    exp = _experiment("xgboost.XGBClassifier", 0.78).model_copy(
        update={
            "digest": ExperimentDigest(
                techniques=["OneHotEncoder", "XGBClassifier"],
                data_insights=["27% positive class"],
                what_helped=["target encoding: 0.55 -> 0.61"],
                score=0.78,
                val_trail="0.55 -> 0.61",
                takeaway="add an interaction feature",
            )
        }
    )
    memory.record(run_id, exp)

    loaded = memory.history("t")[0]
    assert loaded.digest is not None  # the digest survives the JSON roundtrip
    assert loaded.digest.what_helped == ["target encoding: 0.55 -> 0.61"]
    assert loaded.digest.takeaway == "add an interaction feature"
    assert loaded.digest.score == pytest.approx(0.78)


# ─── A hard stop's own record of the run's end ───────────────────────────


def _end(db: Path, run_id: str) -> tuple[str | None, str | None]:
    conn = sqlite3.connect(db)
    try:
        found: tuple[str | None, str | None] = conn.execute(
            "SELECT stopped_because, finished_at FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
    finally:
        conn.close()
    return found


def test_a_hard_stop_records_the_end_from_a_thread_the_memory_does_not_belong_to(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    memory = SqliteMemory(db)
    run_id = memory.start_run("t", _baseline())
    other = memory.start_run("t", _baseline())
    done: list[bool] = []

    stop = threading.Thread(target=lambda: done.append(record_stop(db, run_id, "stopped-by-user")))
    stop.start()
    stop.join(10)

    assert done == [True]
    why, when = _end(db, run_id)
    assert why == "stopped-by-user"
    assert when is not None
    assert datetime.fromisoformat(when).tzinfo is not None
    assert _end(db, other) == (None, None)


def test_a_hard_stop_leaves_an_end_the_loop_already_recorded(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    memory = SqliteMemory(db)
    run_id = memory.start_run("t", _baseline())
    memory.finish_run(run_id, "patience")
    recorded = _end(db, run_id)

    assert record_stop(db, run_id, "stopped-by-user") is True
    assert _end(db, run_id) == recorded
    assert recorded[0] == "patience"


def test_a_hard_stop_makes_no_file_and_never_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere" / "memory.db"
    absent = tmp_path / "absent.db"
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a database at all " * 64)

    assert record_stop(missing, "r", "stopped-by-user") is False
    assert record_stop(absent, "r", "stopped-by-user") is False
    assert record_stop(junk, "r", "stopped-by-user") is False
    assert not missing.parent.exists()
    assert junk.read_bytes() == b"not a database at all " * 64
    assert sorted(path.name for path in tmp_path.iterdir()) == ["junk.db"]


def test_a_hard_stop_records_the_end_in_a_folder_named_with_a_hash(tmp_path: Path) -> None:
    """In an address written by hand sqlite takes a # as the start of a fragment: the end
    would go to a new, empty file named up to the #, and the run would read as still
    going."""
    folder = tmp_path / "runs #2"
    folder.mkdir()
    db = folder / "memory.db"
    memory = SqliteMemory(db)
    run_id = memory.start_run("t", _baseline())
    memory.close()

    assert record_stop(db, run_id, "stopped-by-user") is True

    why, when = _end(db, run_id)
    assert why == "stopped-by-user"
    assert when is not None
    assert sorted(path.name for path in tmp_path.iterdir()) == ["runs #2"]
    assert sorted(path.name for path in folder.iterdir()) == ["memory.db"]


def test_a_hard_stop_gives_up_on_a_db_another_connection_holds(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    run_id = SqliteMemory(db).start_run("t", _baseline())
    held = sqlite3.connect(db, isolation_level=None)
    held.execute("BEGIN EXCLUSIVE")
    started = time.monotonic()
    try:
        assert record_stop(db, run_id, "stopped-by-user", timeout=0.05) is False
    finally:
        held.execute("ROLLBACK")
        held.close()

    assert time.monotonic() - started < 5.0
    assert _end(db, run_id) == (None, None)


# ─── A database an earlier release wrote ─────────────────────────────────


_SCHEMA_0_7_1 = """
CREATE TABLE runs (
    id              TEXT PRIMARY KEY,
    target_name     TEXT NOT NULL,
    baseline_json   TEXT NOT NULL,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    stopped_because TEXT
);
CREATE TABLE experiments (
    id              TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    target_name     TEXT NOT NULL,
    experiment_json TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE INDEX idx_experiments_target ON experiments(target_name, created_at);
CREATE TABLE proposer_failures (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    target_name     TEXT NOT NULL,
    iteration       INTEGER NOT NULL,
    current_model   TEXT NOT NULL,
    error           TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE INDEX idx_proposer_failures_target
    ON proposer_failures(target_name, created_at);
CREATE TABLE run_records (
    run_id          TEXT PRIMARY KEY,
    record_json     TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
"""


def _written_by_0_7_1(db: Path, baseline: dict[str, float], tried: dict[str, float]) -> None:
    """One table run of one try, as 0.7.1 left it on disk."""
    when = "2026-12-21T09:15:02.927242"

    def scored(name: str, values: dict[str, float]) -> dict[str, Any]:
        metrics = {"values": values, "primary": "f1", "direction": "maximize", "n_samples": 1409}
        return {
            "experiment_id": name,
            "metrics": metrics,
            "failure_cases": [],
            "artifacts": {},
            "logs": None,
            "duration_seconds": None,
            "cost_usd": None,
            "error": None,
            "created_at": f"{when}Z",
        }

    experiment = {
        "id": "4635404d",
        "candidate": {
            "id": "cfdf0efc",
            "description": "Balanced Weights for Imbalance",
            "changes": {"code": "fit()"},
            "rationale": "r",
            "source": "proposer",
            "citations": [],
            "expected_improvement": None,
            "created_at": f"{when}Z",
        },
        "target": "tabular-model",
        "hypothesis": "h",
        "status": "completed",
        "iteration": 1,
        "result": scored("exp-1", tried),
        "digest": None,
        "parent_id": None,
        "created_at": f"{when}Z",
        "started_at": None,
        "finished_at": None,
    }
    record = {
        "data_file": "churn.csv",
        "fingerprint": "9f2c",
        "columns": ["tenure"],
        "target": "Churn",
        "task": "classification",
        "metric": "f1",
        "direction": "maximize",
        "rows": 5634,
        "holdout_rows": 1409,
    }
    at = f"{when}+00:00"
    base = json.dumps(scored("baseline", baseline))
    conn = sqlite3.connect(db)
    conn.executescript(_SCHEMA_0_7_1)
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
        ("1f68d382", "tabular-model", base, at, at, "max_iterations"),
    )
    conn.execute(
        "INSERT INTO experiments VALUES (?, ?, ?, ?, ?)",
        ("4635404d", "1f68d382", "tabular-model", json.dumps(experiment), at),
    )
    conn.execute("INSERT INTO run_records VALUES (?, ?)", ("1f68d382", json.dumps(record)))
    conn.commit()
    conn.close()


def _dump(db: Path) -> list[str]:
    conn = sqlite3.connect(db)
    try:
        return list(conn.iterdump())
    finally:
        conn.close()


def test_a_0_7_1_database_opens_and_keeps_its_names(tmp_path: Path) -> None:
    """A run that starts adds the tables of its evals and of its paper searches, and changes
    nothing that stood there."""
    db = tmp_path / "memory.db"
    baseline = {"accuracy": 0.7935, "precision": 0.6388, "recall": 0.5107, "f1": 0.5676}
    tried = {"accuracy": 0.7559, "precision": 0.5286, "recall": 0.7406, "f1": 0.6169}
    _written_by_0_7_1(db, baseline, tried)
    written = _dump(db)

    # Read before the run starts, when there is no such table yet.
    assert saved_evals(db, "the same rows") is None
    assert _dump(db) == written

    memory = SqliteMemory(db)
    (experiment,) = memory.history("tabular-model")
    (run,) = memory.earlier_runs("tabular-model")
    opened = _dump(db)
    added = [line for line in opened if line not in written]
    assert [line.partition(" (")[0] for line in added] == [
        "CREATE TABLE run_evals",
        "CREATE TABLE run_research",
    ]
    assert [line for line in opened if line not in added] == written

    assert run.experiments == (experiment,)
    assert run.record is not None
    assert (run.record.metric, run.record.task) == ("f1", "classification")
    assert experiment.result is not None
    for stored, values in ((run.baseline, baseline), (experiment.result, tried)):
        assert stored.metrics is not None
        assert (stored.metrics.primary, stored.metrics.values) == ("f1", values)
        # What the scores of a label would be worked out from.
        assert stored.artifacts == {}

    now = Metrics(values={"f1 of 1": 0.6}, primary="f1 of 1", direction="maximize")
    new = memory.start_run("tabular-model", ExperimentResult(experiment_id="b", metrics=now))
    assert memory.earlier_runs("tabular-model", exclude=new) == [run]


# ─── whether a run can keep its tries ────────────────────────────────────────


def test_a_file_a_run_can_write_to_is_left_as_it_is(tmp_path: Path) -> None:
    db, new = tmp_path / "m.db", tmp_path / "not" / "there" / "m.db"
    SqliteMemory(db).start_run("t", _baseline())
    before = db.read_bytes()
    assert [cannot_keep(path) for path in (db, new)] == ["", ""]
    assert db.read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == ["m.db"]


def test_a_file_that_is_no_memory_says_so_and_can_be_put_aside(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    db.write_text("text and more text. " * 100)
    assert cannot_keep(db) == "file is not a database"
    assert cannot_keep(db, anew=True) == ""
    assert cannot_keep(db / "m.db") == f"{db} cannot be written to"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
@pytest.mark.parametrize("there", [True, False], ids=["a file", "no file yet"])
def test_a_folder_that_takes_no_file_is_named(tmp_path: Path, there: bool) -> None:
    folder = tmp_path / "kept"
    folder.mkdir()
    db = folder / "m.db"
    if there:
        SqliteMemory(db).start_run("t", _baseline())
    folder.chmod(0o500)
    try:
        assert cannot_keep(db) == cannot_keep(db, anew=True) == f"{folder} cannot be written to"
    finally:
        folder.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_file_that_can_only_be_read_is_told_in_sqlites_words(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    SqliteMemory(db).start_run("t", _baseline())
    db.chmod(0o400)
    assert cannot_keep(db) == "attempt to write a readonly database"


def test_a_file_another_run_writes_to_right_now_is_no_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "m.db"
    SqliteMemory(db).start_run("t", _baseline())
    connect = sqlite3.connect
    other = connect(db, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **k | {"timeout": 0.01}))
    assert cannot_keep(db) == ""
    other.close()


def test_a_try_waits_a_minute_for_another_process_that_holds_the_file(tmp_path: Path) -> None:
    (waits,) = SqliteMemory(tmp_path / "m.db")._conn.execute("PRAGMA busy_timeout").fetchone()
    assert waits == 60_000


# ─── what a run left out, for the next run on the same file ──────────────────

NAMES = ["customerID", "tenure", "plan", "Churn"]


def _record(**changed: Any) -> RunRecord:
    fields: dict[str, Any] = {
        "data_file": "churn.csv",
        "fingerprint": "9f2c",
        "columns": ("tenure", "plan"),
        "target": "Churn",
        "task": "classification",
        "metric": "f1",
        "direction": "maximize",
        "rows": 80,
        "holdout_rows": 20,
        "dropped": ("customerID",),
    }
    return RunRecord(**{**fields, **changed})


def _ran(db: Path, record: RunRecord, *, before_day_5: bool = False) -> datetime:
    """A run that kept this record, in the words of an older version where asked; its start."""
    memory = SqliteMemory(db)
    run_id = memory.start_run("tabular-model", _baseline())
    memory.describe_run(run_id, record)
    if before_day_5:
        kept = json.loads(record.to_json())
        del kept["dropped"]
        with sqlite3.connect(db) as conn:
            conn.execute(
                "UPDATE run_records SET record_json = ? WHERE run_id = ?",
                (json.dumps(kept), run_id),
            )
    return next(run.started_at for run in memory.earlier_runs("tabular-model"))


@pytest.mark.parametrize("dropped", [("customerID",), (), None])
def test_a_record_keeps_what_was_left_out_and_nothing_is_not_unknown(
    memory: Memory, dropped: tuple[str, ...] | None
) -> None:
    memory.describe_run(memory.start_run("tabular-model", _baseline()), _record(dropped=dropped))
    (run,) = memory.earlier_runs("tabular-model")
    assert run.record is not None
    assert run.record.dropped == dropped


@pytest.mark.parametrize("away", [(("state", "it is Churn written another way"),), (), None])
def test_a_record_keeps_why_a_column_was_best_left_out(
    memory: Memory, away: tuple[tuple[str, str], ...] | None
) -> None:
    memory.describe_run(memory.start_run("tabular-model", _baseline()), _record(away=away))
    (run,) = memory.earlier_runs("tabular-model")
    assert run.record == _record(away=away)


@pytest.mark.parametrize("away", [7, [1], [["state"]], [["state", 1]], [["a", "b", "c"]]])
def test_a_record_whose_reasons_cannot_be_read_is_none(away: Any) -> None:
    kept = json.loads(_record().to_json())
    assert RunRecord.from_json(json.dumps({**kept, "away": away})) is None


def test_a_record_from_before_day_5_does_not_say_what_was_left_out() -> None:
    kept = json.loads(_record().to_json())
    del kept["dropped"]
    record = RunRecord.from_json(json.dumps(kept))
    assert record == _record(dropped=None)
    untold = RunRecord("churn.csv", "9f2c", ("a",), "y", "classification", "f1", "maximize", 8, 2)
    assert untold.dropped is None
    assert RunRecord.from_json(json.dumps({**kept, "dropped": [1]})) is None
    assert RunRecord.from_json(json.dumps({**kept, "dropped": 7})) is None


def test_the_next_run_on_a_file_reads_what_the_last_one_predicted_and_left_out(
    tmp_path: Path,
) -> None:
    db = tmp_path / "m.db"
    _ran(db, _record(target="plan", columns=("tenure", "Churn")))
    away = (("customerID", "it gives Churn away"),)
    last = _ran(db, _record(away=away))
    before = db.read_bytes()
    assert saved_columns(db, "churn.csv", NAMES[::-1]) == (last, "Churn", ("customerID",), away, "")
    assert db.read_bytes() == before


def test_a_user_who_kept_every_column_is_remembered_too(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    when = _ran(db, _record(columns=("customerID", "tenure", "plan"), dropped=()))
    assert saved_columns(db, "churn.csv", NAMES) == (when, "Churn", (), None, "")


def test_a_run_from_before_day_5_never_looks_as_if_every_column_was_kept(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    every = _record(columns=("customerID", "tenure", "plan"), dropped=())
    _ran(db, every, before_day_5=True)
    assert saved_columns(db, "churn.csv", NAMES) is None
    when = _ran(db, _record())
    _ran(db, every, before_day_5=True)
    assert saved_columns(db, "churn.csv", NAMES) == (when, "Churn", ("customerID",), None, "")


def test_a_run_on_another_file_or_on_other_columns_tells_nothing(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    _ran(db, _record())
    assert saved_columns(db, "sales.csv", NAMES) is None
    assert saved_columns(db, "churn.csv", [*NAMES, "gender"]) is None
    assert saved_columns(db, "churn.csv", NAMES[1:]) is None


def test_the_next_run_on_a_file_reads_how_the_last_one_was_split(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    names = [*NAMES, "patient_id"]
    assert saved_split(db, "churn.csv", names) == ""
    by_patient = _record(split_by="patient_id")
    assert RunRecord.from_json(by_patient.to_json()) == by_patient
    when = _ran(db, by_patient)
    # The column is no feature of such a run, and still one of the file.
    assert saved_split(db, "churn.csv", names) == "patient_id"
    last = (when, "Churn", ("customerID",), None, "patient_id")
    assert saved_columns(db, "churn.csv", names) == last
    assert saved_split(db, "churn.csv", NAMES) == saved_split(db, "sales.csv", names) == ""
    # One that says nothing of the split changes nothing of it, and one by single rows does.
    every = _record(columns=("tenure", "plan", "patient_id"))
    _ran(db, every)
    _ran(db, every, before_day_5=True)
    assert saved_split(db, "churn.csv", names) == "patient_id"
    _ran(db, replace(every, split_by=""))
    assert saved_split(db, "churn.csv", names) == ""
    # A flag alone says how to split and nothing of what to leave out.
    left = _record(columns=("customerID", "tenure", "plan"), dropped=None, split_by="patient_id")
    _ran(db, left)
    assert saved_split(db, "churn.csv", names) == "patient_id"
    before = saved_columns(db, "churn.csv", names)
    assert before is not None
    assert (before.dropped, before.split_by) == (("customerID",), "")


def test_on_rows_split_another_way_what_gave_the_answer_away_is_open_again() -> None:
    now = datetime(2026, 12, 31)
    away = (("state", "it is Churn written another way"), ("age", "it gives Churn away"))
    last = LastRun(now, "Churn", ("customerID", "age"), away)
    # A person kept the state, and nobody asks them about it again.
    assert last.on_other_rows() == (now, "Churn", ("customerID",), away[:1], "")
    nobody = last._replace(away=None)
    assert nobody.on_other_rows() == nobody


@pytest.mark.parametrize("split_by", [7, 0, ["patient_id"], []])
def test_a_record_whose_split_cannot_be_read_is_none(split_by: Any) -> None:
    kept = json.loads(_record().to_json())
    assert kept["split_by"] is None
    assert RunRecord.from_json(json.dumps({**kept, "split_by": split_by})) is None
    del kept["split_by"]
    assert RunRecord.from_json(json.dumps(kept)) == _record()


def test_a_db_that_cannot_be_read_tells_nothing(tmp_path: Path) -> None:
    words, folder, old = tmp_path / "words.db", tmp_path / "folder", tmp_path / "old.db"
    words.write_text("text and more text. " * 100)
    folder.mkdir()
    sqlite3.connect(old).executescript("CREATE TABLE runs (id TEXT)")
    for db in (words, folder, old, tmp_path / "none.db"):
        assert saved_columns(db, "churn.csv", NAMES) is None
        assert saved_split(db, "churn.csv", NAMES) == ""
    assert not (tmp_path / "none.db").exists()
