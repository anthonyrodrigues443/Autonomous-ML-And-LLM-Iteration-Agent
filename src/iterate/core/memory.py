"""Persistent memory for the agentic loop.

`history(target_name, run_id)` returns the experiments one run recorded for that
target; without a run id, every run's. `earlier_runs` gives the db's other runs of the
same kind, each with what it ran on where that was recorded. `InMemoryMemory` is
ephemeral; `SqliteMemory(path)` is one sqlite file with no server and no auth.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable
from uuid import uuid4

from iterate.schemas.experiment import Experiment, ExperimentResult

if TYPE_CHECKING:
    from collections.abc import Collection


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class RunRecord:
    """What a run ran on: the data file's name, a content fingerprint of its training
    rows, the columns and the target, the task, the metric and its direction, and the
    row counts. Kept when the run starts; the run's own start time is its date."""

    data_file: str
    fingerprint: str
    columns: tuple[str, ...]
    target: str
    task: str
    metric: str
    direction: str
    rows: int
    holdout_rows: int
    # The columns of the file that no try saw. None in a record of an older version, which
    # must not read as if the user had kept every column.
    dropped: tuple[str, ...] | None = None
    # The columns that give the answer away, each with why, as the user was told before the yes.
    # None where nobody was asked. No agent is told of it: a reason can hold a label.
    away: tuple[tuple[str, str], ...] | None = None
    # The column whose rows were held back whole, "" for a split by single rows. None for single
    # rows that nobody was asked about.
    split_by: str | None = None
    # The link that brought the data, with its version, "" for files of the user's own.
    link: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str | None) -> RunRecord | None:
        """The record, or None for a missing or unreadable one, or one whose fields hold
        other types, as another version could write them."""
        try:
            found = json.loads(text or "")
            columns, dropped = tuple(found["columns"]), found.get("dropped")
            dropped = None if dropped is None else tuple(dropped)
            away = found.get("away")
            away = None if away is None else tuple((name, why) for name, why in away)
            more = {"columns": columns, "dropped": dropped, "away": away}
            record = cls(**{**found, **more})
        except (TypeError, ValueError, KeyError):
            return None
        texts = (
            record.data_file,
            record.fingerprint,
            record.target,
            record.task,
            record.metric,
            record.direction,
            *record.columns,
            *(record.dropped or ()),
            *itertools.chain(*(record.away or ())),
            "" if record.split_by is None else record.split_by,
            record.link,
        )
        counts = (record.rows, record.holdout_rows)
        if all(isinstance(t, str) for t in texts) and all(type(n) is int for n in counts):
            return record
        return None


@dataclass(frozen=True)
class EarlierRun:
    """A run the db holds besides the one asking: its record, None for a run recorded
    before records were kept, its baseline and every experiment it recorded, under any
    target name, oldest first. Its scores were measured on its own data."""

    run_id: str
    target_name: str
    started_at: datetime
    record: RunRecord | None
    baseline: ExperimentResult
    experiments: tuple[Experiment, ...]


def _same_kind(name: str, other: str) -> bool:
    """Whether two runs' target names are the same kind of run. A prompt run is named by
    its model, and a later run that picks its model may pick another, so every prompt run
    is one kind; any other name is its own."""

    def kind(target_name: str) -> str:
        return "prompt" if target_name.split(" ", 1)[0] == "prompt" else target_name

    return kind(name) == kind(other)


@dataclass(frozen=True)
class ProposerFailure:
    """A structured record of a `ProposerError` — separate from Experiment history."""

    run_id: str
    target_name: str
    iteration: int
    current_model: str
    error: str
    created_at: datetime


@runtime_checkable
class Memory(Protocol):
    """The contract every memory backend obeys."""

    def start_run(self, target_name: str, baseline: ExperimentResult) -> str:
        """Begin a new run; return its id."""
        ...

    def describe_run(self, run_id: str, record: RunRecord) -> None:
        """Keep what the run ran on, for the runs after it to read."""
        ...

    def record(self, run_id: str, experiment: Experiment, target_name: str | None = None) -> None:
        """Record one experiment (succeeded or failed at execution), filed under the run's
        target name, or ``target_name`` where the run asked it at another model."""
        ...

    def rewrite(self, run_id: str, experiment: Experiment) -> None:
        """Write a recorded experiment again as it is now, in its old place in the run."""
        ...

    def record_proposer_failure(
        self, run_id: str, iteration: int, current_model: str, error: str
    ) -> None:
        """Record a Proposer error (no Candidate; not in `history()`)."""
        ...

    def history(self, target_name: str, run_id: str | None = None) -> list[Experiment]:
        """The experiments recorded for this target, oldest first: the one run
        ``run_id`` names, or every run's when it is None."""
        ...

    def earlier_runs(self, target_name: str, exclude: str = "") -> list[EarlierRun]:
        """Every run of the same kind as ``target_name`` but ``exclude``, newest first."""
        ...

    def proposer_failures(self, target_name: str) -> list[ProposerFailure]:
        """All proposer failures recorded for this target, oldest first, across runs."""
        ...

    def finish_run(self, run_id: str, stopped_because: str) -> None:
        """Mark a run as finished."""
        ...


# ──────────────────────────────────────────────────────────────────────────────
# InMemoryMemory — dict-backed, ephemeral
# ──────────────────────────────────────────────────────────────────────────────


class InMemoryMemory:
    """Dict-backed Memory. Loses state on process exit; ideal for tests."""

    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}
        self._experiments: list[tuple[str, str, Experiment]] = []
        self._proposer_failures: list[ProposerFailure] = []

    def start_run(self, target_name: str, baseline: ExperimentResult) -> str:
        run_id = uuid4().hex
        self._runs[run_id] = {
            "target_name": target_name,
            "baseline": baseline,
            "started_at": _now(),
            "finished_at": None,
            "stopped_because": None,
            "record": None,
        }
        return run_id

    def describe_run(self, run_id: str, record: RunRecord) -> None:
        self._target_name_for(run_id)
        self._runs[run_id]["record"] = record

    def record(self, run_id: str, experiment: Experiment, target_name: str | None = None) -> None:
        run_target = self._target_name_for(run_id)
        self._experiments.append((run_id, target_name or run_target, experiment))

    def rewrite(self, run_id: str, experiment: Experiment) -> None:
        for at, (rid, tname, old) in enumerate(self._experiments):
            if (rid, old.id) == (run_id, experiment.id):
                self._experiments[at] = (rid, tname, experiment)
                return
        raise ValueError(f"run {run_id} recorded no experiment {experiment.id}")

    def record_proposer_failure(
        self, run_id: str, iteration: int, current_model: str, error: str
    ) -> None:
        target_name = self._target_name_for(run_id)
        self._proposer_failures.append(
            ProposerFailure(
                run_id=run_id,
                target_name=target_name,
                iteration=iteration,
                current_model=current_model,
                error=error,
                created_at=_now(),
            )
        )

    def history(self, target_name: str, run_id: str | None = None) -> list[Experiment]:
        return [
            exp
            for (rid, tname, exp) in self._experiments
            if tname == target_name and run_id in (None, rid)
        ]

    def earlier_runs(self, target_name: str, exclude: str = "") -> list[EarlierRun]:
        found = [
            EarlierRun(
                run_id=run_id,
                target_name=run["target_name"],
                started_at=run["started_at"],
                record=run["record"],
                baseline=run["baseline"],
                experiments=tuple(exp for (rid, _, exp) in self._experiments if rid == run_id),
            )
            for run_id, run in self._runs.items()
            if run_id != exclude and _same_kind(run["target_name"], target_name)
        ]
        return found[::-1]

    def proposer_failures(self, target_name: str) -> list[ProposerFailure]:
        return [f for f in self._proposer_failures if f.target_name == target_name]

    def finish_run(self, run_id: str, stopped_because: str) -> None:
        record = self._runs.get(run_id)
        if record is None:
            raise ValueError(f"unknown run_id: {run_id}")
        record["finished_at"] = _now()
        record["stopped_because"] = stopped_because

    def _target_name_for(self, run_id: str) -> str:
        record = self._runs.get(run_id)
        if record is None:
            raise ValueError(f"unknown run_id: {run_id}")
        target_name: str = record["target_name"]
        return target_name


# ──────────────────────────────────────────────────────────────────────────────
# SqliteMemory — persistent, single file on disk
# ──────────────────────────────────────────────────────────────────────────────


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id              TEXT PRIMARY KEY,
    target_name     TEXT NOT NULL,
    baseline_json   TEXT NOT NULL,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    stopped_because TEXT
);
CREATE TABLE IF NOT EXISTS experiments (
    id              TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    target_name     TEXT NOT NULL,
    experiment_json TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE INDEX IF NOT EXISTS idx_experiments_target ON experiments(target_name, created_at);
CREATE TABLE IF NOT EXISTS proposer_failures (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    target_name     TEXT NOT NULL,
    iteration       INTEGER NOT NULL,
    current_model   TEXT NOT NULL,
    error           TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE INDEX IF NOT EXISTS idx_proposer_failures_target
    ON proposer_failures(target_name, created_at);
CREATE TABLE IF NOT EXISTS run_records (
    run_id          TEXT PRIMARY KEY,
    record_json     TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS run_evals (
    run_id          TEXT PRIMARY KEY,
    kept_for        TEXT NOT NULL,
    evals_json      TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS run_research (
    run_id          TEXT PRIMARY KEY,
    research_json   TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
"""


def cannot_keep(db_path: Path, *, anew: bool = False) -> str:
    """Why a run could not write its tries to this file, "" where it can. The file stays as it
    is. ``anew``: the run puts it aside and starts another."""
    parents = db_path.absolute().parents
    folder = next(parent for parent in parents if os.path.exists(parent))
    if not (folder.is_dir() and os.access(folder, os.W_OK | os.X_OK)):
        return f"{folder} cannot be written to"
    if anew or not os.path.exists(db_path):
        return ""
    try:
        with contextlib.closing(
            sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=rw", uri=True)
        ) as conn:
            # A write that is taken back: a file that can only be read opens like any other.
            conn.execute("BEGIN IMMEDIATE")
            (version,) = conn.execute("PRAGMA user_version").fetchone()
            conn.execute(f"PRAGMA user_version = {version}")
            conn.rollback()
    except sqlite3.Error as exc:
        # Another run may be writing to it right now, which the run itself waits out.
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        return "" if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) else str(exc)
    return ""


def saved_evals(db_path: Path, kept_for: str) -> tuple[datetime, dict[str, object]] | None:
    """The evals an earlier run on the same data kept. Read only: a run that has not started
    yet must leave the file as it is."""
    if not db_path.exists():
        return None
    try:
        with contextlib.closing(
            sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        ) as conn:
            row = conn.execute(
                "SELECT evals_json, created_at FROM run_evals WHERE kept_for = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (kept_for,),
            ).fetchone()
        return None if row is None else (_parse_iso(row[1]), json.loads(row[0]))
    except (sqlite3.Error, ValueError):
        # A file from before this table, or no memory of ours at all.
        return None


def _runs_on(
    db_path: Path, data_file: str, names: Collection[str]
) -> list[tuple[datetime, RunRecord]]:
    """When each run on a file of this name with these very columns started, and its record, the
    latest first. Read only, as ``saved_evals`` is."""
    if not db_path.exists():
        return []
    found = []
    try:
        with contextlib.closing(
            sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        ) as conn:
            for text, at in conn.execute(
                "SELECT record_json, started_at FROM run_records JOIN runs ON runs.id = run_id "
                "ORDER BY started_at DESC"
            ):
                record = RunRecord.from_json(text)
                if record is None or record.data_file != data_file:
                    continue
                # The column that the rows were split by is no feature, and may not be left out.
                gone = {*(record.dropped or ()), *filter(None, [record.split_by])}
                if {*record.columns, *gone, record.target} == {*names}:
                    found.append((_parse_iso(at), record))
    except (sqlite3.Error, ValueError):
        pass
    return found


class LastRun(NamedTuple):
    """What an earlier run on a file predicted and left out."""

    at: datetime
    target: str
    dropped: tuple[str, ...]
    # What gives that answer away, None where nobody was asked.
    away: tuple[tuple[str, str], ...] | None
    split_by: str = ""

    def on_other_rows(self) -> LastRun:
        """The same for rows that are split another way: what gave the answer away there is
        looked for anew, but for what a person kept."""
        gone = {name for name, _ in self.away or ()}
        kept = tuple(pair for pair in self.away or () if pair[0] not in self.dropped)
        dropped = tuple(name for name in self.dropped if name not in gone)
        return self._replace(dropped=dropped, away=None if self.away is None else kept)


def saved_columns(db_path: Path, data_file: str, names: Collection[str]) -> LastRun | None:
    """The latest run on a file of this name with these very columns. A record that does not say
    what was left out is passed over."""
    for at, record in _runs_on(db_path, data_file, names):
        if record.dropped is not None:
            split_by = record.split_by or ""
            return LastRun(at, record.target, record.dropped, record.away, split_by)
    return None


def saved_split(db_path: Path, data_file: str, names: Collection[str]) -> str:
    """The column that the latest run on such a file was split by, "" for single rows. A record
    that does not say so is passed over."""
    each = (record.split_by for _, record in _runs_on(db_path, data_file, names))
    return next((column for column in each if column is not None), "")


# How long a write waits for another process that holds the file: a try cost far more.
_WAIT_SECONDS = 60.0


class SqliteMemory:
    """File-backed Memory (a single sqlite file). Persists across processes."""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path, timeout=_WAIT_SECONDS)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def start_run(self, target_name: str, baseline: ExperimentResult) -> str:
        run_id = uuid4().hex
        self._conn.execute(
            "INSERT INTO runs (id, target_name, baseline_json, started_at) VALUES (?, ?, ?, ?)",
            (run_id, target_name, baseline.model_dump_json(), _now().isoformat()),
        )
        self._conn.commit()
        return run_id

    def describe_run(self, run_id: str, record: RunRecord) -> None:
        self._target_name_for(run_id)
        self._conn.execute(
            "INSERT OR REPLACE INTO run_records (run_id, record_json) VALUES (?, ?)",
            (run_id, record.to_json()),
        )
        self._conn.commit()

    def keep_evals(self, run_id: str, kept_for: str, evals: dict[str, object]) -> None:
        """How the run judged its tries, found again by ``kept_for``: the training rows, the
        target and the score the user typed."""
        self._conn.execute(
            "INSERT OR REPLACE INTO run_evals (run_id, kept_for, evals_json, created_at) "
            "VALUES (?, ?, ?, ?)",
            (run_id, kept_for, json.dumps(evals), _now().isoformat()),
        )
        self._conn.commit()

    def keep_research(self, run_id: str, research: dict[str, object]) -> None:
        """What the run searched for and the ideas that brought, over what it kept before."""
        self._conn.execute(
            "INSERT OR REPLACE INTO run_research (run_id, research_json, created_at) "
            "VALUES (?, ?, ?)",
            (run_id, json.dumps(research), _now().isoformat()),
        )
        self._conn.commit()

    def record(self, run_id: str, experiment: Experiment, target_name: str | None = None) -> None:
        run_target = self._target_name_for(run_id)
        self._conn.execute(
            "INSERT INTO experiments (id, run_id, target_name, experiment_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                experiment.id,
                run_id,
                target_name or run_target,
                experiment.model_dump_json(),
                _now().isoformat(),
            ),
        )
        self._conn.commit()

    def rewrite(self, run_id: str, experiment: Experiment) -> None:
        cursor = self._conn.execute(
            "UPDATE experiments SET experiment_json = ? WHERE id = ? AND run_id = ?",
            (experiment.model_dump_json(), experiment.id, run_id),
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            raise ValueError(f"run {run_id} recorded no experiment {experiment.id}")

    def record_proposer_failure(
        self, run_id: str, iteration: int, current_model: str, error: str
    ) -> None:
        target_name = self._target_name_for(run_id)
        self._conn.execute(
            "INSERT INTO proposer_failures "
            "(run_id, target_name, iteration, current_model, error, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, target_name, iteration, current_model, error, _now().isoformat()),
        )
        self._conn.commit()

    def history(self, target_name: str, run_id: str | None = None) -> list[Experiment]:
        rows = self._conn.execute(
            "SELECT experiment_json FROM experiments WHERE target_name = ? "
            "AND (? IS NULL OR run_id = ?) ORDER BY created_at",
            (target_name, run_id, run_id),
        ).fetchall()
        return [Experiment.model_validate_json(row["experiment_json"]) for row in rows]

    def earlier_runs(self, target_name: str, exclude: str = "") -> list[EarlierRun]:
        runs = self._conn.execute(
            "SELECT runs.id, runs.target_name, runs.baseline_json, runs.started_at, "
            "run_records.record_json FROM runs "
            "LEFT JOIN run_records ON run_records.run_id = runs.id "
            "WHERE runs.id != ? ORDER BY runs.started_at DESC",
            (exclude,),
        ).fetchall()
        found: list[EarlierRun] = []
        for run in runs:
            if not _same_kind(run["target_name"], target_name):
                continue
            rows = self._conn.execute(
                "SELECT experiment_json FROM experiments WHERE run_id = ? ORDER BY created_at",
                (run["id"],),
            ).fetchall()
            # A run some older version wrote in a shape this one cannot read is left out:
            # reading earlier runs must never stop this one from starting.
            try:
                found.append(
                    EarlierRun(
                        run_id=run["id"],
                        target_name=run["target_name"],
                        started_at=_parse_iso(run["started_at"]),
                        record=RunRecord.from_json(run["record_json"]),
                        baseline=ExperimentResult.model_validate_json(run["baseline_json"]),
                        experiments=tuple(
                            Experiment.model_validate_json(row["experiment_json"]) for row in rows
                        ),
                    )
                )
            except ValueError:
                continue
        return found

    def proposer_failures(self, target_name: str) -> list[ProposerFailure]:
        rows = self._conn.execute(
            "SELECT run_id, target_name, iteration, current_model, error, created_at "
            "FROM proposer_failures WHERE target_name = ? ORDER BY created_at",
            (target_name,),
        ).fetchall()
        return [
            ProposerFailure(
                run_id=row["run_id"],
                target_name=row["target_name"],
                iteration=row["iteration"],
                current_model=row["current_model"],
                error=row["error"],
                created_at=_parse_iso(row["created_at"]),
            )
            for row in rows
        ]

    def finish_run(self, run_id: str, stopped_because: str) -> None:
        cursor = self._conn.execute(
            "UPDATE runs SET stopped_because = ?, finished_at = ? WHERE id = ?",
            (stopped_because, _now().isoformat(), run_id),
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            raise ValueError(f"unknown run_id: {run_id}")

    def close(self) -> None:
        self._conn.close()

    def _target_name_for(self, run_id: str) -> str:
        row = self._conn.execute("SELECT target_name FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"unknown run_id: {run_id}")
        target_name: str = row["target_name"]
        return target_name


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def record_stop(
    db_path: Path | str, run_id: str, stopped_because: str, *, timeout: float = 1.0
) -> bool:
    """The end of a run whose loop will not record it: a hard stop quits at once, from a
    thread the memory's own connection does not belong to, so this opens one of its own.
    An end the loop already recorded stays, and no file is made. False when the db
    refuses the write, which leaves the run with no end."""
    try:
        conn = sqlite3.connect(
            Path(db_path).resolve().as_uri() + "?mode=rw", uri=True, timeout=timeout
        )
    except (sqlite3.Error, OSError, ValueError):
        return False
    try:
        with conn:
            conn.execute(
                "UPDATE runs SET stopped_because = ?, finished_at = ? "
                "WHERE id = ? AND finished_at IS NULL",
                (stopped_because, _now().isoformat(), run_id),
            )
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    return True


__all__ = [
    "EarlierRun",
    "InMemoryMemory",
    "Memory",
    "ProposerFailure",
    "RunRecord",
    "SqliteMemory",
    "record_stop",
]
