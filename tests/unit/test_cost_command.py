"""`iterate cost`: a run's harness calls read back from its memory db, by role and by
experiment, beside its tuning spend, with every file left exactly as it was.

The dbs are written here by the core's own writers (`SqliteMemory`, `OperatingStore`
and the tally), so the command reads the columns the hooks write, or are trimmed copies
of real evidence dbs in tests/fixtures/operating (its README.txt names each source).
No key and no network."""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from iterate.cli import app
from iterate.config import get_settings
from iterate.core import operating
from iterate.core.memory import SqliteMemory
from iterate.core.operating import (
    CODER,
    CRITIC,
    LINKER,
    RESEARCHER,
    SETUP,
    SUMMARIZER,
    SUPERVISOR,
    CallCounts,
    Harness,
    HarnessPrice,
    OperatingStore,
    OperatingTally,
    RoleClient,
    UsageRow,
)
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, Message, Usage

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "operating"
MODEL = "gpt-4.1-mini"
PAGE = "https://developers.openai.com/api/docs/pricing.md"
PRICED = HarnessPrice.priced(0.40, 1.60, source=PAGE, read_on="2026-12-19")
FREE = HarnessPrice.free()
UNPRICED = HarnessPrice.unpriced("developers.openai.com could not be read")
RUN = "3f9c2a1b5e6d4c3b9a8f7e6d5c4b3a29"
OLDER = "7d41e0c5a1b2c3d4e5f6a7b8c9d0e1f2"
TOKEN = "0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a"
# When the command of a run made here began counting: four minutes before its loop started.
COUNTED_FROM = "2026-12-19T09:56:00+00:00"
_NO_END = (
    "  no end is recorded: the run is still going, or it was killed or crashed before it "
    "could record one"
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def _clock_in_utc() -> Iterator[None]:
    """The screen shows times in this machine's zone; here that zone is UTC."""
    before = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    time.tzset()
    yield
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*args: object, **kwargs: object) -> None:
        raise OSError("iterate cost reaches no network")

    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket, "create_connection", refused)


# ─── Building a run's db ─────────────────────────────────────────────────────


def _result(
    score: float | None, *, error: str | None = None, eid: str = "base"
) -> ExperimentResult:
    metrics = (
        Metrics(values={"f1": score}, primary="f1", direction="maximize")
        if score is not None
        else None
    )
    return ExperimentResult(experiment_id=eid, metrics=metrics, error=error)


def _experiment(
    iteration: int,
    score: float | None,
    *,
    error: str | None = None,
    changes: dict[str, Any] | None = None,
    target: str = "tabular-model",
) -> Experiment:
    return Experiment(
        candidate=Candidate(
            description=f"pass {iteration}", changes=changes or {"cells": []}, rationale="r"
        ),
        target=target,
        hypothesis="h",
        status="completed" if error is None else "failed",
        iteration=iteration,
        result=_result(score, error=error, eid=f"e{iteration}"),
    )


def _start(
    db: Path,
    run_id: str,
    *,
    target: str = "tabular-model",
    started: str = "2026-12-19T10:00:00+00:00",
    finished: str | None = "2026-12-19T10:36:00+00:00",
    stopped: str | None = "max_iterations",
    baseline: float = 0.7311,
) -> None:
    SqliteMemory(db).close()
    conn = sqlite3.connect(db)
    with conn:
        conn.execute(
            "INSERT INTO runs (id, target_name, baseline_json, started_at, finished_at, "
            "stopped_because) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, target, _result(baseline).model_dump_json(), started, finished, stopped),
        )
    conn.close()


def _record(
    db: Path,
    run_id: str,
    *experiments: Experiment,
    failures: Sequence[tuple[int, str, str]] = (),
) -> None:
    memory = SqliteMemory(db)
    for experiment in experiments:
        memory.record(run_id, experiment)
    for iteration, who, error in failures:
        memory.record_proposer_failure(run_id, iteration, who, error)
    memory.close()


def _harness(price: HarnessPrice = PRICED, **more: Any) -> Harness:
    fields: dict[str, Any] = {"backend": "openai", "provider": "openai", "model": MODEL}
    fields.update(more)
    return Harness(price=price, **fields)


def _ollama(**more: Any) -> Harness:
    return _harness(FREE, backend="ollama", provider="ollama", model="gemma4:12b", **more)


def _row(
    iteration: int,
    role: str,
    calls: int,
    tokens_in: int,
    tokens_out: int,
    seconds: float,
    *,
    price: HarnessPrice = PRICED,
    cached: int = 0,
    failed: int = 0,
    no_usage: int = 0,
    model: str = MODEL,
) -> UsageRow:
    return UsageRow(
        iteration,
        role,
        model,
        CallCounts(
            calls=calls,
            failed=failed,
            no_usage=no_usage,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_cached=cached,
            seconds=seconds,
            usd=price.usd(tokens_in, tokens_out),
        ),
    )


def _operating(
    db: Path,
    run_id: str,
    harness: Harness,
    rows: Sequence[UsageRow],
    *,
    created: str = COUNTED_FROM,
) -> None:
    """What the hooks write for a run: its row, stamped when its command began counting,
    then its usage rows, through the store."""
    store = OperatingStore(db)
    assert store.write(run_id, (harness, created), rows)
    store.close()


# (iteration, role, calls, tokens in, tokens out, seconds, cache hits)
PASSES = (
    (0, SETUP, 1, 1_200, 150, 4.2, 0),
    (1, RESEARCHER, 1, 8_000, 900, 12.0, 0),
    (1, SUPERVISOR, 2, 31_000, 2_100, 61.0, 0),
    (1, CODER, 31, 640_000, 21_000, 610.0, 500_000),
    (1, SUMMARIZER, 1, 7_000, 600, 13.0, 0),
    (1, CRITIC, 1, 6_500, 400, 14.0, 0),
    (2, SUPERVISOR, 1, 16_000, 1_000, 30.0, 0),
    (2, CODER, 24, 520_000, 17_000, 420.0, 410_000),
    (2, SUMMARIZER, 1, 7_200, 700, 12.0, 0),
    (2, CRITIC, 1, 6_800, 300, 15.0, 0),
    (3, SUPERVISOR, 1, 17_000, 900, 29.0, 0),
    (3, CODER, 18, 410_000, 12_000, 300.0, 300_000),
)


def _passes(price: HarnessPrice, *, cached: bool = True) -> list[UsageRow]:
    return [
        _row(
            iteration,
            role,
            calls,
            tokens_in,
            tokens_out,
            seconds,
            price=price,
            cached=hits if cached else 0,
            failed=1 if (iteration, role) == (3, CODER) else 0,
        )
        for iteration, role, calls, tokens_in, tokens_out, seconds, hits in PASSES
    ]


def _scored_run(
    db: Path,
    harness: Harness | None = None,
    *,
    run_id: str = RUN,
    cached: bool = True,
    older: bool = True,
    created: str = COUNTED_FROM,
    **start: Any,
) -> None:
    """A run of three passes: two experiments, then a pass whose coder failed; and,
    before it, an older run made before iterate recorded the harness's calls."""
    harness = harness or _harness()
    if older:
        _start(
            db,
            OLDER,
            started="2026-12-18T09:00:00+00:00",
            finished="2026-12-18T09:40:00+00:00",
            stopped="patience",
        )
        _record(db, OLDER, _experiment(1, 0.7012))
    _start(db, run_id, **start)
    _record(
        db,
        run_id,
        _experiment(1, 0.7542),
        _experiment(2, 0.7601),
        failures=[(3, "coder", "Server error '500'")],
    )
    _operating(db, run_id, harness, _passes(harness.price, cached=cached), created=created)


def _cost(*args: str) -> Any:
    return runner.invoke(app, ["cost", *args])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state(folder: Path) -> list[tuple[str, str, int]]:
    """Every file under ``folder`` with its hash and modification time."""
    return sorted(
        (str(path.relative_to(folder)), _sha(path), path.stat().st_mtime_ns)
        for path in folder.rglob("*")
        if path.is_file()
    )


# ─── The screens ─────────────────────────────────────────────────────────────


def test_the_latest_run_on_a_priced_harness(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output == "\n".join(
        [
            "run 3f9c2a1b · tabular-model · 2026-12-19 09:56 to 10:36 (40 min) · "
            "2 experiments · stopped: max_iterations",
            "harness: openai gpt-4.1-mini, $0.4 in and $1.6 out per million tokens, read "
            f"live from {PAGE} when the run started",
            "",
            "operating: $0.76, 83 calls, 1 failed, 1.7M tokens in and 57k out, 25 min in calls",
            "  the harness's own calls; reported, never a limit",
            "  1.2M of the 1.7M tokens in were cache hits, which openai bills lower; counted "
            "here at the full price",
            "",
            "by role        calls     in    out       cost     time",
            "  coder           73   1.6M    50k     $0.708   22 min",
            "  supervisor       4    64k     4k     $0.032    2 min",
            "  summarizer       2    14k   1.3k   $0.00776     25 s",
            "  critic           2    13k    700   $0.00644     29 s",
            "  researcher       1     8k    900   $0.00464     12 s",
            "  setup            1   1.2k    150   $0.00072    4.2 s",
            "",
            "by experiment, f1 (baseline 0.7311)   calls       cost     time",
            "  before the loop                         1   $0.00072    4.2 s   setup",
            "  1  0.7542                              36     $0.317   12 min   researcher, "
            "supervisor 2, coder 31, summarizer, critic",
            "  2  0.7601                              27      $0.25    8 min   supervisor, "
            "coder 24, summarizer, critic",
            "  3  no experiment                       19     $0.191    5 min   supervisor, "
            "coder 18; the coder failed (Server error '500')",
            "",
            "tuning: none (a table run calls no model under test)",
            "",
            f"other runs in {db}, newest first (iterate cost <id> --memory {db} reads one):",
            "  7d41e0c5   tabular-model   2026-12-18 09:00",
            "",
        ]
    )


def test_a_free_harness_shows_no_api_fees_and_where_the_time_went(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db, _ollama(), cached=False, older=False)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output == "\n".join(
        [
            "run 3f9c2a1b · tabular-model · 2026-12-19 09:56 to 10:36 (40 min) · "
            "2 experiments · stopped: max_iterations",
            "harness: ollama gemma4:12b, no API fees",
            "",
            "operating: no API fees, 83 calls, 1 failed, 1.7M tokens in and 57k out, 25 min "
            "in calls",
            "  the harness's own calls; reported, never a limit",
            "",
            "by role        calls     in    out     time",
            "  coder           73   1.6M    50k   22 min",
            "  supervisor       4    64k     4k    2 min",
            "  summarizer       2    14k   1.3k     25 s",
            "  critic           2    13k    700     29 s",
            "  setup            1   1.2k    150    4.2 s",
            "  researcher       1     8k    900     12 s",
            "",
            "by experiment, f1 (baseline 0.7311)   calls     time",
            "  before the loop                         1    4.2 s   setup",
            "  1  0.7542                              36   12 min   researcher, supervisor 2, "
            "coder 31, summarizer, critic",
            "  2  0.7601                              27    8 min   supervisor, coder 24, "
            "summarizer, critic",
            "  3  no experiment                       19    5 min   supervisor, coder 18; the "
            "coder failed (Server error '500')",
            "",
            "tuning: none (a table run calls no model under test)",
            "",
        ]
    )
    assert "$" not in result.output


def test_an_unpriced_harness_counts_calls_and_tokens_with_no_dollars(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db, _harness(UNPRICED), older=False)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[1] == (
        "harness: openai gpt-4.1-mini, no live price was read for gpt-4.1-mini when the run "
        "started (developers.openai.com could not be read); calls and tokens below"
    )
    assert lines[3] == (
        "operating: no live price, 83 calls, 1 failed, 1.7M tokens in and 57k out, 25 min in calls"
    )
    assert "$" not in result.output
    assert "cache hits" not in result.output
    assert "by role        calls     in    out     time" in lines


def test_a_run_made_before_day_11_says_not_recorded_never_zero() -> None:
    db = FIXTURES / "memory-pre-day11.db"

    for asked, head, tuning, others in (
        (
            "b97a",
            "run b97a1900 · prompt · 2026-08-11 12:39 to 18:40 (6 h) · 1 experiment · "
            "stopped: patience",
            "tuning: not recorded with this run",
            [
                "  c7370dbb   vision-model    2026-09-21 16:48",
                "  b220457a   prompt          2026-09-08 18:05",
                "  9d10c050   prompt          2026-09-08 15:36",
                "  5e1d7916   prompt          2026-08-11 08:00",
                "  32f3bd77   tabular-model   2026-08-01 17:41",
            ],
        ),
        (
            "32f3",
            "run 32f3bd77 · tabular-model · 2026-08-01 17:41 to 18:25 (44 min) · "
            "3 experiments · stopped: patience",
            "tuning: none (a table run calls no model under test)",
            [
                "  c7370dbb   vision-model   2026-09-21 16:48",
                "  b220457a   prompt         2026-09-08 18:05",
                "  9d10c050   prompt         2026-09-08 15:36",
                "  b97a1900   prompt         2026-08-11 12:39",
                "  5e1d7916   prompt         2026-08-11 08:00",
            ],
        ),
    ):
        result = _cost(asked, "--memory", str(db))

        assert result.exit_code == 0, result.output
        assert result.output == "\n".join(
            [
                head,
                "operating: not recorded; this run was made before iterate recorded the "
                "harness's calls",
                "",
                tuning,
                "",
                f"other runs in {db}, newest first (iterate cost <id> --memory "
                f"{shlex.quote(str(db))} reads one):",
                *others,
                "",
            ]
        )
        assert "$0" not in result.output


def test_the_latest_run_of_a_pre_day_11_db_is_the_last_started_and_still_open() -> None:
    db = FIXTURES / "memory-pre-day11.db"

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[:3] == [
        "run c7370dbb · vision-model · started 2026-09-21 16:48 · 2 experiments so far · "
        "in progress",
        _NO_END,
        "operating: not recorded; this run was made before iterate recorded the harness's calls",
    ]
    assert "tuning: none (an image run calls no model under test)" in result.output


def test_an_archived_bak_db_reads_the_same(tmp_path: Path) -> None:
    db = FIXTURES / "memory.20260718-140832.bak.db"

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output == "\n".join(
        [
            "run 448124d7 · tabular-model · 2026-07-18 09:14 to 10:32 (1 h 17 min) · "
            "10 experiments · stopped: max_iterations",
            "operating: not recorded; this run was made before iterate recorded the "
            "harness's calls",
            "",
            "tuning: none (a table run calls no model under test)",
            "",
        ]
    )

    archived = tmp_path / "memory.20261219-101500.bak.db"
    _scored_run(archived)
    assert _cost("--memory", str(archived)).output == _cost(
        "--memory", str(_copy(archived, tmp_path / "memory.db"))
    ).output.replace(str(tmp_path / "memory.db"), str(archived))


def _copy(source: Path, dest: Path) -> Path:
    shutil.copyfile(source, dest)
    return dest


def test_an_older_run_in_a_day_11_db_is_not_recorded(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db)

    result = _cost("7d41", "--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[:2] == [
        "run 7d41e0c5 · tabular-model · 2026-12-18 09:00 to 09:40 (40 min) · 1 experiment · "
        "stopped: patience",
        "operating: not recorded; this run was made before iterate recorded the harness's calls",
    ]
    assert result.output.splitlines()[-2:] == [
        f"other runs in {db}, newest first (iterate cost <id> --memory {db} reads one):",
        "  3f9c2a1b   tabular-model   2026-12-19 09:56",
    ]


def test_a_run_its_supervisor_stopped_still_reads_under_the_reason_it_recorded(
    tmp_path: Path,
) -> None:
    """The Supervisor's model could once end a run. It no longer can, and a db that holds
    such a run still shows it as it was recorded."""
    db = tmp_path / "memory.db"
    _start(db, RUN, stopped="supervisor")
    _record(db, RUN, _experiment(1, 0.7542))

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == (
        "run 3f9c2a1b · tabular-model · 2026-12-19 10:00 to 10:36 (36 min) · 1 experiment · "
        "stopped: supervisor"
    )


@pytest.mark.parametrize(
    ("others", "more"), [(5, []), (6, ["  and 1 more"]), (7, ["  and 2 more"])]
)
def test_the_other_runs_are_the_newest_five_then_how_many_more(
    tmp_path: Path, others: int, more: list[str]
) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    for day in range(1, others + 1):
        _start(
            db,
            f"{day:08d}" + "0" * 24,
            started=f"2026-12-{day:02d}T08:00:00+00:00",
            finished=f"2026-12-{day:02d}T08:30:00+00:00",
        )

    lines = _cost("--memory", str(db)).output.splitlines()

    head = f"other runs in {db}, newest first (iterate cost <id> --memory {db} reads one):"
    assert lines[lines.index(head) - 1] == ""
    assert lines[lines.index(head) + 1 :] == [
        *[
            f"  {day:08d}   tabular-model   2026-12-{day:02d} 08:00"
            for day in range(others, others - 5, -1)
        ],
        *more,
    ]


def test_another_run_with_no_start_or_no_target_recorded_is_listed_by_its_id(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _start(db, OLDER, target="", started="")
    _start(db, "aaaa1111" + "0" * 24, started="2026-12-18T09:00:00+00:00")

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[-2:] == [
        "  aaaa1111   tabular-model        2026-12-18 09:00",
        "  7d41e0c5   no target recorded",
    ]


def test_with_no_memory_flag_the_command_that_reads_another_run_names_no_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ITERATE_MEMORY_DB", raising=False)
    (tmp_path / ".iterate").mkdir()
    _scored_run(tmp_path / ".iterate" / "memory.db")

    get_settings.cache_clear()
    try:
        result = _cost()
    finally:
        get_settings.cache_clear()

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-2:] == [
        "other runs in .iterate/memory.db, newest first (iterate cost <id> reads one):",
        "  7d41e0c5   tabular-model   2026-12-18 09:00",
    ]


def test_the_command_that_reads_another_run_names_the_db_this_one_was_given(
    tmp_path: Path,
) -> None:
    """Quoted for the shell, so the command opens the other run as it is printed."""
    folder = tmp_path / "my runs"
    folder.mkdir()
    db = folder / "memory.db"
    _scored_run(db)

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[-2] == (
        f"other runs in {db}, newest first (iterate cost <id> --memory '{db}' reads one):"
    )
    command = lines[-2].partition("(")[2].partition(" reads one):")[0]
    other = runner.invoke(app, shlex.split(command.replace("<id>", lines[-1].split()[0]))[1:])
    assert other.exit_code == 0, other.output
    assert other.output.startswith("run 7d41e0c5 · ")


def test_a_run_in_progress_shows_what_has_landed_so_far(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN, finished=None, stopped=None)
    _record(db, RUN, _experiment(1, 0.7542))
    _operating(
        db,
        RUN,
        _harness(),
        [
            _row(0, SETUP, 1, 1_200, 150, 4.2),
            _row(1, CODER, 31, 640_000, 21_000, 610.0),
            _row(2, SUPERVISOR, 1, 16_000, 1_000, 30.0),
            _row(2, CODER, 5, 90_000, 3_000, 70.0),
        ],
    )

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[:3] == [
        "run 3f9c2a1b · tabular-model · started 2026-12-19 09:56 · 1 experiment so far · "
        "in progress",
        _NO_END,
        "harness: openai gpt-4.1-mini, $0.4 in and $1.6 out per million tokens, read live "
        f"from {PAGE} when the run started",
    ]
    assert lines[4].startswith("operating: $0.339, 38 calls, 747k tokens in and 25k out")
    assert any(line.startswith("  2  in progress ") for line in lines), lines
    assert "stopped:" not in result.output


# ─── Which run, and the messages ─────────────────────────────────────────────


def test_an_id_start_reads_the_one_run_it_fits(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db)

    for asked in ("3f9c", "3F9C2A1B", RUN):
        result = _cost(asked, "--memory", str(db))

        assert result.exit_code == 0, result.output
        assert result.output.startswith("run 3f9c2a1b · tabular-model · ")


def test_an_id_start_two_runs_share_lists_both_and_reads_neither(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db, run_id="7d41ffff" + "0" * 24)

    result = _cost("7d41", "--memory", str(db))

    assert result.exit_code == 1
    assert result.output == "\n".join(
        [
            f"2 runs in {db} have an id that starts with 7d41; give more of the id",
            f"  {OLDER}  tabular-model  started 2026-12-18 09:00",
            f"  {'7d41ffff' + '0' * 24}  tabular-model  started 2026-12-19 09:56",
            "",
        ]
    )


def test_two_runs_of_a_real_db_fitting_one_start() -> None:
    db = FIXTURES / "memory-pre-day11.db"

    result = _cost("b", "--memory", str(db))

    assert result.exit_code == 1
    assert result.output.splitlines()[1:] == [
        "  b97a1900546c45079728e1c0c3754561  prompt  started 2026-08-11 12:39",
        "  b220457acf90427c8c535bdbd2debd36  prompt  started 2026-09-08 18:05",
    ]


def test_an_unknown_id(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db)

    result = _cost("ffff", "--memory", str(db))

    assert result.exit_code == 1
    assert result.output == (
        f"no run in {db} has an id that starts with ffff; iterate cost with no id reads the "
        "latest run\n"
    )


def _archive(folder: Path, stamp: str, *run_ids: str) -> Path:
    """The archive `--fresh` names beside ``folder``'s memory.db at ``stamp``, holding
    the runs."""
    path = folder / f"memory.{stamp}.bak.db"
    for at, run_id in enumerate(run_ids):
        _start(
            path,
            run_id,
            started=f"2026-12-1{at}T09:00:00+00:00",
            finished=f"2026-12-1{at}T09:40:00+00:00",
        )
    return path


def test_an_id_a_later_fresh_run_moved_into_an_archive_is_pointed_to_there(
    tmp_path: Path,
) -> None:
    """The command an earlier run's end line named finds no run once a later --fresh or
    --source run has archived the db; the message gives the command that reads it."""
    folder = tmp_path / "my runs"
    folder.mkdir()
    db = folder / "memory.db"
    _scored_run(db, older=False)
    archive = _archive(folder, "20261218-094000", OLDER)
    before = _state(tmp_path)

    result = _cost("7D41", "--memory", str(db))

    assert result.exit_code == 1
    assert result.output == "\n".join(
        [
            f"no run in {db} has an id that starts with 7D41; it is in an archive beside it:",
            f"  iterate cost 7d41e0c5 --memory '{archive}'",
            "",
        ]
    )
    assert _state(tmp_path) == before
    shown = runner.invoke(app, shlex.split(result.output.splitlines()[1])[1:])
    assert shown.exit_code == 0, shown.output
    assert shown.output.startswith("run 7d41e0c5 · tabular-model · ")
    assert _state(tmp_path) == before


def test_each_archive_that_holds_the_one_run_is_named_newest_first(tmp_path: Path) -> None:
    """Only the files the archive step names after this db are looked in. One that is no
    db is skipped, and so is one where the id start fits two runs."""
    db = tmp_path / "memory.db"
    _scored_run(db, older=False)
    oldest = _archive(tmp_path, "20261216-080000", OLDER)
    newest = _archive(tmp_path, "20261218-094000", "aaaa1111" + "0" * 24, OLDER)
    _archive(tmp_path, "20261217-070000", OLDER, "7d41ffff" + "0" * 24)
    (tmp_path / "memory.20261219-080000.bak.db").write_bytes(b"not a database at all " * 64)
    (tmp_path / "memory.20261219-090000.bak.db").mkdir()
    for name in ("memory.bak.db", "other.20261219-100000.bak.db", "memory.20261219.bak.sqlite"):
        _start(tmp_path / name, OLDER)
    before = _state(tmp_path)

    result = _cost("7d41", "--memory", str(db))

    assert result.exit_code == 1
    assert result.output == "\n".join(
        [
            f"no run in {db} has an id that starts with 7d41; it is in an archive beside it:",
            f"  iterate cost 7d41e0c5 --memory {newest}",
            f"  iterate cost 7d41e0c5 --memory {oldest}",
            "",
        ]
    )
    assert _state(tmp_path) == before


def test_an_id_no_archive_holds_is_an_unknown_id_as_before(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db, older=False)
    _archive(tmp_path, "20261218-094000", OLDER)
    before = _state(tmp_path)

    result = _cost("ffff", "--memory", str(db))

    assert result.exit_code == 1
    assert result.output == (
        f"no run in {db} has an id that starts with ffff; iterate cost with no id reads the "
        "latest run\n"
    )
    assert _state(tmp_path) == before


def test_with_no_memory_flag_an_archived_id_is_found_beside_the_default_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ITERATE_MEMORY_DB", raising=False)
    (tmp_path / ".iterate").mkdir()
    _scored_run(tmp_path / ".iterate" / "memory.db", older=False)
    _archive(tmp_path / ".iterate", "20261218-094000", OLDER)

    get_settings.cache_clear()
    try:
        result = _cost("7d41")
        shown = runner.invoke(app, shlex.split(result.output.splitlines()[1])[1:])
    finally:
        get_settings.cache_clear()

    assert result.exit_code == 1
    assert result.output == (
        "no run in .iterate/memory.db has an id that starts with 7d41; it is in an archive "
        "beside it:\n"
        "  iterate cost 7d41e0c5 --memory .iterate/memory.20261218-094000.bak.db\n"
    )
    assert shown.exit_code == 0, shown.output
    assert shown.output.startswith("run 7d41e0c5 · ")


def test_a_missing_file_is_said_and_nothing_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = tmp_path / "elsewhere" / "memory.db"

    result = _cost("--memory", str(named))

    assert result.exit_code == 1
    assert result.output == f"no memory db at {named}\n"
    assert not named.parent.exists()

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ITERATE_MEMORY_DB", raising=False)
    get_settings.cache_clear()
    try:
        result = _cost()
    finally:
        get_settings.cache_clear()

    assert result.exit_code == 1
    assert result.output == (
        "no memory db at .iterate/memory.db; run iterate cost in the folder the run ran in, "
        "or pass --memory PATH\n"
    )
    assert list(tmp_path.iterdir()) == []


def test_with_no_memory_flag_it_reads_the_db_a_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ITERATE_MEMORY_DB", raising=False)
    (tmp_path / ".iterate").mkdir()
    _scored_run(tmp_path / ".iterate" / "memory.db", older=False)
    elsewhere = tmp_path / "chapter-two.db"
    _start(elsewhere, OLDER)

    get_settings.cache_clear()
    try:
        default = _cost()
        monkeypatch.setenv("ITERATE_MEMORY_DB", str(elsewhere))
        get_settings.cache_clear()
        from_env = _cost()
    finally:
        get_settings.cache_clear()

    assert default.exit_code == 0, default.output
    assert default.output.startswith("run 3f9c2a1b · ")
    assert from_env.exit_code == 0, from_env.output
    assert from_env.output.startswith("run 7d41e0c5 · ")


def test_a_db_with_no_runs_says_so_and_exits_0(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    SqliteMemory(db).close()

    result = _cost("--memory", str(db))

    assert result.exit_code == 0
    assert result.output == f"no runs in {db} yet\n"


@pytest.mark.parametrize("content", [b"", b"not a database at all, just text " * 40])
def test_a_file_that_is_not_a_memory_db(tmp_path: Path, content: bytes) -> None:
    db = tmp_path / "memory.db"
    db.write_bytes(content)

    result = _cost("--memory", str(db))

    assert result.exit_code == 1
    assert str(db) in result.output
    assert db.read_bytes() == content


def test_a_db_a_run_is_writing_to_says_try_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db)
    monkeypatch.setattr(operating, "READ_TIMEOUT", 0.05)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        result = _cost("--memory", str(db))
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    assert result.exit_code == 1
    assert result.output == f"a run is writing to {db}; try again in a moment\n"


def test_a_db_locked_for_a_moment_is_waited_out(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db)
    locked, done = threading.Event(), threading.Event()

    def hold() -> None:
        holder = sqlite3.connect(db, isolation_level=None)
        holder.execute("BEGIN EXCLUSIVE")
        locked.set()
        done.wait(0.3)
        holder.execute("ROLLBACK")
        holder.close()

    writer = threading.Thread(target=hold)
    writer.start()
    locked.wait(5)
    try:
        result = _cost("--memory", str(db))
    finally:
        done.set()
        writer.join(5)

    assert result.exit_code == 0, result.output
    assert result.output.startswith("run 3f9c2a1b · ")


def _half_write(db: Path) -> None:
    """Leaves ``db`` holding a write its process never finished, as a run killed mid-commit
    does: a transaction large enough to reach the file, then os._exit before the commit."""
    code = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "conn.execute('PRAGMA cache_size=1')\n"
        "conn.execute('BEGIN IMMEDIATE')\n"
        "conn.execute('CREATE TABLE half (x)')\n"
        "conn.executemany('INSERT INTO half VALUES (?)', [('x' * 1000,)] * 200)\n"
        "os._exit(0)\n"
    )
    subprocess.run([sys.executable, "-c", code, str(db)], check=True, timeout=60)
    assert db.with_name(db.name + "-journal").is_file()


def test_a_db_a_run_left_half_written_says_so_and_stays_as_it_is(tmp_path: Path) -> None:
    """Read-only, sqlite cannot undo a write a dead run left, so the db is not one iterate
    cost can read until a run opens it; it says that, not that the file is no memory db."""
    db = tmp_path / "memory.db"
    _scored_run(db)
    _half_write(db)
    before = _state(tmp_path)

    result = _cost("--memory", str(db))

    assert result.exit_code == 1
    assert result.output == (
        f"{db} holds a write a run did not finish (it stopped mid-write); iterate cost only "
        "reads, and the next iterate run on this db undoes it, then try again\n"
    )
    assert _state(tmp_path) == before


def test_reading_changes_no_file_and_makes_none(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    db = folder / "memory.db"
    cache = _copy(FIXTURES / "prompt-answers-day10c.db", folder / "prompt-answers.db")
    _prompt_run(db, cache, "7c8cdc46b1d242a6881312b5fe4c3f5d")
    _start(db, OLDER, target="prompt", started="2026-12-18T09:00:00+00:00")
    before = _state(folder)

    for args in ((), ("3f9c",), ("7d41",), ("ffff",), ("",)):
        _cost(*args, "--memory", str(db))

    assert _state(folder) == before
    assert not (tmp_path / "xdg-config").exists()


# ─── The tuning line ─────────────────────────────────────────────────────────


def _prompt_run(db: Path, cache: Path | None, token: str | None) -> None:
    """A prompt run whose harness is Ollama and whose model under test was counted in
    ``cache`` under ``token``."""
    _start(db, RUN, target="prompt")
    _record(db, RUN, _experiment(1, 0.7685, target="prompt"))
    harness = _ollama(tuning_run=token, answer_cache=str(cache) if cache else None)
    _operating(
        db,
        RUN,
        harness,
        [_row(0, SETUP, 1, 900, 80, 6.0, price=FREE), _row(1, CODER, 12, 50_000, 4_000, 90.0)],
    )


# The first lines each run printed itself, in the run.log the README names.
ERAS = [
    (
        "prompt-answers-day7.db",
        "d5d6ad22e53749009f09deabfb75610a",
        [
            "tuning spend: $0.158 of $15 on anthropic claude-haiku-5-5, 1,890 calls, 1.3M "
            "tokens in and 61k out, calls to the model under test only"
        ],
    ),
    (
        "prompt-answers-day7-ollama.db",
        "7f29656e52e6446ea611f9617e0ab303",
        [
            "tuning spend: no API fees on ollama gemma4:12b, 769 calls, 123k tokens in and "
            "11k out, calls to the model under test only"
        ],
    ),
    (
        "prompt-answers-day8.db",
        "5d92b1009cd54b6da00c437e154bf47a",
        [
            "tuning spend: $0.27 of $2 on anthropic claude-haiku-5-5, 2,920 calls, 2.2M "
            "tokens in and 95k out, calls to the model under test only"
        ],
    ),
    (
        "prompt-answers-day10c.db",
        "7c8cdc46b1d242a6881312b5fe4c3f5d",
        [
            "tuning spend: $0.278 on openai gpt-4.1-mini, 3,560 calls, 495k tokens in and "
            "50k out, calls to the model under test",
            "  and 540 calls, $0.466, to 1 other model; $0.743 of $3 in all",
        ],
    ),
]


@pytest.mark.parametrize(("fixture", "token", "expected"), ERAS)
def test_the_tuning_line_of_each_answer_cache_era_is_the_runs_own(
    tmp_path: Path, fixture: str, token: str, expected: list[str]
) -> None:
    db = tmp_path / "memory.db"
    cache = _copy(FIXTURES / fixture, tmp_path / "prompt-answers.db")
    _prompt_run(db, cache, token)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    at = lines.index(expected[0])
    assert lines[at : at + len(expected)] == expected
    assert lines[at + len(expected) :] == []
    assert lines[3].startswith("operating: no API fees, 13 calls, ")


def test_an_answer_cache_from_before_day_7_kept_no_tuning_spend(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    cache = _copy(FIXTURES / "prompt-answers-pre-day7.db", tmp_path / "prompt-answers.db")
    _prompt_run(db, cache, TOKEN)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == (
        f"tuning: the answer cache at {cache} was made before iterate counted the tuning spend"
    )


def test_a_gone_answer_cache_is_said_in_one_line(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    gone = tmp_path / "moved" / "prompt-answers.db"
    _prompt_run(db, gone, TOKEN)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == (
        f"tuning: the answer cache at {gone} is gone, so the tuning spend cannot be read"
    )
    assert not gone.parent.exists()


def test_an_answer_cache_a_run_left_half_written_is_said_in_one_line(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    cache = _copy(FIXTURES / "prompt-answers-day10c.db", tmp_path / "prompt-answers.db")
    _prompt_run(db, cache, "7c8cdc46b1d242a6881312b5fe4c3f5d")
    _half_write(cache)
    before = _state(tmp_path)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == (
        f"tuning: the answer cache at {cache} holds a write a run did not finish (it stopped "
        "mid-write); the next prompt run on it undoes it, then try again"
    )
    assert _state(tmp_path) == before


def test_an_answer_cache_that_is_no_database_is_said_in_one_line(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    cache = tmp_path / "prompt-answers.db"
    cache.write_bytes(b"not a database at all, just text " * 40)
    _prompt_run(db, cache, TOKEN)

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == (
        f"tuning: the answer cache at {cache} cannot be read (file is not a database)"
    )
    assert result.output.splitlines()[3].startswith("operating: no API fees, 13 calls, ")
    assert cache.read_bytes() == b"not a database at all, just text " * 40


def _tuned(
    tmp_path: Path,
    era: str,
    runs: list[dict[str, Any]],
    spend: list[dict[str, Any]],
    prices: list[dict[str, Any]] | None = None,
) -> list[str]:
    """The tuning lines of a prompt run whose answer cache holds these ledger rows, in
    the columns of ``era``."""
    from tests.unit.test_operating import _cache

    db = tmp_path / "memory.db"
    cache = _cache(tmp_path / "prompt-answers.db", era, runs, spend, prices)
    _prompt_run(db, cache, runs[0]["run"])
    lines: list[str] = _cost("--memory", str(db)).output.splitlines()
    return lines[lines.index(next(line for line in lines if line.startswith("tuning"))) :]


def test_a_model_under_test_with_no_live_price_is_never_called_free(tmp_path: Path) -> None:
    """A server at a public address has API fees iterate read no price for: the run's own
    line said no live price, and so does this one."""
    spend = {
        "run": TOKEN,
        "scope": "vllm|gpu.example.com/v1",
        "model": "llama",
        "requests": 3,
        "prompt_tokens": 30,
        "completion_tokens": 3,
        "usd": None,
    }

    assert _tuned(
        tmp_path, "day8", [{"run": TOKEN, "provider": "vllm", "model": "llama"}], [spend]
    ) == [
        "tuning spend: no live price on vllm llama, 3 calls, 30 tokens in and 3 out, calls to "
        "the model under test only"
    ]


def test_a_tuning_run_that_counted_no_call_says_so(tmp_path: Path) -> None:
    run = {
        "run": TOKEN,
        "provider": "openai",
        "model": MODEL,
        "usd_per_1m_in": 0.4,
        "usd_per_1m_out": 1.6,
        "budget_usd": 2.0,
    }

    assert _tuned(tmp_path, "day8", [run], []) == [
        "tuning spend: no call to the model under test was counted"
    ]


def _chose_among(
    tmp_path: Path, others: list[tuple[str, str, int, float | None]], *, own_calls: int = 1_380
) -> list[str]:
    """The tuning lines of a run that chose gpt-4.1-mini on OpenAI over ``others``: each
    another model's scope, name, calls and dollars, None where it has no API fees."""
    scope = "openai|api.openai.com/v1"
    spend: list[dict[str, Any]] = []
    prices: list[dict[str, Any]] = [
        {
            "run": TOKEN,
            "scope": scope,
            "model": MODEL,
            "provider": "openai",
            "usd_per_1m_in": 0.4,
            "usd_per_1m_out": 1.6,
            "free": 0,
        }
    ]
    if own_calls:
        spend.append(
            {
                "run": TOKEN,
                "scope": scope,
                "model": MODEL,
                "requests": own_calls,
                "prompt_tokens": 184_732,
                "completion_tokens": 19_320,
                "usd": 0.1048048,
            }
        )
    for at, name, calls, usd in others:
        spend.append(
            {
                "run": TOKEN,
                "scope": at,
                "model": name,
                "requests": calls,
                "prompt_tokens": 10_088,
                "completion_tokens": 1_400,
                "usd": usd,
            }
        )
        prices.append(
            {
                "run": TOKEN,
                "scope": at,
                "model": name,
                "provider": at.partition("|")[0],
                "usd_per_1m_in": None if usd is None else 2.0,
                "usd_per_1m_out": None if usd is None else 8.0,
                "free": int(usd is None),
            }
        )
    run = {
        "run": TOKEN,
        "provider": "openai",
        "model": MODEL,
        "scope": scope,
        "usd_per_1m_in": 0.4,
        "usd_per_1m_out": 1.6,
        "budget_usd": 1.0,
    }
    return _tuned(tmp_path, "day9", [run], spend, prices)


def test_two_other_models_are_said_in_the_plural(tmp_path: Path) -> None:
    scope = "openai|api.openai.com/v1"

    assert _chose_among(
        tmp_path, [(scope, "gpt-4.1", 200, 0.062888), (scope, "gpt-4o-mini", 100, 0.0023532)]
    ) == [
        "tuning spend: $0.105 on openai gpt-4.1-mini, 1,380 calls, 185k tokens in and 19k out, "
        "calls to the model under test",
        "  and 300 calls, $0.0652, to 2 other models; $0.17 of $1 in all",
    ]


def test_other_models_with_no_api_fees_show_no_dollars(tmp_path: Path) -> None:
    assert _chose_among(tmp_path, [("ollama|localhost:11434", "gemma4:12b", 100, None)]) == [
        "tuning spend: $0.105 on openai gpt-4.1-mini, 1,380 calls, 185k tokens in and 19k out, "
        "calls to the model under test",
        "  and 100 calls to 1 other model; $0.105 of $1 in all",
    ]


def test_other_models_are_shown_when_the_chosen_one_made_no_call(tmp_path: Path) -> None:
    assert _chose_among(
        tmp_path, [("openai|api.openai.com/v1", "gpt-4.1", 100, 0.0314)], own_calls=0
    ) == [
        "tuning spend: $0.00 on openai gpt-4.1-mini, 0 calls, 0 tokens in and 0 out, calls to "
        "the model under test",
        "  and 100 calls, $0.0314, to 1 other model; $0.0314 of $1 in all",
    ]


def test_a_run_token_the_answer_cache_never_saw(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    cache = _copy(FIXTURES / "prompt-answers-day8.db", tmp_path / "prompt-answers.db")
    _prompt_run(db, cache, TOKEN)

    result = _cost("--memory", str(db))

    assert result.output.splitlines()[-1] == (
        f"tuning: the answer cache at {cache} holds no tuning spend for this run"
    )


def test_a_prompt_run_with_no_tuning_token_says_so(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _prompt_run(db, None, None)

    result = _cost("--memory", str(db))

    assert result.output.splitlines()[-1] == "tuning: not recorded with this run"


@pytest.mark.parametrize("target", ["prompt openai/gpt-4.1-mini", "prompt ollama/gemma4:12b"])
def test_a_prompt_run_kept_under_its_model_is_never_called_a_table_run(
    tmp_path: Path, target: str
) -> None:
    """A prompt run's history is kept as `prompt <provider>/<model>`, as every prompt run
    from Day 9a on is; the Dec 7 to Dec 9 runs are plain `prompt`. Made before Day 11, it
    kept no tuning token."""
    db = tmp_path / "memory.db"
    _start(db, RUN, target=target)
    _record(db, RUN, _experiment(1, 0.7685, target=target))

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0].startswith(f"run 3f9c2a1b · {target} · ")
    assert result.output.splitlines()[-1] == "tuning: not recorded with this run"


def test_an_image_run_calls_no_model_under_test(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN, target="vision-model")
    _operating(db, RUN, _ollama(), [_row(0, LINKER, 2, 3_000, 400, 20.0, price=FREE)])

    result = _cost("--memory", str(db))

    assert result.output.splitlines()[-1] == (
        "tuning: none (an image run calls no model under test)"
    )
    assert "  before the loop                         2   20 s   linker" in result.output


def test_tuning_is_never_added_to_operating(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    cache = _copy(FIXTURES / "prompt-answers-day10c.db", tmp_path / "prompt-answers.db")
    _start(db, RUN, target="prompt")
    _operating(
        db,
        RUN,
        _harness(tuning_run="7c8cdc46b1d242a6881312b5fe4c3f5d", answer_cache=str(cache)),
        [_row(1, CODER, 10, 100_000, 5_000, 60.0)],
    )

    result = _cost("--memory", str(db))

    lines = result.output.splitlines()
    assert lines[3].startswith("operating: $0.048, 10 calls, ")
    assert "  coder      10   100k    5k   $0.048   1 min" in lines


# ─── What each row says ──────────────────────────────────────────────────────


def test_calls_with_no_usage_make_the_totals_a_floor(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _operating(
        db,
        RUN,
        _harness(),
        [_row(1, CODER, 5, 10_000, 1_000, 40.0, failed=1, no_usage=2)],
    )

    result = _cost("--memory", str(db))

    lines = result.output.splitlines()
    assert lines[3] == (
        "operating: $0.0056, 5 calls, 1 failed, 2 with no usage, 10k tokens in and 1k out, "
        "40 s in calls"
    )
    assert lines[5] == (
        "  2 calls came back with no token counts, so the tokens and dollars above are a floor"
    )


def test_on_a_free_harness_calls_with_no_usage_make_the_tokens_a_floor(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _operating(db, RUN, _ollama(), [_row(1, CODER, 4, 8_000, 900, 30.0, price=FREE, no_usage=1)])

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[3] == (
        "operating: no API fees, 4 calls, 1 with no usage, 8k tokens in and 900 out, 30 s in calls"
    )
    assert lines[5] == "  1 call came back with no token counts, so the tokens above are a floor"


def test_on_an_unpriced_harness_calls_with_no_usage_make_the_tokens_a_floor(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _operating(
        db,
        RUN,
        _harness(UNPRICED),
        [_row(1, CODER, 4, 8_000, 900, 30.0, price=UNPRICED, no_usage=1)],
    )

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[3] == (
        "operating: no live price, 4 calls, 1 with no usage, 8k tokens in and 900 out, "
        "30 s in calls"
    )
    assert lines[5] == "  1 call came back with no token counts, so the tokens above are a floor"
    assert "dollars" not in "\n".join(lines)


def test_a_run_that_made_no_harness_call_has_no_table(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _operating(db, RUN, _ollama(), [])

    result = _cost("--memory", str(db))

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[3] == (
        "operating: no API fees, 0 calls, 0 tokens in and 0 out, 0.0 s in calls"
    )
    assert "by role" not in result.output
    assert "by experiment" not in result.output


def test_cache_hits_are_noted_on_a_priced_harness_only(tmp_path: Path) -> None:
    priced, free = tmp_path / "priced.db", tmp_path / "free.db"
    for db, harness in ((priced, _harness()), (free, _ollama())):
        _start(db, RUN)
        _operating(
            db,
            RUN,
            harness,
            [_row(1, CODER, 3, 9_000, 300, 9.0, price=harness.price, cached=6_000)],
        )

    assert (
        "  6k of the 9k tokens in were cache hits, which openai bills lower; counted here "
        "at the full price"
    ) in _cost("--memory", str(priced)).output.splitlines()
    assert "cache hits" not in _cost("--memory", str(free)).output


def test_a_harness_reached_through_another_backend_and_a_thinking_coder(
    tmp_path: Path,
) -> None:
    """Only an Ollama coder thinks under --think, so only an Ollama run keeps the flag."""
    db, thinking = tmp_path / "memory.db", tmp_path / "thinking.db"
    _start(db, RUN)
    _operating(db, RUN, _harness(backend="openai-compatible"), [_row(1, CODER, 1, 100, 10, 1.0)])
    _start(thinking, RUN)
    _operating(
        thinking,
        RUN,
        _ollama(think=True, coder_model="gemma4:12b"),
        [_row(1, CODER, 1, 100, 10, 1.0, price=FREE, model="gemma4:12b")],
    )

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[1] == (
        "harness: openai gpt-4.1-mini (--backend openai-compatible), $0.4 in and $1.6 out per "
        f"million tokens, read live from {PAGE} when the run started"
    )
    assert lines[3].startswith("operating: $0.000056, 1 call, 100 tokens in and 10 out, ")
    assert _cost("--memory", str(thinking)).output.splitlines()[1] == (
        "harness: ollama gemma4:12b, no API fees; the coder thinks (--think)"
    )


def test_a_priced_harness_with_no_page_kept_still_says_when_its_price_was_read(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _operating(
        db,
        RUN,
        _harness(HarnessPrice("priced", 0.4, 1.6, read_on="2026-12-19")),
        [_row(1, CODER, 1, 100, 10, 1.0)],
    )

    assert _cost("--memory", str(db)).output.splitlines()[1] == (
        "harness: openai gpt-4.1-mini, $0.4 in and $1.6 out per million tokens, read live when "
        "the run started"
    )


def test_each_pass_says_what_became_of_it(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _record(
        db,
        RUN,
        _experiment(1, None, error="Traceback (most recent call last):\n  KeyError: 'age'"),
        _experiment(2, 0.7712, changes={"switch": {"outcome": "switched"}}),
        _experiment(3, 0.7900, changes={"critic_rejected": True, "cells": []}),
        failures=[
            (4, "supervisor", "no plan in the reply"),
            (5, "lightgbm", "the proposer named no estimator " + "x" * 80),
        ],
    )
    _operating(db, RUN, _harness(), [_row(i, CODER, 1, 100, 10, 1.0) for i in range(1, 7)])

    lines = _cost("--memory", str(db)).output.splitlines()
    passes = lines[lines.index(next(x for x in lines if x.startswith("by experiment"))) + 1 :]

    said = [line.split("   ")[0] + " | " + line.rsplit("   ", 1)[-1] for line in passes[:6]]
    assert said == [
        "  1  failed | coder; failed: Traceback (most recent call last):",
        "  2  0.7712 | coder; a switch",
        "  3  0.7900 | coder; the critic rejected it",
        "  4  no experiment | coder; the supervisor failed (no plan in the reply)",
        "  5  no experiment | coder; the proposer failed (the proposer named no estimator "
        "xxxxxxxxxxxxxxxxxxxxxxxxx...)",
        "  6  no experiment | coder",
    ]


def test_a_pass_that_made_no_call_keeps_its_row(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _record(db, RUN, _experiment(1, 0.7712), _experiment(2, 0.7900))
    _operating(db, RUN, _harness(), [_row(2, CODER, 1, 100, 10, 1.0)])

    lines = _cost("--memory", str(db)).output.splitlines()
    passes = lines[lines.index(next(x for x in lines if x.startswith("by experiment"))) + 1 :]

    said = [line.split()[:3] for line in passes[:2]]
    assert said == [["1", "0.7712", "0"], ["2", "0.7900", "1"]]


def test_a_pass_with_no_score_says_its_status_and_an_empty_error_adds_nothing(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    aborted = _experiment(1, None, error="").model_copy(update={"status": "aborted"})
    _record(db, RUN, aborted, failures=[(2, "coder", "  ")])
    _operating(db, RUN, _harness(), [_row(i, CODER, 1, 100, 10, 1.0) for i in (1, 2)])

    lines = _cost("--memory", str(db)).output.splitlines()

    assert any(
        line.startswith("  1  aborted ") and line.endswith("coder; failed") for line in lines
    )
    assert any(
        line.startswith("  2  no experiment ") and line.endswith("coder; the coder failed")
        for line in lines
    )


def test_a_last_pass_that_recorded_why_it_has_no_experiment_is_not_in_progress(
    tmp_path: Path,
) -> None:
    """A run with no end may be still going, or was killed: a last pass that already
    recorded its failure is over either way, and reads so."""
    db = tmp_path / "memory.db"
    _start(db, RUN, finished=None, stopped=None)
    _record(db, RUN, _experiment(1, 0.7542), failures=[(2, "supervisor", "no plan")])
    _operating(db, RUN, _harness(), [_row(i, SUPERVISOR, 1, 100, 10, 1.0) for i in (1, 2)])

    lines = _cost("--memory", str(db)).output.splitlines()

    (last,) = [line for line in lines if line.startswith("  2  ")]
    assert last.startswith("  2  no experiment ")
    assert last.endswith("supervisor; the supervisor failed (no plan)")
    assert "in progress" in lines[0]


def test_pass_numbers_line_up_in_a_run_of_ten_passes(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    _record(db, RUN, *[_experiment(i, 0.7 + i / 1000) for i in range(1, 11)])
    _operating(db, RUN, _harness(), [_row(i, CODER, 1, 100, 10, 1.0) for i in range(1, 11)])

    lines = _cost("--memory", str(db)).output.splitlines()

    assert [line[:15] for line in lines if line[:6].strip().isdigit()] == [
        *[f"   {i}  0.70{i}0   " for i in range(1, 10)],
        "  10  0.7100   ",
    ]


def test_a_pass_another_run_failed_never_shows_on_this_run(tmp_path: Path) -> None:
    """Why a pass has no experiment is read from that run's failures alone: an older run's
    failed pass 3 is not a pass this run ran."""
    db = tmp_path / "memory.db"
    _start(db, OLDER, started="2026-12-18T09:00:00+00:00", finished="2026-12-18T09:40:00+00:00")
    _record(db, OLDER, failures=[(3, "coder", "Server error '500'")])
    _start(db, RUN)
    _record(db, RUN, _experiment(1, 0.7542), _experiment(2, 0.7601))
    _operating(db, RUN, _harness(), [_row(i, CODER, 1, 100, 10, 1.0) for i in (1, 2)])

    latest = operating.read_run(db)
    older = operating.read_run(db, OLDER[:4])
    lines = _cost("--memory", str(db)).output.splitlines()

    assert isinstance(latest, operating.RunCost)
    assert latest.failures == ()
    assert [found.iteration for found in latest.by_iteration()] == [0, 1, 2]
    assert not [line for line in lines if "Server error" in line or line.startswith("  3  ")]
    assert isinstance(older, operating.RunCost)
    assert [(f.iteration, f.who, f.error) for f in older.failures] == [
        (3, "coder", "Server error '500'")
    ]
    real = operating.read_run(FIXTURES / "memory-pre-day11.db", "32f3")
    assert isinstance(real, operating.RunCost)
    assert real.failures == ()


def test_usage_with_no_run_row_still_shows_its_calls(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    store = OperatingStore(db)
    assert store.write(RUN, None, [_row(1, CODER, 2, 4_000, 300, 8.0)])
    store.close()

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[1] == "harness: not recorded; its calls below were counted"
    assert lines[3].startswith("operating: no live price, 2 calls, 4k tokens in and 300 out")


def test_the_help_names_the_run_and_the_memory_db() -> None:
    listed = CliRunner(env={"COLUMNS": "200"}).invoke(app, ["--help"])
    helped = CliRunner(env={"COLUMNS": "200"}).invoke(app, ["cost", "--help"])

    assert listed.exit_code == 0
    assert "cost" in listed.output
    assert "What the harness's own calls cost a run" in listed.output
    assert helped.exit_code == 0
    assert "Usage: iterate cost [OPTIONS] [RUN]" in helped.output
    assert "--memory" in helped.output
    assert "reads the same" in " ".join(helped.output.split())


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (9.94, "9.9 s"),
        (9.95, "10 s"),
        (59.4, "59 s"),
        (59.5, "1 min"),
        (3_569.9, "59 min"),
        (3_570.0, "1 h"),
        (3_660.0, "1 h 1 min"),
        (86_340.0, "23 h 59 min"),
    ],
)
def test_a_time_changes_unit_where_its_rounded_figure_does(seconds: float, said: str) -> None:
    """Never 10.0 s, 60 s or 60 min: each unit hands over at the value that rounds up to
    the next."""
    from iterate import cli as cli_module

    assert cli_module._cost_took(seconds) == said


def test_a_run_longer_than_a_day_says_its_whole_length(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(
        db,
        older=False,
        created="2026-12-19T10:00:00+00:00",
        started="2026-12-19T10:04:00+00:00",
        finished="2026-12-20T12:00:00+00:00",
    )

    head = _cost("--memory", str(db)).output.splitlines()[0]

    assert " · 2026-12-19 10:00 to 2026-12-20 12:00 (26 h) · " in head


def test_times_are_shown_in_this_machines_zone(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(
        db,
        created="2026-12-19T17:56:00+00:00",
        started="2026-12-19T18:00:00+00:00",
        finished="2026-12-19T18:36:00+00:00",
    )
    os.environ["TZ"] = "Asia/Kolkata"
    time.tzset()

    lines = _cost("--memory", str(db)).output.splitlines()

    assert " · 2026-12-19 23:26 to 2026-12-20 00:06 (40 min) · " in lines[0]
    assert lines[-1] == "  7d41e0c5   tabular-model   2026-12-18 14:30"


def test_the_notes_print_dim(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _scored_run(db)

    colored = runner.invoke(app, ["cost", "--memory", str(db)], color=True).output

    dim = "\x1b[2m"
    assert f"{dim}  the harness's own calls; reported, never a limit" in colored
    assert f"{dim}  1.2M of the 1.7M tokens in were cache hits" in colored
    assert f"{dim}operating:" not in colored
    assert "operating: $0.76, 83 calls" in colored

    going = tmp_path / "going.db"
    _start(going, RUN, finished=None, stopped=None)
    _operating(going, RUN, _harness(), [_row(1, CODER, 1, 100, 10, 1.0, no_usage=1)])
    colored = runner.invoke(app, ["cost", "--memory", str(going)], color=True).output

    assert f"{dim}{_NO_END}" in colored
    assert f"{dim}  1 call came back with no token counts" in colored
    assert f"{dim}run 3f9c2a1b" not in colored


# ─── Through the wrappers ────────────────────────────────────────────────────


class _Client:
    def __init__(self, *replies: Any) -> None:
        self._replies = list(replies)

    @property
    def model(self) -> str:
        return MODEL

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        found = self._replies.pop(0)
        if isinstance(found, BaseException):
            raise found
        return found  # type: ignore[no-any-return]


def _reply(tokens_in: int, tokens_out: int, *, cached: int = 0) -> ChatResponse:
    return ChatResponse(
        model=MODEL,
        usage=Usage(
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
            cached_tokens=cached,
        ),
    )


def test_calls_counted_through_the_role_wrappers_reach_the_screen(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _start(db, RUN)
    tally = OperatingTally(_harness(), memory_path=db)
    ask = [Message(role="user", content="hello")]
    RoleClient(_Client(_reply(1_000, 100)), SETUP, tally).chat(ask)
    tally.at(RUN)
    tally.iteration(1)
    coder = RoleClient(
        _Client(_reply(5_000, 300, cached=4_000), _reply(6_000, 200), RuntimeError("boom")),
        CODER,
        tally,
    )
    coder.chat(ask)
    coder.chat(ask)
    with pytest.raises(RuntimeError):
        coder.chat(ask)
    RoleClient(_Client(ChatResponse(model=MODEL)), SUPERVISOR, tally).chat(ask)
    tally.close()

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[3].startswith(
        "operating: $0.00576, 5 calls, 1 failed, 1 with no usage, 12k tokens in and 600 out, "
    )
    rows = {line.split()[0]: line.split()[1:4] for line in lines if line.startswith("  ")}
    assert rows["coder"] == ["3", "11k", "500"]
    assert rows["supervisor"] == ["1", "0", "0"]
    assert rows["setup"] == ["1", "1k", "100"]


def test_the_header_spans_the_whole_run_with_the_calls_made_before_its_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run's loop starts after its setup calls, its probe and its baseline. The header
    starts where the command began counting, so its span is never shorter than the time
    its own calls took."""
    clock = ["2026-12-19T10:00:00+00:00"]
    monkeypatch.setattr(operating, "_now", lambda: clock[0])
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(), memory_path=db)
    usage = _reply(1_000, 100).usage
    tally.record(SETUP, MODEL, usage, 720.0)
    clock[0] = "2026-12-19T10:12:00+00:00"
    _start(db, RUN, started=clock[0], finished="2026-12-19T10:14:00+00:00")
    tally.at(RUN)
    tally.iteration(1)
    tally.record(CODER, MODEL, usage, 120.0)
    tally.close()

    lines = _cost("--memory", str(db)).output.splitlines()

    assert lines[0] == (
        "run 3f9c2a1b · tabular-model · 2026-12-19 10:00 to 10:14 (14 min) · 0 experiments · "
        "stopped: max_iterations"
    )
    assert lines[3] == "operating: $0.00112, 2 calls, 2k tokens in and 200 out, 14 min in calls"
