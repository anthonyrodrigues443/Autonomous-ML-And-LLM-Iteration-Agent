"""The tuning spend: one run's calls to the model under test, counted per billed reply in
the answer-cache db the host and its kernel share, and held under the run's cap."""

from __future__ import annotations

import logging
import multiprocessing
import sqlite3
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core.prompt_runtime import (
    AnswerCache,
    NoReplyError,
    PassTooBig,
    ProviderSpendLimit,
    TuningBudgetSpent,
)
from iterate.core.spend import _TALLIES, SpendLedger

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

SCOPE = "anthropic|api.anthropic.com"
MODEL = "claude-haiku-4-5"


def _token() -> str:
    return uuid.uuid4().hex


def _open(
    path: Path | str | None,
    *,
    cap: float | None = None,
    budget: float | None = None,
    reserve: float = 0.0,
    call_usd: float | None = None,
    prices: tuple[float | None, float | None] = (1.0, 5.0),
    run: str | None = None,
) -> SpendLedger:
    """With no ``budget`` the cap is the whole budget: nothing is held for a re-score."""
    return SpendLedger.open(
        AnswerCache(path),
        run or _token(),
        provider="anthropic",
        model=MODEL,
        usd_per_1m_in=prices[0],
        usd_per_1m_out=prices[1],
        prices_read_on="2026-09-30",
        budget_usd=cap if budget is None else budget,
        cap_usd=cap,
        reserve_usd=reserve,
        call_usd=call_usd,
    )


def _spent_elsewhere(path: Path, run: str, *, requests: int, usd: float) -> None:
    """Spend counted by processes long gone: this one has seen none of their replies."""
    written = sqlite3.connect(path)
    written.execute(
        "INSERT INTO tuning_spend VALUES (?, 'earlier', ?, ?, 0, 0, ?)", (run, MODEL, requests, usd)
    )
    written.commit()
    written.close()


def _held(path: Path, ledger: SpendLedger) -> sqlite3.Connection:
    """Another connection holding the db's write lock past this ledger's short wait."""
    ledger._cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    writer = sqlite3.connect(path)
    writer.execute("BEGIN IMMEDIATE")
    return writer


def _row(path: Path, run: str, *columns: str) -> tuple[Any, ...]:
    found = (
        sqlite3.connect(path)
        .execute(f"SELECT {', '.join(columns)} FROM tuning_runs WHERE run = ?", (run,))
        .fetchone()
    )
    assert found is not None
    return tuple(found)


def test_the_db_takes_the_one_statement_upsert() -> None:
    """ON CONFLICT ... DO UPDATE needs SQLite 3.24 or later."""
    major, minor, _ = (int(part) for part in sqlite3.sqlite_version.split("."))
    assert (major, minor) >= (3, 24)


def test_every_billed_reply_is_counted_by_provider_and_model(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db")
    ledger.record(SCOPE, MODEL, 1000, 10)
    ledger.record(SCOPE, MODEL, 500, 20)
    ledger.record("groq|api.groq.com/openai/v1", "qwen/qwen3.8-27b", 100, 0)

    totals = ledger.totals()

    assert totals["requests"] == 3
    assert (totals["prompt_tokens"], totals["completion_tokens"]) == (1600, 30)
    # $1 in and $5 out per million, whichever provider answered: the run has one price.
    assert totals["usd"] == pytest.approx((1600 * 1.0 + 30 * 5.0) / 1e6)
    assert [(row["scope"], row["requests"]) for row in totals["by_model"]] == [
        (SCOPE, 2),
        ("groq|api.groq.com/openai/v1", 1),
    ]
    assert totals["by_model"][0]["usd"] == pytest.approx((1500 + 150) / 1e6)
    assert ledger.spent() == pytest.approx(totals["usd"])


def test_a_run_with_no_price_counts_calls_and_tokens_and_no_dollars(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    ledger = _open(path, prices=(None, None))
    ledger.record("ollama|", "gemma4:12b", 120, 16)
    ledger.record("ollama|", "gemma4:12b", 80, 4)

    totals = ledger.totals()

    assert (totals["requests"], totals["prompt_tokens"], totals["usd"]) == (2, 200, None)
    assert totals["by_model"][0]["usd"] is None
    assert ledger.spent() == 0.0
    assert ledger.average_call_usd() is None
    stored = sqlite3.connect(path).execute("SELECT usd FROM tuning_spend").fetchall()
    assert stored == [(None,)]


def test_a_reply_billed_at_a_premium_counts_at_its_rate(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db")
    ledger.record(SCOPE, MODEL, 1000, 0, rate=1.1)

    assert ledger.spent() == pytest.approx(0.0011)


def test_a_premium_reply_that_says_nothing_of_its_tokens_counts_at_its_worst_and_rate(
    tmp_path: Path,
) -> None:
    ledger = _open(tmp_path / "answers.db")
    ledger.record(SCOPE, MODEL, 0, 0, rate=2.0, worst_usd=0.01)

    assert ledger.spent() == pytest.approx(0.02)
    assert ledger.totals()["prompt_tokens"] == 0


def test_the_kernel_counts_into_the_run_the_host_opened(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=5.0, reserve=0.02, call_usd=0.001, run=run)
    host.record(SCOPE, MODEL, 1000, 0)

    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    kernel.record(SCOPE, MODEL, 2000, 0)

    assert kernel.cap() == 5.0
    assert host.totals()["requests"] == 2
    assert host.spent() == pytest.approx(0.003)
    assert kernel.spent() == pytest.approx(0.003)
    assert _row(path, run, "provider", "model", "prices_read_on", "reserve_usd") == (
        "anthropic",
        MODEL,
        "2026-09-30",
        0.02,
    )


def test_a_run_that_has_ended_or_was_never_opened_is_not_attached(tmp_path: Path) -> None:
    """A delivered notebook run by hand is never counted against, or stopped by, a run
    that has ended."""
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=0.0001, run=run)
    host.close()

    assert SpendLedger.attach(AnswerCache(path), run) is None
    # Another process knows the run only by its row.
    _TALLIES.pop(run)
    assert SpendLedger.attach(AnswerCache(path), run) is None
    assert SpendLedger.attach(AnswerCache(path), "never-opened") is None
    assert SpendLedger.attach(AnswerCache(path), None) is None
    assert SpendLedger.attach(AnswerCache(path), "") is None


def test_close_is_kept_the_first_time(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, run=run)
    host.close()
    (first,) = _row(path, run, "closed_at")
    host.close()

    assert first is not None
    assert _row(path, run, "closed_at") == (first,)


def test_a_capped_run_with_nowhere_to_count_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TuningBudgetSpent, match="the tuning budget cannot be counted") as raised:
        _open(tmp_path, cap=5.0)  # a directory, not a db

    assert str(raised.value) == (
        f"the tuning budget cannot be counted: the answer cache at {tmp_path} cannot be opened"
    )


def test_an_uncapped_run_with_nowhere_to_count_counts_in_this_process(tmp_path: Path) -> None:
    ledger = _open(tmp_path, cap=None)
    ledger.record(SCOPE, MODEL, 1000, 0)

    assert ledger.totals()["requests"] == 1
    assert ledger.spent() == pytest.approx(0.001)


def test_the_process_that_opened_an_uncapped_run_it_could_not_store_counts_it(
    tmp_path: Path,
) -> None:
    """The host's own passes on a run with no cap: a broken cache never stops them."""
    run = _token()
    host = _open(tmp_path, cap=None, run=run)  # a directory, not a db
    passes = SpendLedger.attach(AnswerCache(tmp_path), run)

    assert passes is not None
    passes.admit(10)
    passes.check()
    passes.record(SCOPE, MODEL, 1000, 0)
    assert not host.stored
    assert host.totals()["requests"] == 1
    assert host.spent() == pytest.approx(0.001)
    assert host.stop_reason() is None
    host.close()
    assert SpendLedger.attach(AnswerCache(tmp_path), run) is None


def test_a_stop_with_nowhere_to_count_still_stops_this_process(tmp_path: Path) -> None:
    ledger = _open(tmp_path, cap=None)  # a directory, not a db
    ledger.stop("provider_spend_limit", "HTTP 402")

    assert ledger.stopped() == ("provider_spend_limit", "HTTP 402")
    assert ledger.stop_reason() == "provider_spend_limit"
    with pytest.raises(ProviderSpendLimit, match="HTTP 402"):
        ledger.check()
    with pytest.raises(ProviderSpendLimit, match="HTTP 402"):
        ledger.admit(1)


def test_with_nowhere_to_count_the_first_stop_is_kept_and_a_new_cap_lifts_only_the_budgets(
    tmp_path: Path,
) -> None:
    ledger = _open(tmp_path, cap=None)  # a directory, not a db
    ledger.stop("tuning_budget", "the loop's share is spent")
    ledger.stop("provider_spend_limit", "later")
    assert ledger.stopped() == ("tuning_budget", "the loop's share is spent")

    ledger.set_cap(1.0)
    assert ledger.stopped() is None

    ledger.stop("provider_spend_limit", "HTTP 402")
    ledger.set_cap(2.0)
    assert ledger.stopped() == ("provider_spend_limit", "HTTP 402")


def test_a_run_the_kernel_cannot_read_refuses_every_call(tmp_path: Path) -> None:
    """It may carry a cap: a kernel that cannot count must not spend."""
    ledger = SpendLedger.attach(AnswerCache(tmp_path), _token())

    assert ledger is not None
    with pytest.raises(TuningBudgetSpent, match=r"cannot be counted: .* cannot be opened"):
        ledger.check()
    with pytest.raises(TuningBudgetSpent, match="cannot be opened"):
        ledger.admit(1)
    assert ledger.stop_reason() == "tuning_budget"


def test_a_run_the_kernel_cannot_read_on_an_open_db_refuses_every_call(tmp_path: Path) -> None:
    """A read that fails for any reason but a missing table may hide a cap."""
    path = tmp_path / "answers.db"
    host = _open(path, cap=5.0)
    cache = AnswerCache(path)
    cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    locker = sqlite3.connect(path)
    locker.execute("BEGIN EXCLUSIVE")
    try:
        kernel = SpendLedger.attach(cache, host.run)
    finally:
        locker.rollback()
        locker.close()

    assert kernel is not None
    with pytest.raises(
        TuningBudgetSpent, match=r"cannot be counted: .* cannot be read \(database is locked\)"
    ):
        kernel.check()
    with pytest.raises(TuningBudgetSpent, match="cannot be read"):
        kernel.admit(1)
    assert kernel.stop_reason() == "tuning_budget"


def test_a_capped_run_the_kernel_cannot_write_to_refuses_every_call(tmp_path: Path) -> None:
    """Its spend would stay in a process that ends with the session."""
    path = tmp_path / "answers.db"
    capped, uncapped = _token(), _token()
    _open(path, cap=5.0, run=capped)
    _open(path, cap=None, run=uncapped)
    path.chmod(0o444)
    try:
        kernel = SpendLedger.attach(AnswerCache(path), capped)
        free = SpendLedger.attach(AnswerCache(path), uncapped)
    finally:
        path.chmod(0o644)

    assert kernel is not None
    assert free is not None
    with pytest.raises(TuningBudgetSpent, match="cannot be written"):
        kernel.check()
    free.check()


def test_a_db_without_the_spend_tables_holds_no_run(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    made = sqlite3.connect(path)
    made.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, value TEXT)")
    made.commit()
    made.close()
    path.chmod(0o444)
    try:
        cache = AnswerCache(path)
        assert SpendLedger.attach(cache, _token()) is None
        with pytest.raises(TuningBudgetSpent, match="cannot be written"):
            _open(path, cap=1.0)
    finally:
        path.chmod(0o644)


def test_a_reply_the_db_will_not_take_still_counts_here(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A cap that loses spend lets a run past it. The failed write is rolled back, so it
    holds no lock that would stall the other process's reads."""
    path = tmp_path / "answers.db"
    ledger = _open(path, cap=5.0)
    ledger.record(SCOPE, MODEL, 1000, 0)
    ledger._cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    writer = sqlite3.connect(path)
    writer.execute("BEGIN IMMEDIATE")

    with caplog.at_level(logging.WARNING, logger="iterate.core.spend"):
        ledger.record(SCOPE, MODEL, 2000, 0)
        ledger.record(SCOPE, MODEL, 3000, 0)

    assert ledger._cache._conn.in_transaction is False  # type: ignore[union-attr]
    assert ledger.spent() == pytest.approx(0.006)
    assert ledger.totals()["requests"] == 3
    warned = [r for r in caplog.records if "counting the tuning spend in this process" in r.message]
    assert len(warned) == 1
    writer.rollback()
    other = sqlite3.connect(path, timeout=0.2)
    other.execute("BEGIN IMMEDIATE")
    other.rollback()


def test_a_reply_kept_here_is_written_with_the_next_write_the_db_takes(tmp_path: Path) -> None:
    """The other process reads only the db: the host must see a kernel's calls."""
    path = tmp_path / "answers.db"
    ledger = _open(path, cap=5.0)
    writer = _held(path, ledger)
    ledger.record(SCOPE, MODEL, 2000, 0)
    writer.rollback()
    ledger.record(SCOPE, MODEL, 3000, 0)
    _TALLIES.clear()

    other = SpendLedger.attach(AnswerCache(path), ledger.run)

    assert other is not None
    assert other.totals()["requests"] == 2
    assert other.spent() == pytest.approx(0.005)


def test_a_flush_writes_what_was_kept_and_counts_it_once(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    ledger = _open(path, cap=5.0)
    writer = _held(path, ledger)
    ledger.record(SCOPE, MODEL, 2000, 0)
    ledger.flush()
    writer.rollback()
    ledger.flush()
    ledger.flush()

    assert ledger.spent() == pytest.approx(0.002)
    _TALLIES.clear()
    other = SpendLedger.attach(AnswerCache(path), ledger.run)
    assert other is not None
    assert other.totals()["requests"] == 1
    assert other.spent() == pytest.approx(0.002)


def test_closing_writes_what_was_kept(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    ledger = _open(path, cap=5.0, run=run)
    writer = _held(path, ledger)
    ledger.record(SCOPE, MODEL, 2000, 0)
    writer.rollback()

    ledger.close()

    found = sqlite3.connect(path).execute(
        "SELECT requests, usd FROM tuning_spend WHERE run = ?", (run,)
    )
    assert found.fetchall() == [(1, pytest.approx(0.002))]


def test_a_read_that_fails_counts_the_last_read_and_what_was_written_since(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    ledger = _open(path, cap=0.0055)
    for _ in range(2):
        ledger.record(SCOPE, MODEL, 1000, 0)
    assert ledger.spent() == pytest.approx(0.002)
    for _ in range(3):
        ledger.record(SCOPE, MODEL, 1000, 0)
    ledger._cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    locker = sqlite3.connect(path)
    locker.execute("BEGIN EXCLUSIVE")
    try:
        assert ledger.spent() == pytest.approx(0.005)
        with pytest.raises(TuningBudgetSpent):
            ledger.check(worst_call_usd=0.001)
    finally:
        locker.rollback()


def test_a_stop_the_db_will_not_take_still_stops_this_process(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A kernel's later asks, after the db refused its stop: every ledger the process
    holds for the run keeps it."""
    path, run = tmp_path / "answers.db", _token()
    _open(path, cap=5.0, run=run)
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    writer = _held(path, kernel)
    with caplog.at_level(logging.WARNING, logger="iterate.core.spend"):
        kernel.stop("provider_spend_limit", "HTTP 402")
    # Rolled back: a failed write left open would stall the host's reads.
    assert kernel._cache._conn.in_transaction is False  # type: ignore[union-attr]
    writer.rollback()

    assert _row(path, run, "stopped_code") == (None,)
    assert any("stop was not saved" in r.message for r in caplog.records)
    later = SpendLedger.attach(AnswerCache(path), run)
    assert later is not None
    for ledger in (kernel, later):
        assert ledger.stop_reason() == "provider_spend_limit"
        with pytest.raises(ProviderSpendLimit, match="HTTP 402"):
            ledger.check()


def test_pass_admission_weighs_the_pass_at_the_runs_estimate(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db", cap=0.10, call_usd=0.001)

    ledger.admit(100)
    with pytest.raises(PassTooBig) as raised:
        ledger.admit(101)

    assert str(raised.value) == (
        "the tuning budget of $0.10 cannot pay for this pass: "
        "101 calls at about $0.001 each; $0.10 is left"
    )
    assert raised.value.fits == 100
    assert ledger.stopped() is None


def test_pass_admission_weighs_the_calls_that_must_follow_the_pass(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db", cap=0.10, call_usd=0.001)

    ledger.admit(60, after=40)
    with pytest.raises(PassTooBig) as raised:
        ledger.admit(60, after=41)

    assert str(raised.value) == (
        "the tuning budget of $0.10 cannot pay for this pass: "
        "60 calls and 41 more after it at about $0.001 each; $0.10 is left"
    )
    assert raised.value.fits == 59


def test_pass_admission_uses_the_measured_average_once_calls_are_counted(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db", cap=0.05, call_usd=0.00001)
    for _ in range(4):
        ledger.record(SCOPE, MODEL, 5000, 0)

    assert ledger.average_call_usd() == pytest.approx(0.005)
    with pytest.raises(TuningBudgetSpent, match=r"7 calls at about \$0\.005 each; \$0\.03 is left"):
        ledger.admit(7)
    ledger.admit(5)


def test_a_pass_with_nothing_to_ask_is_never_refused(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db", cap=0.001, call_usd=1.0)
    ledger.stop("tuning_budget", "spent")

    ledger.admit(0)


def test_the_call_that_would_pass_the_cap_is_refused_and_stops_the_run(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    ledger = _open(path, cap=0.01, run=run)
    for _ in range(9):
        ledger.record(SCOPE, MODEL, 1000, 0)

    ledger.check(0.0009)
    with pytest.raises(TuningBudgetSpent) as raised:
        ledger.check(0.0011)

    assert type(raised.value) is TuningBudgetSpent
    assert str(raised.value) == (
        "the tuning budget of $0.01 cannot pay for another call: $0.009 spent so far"
    )
    assert ledger.stopped() == ("tuning_budget", str(raised.value))
    # Stopped for every process, whatever the next call would cost.
    other = SpendLedger.attach(AnswerCache(path), run)
    assert other is not None
    with pytest.raises(TuningBudgetSpent, match="cannot pay for another call"):
        other.check(0.0)


def test_room_is_kept_for_the_calls_in_flight(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db", cap=0.10, reserve=0.02)
    ledger.record(SCOPE, MODEL, 70_000, 0)

    ledger.check(0.009)
    with pytest.raises(TuningBudgetSpent):
        ledger.check(0.011)

    wide = _open(tmp_path / "wide.db", cap=0.10)
    wide.note_workers(8)
    wide.record(SCOPE, MODEL, 10_000, 0)  # the priciest call: $0.01, eight at once
    wide.check(0.0)
    with pytest.raises(TuningBudgetSpent):
        wide.check(0.0101)


def test_the_reserve_is_the_room_a_pass_leaves_for_the_calls_in_flight(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db", reserve=0.02)
    assert ledger.reserve() == pytest.approx(0.02)

    ledger.note_workers(8)
    ledger.record(SCOPE, MODEL, 10_000, 0)  # the priciest call: $0.01, eight at once

    assert ledger.reserve() == pytest.approx(0.08)


def test_the_room_is_kept_for_the_widest_pass_this_process_has_sent(tmp_path: Path) -> None:
    """A cell can run passes side by side, so a narrow pass after a wide one does not
    shrink the room."""
    ledger = _open(tmp_path / "answers.db", cap=0.10)
    ledger.note_workers(8)
    ledger.record(SCOPE, MODEL, 10_000, 0)  # the priciest call: $0.01
    ledger.note_workers(2)

    assert ledger.reserve() == pytest.approx(0.08)


def test_room_for_the_calls_in_flight_is_sized_from_the_pass_being_sent(tmp_path: Path) -> None:
    """A new session has seen no reply: beside each call the room is the pass's own
    dearest call where that is dearer than the room the run keeps."""
    path = tmp_path / "answers.db"
    run = _token()
    _open(path, cap=1.0, reserve=0.004, call_usd=0.0002, run=run)
    _spent_elsewhere(path, run, requests=4000, usd=0.95)
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    kernel.note_workers(8)

    kernel.admit(40, pass_worst=0.0005)
    kernel.check(0.0005, pass_worst=0.0005)
    with pytest.raises(PassTooBig) as raised:
        kernel.admit(40, pass_worst=0.01)

    assert str(raised.value) == (
        "the tuning budget of $1 cannot pay for this pass: 40 calls at about $0.000237 each, "
        "with room for 7 more in flight at up to $0.01 each; $0.05 is left"
    )
    assert raised.value.fits == 0
    assert kernel.stopped() is None
    with pytest.raises(TuningBudgetSpent, match="cannot pay for another call"):
        kernel.check(0.01, pass_worst=0.01)


def test_the_stop_the_run_holds_is_read_without_predicting_one(tmp_path: Path) -> None:
    """What the loop reads at a failed baseline: a stop, never a forecast of one."""
    ledger = _open(tmp_path / "answers.db", cap=0.10, call_usd=0.001)
    ledger.set_pass_size(1_000)

    assert ledger.stopped_code() is None
    assert ledger.stopped() is None
    ledger.stop("provider_spend_limit", "HTTP 402")
    assert ledger.stopped_code() == "provider_spend_limit"


def test_the_first_stop_is_the_one_kept(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    ledger = _open(path, cap=5.0)
    ledger.stop("provider_spend_limit", "the provider says so")
    ledger.stop("tuning_budget", "later")

    assert ledger.stopped() == ("provider_spend_limit", "the provider says so")
    with pytest.raises(ProviderSpendLimit, match="the provider says so"):
        ledger.check()


def test_the_loop_is_told_to_stop_when_another_experiment_cannot_be_paid(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "answers.db", cap=0.10, call_usd=0.001)
    ledger.set_pass_size(100)

    assert ledger.stop_reason() is None
    for _ in range(10):
        ledger.record(SCOPE, MODEL, 1000, 0)
    assert ledger.stop_reason() == "tuning_budget"
    assert ledger.stopped() == (
        "tuning_budget",
        "the tuning budget of $0.10 cannot pay for another experiment of about 100 calls at "
        "about $0.001 each: $0.01 spent so far",
    )


# ─── every message names the budget the user typed ────────────────────────────


def test_the_row_keeps_the_typed_budget_apart_from_the_loops_cap(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    capped, uncapped = _token(), _token()
    _open(path, cap=4.81, budget=5.0, run=capped)
    _open(path, run=uncapped)

    assert _row(path, capped, "budget_usd", "cap_usd") == (5.0, 4.81)
    assert _row(path, uncapped, "budget_usd", "cap_usd") == (None, None)
    kernel = SpendLedger.attach(AnswerCache(path), capped)
    assert kernel is not None
    assert (kernel.budget(), kernel.cap()) == (5.0, 4.81)


@pytest.mark.parametrize("side", ["host", "kernel"])
def test_a_refused_pass_names_the_typed_budget_and_what_is_held_for_the_rescore(
    tmp_path: Path, side: str
) -> None:
    """$5 typed, $0.19 of it held for the re-score: the loop's $4.81 is never named."""
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=4.81, budget=5.0, reserve=4.75, call_usd=0.0012, run=run)
    ledger = host if side == "host" else SpendLedger.attach(AnswerCache(path), run)
    assert ledger is not None

    with pytest.raises(TuningBudgetSpent) as raised:
        ledger.admit(120)

    assert str(raised.value) == (
        "the tuning budget of $5 cannot pay for this pass: 120 calls at about $0.0012 each; "
        "$0.06 is left, and $0.19 more is held for the winner's re-score"
    )


def test_a_refused_call_names_the_typed_budget_and_the_rescore_names_nothing_held(
    tmp_path: Path,
) -> None:
    ledger = _open(tmp_path / "answers.db", cap=4.81, budget=5.0, reserve=4.75)
    for _ in range(10):
        ledger.record(SCOPE, MODEL, 1200, 0)

    with pytest.raises(TuningBudgetSpent) as raised:
        ledger.check(0.1)

    assert str(raised.value) == (
        "the tuning budget of $5 cannot pay for another call: $0.012 spent so far, and $0.19 "
        "more is held for the winner's re-score"
    )
    # The re-score runs under the whole budget: nothing is held back any more.
    ledger.set_cap(5.0)
    with pytest.raises(TuningBudgetSpent) as again:
        ledger.check(0.3)

    assert str(again.value) == (
        "the tuning budget of $5 cannot pay for another call: $0.012 spent so far"
    )


def test_the_loops_stop_names_the_typed_budget_and_what_is_held_for_the_rescore(
    tmp_path: Path,
) -> None:
    ledger = _open(tmp_path / "answers.db", cap=4.81, budget=5.0, reserve=4.1, call_usd=0.0012)
    ledger.set_pass_size(620)
    for _ in range(10):
        ledger.record(SCOPE, MODEL, 1200, 0)

    assert ledger.stop_reason() == "tuning_budget"
    assert ledger.stopped() == (
        "tuning_budget",
        "the tuning budget of $5 cannot pay for another experiment of about 620 calls at about "
        "$0.0012 each: $0.012 spent so far, and $0.19 more is held for the winner's re-score",
    )


def test_the_loop_is_told_of_a_stop_any_process_made(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, run=run)
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    assert host.stop_reason() is None

    kernel.stop("provider_spend_limit", "HTTP 402")

    assert host.stop_reason() == "provider_spend_limit"


def test_a_new_cap_lifts_the_budgets_stop_and_keeps_the_providers(tmp_path: Path) -> None:
    """The winner's re-score runs under the whole budget after the loop's share ran out."""
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=0.01, run=run)
    for _ in range(10):
        host.record(SCOPE, MODEL, 1000, 0)
    with pytest.raises(TuningBudgetSpent):
        host.check(0.001)

    host.set_cap(0.05)

    assert host.stopped() is None
    rescore = SpendLedger.attach(AnswerCache(path), run)
    assert rescore is not None
    assert rescore.cap() == 0.05
    rescore.check(0.001)
    host.stop("provider_spend_limit", "HTTP 402")
    host.set_cap(1.0)
    assert host.stopped() == ("provider_spend_limit", "HTTP 402")
    # Where the kernel reads it.
    assert _row(path, run, "stopped_code", "stopped_why") == ("provider_spend_limit", "HTTP 402")


def test_a_budget_stop_is_a_pass_not_scored() -> None:
    """The host scores a NoReplyError as `not scored`, and a session's ask stops on it."""
    assert issubclass(TuningBudgetSpent, NoReplyError)
    assert issubclass(ProviderSpendLimit, TuningBudgetSpent)
    assert issubclass(PassTooBig, TuningBudgetSpent)
    assert PassTooBig.code == "tuning_budget"
    assert (TuningBudgetSpent.code, ProviderSpendLimit.code) == (
        "tuning_budget",
        "provider_spend_limit",
    )


# ─── one read of a run, under its lock ───────────────────────────────────────


def test_a_check_never_weighs_a_replys_room_before_its_dollars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reply on its way to the db: a check in another thread sees neither its dollars
    nor the room it raises, never that room against the spend before it."""
    ledger = _open(tmp_path / "answers.db", cap=1.0)
    ledger.note_workers(4)
    landing, landed = threading.Event(), threading.Event()
    save = ledger._save

    def slow(*args: Any, **kwargs: Any) -> None:
        landing.set()
        landed.wait(5)
        save(*args, **kwargs)

    monkeypatch.setattr(ledger, "_save", slow)
    reply = threading.Thread(target=ledger.record, args=(SCOPE, MODEL, 300_000, 0))  # $0.30
    reply.start()
    assert landing.wait(5)
    try:
        ledger.check(0.0)
    finally:
        landed.set()
        reply.join(5)

    # Four in flight at up to $0.30 each no longer fit beside the $0.30 spent.
    with pytest.raises(TuningBudgetSpent, match=r"\$0\.30 spent so far"):
        ledger.check(0.0)


def test_a_reply_lands_after_a_read_of_the_run_not_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _open(tmp_path / "answers.db", cap=1.0)
    ledger.note_workers(4)
    cache = ledger._cache
    read = cache.read
    replies: list[threading.Thread] = []

    def mid_read(statement: str, params: Any) -> list[Any]:
        if not replies:
            reply = threading.Thread(target=ledger.record, args=(SCOPE, MODEL, 300_000, 0))
            replies.append(reply)
            reply.start()
            reply.join(0.2)
            assert reply.is_alive(), "the reply landed inside the read"
        return read(statement, params)

    monkeypatch.setattr(cache, "read", mid_read)
    ledger.check(0.0)
    replies[0].join(5)

    with pytest.raises(TuningBudgetSpent, match=r"\$0\.30 spent so far"):
        ledger.check(0.0)


def test_the_ledger_and_ask_reach_each_other_through_public_names_only() -> None:
    """The ledger uses the answer cache's public names and ask() the ledger's, so each
    module's private names change with it alone."""
    import ast
    import inspect

    from iterate.core import prompt_runtime, spend

    def reached(module: Any, owners: set[str]) -> list[str]:
        found = []
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if not isinstance(node, ast.Attribute):
                continue
            if not node.attr.startswith("_") or node.attr.startswith("__"):
                continue
            owner = node.value
            name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", "")
            if name in owners:
                found.append(f"{name}.{node.attr}")
        return found

    assert reached(spend, {"cache", "_cache"}) == []
    assert reached(prompt_runtime, {"ledger"}) == []


# ─── two processes on one db ──────────────────────────────────────────────────

_CALL_USD = 0.001
_THREADS = 4


def _spend_until_stopped(path: str, run: str, done: Any) -> None:
    """A kernel stand-in: four threads call until the run refuses them."""
    ledger = SpendLedger.attach(AnswerCache(path), run)
    assert ledger is not None
    counted = 0
    refused = 0
    lock = threading.Lock()

    def calls() -> None:
        nonlocal counted, refused
        while True:
            try:
                ledger.check(_CALL_USD)
            except TuningBudgetSpent:
                with lock:
                    refused += 1
                return
            time.sleep(0.001)
            ledger.record(SCOPE, MODEL, 1000, 0)
            with lock:
                counted += 1

    workers = [threading.Thread(target=calls) for _ in range(_THREADS)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    done.put((counted, refused))


def test_two_processes_lose_nothing_and_hold_under_the_cap(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    cap = 0.20
    reserve = 2 * _THREADS * _CALL_USD
    host = _open(path, cap=cap, reserve=reserve, call_usd=_CALL_USD, run=run)
    for _ in range(10):
        host.record(SCOPE, MODEL, 1000, 0)

    context = multiprocessing.get_context("spawn")
    done = context.Queue()
    kernels = [
        context.Process(target=_spend_until_stopped, args=(str(path), run, done)) for _ in range(2)
    ]
    for kernel in kernels:
        kernel.start()
    results = [done.get(timeout=120) for _ in kernels]
    for kernel in kernels:
        kernel.join(timeout=30)

    assert [kernel.exitcode for kernel in kernels] == [0, 0]
    assert all(refused == _THREADS for _, refused in results)
    counted = sum(n for n, _ in results)
    totals = host.totals()
    assert totals["requests"] == 10 + counted
    spent = host.spent()
    assert spent <= cap + reserve
    assert spent > cap - reserve - _CALL_USD
    assert host.stop_reason() == "tuning_budget"


def test_a_raised_budget_keeps_the_rescores_share_held_and_lifts_the_budgets_stop(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=0.008, budget=0.01, run=run)
    for _ in range(8):
        host.record(SCOPE, MODEL, 1000, 0)
    with pytest.raises(TuningBudgetSpent):
        host.check(0.001)

    host.raise_budget(0.03)

    assert host.stopped() is None
    assert host.budget() == 0.03
    assert host.cap() == pytest.approx(0.028)
    assert _row(path, run, "budget_usd", "cap_usd", "stopped_code") == (
        0.03,
        pytest.approx(0.028),
        None,
    )
    host.check(0.001)


def test_a_raised_budget_keeps_a_providers_stop(tmp_path: Path) -> None:
    host = _open(tmp_path / "answers.db", cap=0.01)
    host.stop(ProviderSpendLimit.code, "HTTP 402")

    host.raise_budget(1.0)

    assert host.stopped() == (ProviderSpendLimit.code, "HTTP 402")
    with pytest.raises(ProviderSpendLimit):
        host.check(0.001)


def test_a_kernel_takes_a_budget_raised_while_its_session_runs(tmp_path: Path) -> None:
    """The kernel attached under the old cap; the raise holds at its next call."""
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=0.01, run=run)
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    for _ in range(10):
        kernel.record(SCOPE, MODEL, 1000, 0)

    host.raise_budget(0.05)
    kernel.check(0.001)

    assert kernel.cap() == pytest.approx(0.05)
    assert kernel.budget() == 0.05
    for _ in range(39):
        kernel.record(SCOPE, MODEL, 1000, 0)
    with pytest.raises(TuningBudgetSpent, match=r"tuning budget of \$0\.05 cannot pay"):
        kernel.check(0.002)


def test_the_host_keeps_its_own_cap_when_the_row_was_never_written(tmp_path: Path) -> None:
    """Only a kernel follows the row: the host is the one that writes it."""
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=0.01, run=run)
    written = sqlite3.connect(path)
    written.execute("UPDATE tuning_runs SET cap_usd = 99 WHERE run = ?", (run,))
    written.commit()
    written.close()

    host.check(0.001)

    assert host.cap() == 0.01


def test_a_raise_the_db_would_not_take_is_undone_with_its_stop(tmp_path: Path) -> None:
    """A kernel reads the cap from the db, so a raise the db refused must not stand in the
    host either."""
    path = tmp_path / "answers.db"
    run = _token()
    host = _open(path, cap=0.008, budget=0.01, run=run)
    for _ in range(8):
        host.record(SCOPE, MODEL, 1000, 0)
    with pytest.raises(TuningBudgetSpent):
        host.check(0.001)
    writer = _held(path, host)
    try:
        failed = host.raise_budget(0.03)
    finally:
        writer.rollback()
        writer.close()

    assert failed is not None
    assert (host.budget(), host.cap()) == (0.01, pytest.approx(0.008))
    assert host.stopped() is not None
    assert host.stopped()[0] == TuningBudgetSpent.code  # type: ignore[index]


# ─── the run's cap out and input factor (v0.7 Day 8) ─────────────────────

# tuning_runs as Day 7 made it, before max_tokens and in_factor.
_DAY_7_RUNS_TABLE = (
    "CREATE TABLE tuning_runs ("
    "run TEXT PRIMARY KEY, provider TEXT, model TEXT, "
    "usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, "
    "budget_usd REAL, cap_usd REAL, reserve_usd REAL NOT NULL DEFAULT 0, call_usd REAL, "
    "host_pid INTEGER, opened_at REAL, closed_at REAL, "
    "stopped_code TEXT, stopped_why TEXT)"
)


def _tool() -> Any:
    from iterate.core.prompt_runtime import answer_tool

    return answer_tool(["toxic", "not toxic"])


def _worst(text_chars: int, out: int, in_factor: float = 1.0) -> float:
    from iterate.core import tuning

    tokens_in = tuning.call_tokens_in(text_chars, _tool(), in_factor=in_factor)
    return tuning.per_call_usd(tokens_in, out, 1.0, 5.0)


def _open_sized(path: Path, run: str, *, cap: float | None, max_tokens: int | None) -> SpendLedger:
    return SpendLedger.open(
        AnswerCache(path),
        run,
        provider="anthropic",
        model=MODEL,
        usd_per_1m_in=1.0,
        usd_per_1m_out=5.0,
        prices_read_on="2026-09-30",
        budget_usd=cap,
        cap_usd=cap,
        reserve_usd=0.0,
        call_usd=None,
        max_tokens=max_tokens,
    )


def _day_7_db(path: Path, run: str, model: str = MODEL) -> None:
    """An answer cache as Day 7 left it, with ``run`` open on it."""
    made = sqlite3.connect(path)
    made.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, value TEXT)")
    made.execute("INSERT INTO answers VALUES ('k', 'toxic')")
    made.execute(_DAY_7_RUNS_TABLE)
    made.execute(
        "INSERT INTO tuning_runs (run, provider, model, usd_per_1m_in, usd_per_1m_out, "
        "cap_usd, call_usd, opened_at) VALUES (?, 'anthropic', ?, 1.0, 5.0, 5.0, 0.001, 0)",
        (run, model),
    )
    made.commit()
    made.close()


def _day_7_worst(text_chars: int, out: int, model: str) -> float:
    """A call at its worst as Day 7 sized it: Claude's denser tokenizers and the tool
    prompt Anthropic adds, at no measured factor."""
    from iterate.core import tuning
    from iterate.llm.claude_models import rules_for

    text = tuning.call_tokens_in(text_chars, _tool()) - tuning.TEMPLATE_TOKENS
    denser = (
        1.3 if model.startswith(("claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5")) else 1.0
    )
    tokens_in = text * denser + tuning.TEMPLATE_TOKENS + rules_for(model).tool_prompt_tokens
    return tuning.per_call_usd(tokens_in, out, 1.0, 5.0)


def test_a_db_from_day_7_opens_and_gains_the_run_columns_when_a_run_opens(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    earlier = _token()
    _day_7_db(path, earlier)

    assert AnswerCache(path).get("k") == "toxic"
    run = _token()
    host = _open_sized(path, run, cap=5.0, max_tokens=128)

    assert host.stored
    assert _row(path, run, "max_tokens", "in_factor") == (128, None)
    assert _row(path, earlier, "max_tokens", "in_factor", "cap_usd") == (None, None, 5.0)
    # A run Day 7 left open is read at Day 7's sizes: the call's own cap, and the tool
    # prompt no probe measured.
    day_7 = SpendLedger.attach(AnswerCache(path), earlier)
    assert day_7 is not None
    assert day_7.worst_call_usd(400, _tool(), MODEL, 64) == pytest.approx(
        _day_7_worst(400, 64, MODEL)
    )
    assert _day_7_worst(400, 64, MODEL) > _worst(400, 64)
    # The next run on the db finds the columns there.
    assert _open_sized(path, _token(), cap=None, max_tokens=64).stored


@pytest.mark.parametrize("model", [MODEL, "claude-sonnet-5"])
def test_a_kernel_attaches_to_a_run_day_7_opened_on_a_db_no_day_8_run_has_opened(
    tmp_path: Path, model: str
) -> None:
    """iterate upgraded while a Day 7 run works: its next kernel reads the run, adding the
    columns, and sizes a call as Day 7 did."""
    path = tmp_path / "answers.db"
    earlier = _token()
    _day_7_db(path, earlier, model)

    kernel = SpendLedger.attach(AnswerCache(path), earlier)

    assert kernel is not None
    kernel.check(kernel.worst_call_usd(400, _tool(), model, 64))
    assert kernel.cap() == pytest.approx(5.0)
    assert kernel.worst_call_usd(400, _tool(), model, 64) == pytest.approx(
        _day_7_worst(400, 64, model)
    )
    assert _row(path, earlier, "max_tokens", "in_factor") == (None, None)


def test_a_run_opened_before_its_probe_is_capped_at_the_whole_budget_until_planned(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    run = _token()
    host = _open_sized(path, run, cap=5.0, max_tokens=64)

    assert _row(path, run, "budget_usd", "cap_usd", "reserve_usd", "call_usd") == (
        5.0,
        5.0,
        0.0,
        None,
    )
    host.record(SCOPE, MODEL, 1000, 10)
    host.plan(cap=4.9, reserve=0.02, call_usd=0.003, pass_calls=584, in_factor=2.5)

    assert _row(path, run, "cap_usd", "reserve_usd", "call_usd", "in_factor", "max_tokens") == (
        4.9,
        0.02,
        0.003,
        2.5,
        64,
    )
    assert (host.cap(), host.budget(), host._pass_calls) == (4.9, 5.0, 584)
    # The probe's reply is counted once, and is the average from here on.
    assert host.totals()["requests"] == 1
    assert host.average_call_usd() == pytest.approx(0.00105)
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    assert (kernel.cap(), kernel.reserve()) == (4.9, 0.02)


@pytest.mark.parametrize("cap", [64, 128])
def test_a_calls_worst_case_is_sized_alike_in_the_host_and_its_kernel(
    tmp_path: Path, cap: int
) -> None:
    """At the probe's input factor, and the larger of the call's cap and the run's: a
    kernel reads both from the run's row."""
    path = tmp_path / "answers.db"
    run = _token()
    host = _open_sized(path, run, cap=5.0, max_tokens=128)
    host.plan(cap=4.9, reserve=0.0, call_usd=None, pass_calls=1, in_factor=3.0)
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None

    expected = _worst(400, 128, in_factor=3.0)
    assert host.worst_call_usd(400, _tool(), MODEL, cap) == pytest.approx(expected)
    assert kernel.worst_call_usd(400, _tool(), MODEL, cap) == pytest.approx(expected)
    assert kernel.worst_call_usd(400, _tool(), MODEL, 512) == pytest.approx(
        _worst(400, 512, in_factor=3.0)
    )


def test_a_plan_a_capped_run_cannot_write_refuses_the_run(tmp_path: Path) -> None:
    """A kernel reads the cap from the db: one the db would not take is no cap at all."""
    path = tmp_path / "answers.db"
    capped = _open_sized(path, _token(), cap=5.0, max_tokens=64)
    free = _open_sized(path, _token(), cap=None, max_tokens=64)
    writer = _held(path, capped)
    free._cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    try:
        with pytest.raises(TuningBudgetSpent, match="the tuning budget cannot be counted"):
            capped.plan(cap=4.9, reserve=0.0, call_usd=0.001, pass_calls=10, in_factor=1.2)
        free.plan(cap=None, reserve=0.0, call_usd=None, pass_calls=10, in_factor=1.2)
    finally:
        writer.rollback()
        writer.close()

    assert free._pass_calls == 10


def test_the_plan_of_a_run_the_db_would_not_take_reaches_the_passes_it_attaches(
    tmp_path: Path,
) -> None:
    run = _token()
    host = _open_sized(tmp_path, run, cap=None, max_tokens=128)  # a directory, not a db
    host.plan(cap=None, reserve=0.01, call_usd=0.002, pass_calls=5, in_factor=2.0)
    passes = SpendLedger.attach(AnswerCache(tmp_path), run)

    assert passes is not None
    assert passes.worst_call_usd(400, _tool(), MODEL, 64) == pytest.approx(
        _worst(400, 128, in_factor=2.0)
    )
    assert passes.average_call_usd() == pytest.approx(0.002)
