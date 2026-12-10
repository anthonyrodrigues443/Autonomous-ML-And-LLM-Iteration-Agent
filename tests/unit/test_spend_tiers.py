"""The ledger's thinking column, each price tier's rate and cache writes: the tokens a
model spent thinking kept beside its calls, a reply counted at the tier it says served
it, and a prompt-cache write at its page's write price, never lower."""

from __future__ import annotations

import sqlite3
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core.prompt_runtime import AnswerCache
from iterate.core.spend import WRITE_RATE_UNKNOWN, PriceRow, SpendLedger

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

OPENAI = "openai|api.openai.com/v1"
LUNA = PriceRow(
    OPENAI,
    "gpt-6-luna",
    "openai",
    0.10,
    0.50,
    "2026-12-10",
    fast_rate=2.0,
    usd_per_1m_cache_write=0.125,
)
FIVE_FIVE = PriceRow(OPENAI, "gpt-5.5", "openai", 5.0, 30.0, "2026-12-10", fast_rate=2.5)
NANO = PriceRow(OPENAI, "gpt-5.4-nano", "openai", 0.20, 1.25, "2026-12-10")


def _open(path: Path, *rows: PriceRow, run: str | None = None) -> SpendLedger:
    return SpendLedger.open(
        AnswerCache(path),
        run or uuid.uuid4().hex,
        provider="",
        model="",
        usd_per_1m_in=None,
        usd_per_1m_out=None,
        prices_read_on=None,
        budget_usd=5.0,
        cap_usd=5.0,
        reserve_usd=0.0,
        call_usd=None,
        prices=list(rows),
    )


def _usd(ledger: SpendLedger, model: str) -> float:
    (row,) = [r for r in ledger.totals()["by_model"] if r["model"] == model]
    return float(row["usd"])


# ─── the thinking column ─────────────────────────────────────────────────────

# The three spend tables as Day 9 left them: no thinking column, no tier columns.
_DAY_9_TABLES = (
    "CREATE TABLE tuning_runs (run TEXT PRIMARY KEY, provider TEXT, model TEXT, "
    "usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, budget_usd REAL, "
    "cap_usd REAL, reserve_usd REAL NOT NULL DEFAULT 0, call_usd REAL, host_pid INTEGER, "
    "opened_at REAL, closed_at REAL, stopped_code TEXT, stopped_why TEXT, "
    "max_tokens INTEGER, in_factor REAL, scope TEXT)",
    "CREATE TABLE tuning_spend (run TEXT NOT NULL, scope TEXT NOT NULL, model TEXT NOT NULL, "
    "requests INTEGER NOT NULL, prompt_tokens INTEGER NOT NULL, "
    "completion_tokens INTEGER NOT NULL, usd REAL, PRIMARY KEY (run, scope, model)) "
    "WITHOUT ROWID",
    "CREATE TABLE tuning_prices (run TEXT NOT NULL, scope TEXT NOT NULL, model TEXT NOT NULL, "
    "provider TEXT, usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, "
    "free INTEGER NOT NULL DEFAULT 0, max_tokens INTEGER, in_factor REAL, "
    "PRIMARY KEY (run, scope, model)) WITHOUT ROWID",
)


def _day_9_db(path: Path, run: str) -> None:
    made = sqlite3.connect(path)
    for statement in _DAY_9_TABLES:
        made.execute(statement)
    made.execute(
        "INSERT INTO tuning_runs (run, provider, model, usd_per_1m_in, usd_per_1m_out, "
        "cap_usd, opened_at) VALUES (?, 'openai', 'gpt-4.1-mini', 0.4, 1.6, 5.0, 0)",
        (run,),
    )
    made.execute(
        "INSERT INTO tuning_spend VALUES (?, 'earlier', 'gpt-4.1-mini', 3, 300, 30, 0.00017)",
        (run,),
    )
    made.commit()
    made.close()


def _columns(path: Path, table: str) -> set[str]:
    with sqlite3.connect(path) as db:
        return {str(row[1]) for row in db.execute(f"PRAGMA table_info({table})")}


def test_an_older_db_gains_the_thinking_column_on_open_and_keeps_its_spend(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    earlier = uuid.uuid4().hex
    _day_9_db(path, earlier)
    ledger = _open(path, LUNA)
    assert "thinking_tokens" in _columns(path, "tuning_spend")
    assert {"fast_rate", "usd_per_1m_cache_write"} <= _columns(path, "tuning_prices")
    assert {"fast_rate", "usd_per_1m_cache_write"} <= _columns(path, "tuning_runs")
    ledger.record(OPENAI, "gpt-6-luna", 100, 50, thinking_tokens=30)
    ledger.flush()
    with sqlite3.connect(path) as db:
        before = db.execute(
            "SELECT requests, thinking_tokens FROM tuning_spend WHERE run = ?", (earlier,)
        ).fetchone()
    assert before == (3, 0)
    assert ledger.thinking_tokens(OPENAI, "gpt-6-luna") == 30


def test_a_kernel_attaching_to_an_older_db_gains_the_columns_too(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    earlier = uuid.uuid4().hex
    _day_9_db(path, earlier)
    attached = SpendLedger.attach(AnswerCache(path), earlier)
    assert attached is not None
    attached.record("earlier", "gpt-4.1-mini", 100, 10, thinking_tokens=0)
    attached.flush()
    assert "thinking_tokens" in _columns(path, "tuning_spend")
    assert attached.totals()["requests"] == 4


def test_thinking_tokens_add_up_across_replies_and_leave_the_dollars_alone(
    tmp_path: Path,
) -> None:
    ledger = _open(tmp_path / "a.db", LUNA)
    ledger.record(OPENAI, "gpt-6-luna", 100, 200, thinking_tokens=150)
    ledger.record(OPENAI, "gpt-6-luna", 100, 50)
    ledger.flush()
    assert ledger.thinking_tokens(OPENAI, "gpt-6-luna") == 150
    assert ledger.thinking_tokens() == 150
    # Thinking is billed as output, inside the completion tokens.
    assert _usd(ledger, "gpt-6-luna") == pytest.approx((200 * 0.10 + 250 * 0.50) / 1e6)


# ─── cache writes ────────────────────────────────────────────────────────────


def test_cache_writes_are_priced_at_the_pages_write_price(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", LUNA)
    ledger.record(OPENAI, "gpt-6-luna", 2000, 10, cache_write_tokens=1500)
    expected = (500 * 0.10 + 1500 * 0.125 + 10 * 0.50) / 1e6
    assert _usd(ledger, "gpt-6-luna") == pytest.approx(expected)


def test_a_cache_write_with_no_write_price_counts_at_two_and_a_half_times_input(
    tmp_path: Path,
) -> None:
    ledger = _open(tmp_path / "a.db", NANO)
    ledger.record(OPENAI, "gpt-5.4-nano", 1000, 0, cache_write_tokens=1000)
    assert _usd(ledger, "gpt-5.4-nano") == pytest.approx(1000 * WRITE_RATE_UNKNOWN * 0.20 / 1e6)
    # The dearest write any OpenAI row lists, so a write is never counted low.
    assert _usd(ledger, "gpt-5.4-nano") == pytest.approx(1000 * 2.5 * 0.20 / 1e6)


def test_a_cache_write_is_never_counted_under_the_input_price(tmp_path: Path) -> None:
    cheap = PriceRow(OPENAI, "m", "openai", 1.0, 2.0, "2026-12-10", usd_per_1m_cache_write=0.1)
    ledger = _open(tmp_path / "a.db", cheap)
    ledger.record(OPENAI, "m", 1000, 0, cache_write_tokens=1000)
    assert _usd(ledger, "m") == pytest.approx(1000 * 1.0 / 1e6)


def test_a_model_with_a_write_price_is_called_with_its_cache_off(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", LUNA, NANO)
    assert ledger.cache_writes(OPENAI, "gpt-6-luna") is True
    assert ledger.cache_writes(OPENAI, "gpt-5.4-nano") is False
    # No live price, no row to say: the model's name decides.
    assert ledger.cache_writes(OPENAI, "unpriced") is None


# ─── the rate of each tier ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tier", "row", "rate"),
    [
        ("default", LUNA, 1.0),
        ("priority", LUNA, 2.0),
        ("fast", FIVE_FIVE, 2.5),
        ("priority", NANO, 2.5),
        ("flex", LUNA, 0.5),
        ("ultrafast", LUNA, 6.0),
        ("something-new", LUNA, 6.0),
    ],
)
def test_a_reply_is_counted_at_the_tier_it_names(
    tmp_path: Path, tier: str, row: PriceRow, rate: float
) -> None:
    ledger = _open(tmp_path / "a.db", row)
    # The client's own rate, sized without the page, is replaced by the row's.
    ledger.record(OPENAI, row.model, 1000, 100, 9.9, tier=tier)
    usd_in, usd_out = row.usd_per_1m_in or 0.0, row.usd_per_1m_out or 0.0
    assert _usd(ledger, row.model) == pytest.approx((1000 * usd_in + 100 * usd_out) / 1e6 * rate)


def test_a_reply_that_names_no_tier_keeps_the_clients_rate(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", LUNA)
    ledger.record(OPENAI, "gpt-6-luna", 1000, 0, 1.1)
    assert _usd(ledger, "gpt-6-luna") == pytest.approx(1000 * 0.10 / 1e6 * 1.1)


def test_the_chosen_rows_fast_rate_and_write_price_reach_a_kernel(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    host = _open(path, LUNA, FIVE_FIVE)
    host.choose(OPENAI, "gpt-6-luna")
    assert host.rate_for("priority") == pytest.approx(2.0)
    assert host.cache_write_usd() == pytest.approx(0.125)
    kernel = SpendLedger.attach(AnswerCache(path), host.run)
    assert kernel is not None
    assert kernel.rate_for("priority") == pytest.approx(2.0)
    assert kernel.cache_write_usd() == pytest.approx(0.125)


def test_a_pinned_runs_own_row_keeps_its_fast_rate(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    run = uuid.uuid4().hex
    SpendLedger.open(
        AnswerCache(path),
        run,
        provider="openai",
        model="gpt-5.5",
        usd_per_1m_in=5.0,
        usd_per_1m_out=30.0,
        prices_read_on="2026-12-10",
        budget_usd=1.0,
        cap_usd=1.0,
        reserve_usd=0.0,
        call_usd=None,
        fast_rate=2.5,
    )
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    kernel.record("openai|api.openai.com/v1", "gpt-5.5", 1000, 0, tier="priority")
    totals: dict[str, Any] = kernel.totals()
    assert totals["usd"] == pytest.approx(1000 * 5.0 / 1e6 * 2.5)


def test_a_model_whose_write_price_went_unread_still_has_its_cache_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A priced row with no write price is also what a tiers read that failed leaves:
    the model's name then decides, so gpt-6-luna still goes out with its cache off."""
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import make_ask
    from iterate.core.prompting import Prompt
    from iterate.llm import factory
    from iterate.schemas.llm import ChatResponse, ToolCall, Usage

    unread = PriceRow(OPENAI, "gpt-6-luna", "openai", 0.10, 0.50, "2026-12-10")
    path = tmp_path / "a.db"
    ledger = _open(path, unread)
    assert ledger.cache_writes(OPENAI, "gpt-6-luna") is False
    built: list[Any] = []
    real = factory.build_target_client

    class _Answers:
        model = "gpt-6-luna"

        def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
            return ChatResponse(
                model=self.model,
                content=None,
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})],
                usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
            )

    def spy(*args: Any, **kwargs: Any) -> Any:
        built.append(real(*args, **kwargs))
        return _Answers()

    monkeypatch.setattr(factory, "build_target_client", spy)
    make_ask(
        columns=["text"],
        labels=["toxic", "clean"],
        backend="openai",
        model="gpt-6-luna",
        api_key="sk",
        cache_path=path,
        scoped=True,
        run=ledger.run,
        settings=CallSettings(max_tokens=64, thinking="disabled").as_dict(),
    )(Prompt(system="say toxic or clean", user_template="{text}"), [{"text": "a"}])
    (client,) = built
    assert client._cache_writes is True
