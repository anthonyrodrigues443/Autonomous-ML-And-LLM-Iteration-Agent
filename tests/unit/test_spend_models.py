"""The tuning spend of a run that calls several models before it chooses one: a price row
per model, each reply counted at its own model's price, the average call, the dearest
reply and the room for the calls in flight taken per model, and `choose` moving the run's
row to the chosen model's price, which a kernel's attach reads as before."""

from __future__ import annotations

import sqlite3
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core.prompt_runtime import AnswerCache, PassTooBig, TuningBudgetSpent
from iterate.core.spend import PriceRow, SpendLedger
from iterate.schemas.llm import ToolSpec

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

CLAUDE = "anthropic|api.anthropic.com"
OPENAI = "openai|api.openai.com/v1"
LOCAL = "ollama|localhost:11434"
HAIKU = PriceRow(CLAUDE, "claude-haiku-5-5", "anthropic", 0.10, 0.50, "2026-12-10")
SONNET = PriceRow(CLAUDE, "claude-sonnet-5-5", "anthropic", 2.0, 10.0, "2026-12-10")
MINI = PriceRow(OPENAI, "gpt-4.1-mini", "openai", 0.40, 1.60, "2026-12-10")
GEMMA = PriceRow(LOCAL, "gemma4:12b", "ollama", None, None, None, free=True)
_TOOL = ToolSpec(
    name="answer",
    description="the answer",
    parameters={"type": "object", "properties": {"value": {"type": "string"}}},
)


def _open(
    path: Path, *rows: PriceRow, cap: float | None = None, run: str | None = None
) -> SpendLedger:
    return SpendLedger.open(
        AnswerCache(path),
        run or uuid.uuid4().hex,
        provider="",
        model="",
        usd_per_1m_in=None,
        usd_per_1m_out=None,
        prices_read_on=None,
        budget_usd=cap,
        cap_usd=cap,
        reserve_usd=0.0,
        call_usd=None,
        prices=list(rows),
    )


def _run_row(path: Path, run: str, *columns: str) -> tuple[Any, ...]:
    found = (
        sqlite3.connect(path)
        .execute(f"SELECT {', '.join(columns)} FROM tuning_runs WHERE run = ?", (run,))
        .fetchone()
    )
    assert found is not None
    return tuple(found)


def _usd(tokens_in: int, tokens_out: int, row: PriceRow) -> float:
    assert row.usd_per_1m_in is not None
    assert row.usd_per_1m_out is not None
    return (tokens_in * row.usd_per_1m_in + tokens_out * row.usd_per_1m_out) / 1e6


def test_each_reply_is_counted_at_its_own_models_price(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", HAIKU, SONNET, MINI)
    ledger.record(CLAUDE, HAIKU.model, 600, 30)
    ledger.record(CLAUDE, SONNET.model, 500, 60)
    ledger.record(OPENAI, MINI.model, 125, 5)
    by_model = {row["model"]: row["usd"] for row in ledger.totals()["by_model"]}
    assert by_model == {
        HAIKU.model: pytest.approx(_usd(600, 30, HAIKU)),
        SONNET.model: pytest.approx(_usd(500, 60, SONNET)),
        MINI.model: pytest.approx(_usd(125, 5, MINI)),
    }
    assert ledger.spent() == pytest.approx(sum(by_model.values()))


def test_a_free_model_counts_its_calls_and_no_dollars_beside_a_paid_one(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", GEMMA, HAIKU)
    ledger.record(LOCAL, GEMMA.model, 500, 20)
    ledger.record(CLAUDE, HAIKU.model, 600, 30)
    totals = ledger.totals()
    by_model = {row["model"]: row["usd"] for row in totals["by_model"]}
    assert by_model[GEMMA.model] is None
    # A free model chosen after a paid probe does not hide the paid dollars.
    assert totals["usd"] == pytest.approx(_usd(600, 30, HAIKU))


def test_a_spent_tuning_budget_never_refuses_a_free_call(tmp_path: Path) -> None:
    """A free model's call costs nothing, so the money running out does not refuse it,
    at the call or at the pass; a paid model's is refused."""
    ledger = _open(tmp_path / "a.db", GEMMA, HAIKU, cap=1.0)
    # Replies landing after the stop can take the spend past the cap.
    ledger.record(CLAUDE, HAIKU.model, 12_000_000, 0)
    assert ledger.spent() > 1.0
    ledger.stop(TuningBudgetSpent.code, "the tuning budget of $1 cannot pay for another call")
    ledger.check(0.0, scope=LOCAL, model=GEMMA.model)
    ledger.admit(100, scope=LOCAL, model=GEMMA.model)
    with pytest.raises(TuningBudgetSpent):
        ledger.check(0.001, scope=CLAUDE, model=HAIKU.model)
    with pytest.raises(TuningBudgetSpent):
        ledger.admit(100, scope=CLAUDE, model=HAIKU.model)


def test_a_stop_by_hand_refuses_a_free_call_too(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", GEMMA, cap=1.0)
    ledger.stop("stopped_by_user", "stopped by hand")
    with pytest.raises(TuningBudgetSpent):
        ledger.check(0.0, scope=LOCAL, model=GEMMA.model)
    with pytest.raises(TuningBudgetSpent):
        ledger.admit(100, scope=LOCAL, model=GEMMA.model)


def test_a_run_of_free_models_only_counts_no_dollars(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", GEMMA)
    ledger.record(LOCAL, GEMMA.model, 500, 20)
    assert ledger.totals()["usd"] is None


def test_the_average_call_and_the_dearest_reply_are_each_models_own(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", HAIKU, SONNET)
    for _ in range(99):
        ledger.record(CLAUDE, HAIKU.model, 600, 30)
    ledger.record(CLAUDE, SONNET.model, 500, 60)
    haiku = ledger.average_call_usd(CLAUDE, HAIKU.model)
    sonnet = ledger.average_call_usd(CLAUDE, SONNET.model)
    assert haiku == pytest.approx(_usd(600, 30, HAIKU))
    assert sonnet == pytest.approx(_usd(500, 60, SONNET))
    assert ledger.dearest_reply_usd(CLAUDE, SONNET.model) == pytest.approx(sonnet)
    assert ledger.dearest_reply_usd(CLAUDE, HAIKU.model) == pytest.approx(haiku)


def test_after_choose_the_runs_own_average_is_the_chosen_models(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    ledger = _open(path, HAIKU, SONNET)
    for _ in range(9):
        ledger.record(CLAUDE, SONNET.model, 500, 60)
    ledger.record(CLAUDE, HAIKU.model, 600, 30)
    # Before a model is chosen, the run's own figures are every model's.
    assert ledger.average_call_usd() == pytest.approx(
        (9 * _usd(500, 60, SONNET) + _usd(600, 30, HAIKU)) / 10
    )
    ledger.choose(CLAUDE, HAIKU.model)
    assert ledger.average_call_usd() == pytest.approx(_usd(600, 30, HAIKU))
    assert ledger.dearest_reply_usd() == pytest.approx(_usd(600, 30, HAIKU))


def test_choose_writes_the_chosen_price_where_a_kernel_attaches(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    run = uuid.uuid4().hex
    ledger = _open(path, HAIKU, MINI, cap=2.0, run=run)
    assert _run_row(path, run, "model", "usd_per_1m_in") == ("", None)
    ledger.choose(OPENAI, MINI.model)
    assert _run_row(path, run, "provider", "model", "scope", "usd_per_1m_in", "usd_per_1m_out") == (
        "openai",
        MINI.model,
        OPENAI,
        0.40,
        1.60,
    )
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None
    kernel.record(OPENAI, MINI.model, 125, 5)
    assert kernel.average_call_usd() == pytest.approx(_usd(125, 5, MINI))
    # The kernel still prices another model's reply at that model's own row.
    kernel.record(CLAUDE, HAIKU.model, 600, 30)
    rows = {row["model"]: row["usd"] for row in kernel.totals()["by_model"]}
    assert rows[HAIKU.model] == pytest.approx(_usd(600, 30, HAIKU))


def test_a_providers_spend_limit_before_choose_stops_that_provider_alone(tmp_path: Path) -> None:
    from iterate.core.prompt_runtime import ProviderSpendLimit

    path = tmp_path / "a.db"
    run = uuid.uuid4().hex
    host = _open(path, MINI, GEMMA, cap=1.0, run=run)
    probe = SpendLedger.attach(AnswerCache(path), run)
    assert probe is not None
    why = "the provider says this account's spend limit is reached (HTTP 429: insufficient_quota)"
    probe.stop(ProviderSpendLimit.code, why, scope=OPENAI)
    with pytest.raises(ProviderSpendLimit, match="spend limit"):
        probe.check(0.0001, scope=OPENAI, model=MINI.model)
    with pytest.raises(ProviderSpendLimit):
        host.admit(3, scope=OPENAI, model=MINI.model)
    # Another provider's model is still asked, and the run holds no stop.
    host.check(None, scope=LOCAL, model=GEMMA.model)
    host.admit(3, scope=LOCAL, model=GEMMA.model)
    assert host.stopped() is None
    assert _run_row(path, run, "stopped_code") == (None,)
    with pytest.raises(ProviderSpendLimit):
        host.choose(OPENAI, MINI.model)
    host.choose(LOCAL, GEMMA.model)
    assert host.stopped() is None
    # Once a model is chosen, its provider's limit stops the run.
    host.stop(ProviderSpendLimit.code, why, scope=LOCAL)
    assert host.stopped() == (ProviderSpendLimit.code, why)
    assert _run_row(path, run, "stopped_code") == (ProviderSpendLimit.code,)


def test_a_capped_call_to_a_model_with_no_price_is_never_sent(tmp_path: Path) -> None:
    unpriced = PriceRow(OPENAI, "gpt-x", "openai", None, None)
    ledger = _open(tmp_path / "a.db", HAIKU, unpriced, GEMMA, cap=1.0)
    with pytest.raises(TuningBudgetSpent, match="gpt-x has no live price in this run"):
        ledger.check(0.0, scope=OPENAI, model="gpt-x")
    # A free model under the same cap is called: it costs nothing.
    ledger.check(None, scope=LOCAL, model=GEMMA.model)
    ledger.check(0.0001, scope=CLAUDE, model=HAIKU.model)


def test_admission_weighs_a_pass_at_its_own_models_average(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", HAIKU, SONNET, cap=0.05)
    ledger.record(CLAUDE, SONNET.model, 5000, 500)
    ledger.record(CLAUDE, HAIKU.model, 600, 30)
    # 100 Haiku calls fit what is left; 100 at Sonnet's average would not.
    ledger.admit(100, None, scope=CLAUDE, model=HAIKU.model)
    with pytest.raises(PassTooBig):
        ledger.admit(100, None, scope=CLAUDE, model=SONNET.model)


def test_a_models_worst_call_is_sized_at_its_own_factor_and_cap(tmp_path: Path) -> None:
    ledger = _open(
        tmp_path / "a.db",
        PriceRow(CLAUDE, HAIKU.model, "anthropic", 0.10, 0.50, max_tokens=64),
        PriceRow(OPENAI, MINI.model, "openai", 0.40, 1.60, max_tokens=512),
    )
    before = ledger.worst_call_usd(400, _TOOL, HAIKU.model, 64, scope=CLAUDE)
    ledger.measure(CLAUDE, HAIKU.model, in_factor=5.28)
    after = ledger.worst_call_usd(400, _TOOL, HAIKU.model, 64, scope=CLAUDE)
    assert before is not None
    assert after is not None
    assert after != before
    # The other model's cap out is its own.
    mini = ledger.worst_call_usd(400, _TOOL, MINI.model, 64, scope=OPENAI)
    from iterate.core import tuning

    assert mini == pytest.approx(
        tuning.per_call_usd(
            tuning.call_tokens_in(400, _TOOL),
            512,
            MINI.usd_per_1m_in or 0,
            MINI.usd_per_1m_out or 0,
        )
    )


def test_measure_keeps_the_probes_figures_in_the_db(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    run = uuid.uuid4().hex
    ledger = _open(path, HAIKU, run=run)
    ledger.measure(CLAUDE, HAIKU.model, in_factor=5.28, max_tokens=512)
    found = (
        sqlite3.connect(path)
        .execute("SELECT in_factor, max_tokens FROM tuning_prices WHERE run = ?", (run,))
        .fetchone()
    )
    assert tuple(found) == (5.28, 512)


def test_a_pinned_run_opens_with_no_price_rows_and_counts_as_it_did(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    run = uuid.uuid4().hex
    ledger = SpendLedger.open(
        AnswerCache(path),
        run,
        provider="anthropic",
        model=HAIKU.model,
        usd_per_1m_in=0.10,
        usd_per_1m_out=0.50,
        prices_read_on="2026-12-10",
        budget_usd=1.0,
        cap_usd=1.0,
        reserve_usd=0.0,
        call_usd=None,
    )
    ledger.record(CLAUDE, HAIKU.model, 600, 30)
    rows = sqlite3.connect(path).execute("SELECT * FROM tuning_prices").fetchall()
    assert rows == []
    assert ledger.totals()["usd"] == pytest.approx(_usd(600, 30, HAIKU))
    assert ledger.average_call_usd() == pytest.approx(_usd(600, 30, HAIKU))


def test_a_db_from_before_the_price_rows_opens_and_gains_them(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE tuning_runs (run TEXT PRIMARY KEY, provider TEXT, model TEXT, "
        "usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, budget_usd REAL, "
        "cap_usd REAL, reserve_usd REAL NOT NULL DEFAULT 0, call_usd REAL, host_pid INTEGER, "
        "opened_at REAL, closed_at REAL, stopped_code TEXT, stopped_why TEXT, "
        "max_tokens INTEGER, in_factor REAL)"
    )
    old.execute(
        "INSERT INTO tuning_runs (run, provider, model, usd_per_1m_in, usd_per_1m_out, cap_usd) "
        "VALUES ('day8', 'anthropic', ?, 1.0, 5.0, NULL)",
        ("claude-haiku-4-5",),
    )
    old.commit()
    old.close()
    # A kernel of a run Day 8 opened still attaches, priced at the run's own row.
    day_8 = SpendLedger.attach(AnswerCache(path), "day8")
    assert day_8 is not None
    day_8.record(CLAUDE, "claude-haiku-4-5", 1000, 10)
    assert day_8.totals()["usd"] == pytest.approx((1000 * 1.0 + 10 * 5.0) / 1e6)
    ledger = _open(path, HAIKU, MINI)
    ledger.record(CLAUDE, HAIKU.model, 600, 30)
    columns = {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(tuning_runs)")}
    assert "scope" in columns


def test_a_capped_choose_the_db_will_not_take_ends_the_run(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    ledger = _open(path, HAIKU, cap=1.0)
    writer = sqlite3.connect(path)
    ledger._cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    writer.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(TuningBudgetSpent, match="cannot be counted"):
            ledger.choose(CLAUDE, HAIKU.model)
    finally:
        writer.rollback()
        writer.close()


def test_ask_weighs_its_pass_at_the_model_it_asks(tmp_path: Path) -> None:
    """The kernel's ask hands the ledger its own scope and model, so a pass is admitted
    at that model's average and checked against that model's price."""
    from iterate.core.prompt_runtime import ask
    from iterate.core.prompting import Prompt
    from iterate.schemas.llm import ChatResponse, ToolCall, Usage

    path = tmp_path / "a.db"
    run = uuid.uuid4().hex
    host = _open(path, HAIKU, SONNET, cap=0.02, run=run)
    for _ in range(2):
        host.record(CLAUDE, SONNET.model, 1000, 100)
        host.record(CLAUDE, HAIKU.model, 600, 30)
    kernel = SpendLedger.attach(AnswerCache(path), run)
    assert kernel is not None

    class _Client:
        model = HAIKU.model

        def chat(self, *a: Any, **kw: Any) -> Any:
            return ChatResponse(
                model=HAIKU.model,
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "a"})],
                usage=Usage(prompt_tokens=600, completion_tokens=30),
            )

    prompt = Prompt(system="s", user_template="{t}")
    rows = [{"t": f"r{i}"} for i in range(20)]
    answers = ask(
        prompt,
        rows,
        client_factory=_Client,
        columns=["t"],
        labels=["a", "b"],
        cache=AnswerCache(path),
        cache_scope=CLAUDE,
        model=HAIKU.model,
        ledger=kernel,
        max_workers=1,
    )
    assert answers == ["a"] * 20
    by_model = {r["model"]: r for r in kernel.totals()["by_model"]}
    assert by_model[HAIKU.model]["requests"] == 22
    assert by_model[HAIKU.model]["usd"] == pytest.approx(22 * _usd(600, 30, HAIKU))
    # At Sonnet's average the same 20 calls would not have been admitted.
    with pytest.raises(PassTooBig):
        kernel.admit(20, None, scope=CLAUDE, model=SONNET.model)


GROQ = "groq|api.groq.com/openai/v1"
TOGETHER = "together|api.together.xyz/v1"


def test_one_model_two_providers_serve_is_priced_at_each_ones_row(tmp_path: Path) -> None:
    model = "openai/gpt-oss-20b"
    groq = PriceRow(GROQ, model, "groq", 0.075, 0.30)
    together = PriceRow(TOGETHER, model, "together", 0.05, 0.20)
    ledger = _open(tmp_path / "a.db", groq, together)
    ledger.record(GROQ, model, 1000, 100)
    ledger.record(TOGETHER, model, 1000, 100)
    by_scope = {row["scope"]: row["usd"] for row in ledger.totals()["by_model"]}
    assert by_scope == {
        GROQ: pytest.approx(_usd(1000, 100, groq)),
        TOGETHER: pytest.approx(_usd(1000, 100, together)),
    }


def test_choose_prices_the_run_at_the_chosen_model_before_any_call(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", HAIKU, MINI)
    ledger.choose(OPENAI, MINI.model)
    assert ledger.totals()["usd"] == pytest.approx(0.0)


def test_an_unchosen_model_with_no_calls_has_no_average_of_the_runs(tmp_path: Path) -> None:
    ledger = SpendLedger.open(
        AnswerCache(tmp_path / "a.db"),
        uuid.uuid4().hex,
        provider="",
        model="",
        usd_per_1m_in=None,
        usd_per_1m_out=None,
        prices_read_on=None,
        budget_usd=None,
        cap_usd=None,
        reserve_usd=0.0,
        call_usd=0.01,
        prices=[HAIKU, SONNET],
    )
    ledger.choose(CLAUDE, HAIKU.model)
    assert ledger.average_call_usd(CLAUDE, SONNET.model) is None


class _Never:
    """A client that must not be called."""

    calls = 0

    def __init__(self, *a: Any, **kw: Any) -> None:
        self.model = "x"

    def chat(self, *a: Any, **kw: Any) -> Any:
        _Never.calls += 1
        raise AssertionError("called")


def _ask(path: Path, ledger: SpendLedger, *, scope: str, model: str, rows: int) -> Any:
    from iterate.core.prompt_runtime import ask
    from iterate.core.prompting import Prompt

    _Never.calls = 0
    return ask(
        Prompt(system="s", user_template="{t}"),
        [{"t": f"r{i}"} for i in range(rows)],
        client_factory=_Never,
        columns=["t"],
        labels=["a", "b"],
        cache=AnswerCache(path),
        cache_scope=scope,
        model=model,
        ledger=ledger,
        max_workers=1,
    )


def test_ask_admits_a_pass_at_its_own_models_average_before_one_is_chosen(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.db"
    host = _open(path, HAIKU, SONNET, cap=0.02)
    for _ in range(2):
        host.record(CLAUDE, SONNET.model, 1000, 100)
    for _ in range(40):
        host.record(CLAUDE, HAIKU.model, 600, 30)
    with pytest.raises(PassTooBig):
        _ask(path, host, scope=CLAUDE, model=SONNET.model, rows=20)
    assert _Never.calls == 0


def test_ask_checks_the_price_of_the_model_it_asks(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    ledger = _open(path, HAIKU, PriceRow(OPENAI, "gpt-x", "openai", None, None), cap=1.0)
    with pytest.raises(TuningBudgetSpent, match="no live price"):
        _ask(path, ledger, scope=OPENAI, model="gpt-x", rows=1)
    assert _Never.calls == 0
