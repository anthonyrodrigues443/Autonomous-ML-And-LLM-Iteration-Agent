"""The ledger after a settings search: each pass admitted at its own probe's price, and
the mark at the choice, so the chosen model's average, which a kernel's admission and the
loop's stop weigh, counts only its calls at the chosen setting. A run with no search
writes no mark and keeps its numbers."""

from __future__ import annotations

import sqlite3
import uuid
from typing import TYPE_CHECKING

import pytest

from iterate.core.prompt_runtime import AnswerCache, PassTooBig, make_ask
from iterate.core.spend import PriceRow, SpendLedger
from tests.unit.test_spend_models import CLAUDE, HAIKU, SONNET, _open, _run_row, _usd

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

OPUS = PriceRow(CLAUDE, "claude-opus-5-5", "anthropic", 5.0, 25.0, "2026-12-10")


def _search_then_choose(path: Path, *, mark: bool) -> SpendLedger:
    """Opus 5.5 asked at effort low (100 calls of 500 in and 100 out) and at effort max
    (100 calls of 500 in and 4,000 out), then chosen at low."""
    ledger = _open(path, OPUS, SONNET, cap=50.0)
    for _ in range(100):
        ledger.record(CLAUDE, OPUS.model, 500, 100)
    for _ in range(100):
        ledger.record(CLAUDE, OPUS.model, 500, 4000)
    ledger.choose(CLAUDE, OPUS.model, mark=mark, call_usd=_usd(500, 100, OPUS))
    return ledger


def test_after_the_mark_the_average_is_the_chosen_settings_own(tmp_path: Path) -> None:
    ledger = _search_then_choose(tmp_path / "a.db", mark=True)
    low = _usd(500, 100, OPUS)
    assert ledger.average_call_usd() == pytest.approx(low)
    for _ in range(10):
        ledger.record(CLAUDE, OPUS.model, 600, 120)
    assert ledger.average_call_usd() == pytest.approx(_usd(600, 120, OPUS))
    assert ledger.average_call_usd(CLAUDE, OPUS.model) == pytest.approx(_usd(600, 120, OPUS))


def test_with_no_mark_the_average_mixes_every_setting_asked(tmp_path: Path) -> None:
    ledger = _search_then_choose(tmp_path / "a.db", mark=False)
    mixed = (_usd(500, 100, OPUS) + _usd(500, 4000, OPUS)) / 2
    assert ledger.average_call_usd() == pytest.approx(mixed)


def test_a_kernel_attaching_after_the_mark_admits_at_the_chosen_settings_average(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.db"
    host = _search_then_choose(path, mark=True)
    kernel = SpendLedger.attach(AnswerCache(path), host.run)
    assert kernel is not None
    assert kernel.average_call_usd() == pytest.approx(_usd(500, 100, OPUS))
    assert kernel.average_call_usd(CLAUDE, OPUS.model) == pytest.approx(_usd(500, 100, OPUS))
    # A pass the money left carries at the chosen setting's own price is admitted: at the
    # mixed average it would not be.
    left = 50.0 - host.spent()
    calls = int(left / _usd(500, 1000, OPUS))
    kernel.admit(calls, scope=CLAUDE, model=OPUS.model)


def test_without_the_mark_the_same_pass_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    host = _search_then_choose(path, mark=False)
    kernel = SpendLedger.attach(AnswerCache(path), host.run)
    assert kernel is not None
    left = 50.0 - host.spent()
    calls = int(left / _usd(500, 1000, OPUS))
    with pytest.raises(PassTooBig):
        kernel.admit(calls, scope=CLAUDE, model=OPUS.model)


@pytest.mark.parametrize("mark", [True, False])
def test_the_loops_stop_weighs_the_next_experiment_at_the_chosen_settings_price(
    tmp_path: Path, mark: bool
) -> None:
    """The stop test: with the mark, what is left pays for another experiment at the
    chosen setting's price; without it, the dear setting's calls make it look unpaid."""
    ledger = _search_then_choose(tmp_path / "a.db", mark=mark)
    left = 50.0 - ledger.spent()
    ledger.set_pass_size(int(left / _usd(500, 500, OPUS)))
    assert (ledger.stop_reason() is None) is mark


def test_the_mark_is_written_on_the_runs_row_only_when_a_search_ran(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    marked = _search_then_choose(path, mark=True)
    assert _run_row(path, marked.run, "mark_requests", "mark_usd") == (
        200,
        pytest.approx(100 * _usd(500, 100, OPUS) + 100 * _usd(500, 4000, OPUS)),
    )
    plain = _search_then_choose(path, mark=False)
    assert _run_row(path, plain.run, "mark_requests", "mark_usd", "call_usd") == (None, None, None)


def test_the_mark_forgets_the_dearest_reply_the_other_settings_brought(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", OPUS, cap=50.0)
    ledger.record(CLAUDE, OPUS.model, 500, 4000)
    assert ledger.dearest_reply_usd(CLAUDE, OPUS.model) == pytest.approx(_usd(500, 4000, OPUS))
    ledger.choose(CLAUDE, OPUS.model, mark=True, call_usd=0.001)
    assert ledger.dearest_reply_usd() == pytest.approx(0.0)


def test_a_pinned_runs_mark_sets_its_own_row(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    ledger = SpendLedger.open(
        AnswerCache(path),
        uuid.uuid4().hex,
        provider="anthropic",
        model=HAIKU.model,
        usd_per_1m_in=0.1,
        usd_per_1m_out=0.5,
        prices_read_on="2026-12-10",
        budget_usd=2.0,
        cap_usd=2.0,
        reserve_usd=0.0,
        call_usd=None,
        max_tokens=64,
    )
    for _ in range(4):
        ledger.record(CLAUDE, HAIKU.model, 100, 2000)
    ledger.mark(CLAUDE, HAIKU.model, call_usd=0.00002, max_tokens=512, in_factor=1.2)
    assert ledger.average_call_usd() == pytest.approx(0.00002)
    assert ledger.dearest_reply_usd() == pytest.approx(0.0)
    assert _run_row(path, ledger.run, "mark_requests", "max_tokens", "in_factor", "call_usd") == (
        4,
        512,
        pytest.approx(1.2),
        pytest.approx(0.00002),
    )
    kernel = SpendLedger.attach(AnswerCache(path), ledger.run)
    assert kernel is not None
    assert kernel.average_call_usd() == pytest.approx(0.00002)
    kernel.record(CLAUDE, HAIKU.model, 100, 10)
    assert kernel.average_call_usd() == pytest.approx((100 * 0.1 + 10 * 0.5) / 1e6)


def test_an_older_db_gains_the_mark_columns_on_open(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE tuning_runs (run TEXT PRIMARY KEY, provider TEXT, model TEXT, "
        "usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, budget_usd REAL, "
        "cap_usd REAL, reserve_usd REAL NOT NULL DEFAULT 0, call_usd REAL, host_pid INTEGER, "
        "opened_at REAL, closed_at REAL, stopped_code TEXT, stopped_why TEXT)"
    )
    conn.commit()
    conn.close()
    ledger = _search_then_choose(path, mark=True)
    assert _run_row(path, ledger.run, "mark_requests")[0] == 200


def test_a_pass_admitted_at_its_own_price_is_weighed_at_that_price(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", OPUS, cap=1.0)
    for _ in range(10):
        ledger.record(CLAUDE, OPUS.model, 500, 100)
    # 100 calls at the model's average fit; at a dear setting's own price they do not.
    ledger.admit(100, scope=CLAUDE, model=OPUS.model)
    with pytest.raises(PassTooBig) as refused:
        ledger.admit(100, scope=CLAUDE, model=OPUS.model, each=_usd(500, 4000, OPUS))
    assert "at about $0.102 each" in str(refused.value)


def test_a_call_is_priced_from_its_tokens_at_its_own_models_row(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", OPUS, HAIKU)
    assert ledger.call_usd_of(500, 100, scope=CLAUDE, model=OPUS.model) == pytest.approx(
        _usd(500, 100, OPUS)
    )
    assert ledger.call_usd_of(500, 100, scope=CLAUDE, model=HAIKU.model) == pytest.approx(
        _usd(500, 100, HAIKU)
    )


def test_an_ask_passes_its_own_price_to_admission(tmp_path: Path) -> None:
    from iterate.core.prompting import Prompt

    path = tmp_path / "a.db"
    ledger = _open(path, OPUS, cap=0.5)
    ledger.record(CLAUDE, OPUS.model, 500, 100)
    ask = make_ask(
        columns=["text"],
        labels=["yes", "no"],
        backend="anthropic",
        model=OPUS.model,
        api_key="sk",
        cache_path=path,
        scoped=True,
        run=ledger.run,
    )
    rows = [{"text": f"r{i}"} for i in range(40)]
    with pytest.raises(PassTooBig):
        ask(Prompt(system="s", user_template="{input}"), rows, call_usd=0.05)


def test_a_cached_only_read_counts_what_the_cache_served(tmp_path: Path) -> None:
    from iterate.core.prompt_runtime import AskStats, _key, call_key_for
    from iterate.core.prompting import Prompt, render
    from iterate.llm import factory

    path = tmp_path / "a.db"
    prompt = Prompt(system="s", user_template="{input}")
    ask = make_ask(
        columns=["text"],
        labels=["yes", "no"],
        backend="ollama",
        model="m",
        cache_path=path,
        scoped=True,
    )
    cache = AnswerCache(path)
    filed = call_key_for(None, provider="ollama", model="m", default_cap=64)
    rows = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    for row, served in zip(rows[:2], [(100, 10), None], strict=True):
        scope = factory.cache_scope("ollama", None)
        key = _key(scope, "m", prompt, render("{input}", row, ["text"]), filed)
        cache.put(key, "yes", served, None)
    stats = AskStats()
    got = ask(prompt, rows, stats=stats, cached_only=True)
    assert got[:2] == ["yes", "yes"]
    assert stats.cached == 2
    assert (stats.served_records, stats.served_prompt_tokens, stats.served_completion_tokens) == (
        1,
        100,
        10,
    )


def test_the_mark_leaves_every_other_models_average_alone(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", OPUS, SONNET, cap=50.0)
    for _ in range(10):
        ledger.record(CLAUDE, SONNET.model, 500, 100)
    for _ in range(100):
        ledger.record(CLAUDE, OPUS.model, 500, 4000)
    ledger.choose(CLAUDE, OPUS.model, mark=True, call_usd=_usd(500, 100, OPUS))
    assert ledger.average_call_usd(CLAUDE, SONNET.model) == pytest.approx(_usd(500, 100, SONNET))


def test_planning_after_the_mark_keeps_the_chosen_settings_own_call(tmp_path: Path) -> None:
    ledger = _search_then_choose(tmp_path / "a.db", mark=True)
    low = _usd(500, 100, OPUS)
    ledger.plan(cap=50.0, reserve=0.0, call_usd=low / 7, pass_calls=100, in_factor=1.0)
    assert ledger.average_call_usd() == pytest.approx(low)
    assert _run_row(tmp_path / "a.db", ledger.run, "call_usd") == (pytest.approx(low),)


def test_planning_with_no_mark_sets_the_estimates_call(tmp_path: Path) -> None:
    ledger = _open(tmp_path / "a.db", OPUS, cap=50.0)
    ledger.choose(CLAUDE, OPUS.model)
    ledger.plan(cap=50.0, reserve=0.0, call_usd=0.001, pass_calls=100, in_factor=1.0)
    assert ledger.average_call_usd() == pytest.approx(0.001)


def test_a_cap_lowered_to_hold_money_back_says_what_it_is_held_for(tmp_path: Path) -> None:
    from iterate.core.prompt_runtime import TuningBudgetSpent

    ledger = _open(tmp_path / "a.db", OPUS, cap=1.0)
    ledger.choose(CLAUDE, OPUS.model)
    ledger.set_cap(0.6, held_for="a starting setting's baseline and first experiment")
    for _ in range(7):
        ledger.record(CLAUDE, OPUS.model, 500, 4000)
    kernel = SpendLedger.attach(AnswerCache(tmp_path / "a.db"), ledger.run)
    assert kernel is not None
    with pytest.raises(TuningBudgetSpent) as raised:
        kernel.check(scope=CLAUDE, model=OPUS.model)
    assert str(raised.value).endswith(
        "and $0.40 more is held for a starting setting's baseline and first experiment"
    )
    ledger.set_cap(1.0)
    assert ledger.stopped() is None
    ledger.set_cap(0.6)
    with pytest.raises(TuningBudgetSpent) as again:
        ledger.check(scope=CLAUDE, model=OPUS.model)
    assert str(again.value).endswith("and $0.40 more is held for the winner's re-score")
