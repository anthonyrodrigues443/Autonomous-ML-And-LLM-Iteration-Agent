"""Each (model, setting) pair keeps its own price after a switch: `switch_to` moves the
run's row to the pair's model and writes the mark as the model's calls less the pair's
own, so the average a kernel admits at, and the loop's stop weighs, is that pair's."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest

from iterate.core.prompt_runtime import AnswerCache
from iterate.core.spend import PriceRow, SpendLedger
from tests.unit.test_spend_models import CLAUDE, HAIKU, MINI, OPENAI, _open, _run_row, _usd

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _two_settings(path: Path) -> tuple[SpendLedger, tuple[int, float], tuple[int, float]]:
    """Haiku 5.5 asked at effort high (100 calls of 500 in and 2,000 out) and at effort
    medium (100 calls of 500 in and 200 out), then chosen at high."""
    ledger = _open(path, HAIKU, MINI, cap=50.0)
    for _ in range(100):
        ledger.record(CLAUDE, HAIKU.model, 500, 2000)
    for _ in range(100):
        ledger.record(CLAUDE, HAIKU.model, 500, 200)
    ledger.choose(CLAUDE, HAIKU.model, mark=True, call_usd=_usd(500, 2000, HAIKU))
    high = (100, 100 * _usd(500, 2000, HAIKU))
    medium = (100, 100 * _usd(500, 200, HAIKU))
    return ledger, high, medium


def test_after_a_switch_the_average_is_the_pairs_own_with_its_earlier_calls(
    tmp_path: Path,
) -> None:
    ledger, _, medium = _two_settings(tmp_path / "a.db")
    ledger.switch_to(CLAUDE, HAIKU.model, own=medium, call_usd=None, max_tokens=1024)
    assert ledger.average_call_usd() == pytest.approx(_usd(500, 200, HAIKU))
    for _ in range(50):
        ledger.record(CLAUDE, HAIKU.model, 500, 300)
    own = (100 * _usd(500, 200, HAIKU) + 50 * _usd(500, 300, HAIKU)) / 150
    assert ledger.average_call_usd() == pytest.approx(own)
    assert ledger.average_call_usd(CLAUDE, HAIKU.model) == pytest.approx(own)


def test_switching_back_gives_the_first_pairs_average_again(tmp_path: Path) -> None:
    ledger, high, medium = _two_settings(tmp_path / "a.db")
    ledger.switch_to(CLAUDE, HAIKU.model, own=medium, call_usd=None)
    ledger.switch_to(CLAUDE, HAIKU.model, own=high, call_usd=None, max_tokens=2048)
    assert ledger.average_call_usd() == pytest.approx(_usd(500, 2000, HAIKU))


def test_a_switch_forgets_the_dearest_reply_of_the_model(tmp_path: Path) -> None:
    ledger, _, medium = _two_settings(tmp_path / "a.db")
    ledger.record(CLAUDE, HAIKU.model, 500, 4000)
    assert ledger.dearest_reply_usd() == pytest.approx(_usd(500, 4000, HAIKU))
    ledger.switch_to(CLAUDE, HAIKU.model, own=medium, call_usd=None)
    assert ledger.dearest_reply_usd() == pytest.approx(0.0)


def test_a_kernel_attaching_after_a_switch_reads_the_new_pairs_mark_and_cap(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.db"
    host, _, medium = _two_settings(path)
    host.switch_to(CLAUDE, HAIKU.model, own=medium, call_usd=0.0001, max_tokens=1024, in_factor=1.3)
    assert _run_row(path, host.run, "mark_requests", "max_tokens", "in_factor", "call_usd") == (
        100,
        1024,
        pytest.approx(1.3),
        pytest.approx(0.0001),
    )
    kernel = SpendLedger.attach(AnswerCache(path), host.run)
    assert kernel is not None
    assert kernel.average_call_usd() == pytest.approx(_usd(500, 200, HAIKU))
    assert kernel.chosen == (CLAUDE, HAIKU.model)


def test_a_switch_to_another_model_moves_the_row_to_its_price(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    ledger, _, _ = _two_settings(path)
    for _ in range(40):
        ledger.record(OPENAI, MINI.model, 125, 5)
    ledger.switch_to(OPENAI, MINI.model, own=(40, 40 * _usd(125, 5, MINI)), call_usd=None)
    assert _run_row(path, ledger.run, "provider", "model", "scope", "usd_per_1m_in") == (
        "openai",
        MINI.model,
        OPENAI,
        pytest.approx(MINI.usd_per_1m_in),
    )
    assert ledger.average_call_usd() == pytest.approx(_usd(125, 5, MINI))
    kernel = SpendLedger.attach(AnswerCache(path), ledger.run)
    assert kernel is not None
    assert kernel.chosen == (OPENAI, MINI.model)
    assert kernel.average_call_usd() == pytest.approx(_usd(125, 5, MINI))


def test_a_pair_with_no_call_of_its_own_averages_at_its_measured_call(tmp_path: Path) -> None:
    ledger, _, _ = _two_settings(tmp_path / "a.db")
    ledger.switch_to(CLAUDE, HAIKU.model, own=(0, 0.0), call_usd=0.00042)
    assert ledger.average_call_usd() == pytest.approx(0.00042)


@pytest.mark.parametrize("own", [True, False])
def test_the_loops_stop_weighs_the_next_experiment_at_the_switched_pairs_price(
    tmp_path: Path, own: bool
) -> None:
    """With the pair's own tally, what is left pays for another experiment at medium's
    price; marked at the model's totals instead, the average would be the run's call and
    high's dear passes would refuse it."""
    ledger, _, medium = _two_settings(tmp_path / "a.db")
    ledger.switch_to(
        CLAUDE, HAIKU.model, own=medium if own else (0, 0.0), call_usd=_usd(500, 2000, HAIKU)
    )
    left = 50.0 - ledger.spent()
    ledger.set_pass_size(int(left / _usd(500, 250, HAIKU)))
    assert (ledger.stop_reason() is None) is own


def test_a_pinned_run_switches_between_its_own_settings_with_no_price_rows(
    tmp_path: Path,
) -> None:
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
    for _ in range(6):
        ledger.record(CLAUDE, HAIKU.model, 100, 20)
    ledger.switch_to(CLAUDE, HAIKU.model, own=(6, 6 * _usd(100, 20, HAIKU)), call_usd=None)
    assert ledger.average_call_usd() == pytest.approx(_usd(100, 20, HAIKU))
    assert _run_row(path, ledger.run, "model", "mark_requests") == (HAIKU.model, 4)


def test_a_switch_to_the_same_model_on_another_provider_moves_the_row(tmp_path: Path) -> None:
    proxy = PriceRow(
        "anthropic|proxy.example.com", HAIKU.model, "anthropic", 1.0, 5.0, "2026-12-10"
    )
    path = tmp_path / "a.db"
    ledger = _open(path, HAIKU, proxy, cap=50.0)
    ledger.choose(CLAUDE, HAIKU.model)
    ledger.switch_to(proxy.scope, HAIKU.model, own=(0, 0.0), call_usd=None)
    assert ledger.chosen == (proxy.scope, HAIKU.model)
    assert _run_row(path, ledger.run, "scope", "usd_per_1m_in") == (
        proxy.scope,
        pytest.approx(1.0),
    )


def test_what_the_average_counts_is_every_call_or_those_after_the_mark(tmp_path: Path) -> None:
    ledger, _, _ = _two_settings(tmp_path / "a.db")
    assert ledger.counted(CLAUDE, HAIKU.model) == (0, 0.0)
    ledger.record(CLAUDE, HAIKU.model, 500, 2000)
    assert ledger.counted(CLAUDE, HAIKU.model) == (1, pytest.approx(_usd(500, 2000, HAIKU)))
    assert ledger.counted(OPENAI, MINI.model) == (0, 0.0)
    unmarked = _open(tmp_path / "b.db", HAIKU, cap=50.0)
    unmarked.record(CLAUDE, HAIKU.model, 500, 200)
    unmarked.choose(CLAUDE, HAIKU.model)
    assert unmarked.counted(CLAUDE, HAIKU.model) == (1, pytest.approx(_usd(500, 200, HAIKU)))
