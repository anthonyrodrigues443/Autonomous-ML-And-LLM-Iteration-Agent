"""The screen's term in the tuning estimate: each candidate's probe, sample and check rows
at its own call, the dearest survivor's rest, and the fixed point that leaves out the
dearest first. And the worst Claude call sized above Opus 4.7's tool prompt."""

from __future__ import annotations

import pytest

from iterate.core import tuning
from iterate.core.tuning import ScreenShare, fit_screen, screen_whole

pytestmark = pytest.mark.unit


def _share(name: str, call: float, rest: float, *, free: bool = False) -> ScreenShare:
    """A candidate at ``call`` dollars a call on 100 sample and 100 check records."""
    return ScreenShare(name, call, 99 * call, 100 * call, rest, free=free)


def test_one_candidate_is_its_probe_and_its_rest_with_no_screen() -> None:
    only = _share("a", 0.001, 0.4)
    assert screen_whole([only]) == pytest.approx(0.001 + 0.4)
    assert screen_whole([only], spent=0.002) == pytest.approx(0.403)


def test_several_are_every_screen_the_two_dearest_checks_and_the_dearest_rest() -> None:
    cheap, middle, dear = _share("a", 0.0001, 0.1), _share("b", 0.001, 0.5), _share("c", 0.01, 4)
    whole = screen_whole([cheap, middle, dear])
    screens = sum(s.probe + s.screen for s in (cheap, middle, dear))
    assert whole == pytest.approx(screens + middle.check + dear.check + dear.rest)


def test_the_dearest_is_left_out_first_until_the_rest_fit() -> None:
    haiku = _share("haiku", 0.00007, 0.14)
    mini = _share("mini", 0.00006, 0.11)
    sonnet = _share("sonnet", 0.002, 3.9)
    opus = _share("opus", 0.0045, 8.5)
    kept, out = fit_screen([haiku, mini, sonnet, opus], 2.0)
    assert [s.name for s in out] == ["opus", "sonnet"]
    assert [s.name for s in kept] == ["haiku", "mini"]
    assert screen_whole(kept) <= 2.0
    # With room for Sonnet, only Opus is left out.
    kept, out = fit_screen([haiku, mini, sonnet, opus], 5.0)
    assert [s.name for s in out] == ["opus"]


def test_a_free_candidate_is_never_left_out() -> None:
    free = _share("gemma", 0.0, 0.0, free=True)
    dear = _share("opus", 0.0045, 8.5)
    kept, out = fit_screen([free, dear], 0.5)
    assert [s.name for s in kept] == ["gemma"]
    assert [s.name for s in out] == ["opus"]


def test_what_was_spent_counts_against_the_budget() -> None:
    a, b = _share("a", 0.001, 0.3), _share("b", 0.001, 0.3)
    assert fit_screen([a, b], 1.0)[1] == []
    assert [s.name for s in fit_screen([a, b], 1.0, spent=0.6)[1]] == ["b"]


def test_a_tie_leaves_out_the_later_one() -> None:
    a, b = _share("a", 0.001, 1.0), _share("b", 0.001, 1.0)
    assert [s.name for s in fit_screen([a, b], 1.2)[1]] == ["b"]


def test_raising_the_budget_never_leaves_more_out() -> None:
    shares = [_share(str(i), 0.0005 * (i + 1), 0.2 * (i + 1)) for i in range(6)]
    left = [len(fit_screen(shares, budget)[1]) for budget in (0.5, 1, 2, 4, 8)]
    assert left == sorted(left, reverse=True)


def test_a_share_is_read_off_the_candidates_own_estimate() -> None:
    from tests.unit.test_tuning import _irony, _records, _row

    est = _irony(
        provider="openai",
        model="gpt-4.1-mini",
        row=_row(0.4, 1.6, cloud="openai", name="gpt-4.1-mini"),
        loop_records=_records(240),
        api_fees=True,
    )
    assert est.call[0] > 0
    share = tuning.share_of(est, name="m")
    assert share.probe == pytest.approx(est.call[0])
    assert share.screen == pytest.approx(99 * est.call[0])
    assert share.check == pytest.approx(100 * est.call[0])
    assert share.rest == pytest.approx(est.needed)
    assert tuning.share_of(est, name="m", probe_sent=True).probe == pytest.approx(0.0)


def test_the_worst_claude_call_holds_opus_4_7s_tool_prompt() -> None:
    """Opus 4.7's forced tool prompt is 804 tokens on the pricing page, above any other
    Claude's; a worst case sized under it was sized under its price."""
    assert tuning.CLAUDE_TOOL_PROMPT_AT_MOST >= 804
    assert tuning.claude_tokens_in_at_most(100) == pytest.approx(100 * 1.35 + 804)


def test_the_dearest_by_what_it_needs_alone_goes_first_not_by_its_rest() -> None:
    a = ScreenShare("a", 0.0001, 0.0099, 0.01, 1.0)
    b = ScreenShare("b", 0.01, 0.99, 1.0, 0.5)
    assert b.alone > a.alone
    assert a.rest > b.rest
    assert [share.name for share in fit_screen([a, b], 1.5)[1]] == ["b"]


def test_a_free_candidate_is_never_left_out_whatever_was_spent() -> None:
    gemma = ScreenShare("gemma", 0.0, 0.0, 0.0, 0.0, free=True)
    assert fit_screen([gemma], 0.5, spent=0.6) == ([gemma], [])
