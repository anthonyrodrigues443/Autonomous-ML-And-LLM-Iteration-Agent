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
    assert share.cached == pytest.approx(100 * est.call_weighed)
    assert tuning.share_of(est, name="m", probe_sent=True).probe == pytest.approx(0.0)


def test_the_first_experiment_counts_the_base_sample_a_screen_cached_as_free() -> None:
    from tests.unit.test_tuning import _irony, _records, _row

    given = {
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "row": _row(0.4, 1.6, cloud="openai", name="gpt-4.1-mini"),
        "loop_records": _records(240),
        "api_fees": True,
    }
    fresh, screened = _irony(**given), _irony(**given, cached_first=100)
    assert fresh.first_experiment_calls - screened.first_experiment_calls == 100
    assert fresh.calls[0] - screened.calls[0] == 100
    assert fresh.needed - screened.needed == pytest.approx(100 * fresh.call_weighed)
    assert fresh.calls[1] == screened.calls[1]
    assert _irony(**given, cached_first=10**6).first_experiment_calls == 0


def test_after_a_screen_the_chosen_rest_leaves_out_the_base_rank_it_paid_for() -> None:
    """The screen term holds each model's base sample; the rest of the one chosen then
    finds its first rank of the starting prompt in the cache. One candidate has no
    screen, so its rest is whole."""
    a = ScreenShare("a", 0.001, 0.099, 0.1, 1.0, cached=0.12)
    b = ScreenShare("b", 0.001, 0.099, 0.1, 0.8)
    assert screen_whole([a, b]) == pytest.approx(0.002 + 0.198 + 0.2 + 0.88)
    assert screen_whole([a]) == pytest.approx(0.001 + 1.0)
    assert a.alone == pytest.approx(0.001 + 0.099 + 0.1 + 1.0 - 0.12)


def test_the_worst_claude_call_holds_opus_4_7s_tool_prompt() -> None:
    """Opus 4.7's forced tool prompt is 804 tokens on the pricing page, above any other
    Claude's; a worst case sized under it was sized under its price."""
    assert tuning.CLAUDE_TOOL_PROMPT_AT_MOST >= 804
    assert tuning.claude_tokens_in_at_most(100) == pytest.approx(100 * 1.5 + 804)


def _opus_4_7_guess(shape: str) -> float:
    """The worst Claude call iterate sizes before any count, for the request Anthropic
    counted on Opus 4.7 on 2026-12-09: its system text and record, and the answer tool
    for tweet_irony's two labels."""
    import json

    from iterate.core.prompt_runtime import _tool_for
    from tests.unit.screen_fixtures import SCREEN

    sizes = json.loads((SCREEN / "claude-counts.json").read_text())["shapes"][shape]
    tool = _tool_for(["ironic", "not ironic"], None, strict=False)
    words = tuning.call_tokens_in(sizes["system_chars"] + sizes["record_chars"], tool)
    return tuning.claude_tokens_in_at_most(words - tuning.TEMPLATE_TOKENS) + tuning.TEMPLATE_TOKENS


def test_the_claude_tokenizer_figure_against_the_recorded_opus_4_7_counts() -> None:
    """Tony's call 3a, 1.35 to 1.5, on Anthropic's own counts of Opus 4.7, the model with
    the largest tool prompt. Words added to the system text count 1.49 tokens to the
    4-character guess on a tweet and 1.504 on a long record, so 1.5 holds the tweet's
    words. The whole call rises from 952 to 968 tokens on a tweet and from 1,947 to 2,072
    on a long record, still under the 996 and 2,106 counted: the tool's schema and the
    record's punctuation count denser than words."""
    import json

    from tests.unit.screen_fixtures import SCREEN

    recorded = json.loads((SCREEN / "claude-counts.json").read_text())
    counts = recorded["counts"]["claude-opus-4-7"]
    assert counts == {"short": [996, 1050], "long": [2106, 3047]}
    for shape, density in (("short", 1.49), ("long", 1.504)):
        sizes = recorded["shapes"][shape]
        grown = (sizes["wider_system_chars"] - sizes["system_chars"]) / tuning.CHARS_PER_TOKEN
        assert (counts[shape][1] - counts[shape][0]) / grown == pytest.approx(density, abs=5e-4)
    assert tuning.CLAUDE_TOKENIZER_AT_MOST >= 1.49
    assert _opus_4_7_guess("short") == pytest.approx(967.8, abs=0.1)
    assert _opus_4_7_guess("long") == pytest.approx(2072.5, abs=0.1)
    assert _opus_4_7_guess("short") < counts["short"][0]
    assert _opus_4_7_guess("long") < counts["long"][0]


def test_the_dearest_by_what_it_needs_alone_goes_first_not_by_its_rest() -> None:
    a = ScreenShare("a", 0.0001, 0.0099, 0.01, 1.0)
    b = ScreenShare("b", 0.01, 0.99, 1.0, 0.5)
    assert b.alone > a.alone
    assert a.rest > b.rest
    assert [share.name for share in fit_screen([a, b], 1.5)[1]] == ["b"]


def test_a_free_candidate_is_never_left_out_whatever_was_spent() -> None:
    gemma = ScreenShare("gemma", 0.0, 0.0, 0.0, 0.0, free=True)
    assert fit_screen([gemma], 0.5, spent=0.6) == ([gemma], [])


def test_the_screens_span_is_every_screen_and_the_two_cheapest_or_dearest_checks() -> None:
    cheap, middle, dear = _share("a", 0.0001, 0.1), _share("b", 0.001, 0.5), _share("c", 0.01, 4)
    screens = sum(s.probe + s.screen for s in (cheap, middle, dear))
    low, high = tuning.screen_span([cheap, middle, dear])
    assert low == pytest.approx(screens + cheap.check + middle.check)
    assert high == pytest.approx(screens + middle.check + dear.check)
    assert tuning.screen_span([cheap]) == (0.0, 0.0)
    assert high <= screen_whole([cheap, middle, dear])


def test_the_screens_span_holds_the_retries_of_a_model_kept_with_unusable_answers() -> None:
    cheap, dear = _share("a", 0.0001, 0.1), _share("c", 0.01, 4)
    low, high = tuning.screen_span([cheap, dear])
    assert tuning.screen_span([cheap, dear], retried=1.4) == (
        pytest.approx(low),
        pytest.approx(high * 1.4),
    )
    assert tuning.screen_span([cheap, dear], retried=0.5) == (low, high)
