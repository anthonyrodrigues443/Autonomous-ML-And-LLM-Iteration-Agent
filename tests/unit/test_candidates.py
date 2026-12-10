"""The models a run that picks its model may pick among: each provider's list and pages as
saved on 2026-12-09, every filter and the reason it gives, and the Claude prune on what a
record costs. Offline: tests/fixtures/screen stands in for every provider."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from iterate.core import api_prices, candidates
from iterate.core.call_settings import AskedSettings, resolve
from iterate.llm import factory
from iterate.schemas.llm import ToolSpec
from tests.unit import screen_fixtures as fx

pytestmark = pytest.mark.unit

DAY_9 = date(2026, 12, 10)


def _provider(name: str, key: str | None = "k", url: str | None = None) -> factory.Provider:
    return factory.Provider(
        name=name,
        base_url=url or factory.resolve_base_url(name, None) or "http://localhost:11434",
        api_key=key,
        key_from="the saved config",
    )


def _found(
    monkeypatch: pytest.MonkeyPatch,
    *names: str,
    today: date = DAY_9,
    named: list[str] | None = None,
    budgeted: bool = False,
    **lists: Any,
) -> candidates.Found:
    fx.serve_pages(monkeypatch, **{k: v for k, v in lists.items() if k in ("down", "fetched")})
    fx.serve_lists(monkeypatch, **{k: v for k, v in lists.items() if k not in ("down", "fetched")})
    return candidates.list_candidates(
        [_provider(n) for n in names], named=named, budgeted=budgeted, today=today
    )


def _kept(found: candidates.Found, provider: str | None = None) -> list[str]:
    return [c.model for c in found.kept if provider is None or c.provider == provider]


def _why(found: candidates.Found, model: str) -> str:
    (out,) = [c for c in found.left_out if c.model == model]
    assert out.left_out_because is not None
    return out.left_out_because


# ─── each provider's list ─────────────────────────────────────────────────────


def test_claudes_list_gives_every_model_with_its_record_price_and_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "anthropic")
    assert len(found.kept) == 17
    haiku = next(c for c in found.kept if c.model == "claude-haiku-5-5")
    assert haiku.price is not None
    # The tiered price is read at its first tier, as the pinned path reads it.
    assert (haiku.price.usd_per_1m_in, haiku.price.usd_per_1m_out) == (0.1, 0.5)
    assert haiku.line == "haiku"
    assert haiku.rules.thinking_off == "disabled"
    # The dated ID is the one the list gives, and the page found by its slug prices it.
    old = next(c for c in found.kept if c.model == "claude-haiku-4-5-20251001")
    assert old.price is not None
    assert old.price.usd_per_1m_in == pytest.approx(1.0)


def test_a_model_open_to_verified_organizations_only_is_flagged_not_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "anthropic")
    mythos = next(c for c in found.kept if c.model == "claude-mythos-5-2")
    assert "limited availability" in mythos.flags
    assert (
        "limited availability"
        not in next(c for c in found.kept if c.model == "claude-fable-5-2").flags
    )


def test_a_deprecated_claude_keeps_its_date_and_one_retiring_soon_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "anthropic")
    opus_45 = next(c for c in found.kept if c.model == "claude-opus-4-5-20251101")
    assert "retires 2027-01-22" in opus_45.flags

    later = _found(monkeypatch, "anthropic", today=date(2026, 12, 23))
    assert _why(later, "claude-opus-4-5-20251101") == (
        "retires 2027-01-22, within 30 days; name it in --target-model to try it"
    )
    # On its date, still deprecated, it is left out as a pinned run refuses it.
    overdue = _found(monkeypatch, "anthropic", today=date(2027, 1, 22))
    assert _why(overdue, "claude-opus-4-5-20251101") == "retired on 2027-01-22"


def _claude_listed(**card: Any) -> Any:
    """Claude's list with Opus 4.5's card changed by ``card``."""

    def listing(provider: factory.Provider, wait: float) -> list[factory.Listed]:
        return [
            factory.Listed(
                row.id,
                created=row.created,
                card={**(row.card or {}), **card}
                if row.id == "claude-opus-4-5-20251101"
                else row.card,
            )
            for row in fx.listed("anthropic")
        ]

    return listing


def test_a_claude_past_its_date_is_left_out_named_or_not_as_a_pinned_run_refuses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iterate.llm import claude_models

    fx.serve_pages(monkeypatch)
    for named in (["claude-opus-4-5"], None):
        found = candidates.list_candidates(
            [_provider("anthropic")],
            named=named,
            today=date(2027, 1, 23),
            lister=_claude_listed(),
        )
        assert "claude-opus-4-5-20251101" not in _kept(found)
        assert _why(found, "claude-opus-4-5-20251101") == "retired on 2027-01-22"
    card = next(c for c in fx.claude_cards() if c["id"] == "claude-opus-4-5-20251101")
    assert card["lifecycle"] == "deprecated"
    refused = claude_models.retired(
        "claude-opus-4-5-20251101", claude_models.from_card(card), today=date(2027, 1, 23)
    )
    assert refused is not None
    assert refused.startswith("Anthropic retired claude-opus-4-5-20251101 on 2027-01-22")


def test_a_claude_card_that_says_retired_is_left_out_even_when_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx.serve_pages(monkeypatch)
    found = candidates.list_candidates(
        [_provider("anthropic")],
        named=["claude-opus-4-5"],
        today=date(2027, 1, 23),
        lister=_claude_listed(lifecycle="retired"),
    )
    assert _kept(found) == []
    assert _why(found, "claude-opus-4-5-20251101") == "retired on 2027-01-22"


def test_a_model_retiring_soon_that_the_run_names_is_kept_with_a_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(
        monkeypatch,
        "openai",
        today=date(2026, 12, 15),
        named=["gpt-4.1-mini", "gpt-4o-mini"],
    )
    assert _kept(found) == ["gpt-4.1-mini", "gpt-4o-mini"]
    assert found.kept[0].flags == ("shuts down 2027-01-14",)


def test_openais_list_is_joined_to_its_standard_price_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "openai")
    assert _kept(found) == [
        "gpt-6-luna",
        "gpt-5.4-mini",
        "gpt-4.1-mini",
        "gpt-4.1",
        "gpt-4o-mini",
        "gpt-4o",
        "o3",
    ]
    not_on_table = "not on OpenAI's standard price table, so not a chat model iterate prices"
    for name in ("gpt-4.1-mini-2025-04-14", "text-embedding-3-small", "whisper-1"):
        assert _why(found, name) == not_on_table


def test_openais_models_that_reason_are_kept_with_the_rules_their_pages_give(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The leave-out is lifted: each is called through the Responses API at the levels
    its page lists; a page that lists none gives the API's own list, lowest first."""
    found = _found(monkeypatch, "openai")
    rules = {c.model: c.rules for c in found.kept}
    luna = rules["gpt-6-luna"]
    assert (luna.thinking_off, luna.efforts, luna.temperature, luna.levels_known) == (
        "disabled",
        ("low", "medium", "high", "xhigh", "max"),
        "off_only",
        True,
    )
    assert rules["gpt-5.4-mini"].efforts == ("low", "medium", "high", "xhigh")
    o3 = rules["o3"]
    assert (o3.thinking_off, o3.efforts, o3.temperature, o3.levels_known) == (
        "cannot",
        ("low", "medium", "high", "xhigh", "max"),
        "never",
        False,
    )
    assert rules["gpt-4.1"].thinking_off == "not_needed"


def test_openais_shutdown_date_leaves_a_model_out_within_30_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "openai", today=date(2026, 12, 15))
    assert _kept(found) == ["gpt-6-luna", "gpt-5.4-mini", "o3"]
    assert _why(found, "gpt-4.1-mini") == (
        "shuts down 2027-01-14, within 30 days; name it in --target-model to try it"
    )
    # A day earlier the window is not open, and the date is shown.
    day_before = _found(monkeypatch, "openai", today=date(2026, 12, 14))
    mini = next(c for c in day_before.kept if c.model == "gpt-4.1-mini")
    assert mini.flags == ("shuts down 2027-01-14",)


def test_a_model_already_shut_down_is_left_out_even_when_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "openai", named=["gpt-5-mini", "gpt-4o"], today=date(2026, 12, 11))
    assert _why(found, "gpt-5-mini") == "shut down on 2026-12-11"
    assert _kept(found) == ["gpt-4o"]


def test_groq_leaves_out_moderation_and_rows_with_no_price_per_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "groq")
    assert _kept(found) == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
    moderation = "a content moderation model, not one that answers a task"
    assert _why(found, "openai/gpt-oss-safeguard-20b") == moderation
    assert _why(found, "meta-llama/llama-prompt-guard-2-86m") == moderation
    assert "no price per token on groq's page" in _why(found, "llama-3.3-70b-versatile")
    assert "ContactSales" in _why(found, "llama-3.3-70b-versatile")
    assert "$0.111 per hour" in _why(found, "whisper-large-v3")


def test_groqs_preview_models_are_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _found(monkeypatch, "groq")
    qwen = next(c for c in found.kept if c.model == "qwen/qwen3.8-27b")
    assert qwen.flags == ("preview",)
    assert next(c for c in found.kept if c.model == "openai/gpt-oss-20b").flags == ()


def test_together_takes_its_chat_table_less_passthrough_and_free_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "together", budgeted=True)
    assert len(found.kept) == 18
    for name in ("Qwen/Qwen3.6-Plus", "Qwen/Qwen3.7-Max", "Qwen/Qwen3.8-Flash", "Qwen/Qwen4-Max"):
        assert _why(found, name).startswith("a passthrough model")
    assert _why(found, "Prism-ML/Ternary-Bonsai-27B") == (
        "listed at $0 a token, so no serving price can hold it"
    )
    assert (
        "preview"
        in next(c for c in found.kept if c.model == "ricursive-ai/Ripple-65B-Preview").flags
    )


def test_together_with_no_list_call_still_takes_its_page(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _found(monkeypatch, "together", broken=("together",))
    assert len(found.kept) == 18
    assert found.providers_out == {}


def test_deepseek_lists_its_two_models_at_the_peak_price(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _found(monkeypatch, "deepseek")
    assert [(c.model, c.price.usd_per_1m_in if c.price else None) for c in found.kept] == [
        ("deepseek-flash", 0.3),
        ("deepseek-v4-pro", 1.32),
    ]


def test_ollama_keeps_models_that_write_and_call_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _found(monkeypatch, "ollama")
    assert _kept(found) == ["gemma4:12b", "qwen3:14b"]
    assert all(c.free for c in found.kept)
    assert (
        _why(found, "nomic-embed-text:latest") == "Ollama says it cannot write text or call a tool"
    )


def test_an_older_ollama_that_names_no_capabilities_keeps_every_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx.serve_lists(monkeypatch)
    monkeypatch.setattr(
        "iterate.llm.factory._ollama_tags",
        lambda host, timeout: [{"name": "gemma4:12b"}, {"name": "llama3"}],
    )
    found = candidates.list_candidates([_provider("ollama")], today=DAY_9)
    assert _kept(found) == ["gemma4:12b", "llama3:latest"]


# ─── what no budget and a budget do ───────────────────────────────────────────


def test_a_model_with_no_live_price_is_left_out_under_a_budget_and_flagged_with_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unbudgeted = _found(monkeypatch, "anthropic", down=("haiku-5-5",))
    haiku = next(c for c in unbudgeted.kept if c.model == "claude-haiku-5-5")
    assert haiku.price is None
    assert "not priced" in haiku.flags

    budgeted = _found(monkeypatch, "anthropic", down=("haiku-5-5",), budgeted=True)
    assert _why(budgeted, "claude-haiku-5-5").startswith("no live price (")
    assert _why(budgeted, "claude-haiku-5-5").endswith("so no budget can count it")


def test_a_row_at_0_on_one_side_only_is_priced() -> None:
    from iterate.schemas.serving import Host

    row = Host(
        cloud="together",
        name="m",
        kind="api",
        usd_per_1m_in=0.0,
        usd_per_1m_out=1.0,
        source="x",
        read_on="2026-12-09",
    )
    kept = candidates._priced(candidates.Candidate("together", "m", price=row), budgeted=True)
    assert kept.left_out_because is None


def test_a_one_page_provider_whose_page_does_not_answer_is_left_out_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "openai", "groq", down=("openai.com/api/docs/pricing",))
    assert "openai" in found.providers_out
    assert "its price page could not be read" in found.providers_out["openai"]
    assert _kept(found, "groq")


def test_a_provider_whose_list_cannot_be_read_is_left_out_and_the_rest_go_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "openai", "deepseek", broken=("openai",))
    assert found.providers_out == {"openai": "its model list could not be read (ConnectError)"}
    assert _kept(found) == ["deepseek-flash", "deepseek-v4-pro"]


def test_a_key_a_provider_refuses_refuses_the_run_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(candidates.KeyRefusedError) as refused:
        _found(monkeypatch, "deepseek", "openai", refused=("openai",))
    assert str(refused.value).startswith(
        "https://api.openai.com/v1 refused the openai key from the saved config"
    )


def test_a_key_together_refuses_refuses_the_run_though_its_list_is_its_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(candidates.KeyRefusedError, match="refused the together key"):
        _found(monkeypatch, "together", refused=("together",))
    assert _kept(_found(monkeypatch, "together", broken=("together",)))


def test_a_key_refused_where_none_was_saved_says_none_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx.serve_pages(monkeypatch)
    fx.serve_lists(monkeypatch, refused=("vllm",))
    with pytest.raises(candidates.KeyRefusedError) as refused:
        candidates.list_candidates(
            [_provider("vllm", None, "http://127.0.0.1:8000/v1")], today=DAY_9
        )
    assert str(refused.value) == (
        "http://127.0.0.1:8000/v1 asks for a key and none is saved for vllm: save one with "
        "`iterate setup`, or pass --providers without it"
    )


def test_an_ollama_that_does_not_answer_says_to_start_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    def down(host: str, timeout: float) -> Any:
        raise httpx.ConnectError("refused", request=httpx.Request("GET", f"{host}/api/tags"))

    monkeypatch.setattr("iterate.llm.factory._ollama_tags", down)
    found = candidates.list_candidates([_provider("ollama")], today=DAY_9)
    assert found.providers_out == {
        "ollama": "no Ollama server answers at http://localhost:11434 (ConnectError): start "
        "it with `ollama serve`"
    }


def test_each_lister_is_handed_its_own_providers_key(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    fx.serve_pages(monkeypatch)
    fx.serve_lists(monkeypatch, asked=asked)
    candidates.list_candidates(
        [_provider("openai", "sk-o"), _provider("groq", "gsk-g")], today=DAY_9
    )
    assert asked == ["openai:sk-o", "groq:gsk-g"]


def test_target_model_names_narrow_every_provider_that_serves_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(
        monkeypatch,
        "anthropic",
        "openai",
        named=["claude-haiku-4-5", "gpt-4o-mini", "claude-sonnet-5"],
    )
    # The alias names its dated ID.
    assert _kept(found) == ["claude-sonnet-5", "claude-haiku-4-5-20251001", "gpt-4o-mini"]
    assert found.unmatched == []


def test_an_alias_and_its_dated_id_named_together_are_one_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(
        monkeypatch, "anthropic", named=["claude-haiku-4-5", "claude-haiku-4-5-20251001"]
    )
    assert _kept(found) == ["claude-haiku-4-5-20251001"]
    assert found.unmatched == []


def test_a_name_no_provider_serves_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _found(monkeypatch, "openai", named=["gpt-4o", "gpt-99"])
    assert found.unmatched == ["gpt-99"]


def test_the_pages_of_one_provider_are_read_once_each(monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[str] = []
    _found(monkeypatch, "openai", "groq", fetched=fetched)
    assert fetched.count(api_prices.PAGES["openai"]) == 1
    assert fetched.count(api_prices.PAGES["groq"]) == 1
    # Only priced, listed models get their own page read.
    model_pages = [u for u in fetched if "/docs/models/" in u]
    assert sorted(model_pages) == sorted(
        f"https://developers.openai.com/api/docs/models/{m}.md"
        for m in (
            "gpt-6-luna",
            "gpt-5.4-mini",
            "gpt-5-mini",
            "gpt-4.1-mini",
            "gpt-4.1",
            "gpt-4o-mini",
            "gpt-4o",
            "o3",
        )
    )


def test_settings_a_model_refuses_leave_it_out_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "anthropic")

    def settings(candidate: candidates.Candidate) -> Any:
        return resolve(AskedSettings(effort="none"), candidate.rules, default_cap=64, think_cap=512)

    candidates.settle(found, settings)
    assert _why(found, "claude-opus-5-5") == (
        "--target-effort none: this model cannot turn its thinking off; the lowest effort "
        "it takes is low"
    )
    assert all(c.settings is not None for c in found.kept)
    assert "claude-haiku-5-5" in _kept(found)


def test_settle_raising_anything_but_a_refusal_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _found(monkeypatch, "deepseek")

    def broken(candidate: candidates.Candidate) -> Any:
        raise KeyError("a bug")

    with pytest.raises(KeyError):
        candidates.settle(found, broken)


def test_left_out_lines_group_by_reason_and_name_four(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _found(monkeypatch, "together", budgeted=True)
    lines = candidates.grouped(found.left_out)
    assert lines == [
        "together Prism-ML/Ternary-Bonsai-27B: listed at $0 a token, so no serving price can "
        "hold it",
        "together Qwen/Qwen3.6-Plus, Qwen/Qwen3.7-Max, Qwen/Qwen3.7-Plus, Qwen/Qwen3.8-Flash "
        "(+1 more): a passthrough model: a third party serves it, streaming only, and "
        "Together refuses it under zero data retention",
    ]


# ─── the Claude prune ─────────────────────────────────────────────────────────


_TOOL = ToolSpec(
    name="answer",
    description="the answer",
    parameters={"type": "object", "properties": {"value": {"type": "string"}}},
)


def _shape(name: str) -> candidates.RecordShape:
    sizes = fx.claude_counts()["shapes"][name]
    return candidates.RecordShape(
        system="s" * sizes["system_chars"], record="r" * sizes["record_chars"], tool=_TOOL
    )


def _settled(monkeypatch: pytest.MonkeyPatch, **lists: Any) -> candidates.Found:
    found = _found(monkeypatch, "anthropic", **lists)
    candidates.settle(
        found,
        lambda c: resolve(AskedSettings(), c.rules, default_cap=64, think_cap=512),
    )
    return found


_KEPT = [
    "claude-fable-5-2",
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-opus-4-6",
]


def test_on_short_records_the_14_claude_models_a_key_is_served_become_7(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anthropic's counts of Dec 9 on the tweet_irony probe's record. Opus 4.6 costs more
    than Opus 5 at the starting prompt and less once the prompt has grown as tuning grows
    it: Opus 5's call 1.8x its start."""
    found = _settled(monkeypatch, without=("claude-mythos",))
    assert len(found.kept) == 14
    costs = candidates.prune_claude(found, _shape("short"), fx.counter("short"))
    assert _kept(found) == _KEPT
    opus_5, opus_46 = costs["claude-opus-5"], costs["claude-opus-4-6"]
    assert opus_5.start < opus_46.start
    grown = opus_5.growth_chars
    assert opus_5.start_tokens + opus_5.density * grown == pytest.approx(1.8 * 593)
    assert opus_5.usd(grown) > opus_46.usd(grown) * (1 + candidates.TIE)


def test_with_mythos_listed_its_newest_stays_beside_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No Mythos card or count was read: the fixtures give Mythos Fable's record and
    counts under a line of its own."""
    found = _settled(monkeypatch)
    assert len(found.kept) == 17
    candidates.prune_claude(found, _shape("short"), fx.counter("short"))
    assert sorted(_kept(found)) == sorted([*_KEPT, "claude-mythos-5-2"])
    assert len(found.left_out) == 9


def test_on_long_records_opus_4_6s_older_tokenizer_keeps_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _settled(monkeypatch, without=("claude-mythos",))
    costs = candidates.prune_claude(found, _shape("long"), fx.counter("long"))
    assert sorted(_kept(found)) == sorted(_KEPT)
    # Cheaper than Opus 5 a record even at the starting prompt.
    assert costs["claude-opus-4-6"].start < costs["claude-opus-5"].start


def test_a_pruned_model_is_named_with_the_newer_one_and_both_costs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _settled(monkeypatch, without=("claude-mythos",))
    candidates.prune_claude(found, _shape("short"), fx.counter("short"))
    why = _why(found, "claude-opus-4-7")
    assert why.startswith("an older opus model: claude-")
    assert "costs no more a record on your data (about $" in why
    assert why.endswith("for 1,000 records)")
    assert _why(found, "claude-haiku-4-5-20251001").startswith(
        "an older haiku model: claude-haiku-5-5 costs no more a record"
    )


def test_a_model_whose_count_fails_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _settled(monkeypatch, without=("claude-mythos",))
    candidates.prune_claude(
        found, _shape("short"), fx.counter("short", failing=("claude-sonnet-4-6",))
    )
    assert "claude-sonnet-4-6" in _kept(found)


def test_a_newer_model_within_3_percent_wins_the_tie(monkeypatch: pytest.MonkeyPatch) -> None:
    """On long records Opus 4.6 counts a token more than Opus 4.5 at the same price."""
    found = _settled(monkeypatch, without=("claude-mythos",))
    costs = candidates.prune_claude(found, _shape("long"), fx.counter("long"))
    older, newer = costs["claude-opus-4-5-20251101"], costs["claude-opus-4-6"]
    assert older.start < newer.start <= older.start * (1 + candidates.TIE)
    assert _why(found, "claude-opus-4-5-20251101") == (
        "an older opus model: claude-opus-4-6 costs about the same a record on your data "
        "(0.1% more at most), and a newer model wins a tie within 3%"
    )


def _opus(model: str, day: int, usd_in: float) -> candidates.Candidate:
    from dataclasses import replace
    from datetime import UTC, datetime

    from iterate.core.call_settings import ModelRules
    from iterate.schemas.serving import Host

    row = Host(
        cloud="anthropic",
        name=model,
        kind="api",
        usd_per_1m_in=usd_in,
        usd_per_1m_out=usd_in * 5,
        source="x",
        read_on="2026-12-09",
    )
    return replace(
        candidates.Candidate(
            "anthropic",
            model,
            price=row,
            card={"line": "opus", "id": model},
            created=datetime(2026, 1, day, tzinfo=UTC),
        ),
        settings=resolve(AskedSettings(), ModelRules(), default_cap=64, think_cap=512),
    )


def test_a_tie_is_won_only_by_a_newer_model_still_kept() -> None:
    """Three of one line, each under 3% dearer a record than the one before, listed
    newest first: the newest leaves out the middle one, and the oldest, near 6% cheaper
    than the newest, stays."""
    oldest, middle, newest = (
        _opus("opus-a", 1, 1.0),
        _opus("opus-b", 2, 1.029),
        _opus("opus-c", 3, 1.058),
    )
    found = candidates.Found(kept=[newest, middle, oldest])
    shape = candidates.RecordShape(system="s" * 400, record="r" * 100, tool=_TOOL)

    def count(c: Any, messages: list[Any], tools: list[Any]) -> int:
        return len(messages[0].content) // 4 + 25

    candidates.prune_claude(found, shape, count)
    assert _kept(found) == ["opus-c", "opus-a"]
    assert _why(found, "opus-b") == (
        "an older opus model: opus-c costs about the same a record on your data (2.8% more "
        "at most), and a newer model wins a tie within 3%"
    )


def _two(
    *, older: tuple[int, float], newer: tuple[int, float], usd_out: float = 1.0
) -> tuple[candidates.Found, Any]:
    """An older and a newer model of one line at $1 a million tokens in, each counted at
    its own tool prompt and characters a token."""
    from dataclasses import replace

    rules = {"opus-old": older, "opus-new": newer}
    old, new = _opus("opus-old", 1, 1.0), _opus("opus-new", 2, 1.0)
    priced = [
        replace(c, price=c.price.model_copy(update={"usd_per_1m_out": usd_out}))
        for c in (new, old)
        if c.price is not None
    ]
    sent: list[str] = []

    def count(c: Any, messages: list[Any], tools: list[Any]) -> int:
        sent.append(messages[1].content)
        tool_prompt, density = rules[c.model]
        return tool_prompt + round(density * sum(len(m.content) for m in messages))

    count.sent = sent  # type: ignore[attr-defined]
    return candidates.Found(kept=priced), count


def test_the_prune_prices_a_typical_record_and_sends_only_the_probes() -> None:
    """A newer model with a smaller tool prompt and a denser tokenizer is cheaper on the
    probe's short record and dearer on a long typical one."""
    shape = candidates.RecordShape(system="s" * 100, record="r" * 50, tool=_TOOL)
    found, count = _two(older=(200, 0.25), newer=(100, 0.4))
    candidates.prune_claude(found, shape, count)
    assert _kept(found) == ["opus-new"]

    found, count = _two(older=(200, 0.25), newer=(100, 0.4))
    typical = candidates.RecordShape(**{**shape.__dict__, "typical_chars": 2000})
    costs = candidates.prune_claude(found, typical, count)
    assert _kept(found) == ["opus-new", "opus-old"]
    assert set(count.sent) == {"r" * 50}
    # The raw count stays the probe record's; the price is the typical record's.
    assert costs["opus-old"].tokens_in == 200 + round(0.25 * 150)
    assert costs["opus-old"].start_tokens == pytest.approx(238 + 0.25 * 1950, abs=1)


def test_a_newer_model_cheaper_only_at_the_start_leaves_no_older_one_out() -> None:
    shape = candidates.RecordShape(system="s" * 100, record="r" * 50, tool=_TOOL)
    found, count = _two(older=(200, 0.2), newer=(100, 0.5), usd_out=0.0)
    costs = candidates.prune_claude(found, shape, count)
    old, new = costs["opus-old"], costs["opus-new"]
    assert new.start < old.start
    assert new.usd(new.growth_chars) > old.usd(new.growth_chars) * (1 + candidates.TIE)
    assert _kept(found) == ["opus-new", "opus-old"]


def test_a_cheaper_newer_model_asked_another_way_leaves_no_older_one_out() -> None:
    from dataclasses import replace

    older = _opus("opus-old", 1, 2.0)
    newer = _opus("opus-new", 2, 1.0)
    assert newer.settings is not None
    newer = replace(newer, settings=replace(newer.settings, thinking="adaptive"))
    assert candidates.thinking_class(newer) != candidates.thinking_class(older)
    found = candidates.Found(kept=[newer, older])
    shape = candidates.RecordShape(system="s" * 400, record="r" * 100, tool=_TOOL)
    candidates.prune_claude(found, shape, lambda c, m, t: len(m[0].content) // 4 + 25)
    assert _kept(found) == ["opus-new", "opus-old"]


def test_the_answer_is_sized_on_the_models_own_tokenizer() -> None:
    from dataclasses import replace

    model = _opus("opus-a", 1, 1.0)
    assert model.price is not None
    model = replace(model, price=model.price.model_copy(update={"usd_per_1m_out": 10.0}))
    shape = candidates.RecordShape(system="s" * 100, record="r" * 50, tool=_TOOL)
    cost = candidates.per_record(model, shape, lambda c, m, t: len(m[0].content) // 2 + 10)
    assert cost is not None
    assert cost.density == pytest.approx(0.5)
    assert cost.start == pytest.approx(
        (cost.tokens_in * 1 + candidates.ANSWER_CHARS_FORCED * 0.5 * 10) / 1e6
    )


def test_a_run_that_named_its_models_counts_them_and_leaves_none_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _settled(monkeypatch, without=("claude-mythos",))
    costs = candidates.prune_claude(found, _shape("short"), fx.counter("short"), named=True)
    assert len(found.kept) == 14
    assert len(costs) == 14


def test_a_claude_with_no_release_date_is_never_left_out_as_older(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Models API may give an epoch date for a release date it does not know."""
    from dataclasses import replace

    epoch = factory._released("1970-01-01T00:00:00Z")
    assert epoch is None
    listed = [
        replace(row, created=epoch) if row.id == "claude-opus-4-8" else row
        for row in fx.listed("anthropic", without=("claude-mythos",))
    ]
    fx.serve_pages(monkeypatch)
    found = candidates.list_candidates(
        [_provider("anthropic")], today=DAY_9, lister=lambda p, wait: listed
    )
    candidates.settle(
        found, lambda c: resolve(AskedSettings(), c.rules, default_cap=64, think_cap=512)
    )
    candidates.prune_claude(found, _shape("short"), fx.counter("short"))
    assert "claude-opus-4-8" in _kept(found)
    assert not any("claude-opus-4-8 costs" in (c.left_out_because or "") for c in found.left_out)


def test_a_model_is_pruned_only_against_its_own_line_and_request_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _settled(monkeypatch, without=("claude-mythos",))
    candidates.prune_claude(found, _shape("short"), fx.counter("short"))
    shapes = {c.model: candidates.thinking_class(c) for c in found.kept}
    # Sonnet 5.5 thinks between tools and Sonnet 5 turns it off: both stay.
    assert shapes["claude-sonnet-5-5"] != shapes["claude-sonnet-5"]
    # Haiku 4.5 needs no thinking turned off and Haiku 5.5 turns it off: one shape.
    haiku_45 = next(c for c in found.left_out if c.model == "claude-haiku-4-5-20251001")
    assert candidates.thinking_class(haiku_45) == shapes["claude-haiku-5-5"] == ("forced", "off")


def test_the_grown_prompt_is_grown_with_its_own_words(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def count(candidate: Any, messages: list[Any], tools: list[Any]) -> int:
        seen.append(messages[0].content)
        return 100 + len(messages[0].content) // 4

    found = _settled(monkeypatch, without=("claude-mythos",))
    shape = candidates.RecordShape(system="Say if ironic.", record="x" * 40, tool=_TOOL)
    candidates.per_record(found.kept[0], shape, count)
    start, grown = seen
    assert start == "Say if ironic."
    assert grown.startswith("Say if ironic.\n\nSay if ironic.")
    assert len(grown) + 40 == -(-int(1.8 * (len(start) + 40) * 10) // 10)


def test_a_server_you_run_is_free_on_your_network_and_unpriced_off_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    fx.serve_pages(monkeypatch)
    rows = [SimpleNamespace(id="llama-70b", created=1, model_extra={})]
    monkeypatch.setattr(
        "iterate.llm.factory._list_models",
        lambda provider, timeout, model: [factory._openai_listed(r) for r in rows],
    )
    home = candidates.list_candidates(
        [_provider("vllm", None, "http://192.168.1.4:8000/v1")], today=DAY_9
    )
    assert [(c.model, c.free) for c in home.kept] == [("llama-70b", True)]
    away = candidates.list_candidates(
        [_provider("vllm", None, "https://gateway.example.com/v1")], today=DAY_9, budgeted=True
    )
    assert _why(away, "llama-70b") == (
        "no live price (vllm has no price page iterate reads), so no budget can count it"
    )


def test_an_ollama_name_and_its_latest_tag_are_one_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fx.serve_lists(monkeypatch)
    monkeypatch.setattr(
        "iterate.llm.factory._ollama_tags",
        lambda host, timeout: [{"name": "llama3"}, {"model": "llama3:latest"}],
    )
    found = candidates.list_candidates([_provider("ollama")], today=DAY_9, named=["llama3"])
    assert _kept(found) == ["llama3:latest"]
    assert found.unmatched == []
    both = candidates.list_candidates(
        [_provider("ollama")], today=DAY_9, named=["llama3", "llama3:latest"]
    )
    assert _kept(both) == ["llama3:latest"]
    assert both.unmatched == []


def test_a_lister_that_returns_nothing_lists_nothing() -> None:
    assert factory.list_served(_provider("openai")) == []
