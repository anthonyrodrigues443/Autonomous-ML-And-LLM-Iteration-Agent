"""The candidates of a run that picks, now that OpenAI's models that think are called:
each read from the 32 model pages and the price page saved on 2026-12-10, Pro models
left out unless named, and every other provider's models with the rules its own record
gives."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from iterate.core import api_prices, candidates
from iterate.llm import factory

if TYPE_CHECKING:
    import pytest

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "settings"
DAY = date(2026, 12, 12)
_THINKERS = (
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
    "gpt-6-sol",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.2",
    "gpt-5.1",
)
_PRO = ("gpt-5.5-pro", "gpt-5.4-pro", "gpt-5.2-pro")


def _serve(monkeypatch: pytest.MonkeyPatch, *, pages: dict[str, str] | None = None) -> None:
    def read(url: str, client: object) -> str | api_prices.NoLivePrice:
        if pages and url in pages:
            return pages[url]
        if url == api_prices.PAGES["openai"]:
            return (FIXTURES / "pages" / "openai-pricing.md").read_text()
        if url == api_prices.REASONING_PAGES["groq"]:
            return (FIXTURES / "pages" / "groq-reasoning.md").read_text()
        if url == api_prices.REASONING_PAGES["together"]:
            return (FIXTURES / "pages" / "together-reasoning.md").read_text()
        prefix = "https://developers.openai.com/api/docs/models/"
        path = FIXTURES / "openai-models" / f"{url.removeprefix(prefix).removesuffix('.md')}.md"
        if url.startswith(prefix) and path.exists():
            return path.read_text()
        return api_prices.NoLivePrice(f"{url} is not there (HTTP 404)")

    monkeypatch.setattr(api_prices, "_read_page", read)


def _openai(
    monkeypatch: pytest.MonkeyPatch, served: tuple[str, ...], **kw: Any
) -> candidates.Found:
    _serve(monkeypatch, pages=kw.pop("pages", None))
    provider = factory.Provider(
        "openai", base_url="https://api.openai.com/v1", api_key="sk", key_from="x"
    )
    return candidates.list_candidates(
        [provider],
        lister=lambda p, t: [factory.Listed(m) for m in served],
        today=DAY,
        **kw,
    )


def _why(found: candidates.Found, model: str) -> str:
    (out,) = [c for c in found.left_out if c.model == model]
    return out.left_out_because or ""


def test_every_openai_model_that_thinks_is_a_candidate_and_no_pro_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _openai(monkeypatch, (*_THINKERS, *_PRO, "gpt-4.1"))
    assert [c.model for c in found.kept] == [*_THINKERS, "gpt-4.1"]
    for model in _PRO:
        assert _why(found, model) == (
            "a Pro model: its page says a request may take several minutes; name it in "
            "--target-model to try it"
        )


def test_a_pro_model_named_in_target_model_is_kept_with_a_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _openai(monkeypatch, (*_PRO, "gpt-5.5"), named=["gpt-5.5-pro", "gpt-5.5"])
    assert [c.model for c in found.kept] == ["gpt-5.5-pro", "gpt-5.5"]
    pro = found.kept[0]
    assert pro.flags == ("pro",)
    assert (pro.rules.thinking_off, pro.rules.efforts) == ("cannot", ("medium", "high", "xhigh"))


def test_a_model_that_thinks_with_no_responses_row_is_left_out_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://developers.openai.com/api/docs/models/gpt-6-sol.md"
    page = (FIXTURES / "openai-models" / "gpt-6-sol.md").read_text()
    page = page.replace(
        "| Responses | `v1/responses` | Supported |",
        "| Responses | `v1/responses` | Not supported |",
    )
    found = _openai(monkeypatch, ("gpt-6-sol",), pages={url: page})
    assert found.kept == []
    assert _why(found, "gpt-6-sol") == (
        "a reasoning model its page does not list as served on the Responses API, which "
        "iterate calls OpenAI's reasoning models through"
    )


def test_a_model_that_thinks_with_no_responses_row_at_all_is_left_out_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://developers.openai.com/api/docs/models/gpt-6-sol.md"
    page = (FIXTURES / "openai-models" / "gpt-6-sol.md").read_text()
    row = "| Responses | `v1/responses` | Supported |\n"
    assert row in page
    found = _openai(monkeypatch, ("gpt-6-sol",), pages={url: page.replace(row, "")})
    assert found.kept == []
    assert "does not list as served on the Responses API" in _why(found, "gpt-6-sol")


def test_each_openai_candidate_carries_its_fast_rate_and_cache_write_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _openai(monkeypatch, ("gpt-5.5", "gpt-6-luna", "gpt-4.1"))
    tiers = {c.model: c.tiers for c in found.kept}
    assert tiers["gpt-5.5"] == api_prices.Tiers(fast_rate=2.5)
    assert tiers["gpt-6-luna"] == api_prices.Tiers(fast_rate=2.0, usd_per_1m_cache_write=0.125)
    assert tiers["gpt-4.1"].usd_per_1m_cache_write is None


def test_a_model_page_that_cannot_be_read_is_called_as_one_that_does_not_think(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://developers.openai.com/api/docs/models/gpt-6-luna.md"
    found = _openai(monkeypatch, ("gpt-6-luna",), pages={url: api_prices.PageUnreadable("down")})  # type: ignore[dict-item]
    (luna,) = found.kept
    assert luna.rules.thinking_off == "not_needed"


def test_groqs_candidates_carry_the_levels_its_reasoning_page_gives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit import screen_fixtures as fx

    fx.serve_lists(monkeypatch)
    real = fx.page

    def read(url: str, client: object) -> str | api_prices.NoLivePrice:
        if url == api_prices.REASONING_PAGES["groq"]:
            return (FIXTURES / "pages" / "groq-reasoning.md").read_text()
        return real(url)

    monkeypatch.setattr(api_prices, "_read_page", read)
    provider = factory.Provider(
        "groq", base_url="https://api.groq.com/openai/v1", api_key="g", key_from="x"
    )
    found = candidates.list_candidates([provider], today=DAY)
    rules = {c.model: c.rules for c in found.kept}
    assert (rules["openai/gpt-oss-20b"].thinking_off, rules["openai/gpt-oss-20b"].efforts) == (
        "cannot",
        ("low", "medium", "high"),
    )
    assert rules["qwen/qwen3.8-27b"].thinking_off == "disabled"


def test_togethers_named_hybrids_turn_their_thinking_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit import screen_fixtures as fx

    real = fx.page

    def read(url: str, client: object) -> str | api_prices.NoLivePrice:
        if url == api_prices.REASONING_PAGES["together"]:
            return (FIXTURES / "pages" / "together-reasoning.md").read_text()
        return real(url)

    monkeypatch.setattr(api_prices, "_read_page", read)
    provider = factory.Provider(
        "together", base_url="https://api.together.xyz/v1", api_key="t", key_from="x"
    )
    found = candidates.list_candidates([provider], lister=lambda p, t: [], today=DAY)
    hybrids = [c for c in found.kept if c.rules.thinking_off == "disabled"]
    assert hybrids
    assert all(c.rules.efforts in ((), ("low", "medium", "high", "max")) for c in hybrids)


def test_deepseeks_candidates_carry_the_levels_its_list_gives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tests.unit import screen_fixtures as fx

    monkeypatch.setattr(api_prices, "_read_page", lambda url, client: fx.page(url))
    rows = json.loads((FIXTURES / "pages" / "deepseek-models.json").read_text())["data"]
    listed = [factory._openai_listed(SimpleNamespace(model_extra={}, **row)) for row in rows]
    provider = factory.Provider(
        "deepseek", base_url="https://api.deepseek.com/v1", api_key="d", key_from="x"
    )
    found = candidates.list_candidates([provider], lister=lambda p, t: listed, today=DAY)
    rules = {c.model: c.rules for c in found.kept}
    assert rules
    for model_rules in rules.values():
        assert (model_rules.thinking_off, model_rules.efforts, model_rules.temperature) == (
            "disabled",
            ("low", "high", "max"),
            "off_only",
        )


def test_ollamas_candidates_carry_what_show_says(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = json.loads((FIXTURES / "pages" / "ollama-show-qwen3_14b.json").read_text())
    monkeypatch.setattr(
        "iterate.llm.factory._ollama_tags",
        lambda host, timeout: [
            {"name": "qwen3:14b", "capabilities": ["completion", "tools", "thinking"]}
        ],
    )
    monkeypatch.setattr("iterate.llm.factory._ollama_show", lambda host, model, timeout: shown)
    provider = factory.Provider("ollama", base_url="http://localhost:11434")
    found = candidates.list_candidates([provider], today=DAY)
    (qwen,) = found.kept
    assert (qwen.rules.thinking_off, qwen.rules.levels_known, qwen.rules.own_temperature) == (
        "disabled",
        True,
        0.6,
    )
