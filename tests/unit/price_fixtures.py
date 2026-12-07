"""A provider's price page as a test reads it, so no test reaches the network."""

from __future__ import annotations

from iterate.core.api_prices import PAGES, NoLivePrice, page_for
from iterate.schemas.serving import Host

# What a test reads as a provider's live price: the per-million rates in and out a page
# listed on 2026-09-30. The real pages are read only by test_api_prices, offline.
LIVE_PRICES: dict[tuple[str, str], tuple[float, float]] = {
    ("openai", "gpt-4o-mini"): (0.15, 0.6),
    ("openai", "gpt-4.1-mini"): (0.4, 1.6),
    ("openai", "gpt-4.1"): (2.0, 8.0),
    ("openai", "gpt-5-nano"): (0.05, 0.4),
    ("openai", "gpt-5-mini"): (0.25, 2.0),
    ("openai", "gpt-5"): (1.25, 10.0),
    ("openai", "gpt-5.6-luna"): (0.2, 1.2),
    ("openai", "gpt-5.6-terra"): (2.0, 12.0),
    ("openai", "gpt-5.6-sol"): (4.0, 20.0),
    ("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo"): (1.04, 1.04),
    ("deepseek", "deepseek-flash"): (0.3, 1.2),
    ("deepseek", "deepseek-v4-pro"): (1.32, 3.96),
    ("anthropic", "claude-haiku-4-5"): (1.0, 5.0),
    ("anthropic", "claude-haiku-4-5-20251001"): (1.0, 5.0),
    ("anthropic", "claude-haiku-5-5"): (0.10, 0.50),
    ("anthropic", "claude-sonnet-5"): (2.0, 10.0),
    ("anthropic", "claude-sonnet-5-5"): (2.0, 10.0),
    ("anthropic", "claude-opus-5"): (5.0, 25.0),
    ("anthropic", "claude-opus-5-5"): (4.0, 20.0),
    ("anthropic", "claude-fable-5-1"): (10.0, 50.0),
    ("groq", "openai/gpt-oss-20b"): (0.075, 0.3),
    ("groq", "openai/gpt-oss-120b"): (0.15, 0.6),
    ("groq", "qwen/qwen3.8-27b"): (0.8, 4.0),
}


def live_price_row(provider: str, model: str, *, client: object = None) -> Host:
    """A provider's page as a test reads it: the rates above, or no price."""
    if provider not in PAGES:
        raise NoLivePrice(f"{provider} has no price page iterate reads")
    rates = LIVE_PRICES.get((provider, model))
    if rates is None:
        raise NoLivePrice(f"the test pages do not list {model} on {provider}")
    return Host(
        cloud=provider,
        name=model,
        kind="api",
        usd_per_1m_in=rates[0],
        usd_per_1m_out=rates[1],
        source=page_for(provider, model),
        read_on="2026-09-30",
    )
