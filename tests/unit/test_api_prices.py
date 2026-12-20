"""A model's price read from its provider's page: the five page layouts, and what a run
is told when a page cannot be read or does not list the model. Offline: every page is
written here or served by a mock transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from iterate.core import api_prices
from iterate.core.api_prices import NoLivePrice, page_for
from iterate.core.api_prices import read as read_live

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit

ANTHROPIC = """---
title: Claude Haiku 4.5
---

Model ID: `claude-haiku-4-5-20251001`

### Model IDs

| Platform | Model ID |
| --- | --- |
| Claude API | `claude-haiku-4-5-20251001` |
| Claude API alias | `claude-haiku-4-5` |
| Amazon Bedrock | `anthropic.claude-haiku-4-5-20251001-v1:0` |

### Pricing

| Feature | Value |
| --- | --- |
| Input | $1 / MTok |
| Output | $5 / MTok |
| [Cache read](https://example.test) | $0.10 / MTok |

### Context
"""

ANTHROPIC_TIERED = """Model ID: `claude-haiku-5-5`

### Model IDs

| Platform | Model ID |
| --- | --- |
| Claude API | `claude-haiku-5-5` |

### Pricing

| Feature | Value |
| --- | --- |
| Input | $0.10 / MTok for prompts up to 100,000 tokens; $0.50 / MTok over |
| Output | $0.50 / MTok for prompts up to 100,000 tokens; $2.50 / MTok over |
"""

OPENAI = """# Pricing

### Standard pricing data

| Model | Short context input | Short context output | Long context input |
| --- | --- | --- | --- |
| gpt-5.6-sol | $5.00 | $30.00 | $10.00 |
| gpt-5.5 (<272K context length) | $5.00 | $30.00 | $10.00 |

| Model | Input | Output | Cached input |
| --- | --- | --- | --- |
| gpt-4o-mini | $0.15 | $0.60 | $0.075 |
| gpt-5-pro | - | - | - |

### Batch pricing data

| Model | Input | Output |
| --- | --- | --- |
| gpt-4o-mini | $0.075 | $0.30 |
| gpt-4.1 | $1.00 | $4.00 |
"""

GROQ = """# Supported Models

## [Production Models](#production-models)

| MODEL ID | SPEED (T/SEC) | PRICE PER 1M TOKENS | CONTEXT WINDOW (TOKENS) |
| --- | --- | --- | --- |
| [![OpenAI](https://x.test/o.svg)GPT OSS 20B](/docs/model/openai/gpt-oss-20b)openai/gpt-oss-20b | 1000 | $0.17 input$0.36 output | 131,072 |
| [![Meta](https://x.test/m.svg)Llama 3.3 70B](/docs/model/llama-3.3-70b-versatile)Enterprisellama-3.3-70b-versatile | 280 | ContactSales | 131,072 |
| [![Acme](https://x.test/a.svg)Acme 7B](/docs/model/acme/acme-7b)Enterpriseacme/acme-7b | 300 | $0.05 input$0.08 output | 131,072 |

## [Preview Models](#preview-models)

| MODEL ID | SPEED (T/SEC) | PRICE PER 1M TOKENS | CONTEXT WINDOW (TOKENS) |
| --- | --- | --- | --- |
| [![Qwen](https://x.test/q.png)Qwen3.8-27B](/docs/model/qwen/qwen3.8-27b)qwen/qwen3.8-27b | 450 | $0.80 input$4.00 output | 131,072 |
"""

TOGETHER = """## Chat models

| Organization | Model name | API model string | Input pricing (per 1M tokens) | Output pricing (per 1M tokens) |
| --- | --- | --- | --- | --- |
| Qwen | Qwen3.5 9B | Qwen/Qwen3.5-9B | \\$0.17 | \\$0.25 |
| Meta | Llama Free | meta-llama/Llama-Free | Free | Free |
| Acme | No Price | acme/no-price | - | - |
"""

DEEPSEEK = """# Models & Pricing

| MODEL | MODEL | MODEL | deepseek-flash(1) | deepseek-v4-pro |
| --- | --- | --- | --- | --- |
| BASE URL | BASE URL | BASE URL | https://api.deepseek.com | https://api.deepseek.com |
| PRICING(2) | 1M INPUT TOKENS / (CACHE HIT) | OFF-PEAK | $0.003 | $0.022 |
| PRICING(2) | 1M INPUT TOKENS / (CACHE HIT) | PEAK | $0.006 | $0.044 |
| PRICING(2) | 1M INPUT TOKENS / (CACHE MISS) | OFF-PEAK | $0.15 | $0.66 |
| PRICING(2) | 1M INPUT TOKENS / (CACHE MISS) | PEAK | $0.3 | $1.32 |
| PRICING(2) | 1M OUTPUT TOKENS | OFF-PEAK | $0.6 | $1.98 |
| PRICING(2) | 1M OUTPUT TOKENS | PEAK | $1.2 | $3.96 |
"""


def _parse(provider: str, page: str, model: str) -> tuple[float, float]:
    return api_prices._PARSERS[provider](page, model, page_for(provider, model))


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-haiku-4-5-20251001"])
def test_claude_is_priced_under_every_name_its_page_gives_the_api(model: str) -> None:
    assert _parse("anthropic", ANTHROPIC, model) == (1.0, 5.0)


def test_claudes_page_is_found_from_its_alias_or_its_dated_name() -> None:
    url = "https://platform.claude.com/docs/en/models/haiku-4-5/overview.md"

    assert page_for("anthropic", "claude-haiku-4-5") == url
    assert page_for("anthropic", "claude-haiku-4-5-20251001") == url


def test_a_tiered_claude_price_is_the_tier_a_prompt_run_is_billed_at() -> None:
    """A prompt run's call is far under the 100,000-token threshold."""
    assert _parse("anthropic", ANTHROPIC_TIERED, "claude-haiku-5-5") == (0.10, 0.50)


def test_a_claude_page_that_does_not_name_the_model_has_no_price_for_it() -> None:
    """Another platform's ID on the page is not the Claude API's."""
    with pytest.raises(NoLivePrice, match="does not name claude-haiku-4-5-v1 as a Claude API"):
        _parse("anthropic", ANTHROPIC, "claude-haiku-4-5-v1")


def test_a_claude_page_with_no_price_table_says_so() -> None:
    page = ANTHROPIC.split("### Pricing")[0]

    with pytest.raises(NoLivePrice, match="no price per million tokens in and out"):
        _parse("anthropic", page, "claude-haiku-4-5")


@pytest.mark.parametrize(
    ("model", "rates"),
    [("gpt-5.6-sol", (5.0, 30.0)), ("gpt-5.5", (5.0, 30.0)), ("gpt-4o-mini", (0.15, 0.60))],
)
def test_openai_is_read_at_its_standard_short_context_rate(
    model: str, rates: tuple[float, float]
) -> None:
    assert _parse("openai", OPENAI, model) == rates


@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-4o-mini-2024-07-18"])
def test_openai_lists_no_standard_price_for_a_batch_only_or_dated_name(model: str) -> None:
    """A dated snapshot can be billed apart from its alias, so it is never read as one."""
    with pytest.raises(NoLivePrice, match=f"does not list {model} at the standard tier"):
        _parse("openai", OPENAI, model)


def test_an_openai_row_with_no_rate_has_no_price() -> None:
    with pytest.raises(NoLivePrice, match="lists gpt-5-pro with no price"):
        _parse("openai", OPENAI, "gpt-5-pro")


@pytest.mark.parametrize(
    ("model", "rates"),
    [("openai/gpt-oss-20b", (0.17, 0.36)), ("qwen/qwen3.8-27b", (0.80, 4.00))],
)
def test_groq_is_read_by_the_id_after_each_link(model: str, rates: tuple[float, float]) -> None:
    assert _parse("groq", GROQ, model) == rates


def test_a_groq_model_sold_by_contract_has_no_price() -> None:
    with pytest.raises(NoLivePrice, match=r"no per-token price \(ContactSales\)"):
        _parse("groq", GROQ, "llama-3.3-70b-versatile")


def test_a_groq_model_with_a_badge_before_its_id_is_still_found() -> None:
    assert _parse("groq", GROQ, "acme/acme-7b") == (0.05, 0.08)


def test_a_model_groq_does_not_list_has_no_price() -> None:
    with pytest.raises(NoLivePrice, match="does not list openai/gpt-oss-120b"):
        _parse("groq", GROQ, "openai/gpt-oss-120b")


def test_together_is_read_by_its_api_string_with_the_escaped_dollar() -> None:
    assert _parse("together", TOGETHER, "Qwen/Qwen3.5-9B") == (0.17, 0.25)
    assert _parse("together", TOGETHER, "meta-llama/Llama-Free") == (0.0, 0.0)


def test_a_together_model_off_serverless_has_no_price() -> None:
    with pytest.raises(NoLivePrice, match="as a serverless model"):
        _parse("together", TOGETHER, "meta-llama/Llama-3.3-70B-Instruct-Turbo")
    with pytest.raises(NoLivePrice, match="no price per million"):
        _parse("together", TOGETHER, "acme/no-price")


@pytest.mark.parametrize(
    ("model", "rates"), [("deepseek-flash", (0.3, 1.2)), ("deepseek-v4-pro", (1.32, 3.96))]
)
def test_deepseek_is_read_at_its_peak_rate_for_input_the_cache_missed(
    model: str, rates: tuple[float, float]
) -> None:
    assert _parse("deepseek", DEEPSEEK, model) == rates


def test_a_legacy_deepseek_name_has_no_price() -> None:
    with pytest.raises(NoLivePrice, match="does not list deepseek-v4-flash"):
        _parse("deepseek", DEEPSEEK, "deepseek-v4-flash")


def _client(answer: Callable[[httpx.Request], httpx.Response], seen: list[httpx.Request]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answer(request)

    return httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=True)


def test_a_live_read_is_a_dated_row_naming_the_page_it_came_from() -> None:
    from iterate.core.prices import today

    seen: list[httpx.Request] = []
    row = read_live(
        "groq",
        "qwen/qwen3.8-27b",
        client=_client(lambda _: httpx.Response(200, text=GROQ), seen),
    )

    assert (row.cloud, row.name, row.kind) == ("groq", "qwen/qwen3.8-27b", "api")
    assert (row.usd_per_1m_in, row.usd_per_1m_out) == (0.80, 4.00)
    assert row.source == "https://console.groq.com/docs/models.md"
    assert row.read_on == today()
    assert [str(r.url) for r in seen] == [row.source]


def test_the_page_is_asked_for_with_no_key() -> None:
    seen: list[httpx.Request] = []
    read_live(
        "deepseek",
        "deepseek-flash",
        client=_client(lambda _: httpx.Response(200, text=DEEPSEEK), seen),
    )

    assert "authorization" not in {name.lower() for name in seen[0].headers}
    assert "x-api-key" not in {name.lower() for name in seen[0].headers}


def test_a_page_that_is_not_there_says_so() -> None:
    """No page for the model is no price for it; it is not a page that is down."""
    with pytest.raises(NoLivePrice, match=r"overview\.md is not there \(HTTP 404\)") as gone:
        read_live(
            "anthropic",
            "claude-nope-9",
            client=_client(lambda _: httpx.Response(404, text="Not found"), []),
        )
    assert not isinstance(gone.value, api_prices.PageUnreadable)


def test_a_page_that_does_not_answer_says_which_host() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(
        api_prices.PageUnreadable, match=r"developers\.openai\.com did not answer \(ConnectError\)"
    ):
        read_live("openai", "gpt-4o-mini", client=_client(refuse, []))


def test_a_page_that_answers_with_an_error_is_unreadable() -> None:
    with pytest.raises(api_prices.PageUnreadable, match="answered HTTP 503"):
        read_live(
            "groq",
            "qwen/qwen3.8-27b",
            client=_client(lambda _: httpx.Response(503, text="busy"), []),
        )


def test_a_claude_name_no_page_could_have_is_refused_before_any_fetch() -> None:
    seen: list[httpx.Request] = []

    with pytest.raises(NoLivePrice, match="not a Claude model name a page could be found by"):
        read_live(
            "anthropic", "claude-../../x", client=_client(lambda _: httpx.Response(200), seen)
        )
    assert seen == []


@pytest.mark.parametrize("provider", ["openai-compatible", "vllm", "ollama"])
def test_a_provider_with_no_page_is_never_fetched(provider: str) -> None:
    seen: list[httpx.Request] = []

    with pytest.raises(NoLivePrice, match=f"{provider} has no price page iterate reads"):
        read_live(provider, "m-x", client=_client(lambda _: httpx.Response(200), seen))
    assert seen == []


def test_a_free_model_is_never_priced_and_a_paid_one_prints_where_its_price_came_from(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from iterate import cli as cli_module
    from iterate.llm import factory

    free = factory.Provider("ollama", base_url="http://localhost:11434")
    assert cli_module._live_price(free, "gemma4:12b", task="t") == (None, None)
    paid = factory.Provider("groq", base_url="https://api.groq.com/openai/v1", api_key="k")
    assert cli_module._live_price(paid, "qwen/qwen3.8-27b", task=None) == (None, None)

    row, why = cli_module._live_price(paid, "qwen/qwen3.8-27b", task="t")

    assert why is None
    assert row is not None
    said = " ".join(capsys.readouterr().out.split())
    assert (
        "price of qwen/qwen3.8-27b on groq: $0.8 in and $4 out per million tokens, read live "
        "from https://console.groq.com/docs/models.md"
    ) in said
    row, why = cli_module._live_price(paid, "llama-3.3-70b", task="t")
    assert row is None
    assert str(why) == "the test pages do not list llama-3.3-70b on groq"


@pytest.mark.parametrize(
    "address",
    ["https://api.openai.com/v1/", "https://API.OPENAI.COM/v1", "https://api.openai.com:443/v1"],
)
def test_the_public_host_spelled_another_way_is_still_the_host_the_page_prices(
    address: str,
) -> None:
    assert api_prices.unpriced_address("openai", address) is None
    assert api_prices.unpriced_address("openai", "https://eu.api.openai.com/v1") == (
        "its page prices https://api.openai.com/v1, not https://eu.api.openai.com/v1, which "
        "can bill more"
    )
