"""Every listed model priced from its provider's page, each page read once and all at the
same time, and what each model's own docs page says of it. Offline: the pages saved on
2026-12-09 are served by a mock transport, or by the run's own page hook."""

from __future__ import annotations

import threading
import time

import httpx
import pytest

from iterate.core import api_prices
from tests.unit import screen_fixtures as fx

pytestmark = pytest.mark.unit

# As the module built it, before the suite's guard stops every page.
_READ_PAGE = api_prices._read_page


@pytest.fixture(autouse=True)
def _pages_through_their_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_prices, "_read_page", _READ_PAGE)


def _client(*, slow: float = 0.0, seen: list[str] | None = None) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if seen is not None:
            seen.append(url)
        time.sleep(slow)
        found = fx.page(url)
        if isinstance(found, api_prices.NoLivePrice):
            return httpx.Response(404, request=request)
        return httpx.Response(200, text=found, request=request)

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_every_model_of_a_one_page_provider_is_priced_from_one_fetch() -> None:
    seen: list[str] = []
    priced = api_prices.read_all(
        "openai",
        ["gpt-4.1-mini", "gpt-4o-mini", "gpt-6-luna", "text-embedding-3-small"],
        pages=api_prices.Pages(_client(seen=seen)),
    )
    assert seen == [api_prices.PAGES["openai"]]
    row = priced["gpt-4.1-mini"]
    assert not isinstance(row, Exception)
    assert (row.usd_per_1m_in, row.usd_per_1m_out) == (0.4, 1.6)
    assert row.source == api_prices.PAGES["openai"]
    assert isinstance(priced["text-embedding-3-small"], api_prices.NotListed)


def test_claude_is_priced_one_page_per_model_fetched_at_the_same_time() -> None:
    models = ["claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2"]
    seen: list[str] = []
    started = time.monotonic()
    priced = api_prices.read_all(
        "anthropic", models, pages=api_prices.Pages(_client(slow=0.2, seen=seen))
    )
    # Four pages at 0.2 s each, read at once rather than in turn.
    assert time.monotonic() - started < 0.6
    assert sorted(seen) == sorted(api_prices.page_for("anthropic", m) for m in models)
    assert {m: (r.usd_per_1m_in, r.usd_per_1m_out) for m, r in priced.items()} == {  # type: ignore[union-attr]
        "claude-haiku-5-5": (0.1, 0.5),
        "claude-opus-5": (5.0, 25.0),
        "claude-sonnet-5-5": (2.0, 10.0),
        "claude-fable-5-2": (8.0, 40.0),
    }


def test_an_alias_and_its_dated_id_read_one_page() -> None:
    seen: list[str] = []
    priced = api_prices.read_all(
        "anthropic",
        ["claude-haiku-4-5-20251001", "claude-haiku-4-5"],
        pages=api_prices.Pages(_client(seen=seen)),
    )
    assert seen == [api_prices.page_for("anthropic", "claude-haiku-4-5")]
    assert all(not isinstance(row, Exception) for row in priced.values())


def test_a_page_that_does_not_answer_fails_each_model_with_why_and_is_asked_once() -> None:
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        raise httpx.ConnectTimeout("slow", request=request)

    pages = api_prices.Pages(httpx.Client(transport=httpx.MockTransport(handle)))
    priced = api_prices.read_all("groq", ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"], pages=pages)
    assert len(calls) == 1
    for row in priced.values():
        assert isinstance(row, api_prices.PageUnreadable)
        assert str(row) == "console.groq.com did not answer (ConnectTimeout)"
    with pytest.raises(api_prices.PageUnreadable):
        pages.get(api_prices.PAGES["groq"])
    assert len(calls) == 1


def test_a_provider_with_no_page_has_no_price_for_any_model() -> None:
    priced = api_prices.read_all("vllm", ["llama"])
    assert str(priced["llama"]) == "vllm has no price page iterate reads"


def test_pages_asked_for_from_several_threads_are_fetched_once() -> None:
    seen: list[str] = []
    pages = api_prices.Pages(_client(slow=0.05, seen=seen))
    url = api_prices.PAGES["deepseek"]
    pages.fetch_all([url])
    threads = [threading.Thread(target=pages.get, args=(url,)) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == [url]


@pytest.mark.parametrize(
    ("model", "reasons", "chat", "tools"),
    [
        ("gpt-4.1-mini", False, True, True),
        ("gpt-4o-mini", False, True, True),
        ("gpt-6-luna", True, True, True),
        ("o3", True, True, True),
    ],
)
def test_an_openai_models_page_says_whether_it_reasons_first(
    model: str, reasons: bool, chat: bool, tools: bool
) -> None:
    read = api_prices.read_model_pages("openai", [model], pages=api_prices.Pages(_client()))[model]
    assert (read.reasons_first, read.chat_completions, read.tool_use) == (reasons, chat, tools)


@pytest.mark.parametrize(
    ("model", "moderation", "tools", "reasons"),
    [
        ("openai/gpt-oss-20b", False, True, True),
        ("qwen/qwen3.8-27b", False, True, True),
        ("openai/gpt-oss-safeguard-20b", True, True, True),
        ("meta-llama/llama-prompt-guard-2-86m", True, False, False),
    ],
)
def test_a_groq_models_page_names_its_capabilities(
    model: str, moderation: bool, tools: bool, reasons: bool
) -> None:
    read = api_prices.read_model_pages("groq", [model], pages=api_prices.Pages(_client()))[model]
    assert (read.moderation, read.tool_use, read.reasons_first) == (moderation, tools, reasons)


def test_a_model_page_that_cannot_be_read_says_why_and_rules_nothing_out() -> None:
    read = api_prices.read_model_pages("openai", ["gpt-99"], pages=api_prices.Pages(_client()))[
        "gpt-99"
    ]
    assert read.unread is not None
    assert "HTTP 404" in read.unread
    assert (read.reasons_first, read.moderation, read.tool_use) == (None, None, None)


def test_claudes_page_says_when_a_model_needs_verification() -> None:
    read = api_prices.read_model_pages(
        "anthropic", ["claude-mythos-5-2", "claude-fable-5-2"], pages=api_prices.Pages(_client())
    )
    assert read["claude-mythos-5-2"].limited is True
    assert read["claude-fable-5-2"].limited is False


def test_a_name_that_is_no_page_path_reads_no_page() -> None:
    assert api_prices.model_page_for("openai", "../../etc/passwd") is None
    assert api_prices.model_page_for("together", "zai-org/GLM-5.3") is None
    assert api_prices.model_page_for("groq", "openai/gpt-oss-20b") == (
        "https://console.groq.com/docs/model/openai/gpt-oss-20b.md"
    )


def test_groqs_preview_section_is_read_from_its_page() -> None:
    preview = api_prices.groq_preview(fx.page(api_prices.PAGES["groq"]))  # type: ignore[arg-type]
    assert "qwen/qwen3.8-27b" in preview
    assert "openai/gpt-oss-20b" not in preview


def test_togethers_chat_table_marks_passthrough_and_free_rows() -> None:
    rows = api_prices.together_chat(fx.page(api_prices.PAGES["together"]))  # type: ignore[arg-type]
    assert len(rows) == 24
    assert all(row.function_calling for row in rows)
    assert sorted(row.model for row in rows if row.passthrough) == [
        "Qwen/Qwen3.6-Plus",
        "Qwen/Qwen3.7-Max",
        "Qwen/Qwen3.7-Plus",
        "Qwen/Qwen3.8-Flash",
        "Qwen/Qwen4-Max",
    ]
    assert [row.model for row in rows if row.free] == ["Prism-ML/Ternary-Bonsai-27B"]


def test_a_model_a_one_page_provider_does_not_list_is_told_from_a_page_that_failed() -> None:
    text = fx.page(api_prices.PAGES["deepseek"])
    assert isinstance(text, str)
    with pytest.raises(api_prices.NotListed):
        api_prices._deepseek(text, "deepseek-chat", "page")
    with pytest.raises(api_prices.NoLivePrice) as no_price:
        api_prices._groq(
            fx.page(api_prices.PAGES["groq"]),  # type: ignore[arg-type]
            "llama-3.3-70b-versatile",
            "page",
        )
    assert not isinstance(no_price.value, api_prices.NotListed)


def test_a_claude_name_no_page_can_be_found_by_is_not_fetched() -> None:
    seen: list[str] = []
    priced = api_prices.read_all(
        "anthropic", ["claude-x/../../y"], pages=api_prices.Pages(_client(seen=seen))
    )
    assert seen == []
    assert "is not a Claude model name a page could be found by" in str(priced["claude-x/../../y"])
