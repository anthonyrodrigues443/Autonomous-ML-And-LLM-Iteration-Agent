"""Each provider's thinking switch, in its own words, on the request one record sends,
and what its reply says of the thinking: through the OpenAI library with a fake
transport for the Chat wire, and Ollama's /api/chat with its post captured."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import OpenAI

from iterate.core.call_settings import (
    THINK_CAP,
    AskedSettings,
    CallSettings,
    Thinks,
    resolve,
    rules_for_run,
)
from iterate.llm import factory
from iterate.llm.ollama_client import OllamaClient
from iterate.llm.openai_compatible import OpenAICompatibleClient
from iterate.llm.openai_responses import OpenAIResponsesClient
from iterate.schemas.llm import Message, ToolSpec

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "settings"
_TOOL = ToolSpec(
    name="answer",
    description="d",
    parameters={"type": "object", "properties": {"value": {"type": "string"}}},
)
_MESSAGES = [Message(role="system", content="sys"), Message(role="user", content="a record")]


def _chat_reply(**message: Any) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": message.pop("finish", "tool_calls"),
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": "answer", "arguments": '{"value": "toxic"}'},
                        }
                    ],
                    **message,
                },
            }
        ],
        "usage": message.pop("usage", None)
        or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _chat(
    provider: str | None,
    settings: CallSettings | None,
    *,
    reply: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=reply or _chat_reply(), headers=headers or {})

    client = OpenAICompatibleClient(
        model="m", base_url="https://x.test/v1", api_key="k", provider=provider, settings=settings
    )
    client._client = OpenAI(
        api_key="k",
        base_url="https://x.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(answer)),
        max_retries=0,
    )
    temperature = settings.temperature if settings is not None else 0.0
    cap = settings.max_tokens if settings is not None else 64
    got = client.chat(_MESSAGES, tools=[_TOOL], temperature=temperature, max_tokens=cap)
    return got, sent[0]


def _off(**over: Any) -> CallSettings:
    return CallSettings(max_tokens=64, thinking="disabled", **over)


def _thinks(effort: str | None, **over: Any) -> CallSettings:
    return CallSettings(
        max_tokens=512,
        temperature=None,
        effort=effort,
        thinking="adaptive",
        tool="auto",
        strict=True,
        **over,
    )


# ─── the Chat wire, provider by provider ─────────────────────────────────────


@pytest.mark.parametrize(
    ("settings", "sent"),
    [(_off(), {"reasoning_effort": "none"}), (_thinks("medium"), {"reasoning_effort": "medium"})],
)
def test_groq_takes_its_reasoning_effort(settings: CallSettings, sent: dict[str, Any]) -> None:
    _, body = _chat("groq", settings)
    assert {k: body[k] for k in sent} == sent
    assert "reasoning_format" not in body
    assert "thinking" not in body


def test_deepseek_turns_thinking_off_with_its_own_switch() -> None:
    _, body = _chat("deepseek", _off())
    assert body["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in body
    assert body["temperature"] == pytest.approx(0.0)


def test_deepseek_thinking_sends_its_level_and_no_temperature() -> None:
    rules = rules_for_run(
        "deepseek",
        "deepseek-flash",
        thinks=Thinks(reasons=True, efforts=("low", "high", "max"), listed=True),
    )
    settings = resolve(AskedSettings(effort="high"), rules, default_cap=64, think_cap=THINK_CAP)
    _, body = _chat("deepseek", settings)
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "high"
    assert "temperature" not in body


@pytest.mark.parametrize(
    ("settings", "sent"),
    [
        (_off(), {"reasoning": {"enabled": False}}),
        (_thinks(None), {"reasoning": {"enabled": True}}),
        (_thinks("max"), {"reasoning_effort": "max"}),
    ],
)
def test_together_takes_its_switch_or_its_level(
    settings: CallSettings, sent: dict[str, Any]
) -> None:
    _, body = _chat("together", settings)
    assert {k: body[k] for k in sent} == sent


@pytest.mark.parametrize("provider", ["groq", "deepseek", "together", "openai", "vllm"])
def test_the_cap_stays_max_tokens_on_the_chat_wire_for_every_provider(provider: str) -> None:
    _, body = _chat(
        provider, _thinks("low") if provider != "openai" else CallSettings(max_tokens=64)
    )
    assert body["max_tokens"] == (64 if provider == "openai" else 512)
    assert "max_completion_tokens" not in body


def test_openai_on_chat_asks_for_the_standard_tier_and_nothing_stored() -> None:
    _, body = _chat("openai", CallSettings(max_tokens=64))
    assert (body["service_tier"], body["store"]) == ("default", False)
    _, groq = _chat("groq", CallSettings(max_tokens=64))
    assert "service_tier" not in groq
    assert "store" not in groq


def test_the_pinned_gpt_4x_request_is_main_s_but_for_the_tier_and_storage() -> None:
    """Day 9's live run sent these keys to gpt-4.1-mini; Day 10 adds the two OpenAI
    request rules and nothing else."""
    recorded = json.loads((FIXTURES / "recorded-gpt-4.1-mini-chat.json").read_text())
    _, body = _chat("openai", CallSettings(max_tokens=64))
    assert sorted(set(body) - {"service_tier", "store"}) == recorded["sent_keys"]
    assert (body["temperature"], body["max_tokens"]) == (
        recorded["temperature"],
        recorded["max_tokens"],
    )


def test_the_harnesss_own_client_sends_nothing_new() -> None:
    _, body = _chat(None, None)
    assert sorted(body) == ["max_tokens", "messages", "model", "temperature", "tools"]


@pytest.mark.parametrize("tier", ["on_demand", "priority", "ultrafast"])
def test_the_harnesss_own_client_prices_no_tier_and_warns_of_none(
    tier: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The harness's calls are never in a spend: a Groq harness's on_demand would read as
    an unknown OpenAI tier, at 6x, with a warning on every reply."""
    reply = _chat_reply()
    reply["service_tier"] = tier
    got, _ = _chat(None, None, reply=reply)
    assert (got.usage.tier, got.usage.rate) == (None, 1.0)
    assert not [r for r in caplog.records if "did not ask for" in r.getMessage()]
    harness = factory.build_client("groq", model="openai/gpt-oss-20b", api_key="gsk")
    assert isinstance(harness, OpenAICompatibleClient)
    assert harness._provider is None


def test_reasoning_tokens_are_read_nested_as_openai_and_deepseek_nest_them() -> None:
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 300,
        "total_tokens": 310,
        "completion_tokens_details": {"reasoning_tokens": 280},
        "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
    }
    got, _ = _chat("deepseek", _thinks("high"), reply=_chat_reply(usage=usage))
    assert (got.usage.thinking_tokens, got.usage.cached_tokens, got.usage.cache_write_tokens) == (
        280,
        4,
        2,
    )
    assert got.thought is True


def test_reasoning_tokens_are_read_flat_as_some_of_togethers_models_give_them() -> None:
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 90,
        "total_tokens": 100,
        "reasoning_tokens": 70,
    }
    got, _ = _chat("together", _thinks(None), reply=_chat_reply(usage=usage))
    assert got.usage.thinking_tokens == 70


def test_groqs_reasoning_text_marks_a_reply_as_thought_though_its_count_reads_0() -> None:
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 64,
        "total_tokens": 74,
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    reply = _chat_reply(usage=usage, reasoning="Let me think about it", finish="length")
    got, _ = _chat("groq", _thinks("low"), reply=reply)
    assert (got.usage.thinking_tokens, got.thought, got.thinking) == (
        0,
        True,
        "Let me think about it",
    )


def test_deepseeks_reasoning_content_marks_a_reply_as_thought() -> None:
    got, _ = _chat("deepseek", _thinks("low"), reply=_chat_reply(reasoning_content="hmm"))
    assert got.thought is True


def test_a_reply_with_no_thinking_is_not_marked() -> None:
    got, _ = _chat("groq", _off())
    assert got.thought is False


def test_groqs_requests_left_today_are_read_from_the_reply_headers() -> None:
    got, _ = _chat("groq", _off(), headers={"x-ratelimit-remaining-requests": "742"})
    assert got.requests_left == 742
    other, _ = _chat(
        "openai", CallSettings(max_tokens=64), headers={"x-ratelimit-remaining-requests": "9"}
    )
    assert other.requests_left is None


# ─── Ollama: think on every call ─────────────────────────────────────────────


def _ollama(
    settings: CallSettings | None, monkeypatch: pytest.MonkeyPatch, **reply: Any
) -> tuple[Any, dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def post(url: str, *, json: dict[str, Any], timeout: float) -> httpx.Response:
        sent.append(json)
        body = {
            "model": "qwen3:14b",
            "message": {"role": "assistant", "content": "toxic", **reply},
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 3,
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr("iterate.llm.ollama_client.httpx.post", post)
    client = OllamaClient(host="http://localhost:11434", model="qwen3:14b", settings=settings)
    got = client.chat(_MESSAGES, tools=[_TOOL], temperature=0.0, max_tokens=64)
    return got, sent[0]


@pytest.mark.parametrize(
    ("settings", "think"),
    [
        (_off(), False),
        (_thinks(None), True),
        (_thinks("high"), "high"),
        (None, False),
        (CallSettings(max_tokens=64), False),
    ],
)
def test_ollama_takes_think_from_the_settings_on_every_call(
    settings: CallSettings | None, think: bool | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, body = _ollama(settings, monkeypatch)
    assert body["think"] == think


def test_thinking_off_sends_think_false_whatever_the_clients_default() -> None:
    """A client built to think, as the harness's coder can be, still sends think false
    at settings that turn thinking off."""
    from iterate.llm.ollama_client import think_for

    assert think_for(_off(), default=True) is False
    assert think_for(CallSettings(max_tokens=64, thinking="between_tools"), default=True) is False


def test_the_ollama_default_request_is_byte_for_byte_mains(monkeypatch: pytest.MonkeyPatch) -> None:
    """Main sent this body for the Ollama default: think false, the cap and temperature
    0 in the options, the context pinned."""
    settings = resolve(
        AskedSettings(),
        rules_for_run("ollama", "gemma4:12b", thinks=_show("gemma4_12b")),
        default_cap=64,
        think_cap=THINK_CAP,
    )
    _, body = _ollama(settings, monkeypatch)
    _, before = _ollama(None, monkeypatch)
    assert json.dumps(body, sort_keys=True) == json.dumps(before, sort_keys=True)
    assert body["think"] is False


def test_an_ollama_reply_with_thinking_text_is_marked_as_thought(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got, _ = _ollama(_thinks(None), monkeypatch, thinking="first, the record")
    assert (got.thought, got.thinking) == (True, "first, the record")
    plain, _ = _ollama(_off(), monkeypatch)
    assert plain.thought is False


def _show(name: str) -> Thinks | None:
    return factory.thinks_of_show(
        json.loads((FIXTURES / "pages" / f"ollama-show-{name}.json").read_text())
    )


# ─── routing ─────────────────────────────────────────────────────────────────


def test_an_openai_model_that_thinks_is_routed_to_responses_and_gpt_4x_stays_on_chat() -> None:
    thinking = factory.build_target_client(
        "openai", model="gpt-6-luna", base_url=None, api_key="sk", settings=_off()
    )
    assert isinstance(thinking, OpenAIResponsesClient)
    assert thinking._cache_writes is True
    older = factory.build_target_client(
        "openai",
        model="gpt-4.1-mini",
        base_url=None,
        api_key="sk",
        settings=CallSettings(max_tokens=64),
    )
    assert isinstance(older, OpenAICompatibleClient)
    groq = factory.build_target_client(
        "groq", model="openai/gpt-oss-20b", base_url=None, api_key="gsk", settings=_thinks("low")
    )
    assert isinstance(groq, OpenAICompatibleClient)
    assert groq._provider == "groq"


def test_a_gateway_in_front_of_openai_is_never_sent_to_responses() -> None:
    client = factory.build_target_client(
        "openai-compatible",
        model="gpt-6-luna",
        base_url="https://gateway.example/v1",
        api_key="k",
        settings=_off(),
    )
    assert isinstance(client, OpenAICompatibleClient)


@pytest.mark.parametrize(
    ("model", "writes"),
    [
        ("gpt-6.2-astra", True),
        ("gpt-6-luna", True),
        ("gpt-5.6-sol", True),
        ("gpt-5.5", False),
        ("gpt-5.4-mini", False),
        ("gpt-4.1", False),
        ("o3", False),
    ],
)
def test_with_no_price_row_cache_writes_are_read_off_the_name(model: str, writes: bool) -> None:
    assert factory.writes_cache(model) is writes


def test_a_price_row_decides_the_cache_over_the_name() -> None:
    client = factory.build_target_client(
        "openai",
        model="gpt-6-luna",
        base_url=None,
        api_key="sk",
        settings=_off(),
        cache_writes=False,
    )
    assert isinstance(client, OpenAIResponsesClient)
    assert client._cache_writes is False


@pytest.mark.parametrize("provider", ["groq", "together", "deepseek"])
def test_a_providers_own_tier_names_are_never_priced_at_openais_rates(provider: str) -> None:
    """Groq names its default tier on_demand: read as OpenAI's, an unknown tier, every
    Groq reply would be counted at 6x."""
    reply = _chat_reply()
    reply["service_tier"] = "on_demand"
    got, _ = _chat(provider, _off(), reply=reply)
    assert (got.usage.tier, got.usage.rate) == (None, 1.0)


def test_openais_tier_on_chat_is_still_priced() -> None:
    reply = _chat_reply()
    reply["service_tier"] = "priority"
    got, _ = _chat("openai", CallSettings(max_tokens=64), reply=reply)
    assert (got.usage.tier, got.usage.rate) == ("priority", 2.5)
