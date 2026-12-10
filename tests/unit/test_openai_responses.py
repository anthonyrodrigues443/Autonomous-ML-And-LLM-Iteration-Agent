"""OpenAI's models that think, over the Responses API: the request one record sends and
the reply read back, through the OpenAI library itself with a fake transport, so the
same tests run on the library line in .venv and on the one CI's fresh install gets."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import OpenAI

from iterate.core.call_settings import CallSettings
from iterate.llm.openai_responses import OpenAIResponsesClient
from iterate.schemas.llm import Message, ToolSpec

_TOOL = ToolSpec(
    name="answer",
    description="Give your answer for this record. Call this exactly once.",
    parameters={
        "type": "object",
        "properties": {"value": {"type": "string", "enum": ["toxic", "clean"]}},
        "required": ["value"],
        "additionalProperties": False,
    },
)
_MESSAGES = [
    Message(role="system", content="Say toxic or clean."),
    Message(role="user", content="hi"),
]
# Effort none, a forced tool, temperature 0: the start of a model that turns thinking off.
_NONE = CallSettings(max_tokens=64, temperature=0.0, thinking="disabled")
# Effort low, the tool left to the model and strict, no temperature: a model that cannot.
_LOW = CallSettings(
    max_tokens=512, temperature=None, effort="low", thinking="adaptive", tool="auto", strict=True
)


def _reply(**over: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "answer",
                "arguments": '{"value": "toxic"}',
                "status": "completed",
            },
        ],
        "service_tier": "default",
        "usage": {
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 40,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 160,
        },
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }
    body.update(over)
    return body


def _client(
    settings: CallSettings, reply: dict[str, Any] | None = None, *, cache_writes: bool = False
) -> tuple[OpenAIResponsesClient, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=reply or _reply())

    client = OpenAIResponsesClient(
        model="gpt-6-luna",
        api_key="sk",
        base_url="https://api.openai.com/v1",
        settings=settings,
        cache_writes=cache_writes,
    )
    client._client = OpenAI(
        api_key="sk",
        base_url="https://api.openai.com/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(answer)),
        max_retries=0,
    )
    return client, sent


def _ask(settings: CallSettings, reply: dict[str, Any] | None = None, **kw: Any) -> Any:
    client, sent = _client(settings, reply, **kw)
    got = client.chat(_MESSAGES, tools=[_TOOL], max_tokens=settings.max_tokens)
    return got, sent[0]


# ─── the request ─────────────────────────────────────────────────────────────


def test_every_request_asks_for_the_standard_tier_and_nothing_stored() -> None:
    for settings in (_NONE, _LOW):
        _, body = _ask(settings)
        assert (body["service_tier"], body["store"]) == ("default", False)


def test_the_system_text_is_a_developer_message_and_never_instructions() -> None:
    _, body = _ask(_NONE)
    assert body["input"] == [
        {"role": "developer", "content": "Say toxic or clean."},
        {"role": "user", "content": "hi"},
    ]
    assert "instructions" not in body


def test_effort_none_sends_its_temperature_and_a_forced_tool() -> None:
    _, body = _ask(_NONE)
    assert body["reasoning"] == {"effort": "none"}
    assert body["temperature"] == pytest.approx(0.0)
    assert body["tool_choice"] == {"type": "function", "name": "answer"}


def test_no_temperature_is_sent_above_effort_none() -> None:
    """The mutation that sends one above none fails here."""
    _, body = _ask(_LOW)
    assert body["reasoning"] == {"effort": "low"}
    assert "temperature" not in body
    assert body["tool_choice"] == "auto"


@pytest.mark.parametrize("settings", [_NONE, _LOW])
def test_strict_is_always_sent_so_responses_never_loosens_the_schema_quietly(
    settings: CallSettings,
) -> None:
    _, body = _ask(settings)
    (tool,) = body["tools"]
    assert tool["strict"] is settings.strict
    assert tool == {
        "type": "function",
        "name": "answer",
        "description": _TOOL.description,
        "parameters": _TOOL.parameters,
        "strict": settings.strict,
    }


def test_one_tool_call_at_most() -> None:
    _, body = _ask(_NONE)
    assert body["parallel_tool_calls"] is False


def test_the_cap_is_max_output_tokens_never_max_tokens() -> None:
    """The mutation that sends max_tokens on Responses fails here."""
    _, body = _ask(_LOW)
    assert body["max_output_tokens"] == 512
    assert "max_tokens" not in body
    assert "max_completion_tokens" not in body


def test_a_cap_under_sixteen_is_sent_at_the_apis_least() -> None:
    client, sent = _client(_NONE)
    client.chat(_MESSAGES, tools=[_TOOL], max_tokens=4)
    assert sent[0]["max_output_tokens"] == 16


def test_caching_is_turned_off_only_on_a_row_with_a_write_price() -> None:
    _, priced = _ask(_NONE, cache_writes=True)
    assert priced["prompt_cache_options"] == {"mode": "explicit"}
    _, free = _ask(_NONE, cache_writes=False)
    assert "prompt_cache_options" not in free


def test_settings_that_say_nothing_of_thinking_send_no_effort() -> None:
    _, body = _ask(CallSettings(max_tokens=64))
    assert "reasoning" not in body


# ─── the reply ───────────────────────────────────────────────────────────────


def test_a_function_call_is_the_answer_and_reasoning_items_are_skipped() -> None:
    got, _ = _ask(_LOW)
    assert [(c.id, c.name, c.arguments) for c in got.tool_calls] == [
        ("call_1", "answer", {"value": "toxic"})
    ]
    assert got.finish_reason == "tool_calls"
    assert got.content is None


def test_a_refusal_is_named_and_no_answer_is_kept() -> None:
    refused = _reply(
        output=[
            {
                "type": "message",
                "id": "m1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "refusal", "refusal": "I can't help with that. toxic"}],
            }
        ]
    )
    got, _ = _ask(_NONE, refused)
    assert got.refusal == "refusal"
    assert (got.tool_calls, got.content, got.finish_reason) == ([], None, "refusal")


def test_a_reply_cut_at_the_cap_is_a_cut_and_its_half_written_call_is_dropped() -> None:
    cut = _reply(
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
        output=[
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "answer",
                "arguments": '{"value": "to',
                "status": "incomplete",
            },
        ],
        usage={
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 512,
            "output_tokens_details": {"reasoning_tokens": 500},
            "total_tokens": 632,
        },
    )
    got, _ = _ask(_LOW, cut)
    assert (got.finish_reason, got.tool_calls, got.thought) == ("length", [], True)
    assert got.usage.thinking_tokens == 500


def test_a_reply_stopped_by_the_content_filter_is_named_as_such() -> None:
    filtered = _reply(status="incomplete", incomplete_details={"reason": "content_filter"})
    got, _ = _ask(_NONE, filtered)
    assert (got.refusal, got.finish_reason, got.tool_calls) == (
        "content_filter",
        "content_filter",
        [],
    )


def test_usage_holds_reasoning_inside_the_output_and_the_cache_fields() -> None:
    reply = _reply(
        usage={
            "input_tokens": 2048,
            "input_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 512},
            "output_tokens": 186,
            "output_tokens_details": {"reasoning_tokens": 150},
            "total_tokens": 2234,
        }
    )
    got, _ = _ask(_LOW, reply)
    usage = got.usage
    # Reasoning is billed as output, so it stays inside the completion tokens.
    assert (usage.prompt_tokens, usage.completion_tokens, usage.thinking_tokens) == (2048, 186, 150)
    assert (usage.cached_tokens, usage.cache_write_tokens) == (1024, 512)
    assert got.thought is True


@pytest.mark.parametrize(
    ("tier", "rate"),
    [
        ("default", 1.0),
        ("priority", 2.5),
        ("fast", 2.5),
        ("flex", 0.5),
        ("ultrafast", 6.0),
        ("scale", 6.0),
    ],
)
def test_each_tier_the_reply_names_has_its_rate(
    tier: str, rate: float, caplog: pytest.LogCaptureFixture
) -> None:
    got, _ = _ask(_NONE, _reply(service_tier=tier))
    assert (got.usage.tier, got.usage.rate) == (tier, rate)
    warned = any("did not ask for" in r.getMessage() for r in caplog.records)
    assert warned is (tier in ("ultrafast", "scale"))


def test_an_item_a_newer_api_adds_is_skipped_not_a_crash() -> None:
    reply = _reply()
    reply["output"].insert(0, {"type": "web_search_call", "id": "ws_1", "status": "completed"})
    got, _ = _ask(_NONE, reply)
    assert [c.name for c in got.tool_calls] == ["answer"]


def test_each_field_is_read_off_a_plain_dict_and_an_extra_field_too() -> None:
    """An older library keeps a newer field as an extra; a reply may come as a dict."""
    client, _ = _client(_LOW)
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "input_tokens_details": {"cache_write_tokens": 2},
        "output_tokens_details": {"reasoning_tokens": 3},
    }
    as_dict = client._to_chat_response(_reply(usage=usage, service_tier="priority"))
    typed = SimpleNamespace(
        status="completed",
        output=[],
        service_tier=None,
        model="gpt-6-luna",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            input_tokens_details=SimpleNamespace(
                cached_tokens=0, model_extra={"cache_write_tokens": 2}
            ),
            output_tokens_details=SimpleNamespace(reasoning_tokens=3),
        ),
        model_extra={"service_tier": "priority"},
    )
    as_extra = client._to_chat_response(typed)
    for got in (as_dict, as_extra):
        assert (got.usage.cache_write_tokens, got.usage.thinking_tokens) == (2, 3)
        assert (got.usage.tier, got.usage.rate) == ("priority", 2.5)


# ─── the library ─────────────────────────────────────────────────────────────


def test_the_openai_floor_takes_every_field_a_responses_request_sends() -> None:
    """openai 1.75.0 is the first release whose responses.create takes service_tier,
    which every request sends: 1.66 to 1.74 raise a TypeError before anything is sent."""
    import inspect
    import tomllib
    from pathlib import Path

    from openai.resources.responses import Responses
    from packaging.requirements import Requirement
    from packaging.version import Version

    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    (floor,) = [
        found
        for found in map(Requirement, project["project"]["dependencies"])
        if found.name == "openai"
    ]
    assert Version("1.74.0") not in floor.specifier
    assert Version("1.75.0") in floor.specifier
    client, _ = _client(_LOW, cache_writes=True)
    body = client.request(_MESSAGES, tools=[_TOOL], max_tokens=512)
    assert set(body) <= set(inspect.signature(Responses.create).parameters)


def _timing_out(
    monkeypatch: pytest.MonkeyPatch, settings: CallSettings
) -> tuple[OpenAIResponsesClient, list[float]]:
    """A client built as the run builds it, whose every request times out; the read
    timeout each request was sent with is kept."""
    import tenacity

    from iterate.llm import openai_responses

    monkeypatch.setattr(OpenAIResponsesClient._create.retry, "wait", tenacity.wait_none())  # type: ignore[attr-defined]
    waited: list[float] = []

    def slow(request: httpx.Request) -> httpx.Response:
        waited.append(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("no answer", request=request)

    def built(**kw: Any) -> OpenAI:
        return OpenAI(**kw, http_client=httpx.Client(transport=httpx.MockTransport(slow)))

    monkeypatch.setattr(openai_responses, "OpenAI", built)
    client = OpenAIResponsesClient(
        model="gpt-6-astra",
        api_key="sk",
        base_url="https://api.openai.com/v1",
        settings=settings,
        timeout=120.0,
    )
    return client, waited


def test_a_request_near_its_cap_is_given_the_time_it_needs_and_never_sent_by_the_library_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thinking request cut by the fixed 120 s would be sent again, each try maybe
    billed with no usage counted: 32,000 tokens out get 900 s, and only tenacity's 3
    tries are made, not the library's 3 inside each."""
    import openai

    deep = CallSettings(
        max_tokens=32_000,
        temperature=None,
        effort="xhigh",
        thinking="adaptive",
        tool="auto",
        strict=True,
    )
    client, waited = _timing_out(monkeypatch, deep)
    with pytest.raises(openai.APITimeoutError):
        client.chat(_MESSAGES, tools=[_TOOL], max_tokens=32_000)
    assert waited == [pytest.approx(900.0)] * 3


def test_a_small_cap_keeps_the_fixed_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import openai

    client, waited = _timing_out(monkeypatch, _LOW)
    with pytest.raises(openai.APITimeoutError):
        client.chat(_MESSAGES, tools=[_TOOL], max_tokens=512)
    assert waited == [pytest.approx(120.0)] * 3
