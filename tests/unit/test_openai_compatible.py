"""Tests for the OpenAI-compatible LLM client.

Offline tests mock the SDK call to prove translation both ways — our types →
OpenAI request, and OpenAI response → ``ChatResponse`` — deterministically, with
no network. A live smoke test exercises a real Ollama call and skips cleanly when
the backend is down (version skew, not pulled, offline, etc.).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)

from iterate.llm import openai_compatible
from iterate.llm.openai_compatible import OpenAICompatibleClient
from iterate.schemas.llm import Message, ToolCall, ToolSpec


def _client() -> OpenAICompatibleClient:
    return OpenAICompatibleClient(model="test-model")


def _openai_client() -> OpenAICompatibleClient:
    """OpenAI's model under test, whose replies' tier names are priced."""
    return OpenAICompatibleClient(model="test-model", provider="openai")


def _completion(
    *,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    usage: tuple[int, int, int] | None = (5, 1, 6),
    model: str = "test-model",
    finish: str = "stop",
) -> Any:
    """A duck-typed stand-in for an OpenAI ChatCompletion (version-robust)."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(index=0, message=message, finish_reason=finish)
    token_usage = (
        SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=usage[2])
        if usage is not None
        else None
    )
    return SimpleNamespace(choices=[choice], usage=token_usage, model=model)


def _tool_call(name: str, arguments: str, *, kind: str = "function") -> Any:
    return SimpleNamespace(
        id="c1", type=kind, function=SimpleNamespace(name=name, arguments=arguments)
    )


def _patch_create(
    monkeypatch: pytest.MonkeyPatch, client: OpenAICompatibleClient, completion: Any
) -> dict[str, Any]:
    """Replace the SDK call with a stub; return a dict that captures its kwargs."""
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return completion

    monkeypatch.setattr(client._client.chat.completions, "create", fake_create)
    return captured


# ─── outgoing: our types → OpenAI request shape ────────────────────


def test_chat_translates_messages_tools_and_params(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    captured = _patch_create(monkeypatch, client, _completion(content="ok"))

    client.chat(
        [Message(role="user", content="hi")],
        tools=[ToolSpec(name="add", description="Add two ints.", parameters={"type": "object"})],
        temperature=0.0,
        max_tokens=64,
    )

    assert captured["model"] == "test-model"
    assert captured["messages"][0] == {"role": "user", "content": "hi"}
    assert captured["tools"][0] == {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two ints.",
            "parameters": {"type": "object"},
        },
    }
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 64


def test_chat_omits_params_the_caller_did_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    captured = _patch_create(monkeypatch, client, _completion(content="ok"))

    client.chat([Message(role="user", content="hi")])

    assert "tools" not in captured
    assert "temperature" not in captured
    assert "max_tokens" not in captured


def test_chat_serializes_outgoing_tool_calls_to_json(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    captured = _patch_create(monkeypatch, client, _completion(content="ok"))

    client.chat(
        [
            Message(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 2})],
            )
        ]
    )

    sent = captured["messages"][0]["tool_calls"][0]
    assert sent["id"] == "c1"
    assert sent["type"] == "function"
    assert sent["function"]["arguments"] == '{"a": 2}'  # dict -> JSON string on the wire


# ─── incoming: OpenAI response → ChatResponse ──────────────────────


def test_chat_parses_plain_text_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    _patch_create(monkeypatch, client, _completion(content="ok"))

    resp = client.chat([Message(role="user", content="hi")])

    assert resp.content == "ok"
    assert resp.model == "test-model"
    assert resp.finish_reason == "stop"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens) == (
        5,
        1,
        6,
    )
    assert not resp.has_tool_calls


def test_chat_parses_tool_calls_into_dicts(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    completion = _completion(
        content=None, tool_calls=[_tool_call("add", '{"a": 2, "b": 2}')], finish="tool_calls"
    )
    _patch_create(monkeypatch, client, completion)

    resp = client.chat([Message(role="user", content="add 2 and 2")])

    assert resp.has_tool_calls
    assert resp.tool_calls[0].name == "add"
    assert resp.tool_calls[0].arguments == {"a": 2, "b": 2}  # parsed from JSON string


def test_chat_ignores_non_function_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    _patch_create(
        monkeypatch, client, _completion(tool_calls=[_tool_call("thing", "{}", kind="custom")])
    )

    resp = client.chat([Message(role="user", content="x")])

    assert resp.tool_calls == []


def test_chat_handles_empty_tool_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    _patch_create(monkeypatch, client, _completion(tool_calls=[_tool_call("ping", "")]))

    resp = client.chat([Message(role="user", content="x")])

    assert resp.tool_calls[0].arguments == {}


@pytest.mark.parametrize("raw", ["null", "[1, 2]", '"text"', "not json {"])
def test_chat_coerces_non_dict_tool_arguments_to_empty(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    # Groq sends the string "null" for no-arg tools (crashed a live run); weak
    # models can emit non-object or malformed JSON. All must degrade to {}.
    client = _client()
    _patch_create(monkeypatch, client, _completion(tool_calls=[_tool_call("finish", raw)]))

    resp = client.chat([Message(role="user", content="x")])

    assert resp.tool_calls[0].arguments == {}


def test_chat_defaults_usage_to_zero_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    _patch_create(monkeypatch, client, _completion(content="ok", usage=None))

    resp = client.chat([Message(role="user", content="hi")])

    assert resp.usage.total_tokens == 0


@pytest.mark.parametrize(
    ("tier", "rate"),
    [
        ("priority", 2.5),
        ("fast", 2.5),
        ("default", 1.0),
        ("flex", 0.5),
        ("ultrafast", 6.0),
        ("scale", 6.0),
        (None, 1.0),
    ],
)
def test_a_reply_served_on_the_fast_tier_is_counted_at_its_premium(
    monkeypatch: pytest.MonkeyPatch, tier: str | None, rate: float
) -> None:
    """A project can default to Fast without the request asking for it; the reply says
    which tier served it."""
    from openai._models import construct_type
    from openai.types.chat import ChatCompletion

    completion = construct_type(
        type_=ChatCompletion,
        value={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "service_tier": tier,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        },
    )
    client = _openai_client()
    _patch_create(monkeypatch, client, completion)

    usage = client.chat([Message(role="user", content="hi")]).usage

    assert (usage.prompt_tokens, usage.rate) == (5, rate)


def test_a_fast_tier_reply_with_no_usage_still_says_its_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spend counts a reply with no usage at its worst case, at the tier it was
    billed on."""
    from openai._models import construct_type
    from openai.types.chat import ChatCompletion

    completion = construct_type(
        type_=ChatCompletion,
        value={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "service_tier": "priority",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
        },
    )
    client = _openai_client()
    _patch_create(monkeypatch, client, completion)

    usage = client.chat([Message(role="user", content="hi")]).usage

    assert (usage.prompt_tokens, usage.completion_tokens, usage.rate) == (0, 0, 2.5)


def _rate_limited(type_: str, code: str | None) -> RateLimitError:
    import httpx

    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    )
    error = {"message": "no", "type": type_, "code": code}
    return RateLimitError(f"Error code: 429 - {error}", response=response, body=error)


@pytest.mark.parametrize(
    ("type_", "code"),
    [
        ("requests", "organization_spend_limit_exceeded"),
        ("requests", "project_spend_limit_exceeded"),
        ("requests", "credit_balance_exhausted"),
        ("insufficient_quota", "insufficient_quota"),
        ("insufficient_quota", None),
    ],
)
def test_a_spend_limit_is_not_waited_out(
    monkeypatch: pytest.MonkeyPatch, type_: str, code: str | None
) -> None:
    import tenacity

    monkeypatch.setattr(OpenAICompatibleClient._create.retry, "wait", tenacity.wait_none())  # type: ignore[attr-defined]
    client = _client()
    calls: list[dict[str, Any]] = []

    def capped(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise _rate_limited(type_, code)

    monkeypatch.setattr(client._client.chat.completions, "create", capped)

    with pytest.raises(RateLimitError):
        client.chat([Message(role="user", content="hi")])

    assert len(calls) == 1


def test_a_busy_provider_is_still_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    import tenacity

    monkeypatch.setattr(OpenAICompatibleClient._create.retry, "wait", tenacity.wait_none())  # type: ignore[attr-defined]
    client = _client()
    calls: list[dict[str, Any]] = []

    def busy(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise _rate_limited("requests", "rate_limit_exceeded")

    monkeypatch.setattr(client._client.chat.completions, "create", busy)

    with pytest.raises(RateLimitError):
        client.chat([Message(role="user", content="hi")])

    assert len(calls) == 3


def test_every_openai_spend_code_stops_a_prompt_pass_too() -> None:
    from iterate.core import prompt_runtime

    assert openai_compatible._SPEND_LIMIT_CODES <= prompt_runtime._SPEND_LIMIT_CODES


# ─── live smoke: real backend, skips when unavailable ──────────────


@pytest.mark.integration
def test_live_ollama_smoke() -> None:
    client = OpenAICompatibleClient()
    try:
        # Generous budget: qwen3's thinking mode spends tokens before the answer.
        resp = client.chat(
            [Message(role="user", content="Reply with exactly: ok")],
            temperature=0,
            max_tokens=512,
        )
    except (APIConnectionError, APITimeoutError, InternalServerError, NotFoundError) as exc:
        pytest.skip(f"Ollama backend unavailable: {exc}")

    assert resp.model
    assert resp.usage.total_tokens > 0  # a real round-trip happened
