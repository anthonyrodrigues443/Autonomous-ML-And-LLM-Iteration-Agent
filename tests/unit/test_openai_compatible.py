"""Tests for the OpenAI-compatible LLM client.

Offline tests mock the SDK call to prove translation both ways — our types →
OpenAI request, and OpenAI response → ``ChatResponse`` — deterministically, with
no network. A live smoke test exercises a real Ollama call and skips cleanly when
the backend is down (version skew, not pulled, offline, etc.).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

from iterate.core.call_settings import CallSettings
from iterate.core.operating import SUPERVISOR, Harness, OperatingTally, RoleClient
from iterate.llm import openai_compatible
from iterate.llm.factory import build_client
from iterate.llm.openai_compatible import OpenAICompatibleClient
from iterate.schemas.llm import Message, ToolCall, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Callable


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
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    )
    error = {"message": "no", "type": type_, "code": code}
    return RateLimitError(f"Error code: 429 - {error}", response=response, body=error)


@pytest.mark.parametrize(
    ("type_", "code"),
    [
        ("requests", "organization_spend_limit_exceeded"),
        ("requests", "organization_usage_limit_exceeded"),
        ("requests", "project_spend_limit_exceeded"),
        ("requests", "api_key_spend_limit_exceeded"),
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


# ─── a temperature the model refuses ───────────────────────────────

_ASK = [Message(role="user", content="hi")]
_ANTHROPIC_REFUSES = {
    "code": "invalid_request_error",
    "message": "`temperature` is deprecated for this model.",
    "type": "invalid_request_error",
    "param": None,
}
_OPENAI_REFUSES = {
    "message": "Unsupported value: 'temperature' does not support 0.4 with this model. "
    "Only the default (1) value is supported.",
    "type": "invalid_request_error",
    "param": "temperature",
    "code": "unsupported_value",
}
_each_refusal = pytest.mark.parametrize(
    "error", [_ANTHROPIC_REFUSES, _OPENAI_REFUSES], ids=["anthropic", "openai"]
)


def _harness(backend: str = "openai-compatible") -> Any:
    """The harness's own client, as the CLI builds it."""
    address = "https://api.anthropic.com/v1/" if backend == "openai-compatible" else None
    return build_client(backend, model="claude-opus-5-6", base_url=address, api_key="k")


def _wire(
    client: Any,
    answer: Callable[[dict[str, Any]], httpx.Response],
    waits: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Sends the client's requests to ``answer`` through the openai library, which raises
    its own errors for what comes back. Returns the list each body sent is added to; the
    seconds each request may wait for its reply go to ``waits``."""
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if waits is not None:
            waits.append(request.extensions["timeout"]["read"])
        return answer(sent[-1])

    client._client = OpenAI(
        api_key="k",
        base_url="https://x.test/v1",
        timeout=client._client.timeout,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return sent


def _answered() -> httpx.Response:
    message = {"role": "assistant", "content": "ok"}
    return httpx.Response(
        200,
        json={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "claude-opus-5-6",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 7, "total_tokens": 127},
        },
    )


def _refused(error: dict[str, Any]) -> httpx.Response:
    return httpx.Response(400, json={"error": error})


def _refusing(error: dict[str, Any]) -> Callable[[dict[str, Any]], httpx.Response]:
    """A model that answers only a request with no temperature."""
    return lambda body: _refused(error) if "temperature" in body else _answered()


def _temperatures(sent: list[dict[str, Any]]) -> list[float | None]:
    return [body.get("temperature") for body in sent]


def _logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == openai_compatible.__name__]


def _caps(sent: list[dict[str, Any]]) -> list[int | None]:
    return [body.get("max_tokens") for body in sent]


@_each_refusal
def test_a_harness_model_that_takes_no_temperature_has_room_to_think(error: dict[str, Any]) -> None:
    client = _harness()
    sent = _wire(client, _refusing(error))

    for cap in (256, 512, 1024, 4096):
        client.chat(_ASK, temperature=0.4, max_tokens=cap)
    client.chat(_ASK, temperature=0.4)

    assert _caps(sent) == [256, 4352, 4608, 5120, 8192, None]


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(120.0, [120.0, 122.4, 144.0, 230.4]), (600.0, [600.0, 600.0, 600.0, 600.0])],
    ids=["the default", "a longer one set by hand"],
)
def test_the_room_to_think_comes_with_the_time_to_use_it(
    limit: float, expected: list[float]
) -> None:
    client = OpenAICompatibleClient(
        base_url="https://x.test/v1", model="claude-opus-5-6", api_key="k", timeout=limit
    )
    waits: list[float] = []
    sent = _wire(client, _refusing(_ANTHROPIC_REFUSES), waits)

    for cap in (256, 1024, 4096):
        client.chat(_ASK, temperature=0.4, max_tokens=cap)

    assert _caps(sent) == [256, 4352, 5120, 8192]
    assert waits == pytest.approx(expected)


def test_a_model_that_takes_its_temperature_waits_no_longer_than_before() -> None:
    client = OpenAICompatibleClient(
        base_url="https://x.test/v1", model="gpt-4.1", api_key="k", timeout=120.0
    )
    waits: list[float] = []
    _wire(client, lambda body: _answered(), waits)

    client.chat(_ASK, temperature=0.4, max_tokens=8192)

    assert waits == [120.0]


def test_a_request_with_no_cap_is_sent_again_with_none() -> None:
    client = _harness()
    sent = _wire(client, _refusing(_ANTHROPIC_REFUSES))

    client.chat(_ASK, temperature=0.4)

    assert _caps(sent) == [None, None]


def test_a_harness_model_that_takes_its_temperature_keeps_each_cap() -> None:
    client = _harness()
    sent = _wire(client, lambda body: _answered())

    for cap in (256, 512, 1024, 4096):
        client.chat(_ASK, temperature=0.4, max_tokens=cap)

    assert _caps(sent) == [256, 512, 1024, 4096]


@_each_refusal
@pytest.mark.parametrize("backend", ["openai-compatible", "groq"])
def test_a_harness_model_that_refuses_a_temperature_is_sent_none_from_then_on(
    backend: str, error: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    client = _harness(backend)
    sent = _wire(client, _refusing(error))
    tool = ToolSpec(name="add", description="Add two ints.", parameters={"type": "object"})

    first = client.chat(_ASK, tools=[tool], temperature=0.4, max_tokens=256)
    second = client.chat(_ASK, temperature=0.0)

    assert (first.content, second.content) == ("ok", "ok")
    assert _temperatures(sent) == [0.4, None, None]
    kept = {k: v for k, v in sent[0].items() if k != "temperature"}
    assert sent[1] == {**kept, "max_tokens": 256 + 4096}
    assert _logged(caplog) == [
        "claude-opus-5-6 does not take a temperature, so the harness sends it none"
    ]


@pytest.mark.parametrize(
    "error",
    [
        {"message": "invalid temperature: only 1 is allowed for this model"},
        {"message": "invalid temperature: only 1 is allowed for this model", "param": ""},
        {
            "message": "Unsupported parameter: 'temperature' is not supported with this model.",
            "param": "temperature",
            "code": "unsupported_parameter",
        },
    ],
    ids=["no param", "an empty param", "another code"],
)
def test_a_temperature_refused_in_other_words_is_taken_off_too(error: dict[str, Any]) -> None:
    client = _harness()
    sent = _wire(client, _refusing(error))

    assert client.chat(_ASK, temperature=0.4).content == "ok"
    assert _temperatures(sent) == [0.4, None]


def test_a_model_that_takes_its_temperature_is_sent_each_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _harness()
    sent = _wire(client, lambda body: _answered())

    client.chat(_ASK, temperature=0.7)
    client.chat(_ASK, temperature=0.0)

    assert _temperatures(sent) == [0.7, 0.0]
    assert _logged(caplog) == []


def test_a_refused_temperature_is_one_call_in_the_runs_tally() -> None:
    client = _harness()
    sent = _wire(client, _refusing(_ANTHROPIC_REFUSES))
    tally = OperatingTally(Harness("openai-compatible", "anthropic", "claude-opus-5-6"))

    RoleClient(client, SUPERVISOR, tally).chat(_ASK, temperature=0.4)

    assert len(sent) == 2
    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 0, 0)
    assert (counts.tokens_in, counts.tokens_out) == (120, 7)


@_each_refusal
@pytest.mark.parametrize(
    ("provider", "settings"),
    [
        (None, CallSettings(max_tokens=64)),
        ("openai", CallSettings(max_tokens=64)),
        ("groq", CallSettings(max_tokens=64)),
        ("together", None),
    ],
)
def test_the_model_under_tests_refused_temperature_is_raised(
    provider: str | None,
    settings: CallSettings | None,
    error: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no settings too, as a notebook delivered before v0.7 builds it."""
    client = OpenAICompatibleClient(model="m", provider=provider, settings=settings)
    sent = _wire(client, _refusing(error))

    for _ in range(2):
        with pytest.raises(BadRequestError):
            client.chat(_ASK, temperature=0.0)

    assert _temperatures(sent) == [0.0, 0.0]
    assert _logged(caplog) == []


@pytest.mark.parametrize(
    "reply",
    [
        {"json": {"error": {"message": "max_tokens: 64001 > 64000", "param": None}}},
        {"json": {"error": {"message": "`top_p` is deprecated for this model.", "param": None}}},
        {"json": {"error": {"message": "'top_p' beside 'temperature'", "param": "top_p"}}},
        {
            "json": {
                "error": {
                    "message": "tool call validation failed: attempted to call tool "
                    "'temperature_stats' which was not in request.tools",
                    "code": "tool_use_failed",
                    "failed_generation": "<function=temperature_stats>",
                }
            }
        },
        {
            "json": {
                "error": {
                    "message": "Failed to generate JSON. See 'failed_generation'.",
                    "code": "json_validate_failed",
                    "failed_generation": "df['temperature'].mean()",
                }
            }
        },
        {
            "json": {
                "error": {
                    "message": "[{'type': 'value_error', 'loc': ('body',), 'msg': 'Value error', "
                    "'input': {'messages': [], 'model': 'm', 'temperature': 0.4}}]",
                    "param": None,
                }
            }
        },
        {"text": "Bad Request"},
    ],
    ids=[
        "another cause",
        "the same words of another field",
        "another field named",
        "groq made-up tool",
        "outside the message",
        "vllm echo",
        "no json",
    ],
)
def test_a_400_that_is_not_about_the_temperature_is_raised_at_once(
    reply: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    client = _harness()
    sent = _wire(client, lambda body: httpx.Response(400, **reply))

    for _ in range(2):
        with pytest.raises(BadRequestError):
            client.chat(_ASK, temperature=0.4)

    assert _temperatures(sent) == [0.4, 0.4]
    assert _logged(caplog) == []


@_each_refusal
def test_a_400_on_a_request_with_no_temperature_is_raised_at_once(error: dict[str, Any]) -> None:
    """Whether the caller gave none or the refused one was taken off."""
    client = _harness()
    sent = _wire(client, lambda body: _refused(error))

    with pytest.raises(BadRequestError):
        client.chat(_ASK)
    assert _temperatures(sent) == [None]

    with pytest.raises(BadRequestError):
        client.chat(_ASK, temperature=0.4)
    assert _temperatures(sent) == [None, 0.4, None]


def test_the_second_requests_own_error_is_raised_and_the_refusal_is_remembered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    replies = iter(
        [
            _refused(_ANTHROPIC_REFUSES),
            _refused({"message": "prompt is too long: 210000 tokens > 200000 maximum"}),
            _refused(_ANTHROPIC_REFUSES),
        ]
    )
    client = _harness()
    sent = _wire(client, lambda body: next(replies))

    for words in ("prompt is too long", "deprecated"):
        with pytest.raises(BadRequestError, match=words):
            client.chat(_ASK, temperature=0.4)

    assert _temperatures(sent) == [0.4, None, None]
    assert len(_logged(caplog)) == 1


@pytest.mark.parametrize(("status", "tries"), [(404, 1), (422, 1), (429, 3), (529, 3)])
def test_the_same_words_with_another_status_are_raised(
    status: int, tries: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import tenacity

    monkeypatch.setattr(OpenAICompatibleClient._create.retry, "wait", tenacity.wait_none())  # type: ignore[attr-defined]
    client = _harness()
    sent = _wire(client, lambda body: httpx.Response(status, json={"error": _ANTHROPIC_REFUSES}))

    with pytest.raises(APIStatusError) as raised:
        client.chat(_ASK, temperature=0.4)

    assert raised.value.status_code == status
    assert _temperatures(sent) == [0.4] * tries
    assert _logged(caplog) == []


def test_transient_errors_are_tried_again_before_and_after_a_refused_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tenacity

    monkeypatch.setattr(OpenAICompatibleClient._create.retry, "wait", tenacity.wait_none())  # type: ignore[attr-defined]
    busy = {"error": {"message": "overloaded"}}
    replies = iter(
        [
            httpx.Response(529, json=busy),
            _refused(_ANTHROPIC_REFUSES),
            httpx.Response(529, json=busy),
            httpx.Response(529, json=busy),
            _answered(),
        ]
    )
    client = _harness()
    sent = _wire(client, lambda body: next(replies))

    assert client.chat(_ASK, temperature=0.4).content == "ok"
    assert _temperatures(sent) == [0.4, 0.4, None, None, None]


# ─── the harness on OpenAI's older chat models ─────────────────────


@pytest.mark.parametrize("address", [None, "https://eu.api.openai.com/v1"])
def test_openais_older_chat_models_run_the_loop_at_the_standard_tier_with_nothing_stored(
    address: str | None,
) -> None:
    client = build_client("openai", model="gpt-4.1-mini", base_url=address, api_key="k")
    sent = _wire(client, lambda body: _answered())
    tool = ToolSpec(name="add", description="Add two ints.", parameters={"type": "object"})

    client.chat(_ASK, tools=[tool], temperature=0.2, max_tokens=4096)
    client.chat(_ASK)

    bare = {"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "hi"}]}
    openais = {"service_tier": "default", "store": False}
    function = {"name": "add", "description": "Add two ints.", "parameters": {"type": "object"}}
    asked = {"tools": [{"type": "function", "function": function}]}
    assert sent == [
        {**bare, **asked, "temperature": 0.2, "max_tokens": 4096, **openais},
        {**bare, **openais},
    ]


@pytest.mark.parametrize(
    ("tier", "rate"), [("default", 1.0), ("priority", 2.5), ("flex", 0.5), (None, 1.0)]
)
def test_the_loops_calls_to_openai_are_counted_at_the_tier_the_reply_names(
    tier: str | None, rate: float
) -> None:
    client = build_client("openai", model="gpt-4.1-mini", api_key="k")
    reply = {**json.loads(_answered().content), "service_tier": tier}
    _wire(client, lambda body: httpx.Response(200, json=reply))

    usage = client.chat(_ASK).usage

    assert (usage.prompt_tokens, usage.tier, usage.rate) == (120, tier, rate)


def test_an_older_chat_model_that_refuses_its_temperature_is_still_asked_again() -> None:
    client = build_client("openai", model="gpt-4o-search-preview", api_key="k")
    sent = _wire(client, _refusing(_OPENAI_REFUSES))

    assert client.chat(_ASK, temperature=0.4, max_tokens=256).content == "ok"

    assert _temperatures(sent) == [0.4, None]
    assert _caps(sent) == [256, 256 + 4096]
    assert [(body["service_tier"], body["store"]) for body in sent] == [("default", False)] * 2


_NO_STANDARD_TIER = {
    "message": "Invalid `service_tier` argument: The requested service tier is not allowed for "
    "this project.",
    "type": "invalid_request_error",
    "param": "service_tier",
    "code": None,
}


def test_a_project_that_does_not_allow_the_standard_tier_is_asked_at_its_own(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = build_client("openai", model="gpt-4.1-mini", api_key="k")
    flex = {**json.loads(_answered().content), "service_tier": "flex"}
    sent = _wire(
        client,
        lambda body: (
            _refused(_NO_STANDARD_TIER)
            if "service_tier" in body
            else httpx.Response(200, json=flex)
        ),
    )

    used = [client.chat(_ASK, temperature=0.4, max_tokens=256).usage for _ in range(2)]

    first, again, later = sent
    assert first == {**again, "service_tier": "default"}
    assert later == again
    assert (again["store"], again["temperature"], again["max_tokens"]) == (False, 0.4, 256)
    assert [(usage.tier, usage.rate) for usage in used] == [("flex", 0.5)] * 2
    assert _logged(caplog) == [
        "this OpenAI project does not allow the standard tier, so gpt-4.1-mini is asked at the "
        "project's own, and each reply is counted at the tier it names"
    ]


@pytest.mark.parametrize(
    "order", [("service_tier", "temperature"), ("temperature", "service_tier")]
)
def test_a_request_refused_for_its_tier_and_its_temperature_is_sent_without_either(
    order: tuple[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    refusals = {"service_tier": _NO_STANDARD_TIER, "temperature": _OPENAI_REFUSES}
    client = build_client("openai", model="gpt-4o-search-preview", api_key="k")
    sent = _wire(
        client,
        lambda body: next((_refused(refusals[f]) for f in order if f in body), _answered()),
    )

    for _ in range(2):
        assert client.chat(_ASK, temperature=0.4).content == "ok"

    left = [[field for field in order if field in body] for body in sent]
    assert left == [list(order), [order[1]], [], []]
    assert len(_logged(caplog)) == 2


@pytest.mark.parametrize("settings", [None, CallSettings(max_tokens=64)])
def test_the_model_under_tests_refused_tier_is_raised(
    settings: CallSettings | None, caplog: pytest.LogCaptureFixture
) -> None:
    client = OpenAICompatibleClient(model="m", provider="openai", settings=settings)
    sent = _wire(client, lambda body: _refused(_NO_STANDARD_TIER))

    for _ in range(2):
        with pytest.raises(BadRequestError):
            client.chat(_ASK)

    assert [body["service_tier"] for body in sent] == ["default", "default"]
    assert _logged(caplog) == []


def test_a_tier_refused_when_none_was_sent_is_raised_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Another host is never sent one, and OpenAI is not once it has refused it."""
    another, openais = _harness(), build_client("openai", model="gpt-4.1-mini", api_key="k")
    for client, requests in ((another, 1), (openais, 2), (openais, 1)):
        sent = _wire(client, lambda body: _refused(_NO_STANDARD_TIER))
        with pytest.raises(BadRequestError):
            client.chat(_ASK)
        assert len(sent) == requests
    assert len(_logged(caplog)) == 1


@pytest.mark.parametrize(
    "error",
    [
        {"message": "Unknown parameter: 'store'.", "param": "store"},
        {"message": "'store' is not taken beside service_tier.", "param": None},
    ],
    ids=["another field", "words that name it"],
)
def test_openais_refusal_of_anything_else_is_raised_at_once(
    error: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    client = build_client("openai", model="gpt-4.1-mini", api_key="k")
    sent = _wire(client, lambda body: _refused(error))
    for _ in range(2):
        with pytest.raises(BadRequestError):
            client.chat(_ASK, temperature=0.4)
    assert [(body["service_tier"], body["temperature"]) for body in sent] == [("default", 0.4)] * 2
    assert _logged(caplog) == []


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
