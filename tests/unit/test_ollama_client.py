"""Tests for OllamaClient — native /api/chat translation, with httpx mocked."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from iterate.core.call_settings import CallSettings
from iterate.llm.base import LLMClient
from iterate.llm.ollama_client import OllamaClient, unreadable_tool_call
from iterate.schemas.llm import Message, ToolSpec
from tests.unit.ollama_fixtures import (
    GARBLED_ANSWER,
    GARBLED_CELLS,
    OTHER_500S,
    UNREADABLE,
    body_of,
    error_of,
    in_turn,
    stand_in,
)

_TOOL = ToolSpec(name="propose_candidate", description="Propose.", parameters={"type": "object"})

_NATIVE_TOOL_REPLY = {
    "model": "qwen3:14b",
    "message": {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_abc",
                "function": {
                    "name": "propose_candidate",
                    "arguments": {"model": "xgboost.XGBClassifier", "params": {"max_depth": 4}},
                },
            }
        ],
    },
    "done_reason": "stop",
    "prompt_eval_count": 389,
    "eval_count": 116,
}


class _FakeResponse:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._data


def _patch_post(
    monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any], captured: dict[str, Any]
) -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> _FakeResponse:
        captured["url"] = url
        captured["payload"] = json
        captured["timeout"] = timeout
        return _FakeResponse(reply)

    monkeypatch.setattr("iterate.llm.ollama_client.httpx.post", fake_post)


def test_satisfies_the_llm_protocol() -> None:
    assert isinstance(OllamaClient(), LLMClient)


def test_disables_thinking_by_default_and_parses_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    _patch_post(monkeypatch, _NATIVE_TOOL_REPLY, captured)

    resp = OllamaClient().chat([Message(role="user", content="hi")], tools=[_TOOL])

    assert captured["url"].endswith("/api/chat")
    assert captured["payload"]["think"] is False
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["tools"][0]["function"]["name"] == "propose_candidate"
    assert resp.has_tool_calls
    call = resp.tool_calls[0]
    assert call.name == "propose_candidate"
    assert call.arguments == {"model": "xgboost.XGBClassifier", "params": {"max_depth": 4}}
    assert call.id == "call_abc"
    assert resp.finish_reason == "tool_calls"


def test_usage_maps_from_native_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_post(monkeypatch, _NATIVE_TOOL_REPLY, {})
    resp = OllamaClient().chat([Message(role="user", content="hi")])
    assert resp.usage.prompt_tokens == 389
    assert resp.usage.completion_tokens == 116
    assert resp.usage.total_tokens == 505


def test_think_true_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    _patch_post(monkeypatch, _NATIVE_TOOL_REPLY, captured)
    OllamaClient(think=True).chat([Message(role="user", content="hi")])
    assert captured["payload"]["think"] is True


def test_temperature_and_max_tokens_map_to_options(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    _patch_post(monkeypatch, _NATIVE_TOOL_REPLY, captured)
    OllamaClient().chat([Message(role="user", content="hi")], temperature=0.2, max_tokens=256)
    assert captured["payload"]["options"]["temperature"] == 0.2
    assert captured["payload"]["options"]["num_predict"] == 256


def test_num_ctx_is_always_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ollama's 4096 default front-truncates long sessions (system prompt + tools
    # dropped first) — the client must always request a real context window.
    captured: dict[str, Any] = {}
    _patch_post(monkeypatch, _NATIVE_TOOL_REPLY, captured)
    OllamaClient().chat([Message(role="user", content="hi")])
    assert captured["payload"]["options"]["num_ctx"] == 16384

    OllamaClient(num_ctx=8192).chat([Message(role="user", content="hi")])
    assert captured["payload"]["options"]["num_ctx"] == 8192


def test_thinking_trace_is_captured_from_the_native_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {
        "model": "gemma4:12b",
        "message": {
            "role": "assistant",
            "content": "",
            "thinking": "First inspect the dtypes, then encode.",
            "tool_calls": [
                {"id": "c1", "function": {"name": "run_cell", "arguments": {"code": "x=1"}}}
            ],
        },
    }
    _patch_post(monkeypatch, reply, {})
    resp = OllamaClient().chat([Message(role="user", content="go")])
    assert resp.thinking == "First inspect the dtypes, then encode."
    assert resp.has_tool_calls  # thinking rides alongside the tool call, not instead of it


def test_plain_content_no_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = {
        "model": "qwen3:14b",
        "message": {"role": "assistant", "content": "hello"},
        "done_reason": "stop",
    }
    _patch_post(monkeypatch, reply, {})
    resp = OllamaClient().chat([Message(role="user", content="hi")])
    assert resp.content == "hello"
    assert not resp.has_tool_calls
    assert resp.finish_reason == "stop"


# ─── a tool call Ollama could not read ───────────────────────────────────────

_ASK = [Message(role="user", content="go")]
_GOOD = (200, json.dumps(_NATIVE_TOOL_REPLY))
# No parser of 0.40.21 says these; one of another version could.
_LATER = ("gemma5: unterminated tool call", "expected '}' in tool call")
# Close to a parser's words, and not about a tool call the model wrote.
_CLOSE = (
    "anthropic: invalid tool schema",
    "invalid tool calls in the request",
    "invalid message before tool call 2",
    "expected 'sha256:' prefix",
    "tool 'answer' is not supported by this model",
    "Failed to parse tool call arguments as JSON: unexpected end of input",
)


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "iterate.llm.ollama_client"]


@pytest.mark.parametrize("body", [*GARBLED_CELLS, GARBLED_ANSWER])
def test_the_harness_asks_the_same_again_for_a_tool_call_ollama_could_not_read(
    body: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sent = stand_in(monkeypatch, in_turn((500, body), _GOOD))

    reply = OllamaClient(model="gemma4:12b").chat(_ASK, tools=[_TOOL], temperature=0.7)

    assert reply.tool_calls[0].name == "propose_candidate"
    assert len(sent) == 2
    assert sent[0] == sent[1]
    assert _lines(caplog) == [
        "gemma4:12b wrote a tool call Ollama could not read; asking again (1 of 2)"
    ]


def test_the_harness_asks_twice_more_at_most_then_raises_ollamas_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sent = stand_in(monkeypatch, in_turn(*((500, body) for body in GARBLED_CELLS)))

    with pytest.raises(httpx.HTTPStatusError) as caught:
        OllamaClient(host="http://localhost:11434", model="gemma4:12b").chat(_ASK, tools=[_TOOL])

    assert len(sent) == 3
    assert caught.value.response.text == GARBLED_CELLS[2]
    assert str(caught.value) == str(error_of(GARBLED_CELLS[2]))
    assert _lines(caplog) == [
        "gemma4:12b wrote a tool call Ollama could not read; asking again (1 of 2)",
        "gemma4:12b wrote a tool call Ollama could not read; asking again (2 of 2)",
    ]


@pytest.mark.parametrize("settings", [None, CallSettings(max_tokens=64)])
def test_the_model_under_test_is_not_asked_again_for_it(
    settings: CallSettings | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sent = stand_in(monkeypatch, in_turn((500, GARBLED_ANSWER)))

    with pytest.raises(httpx.HTTPStatusError):
        OllamaClient(model="gemma4:12b", settings=settings, under_test=True).chat(_ASK)

    assert len(sent) == 1
    assert _lines(caplog) == []


@pytest.mark.parametrize(
    ("status", "said"),
    [
        *((500, said) for said in OTHER_500S),
        (404, "model 'gemma4:12b' not found"),
        (400, "invalid tool call arguments"),
        (503, "server busy, please try again.  maximum pending requests exceeded"),
    ],
)
def test_the_harness_never_asks_again_for_any_other_http_error(
    status: int, said: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sent = stand_in(monkeypatch, in_turn((status, body_of(said))))

    with pytest.raises(httpx.HTTPStatusError) as caught:
        OllamaClient().chat(_ASK)

    assert caught.value.response.status_code == status
    assert len(sent) == 1
    assert _lines(caplog) == []


@pytest.mark.parametrize("before", [[], [(500, GARBLED_ANSWER)]], ids=["first", "asked again"])
@pytest.mark.parametrize(
    "dropped", [httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError]
)
def test_a_dropped_connection_keeps_its_three_attempts(
    dropped: type[httpx.TransportError],
    before: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tenacity

    monkeypatch.setattr(OllamaClient._post.retry, "wait", tenacity.wait_none())  # type: ignore[attr-defined]
    sent = stand_in(monkeypatch, in_turn(*before, *[dropped("dropped")] * 3))

    with pytest.raises(dropped):
        OllamaClient().chat(_ASK)

    assert len(sent) == len(before) + 3


@pytest.mark.parametrize("said", [*UNREADABLE, *_LATER])
def test_an_unreadable_tool_call_is_known_in_its_parsers_words(said: str) -> None:
    wrapped = {"message": said, "type": "api_error", "param": None, "code": None}

    assert unreadable_tool_call(error_of(body_of(said)))
    assert unreadable_tool_call(error_of(json.dumps({"error": wrapped})))
    for status in (400, 503):
        assert not unreadable_tool_call(error_of(body_of(said), status=status))


def test_another_providers_500_in_the_same_words_is_not_ollamas() -> None:
    said = "failed to parse JSON: invalid character '<' looking for beginning of value"
    error = {"message": said, "type": "server_error", "param": None, "code": None}

    assert not unreadable_tool_call(error_of(json.dumps({"error": error})))


@pytest.mark.parametrize(
    "body",
    [
        *map(body_of, (*OTHER_500S, *_CLOSE)),
        "",
        "<html>tool call</html>",
        "[]",
        '{"error":null}',
        '"error"',
    ],
)
def test_no_other_500_reads_as_an_unreadable_tool_call(body: str) -> None:
    assert not unreadable_tool_call(error_of(body))


def test_an_error_with_no_answer_is_not_an_unreadable_tool_call() -> None:
    assert not unreadable_tool_call(httpx.ReadTimeout("expected '{' in tool call"))
    assert not unreadable_tool_call(RuntimeError("expected '{' in tool call"))
