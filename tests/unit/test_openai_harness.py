"""The harness on OpenAI's models that think first: what one request sends, what goes back
with a tool call, and the reply read back. Through the OpenAI library itself with a stand-in
for OpenAI behind it, so the same tests run on the library line in .venv and on the one a
fresh install gets."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from openai import (
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from iterate.adapters.compute.kernel import CellResult
from iterate.config import get_settings
from iterate.core.coder import FINISH, RUN_CELL, CodingAgent
from iterate.core.operating import CODER, Harness, HarnessPrice, OperatingTally, RoleClient
from iterate.core.supervisor import Supervisor
from iterate.llm import openai_harness
from iterate.llm.base import LLMClient
from iterate.llm.factory import build_client
from iterate.llm.openai_harness import FailedReplyError, OpenAIHarnessClient
from iterate.llm.openai_responses import chat_response
from iterate.schemas.llm import Message, ToolCall
from tests.unit.test_coder import _dataset, _FakeKernel
from tests.unit.test_supervisor import _baseline, _qa_experiment

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.unit

_ASK = [
    Message(role="system", content="You are the coder."),
    Message(role="user", content="The brief."),
]
_TOOLS = [RUN_CELL, FINISH]


class _OpenAIs:
    """OpenAI's Responses API as its guide tells it for a model that thinks: it refuses
    what that says is refused, and answers what it takes with the next reply given, an
    error among them raised as the connection would. ``takes_plain`` lets a call come back
    as its message tells it, without the thinking. ``waits`` holds the seconds each request
    may wait for its reply, and ``slept`` those the client let pass before each next try."""

    def __init__(self, *replies: Any, takes_plain: bool = False) -> None:
        self.replies = list(replies)
        self.sent: list[dict[str, Any]] = []
        self.refused: list[str] = []
        self.waits: list[float] = []
        self.slept: list[float] = []
        self._takes_plain = takes_plain
        self._thinking_of: dict[str, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.openai.com/v1/responses"
        body = json.loads(request.content)
        with self._lock:
            self.sent.append(body)
            self.waits.append(request.extensions["timeout"]["read"])
            if (why := self._refusal(body)) is not None:
                self.refused.append(why)
                return httpx.Response(400, json={"error": {"message": why, "code": None}})
            reply = self.replies.pop(0)
            if callable(reply):
                self.replies.insert(0, reply)
                reply = reply(body)
            if isinstance(reply, BaseException):
                raise reply
            if isinstance(reply, httpx.Response):
                return reply
            for n, item in enumerate(reply["output"]):
                if item["type"] == "function_call":
                    thought = [i for i in reply["output"][:n] if i["type"] == "reasoning"]
                    self._thinking_of[item["call_id"]] = thought
        return httpx.Response(200, json=reply)

    def _refusal(self, body: dict[str, Any]) -> str | None:
        for name in ("max_tokens", "temperature"):
            if name in body:
                return f"Unsupported parameter: '{name}' is not supported with this model."
        called: list[str] = []
        answered: list[str] = []
        for n, item in enumerate(body["input"]):
            kind, call_id = item.get("type"), item.get("call_id")
            if kind == "function_call":
                called.append(call_id)
                before = body["input"][:n]
                for thought in self._thinking_of.get(call_id, []):
                    if thought not in before and not (self._takes_plain and "id" not in item):
                        return (
                            f"Item '{item.get('id')}' of type 'function_call' was provided "
                            f"without its required 'reasoning' item: '{thought['id']}'."
                        )
            elif kind == "function_call_output":
                answered.append(call_id)
                if call_id not in called:
                    return f"No tool call found for function call output {call_id}."
        missing = [call_id for call_id in called if call_id not in answered]
        return f"No tool output found for function call {missing[0]}." if missing else None


def _thought(n: int) -> dict[str, Any]:
    return {"type": "reasoning", "id": f"rs_{n}", "summary": [], "encrypted_content": f"sealed-{n}"}


def _said(text: str, *, phase: str | None = "final_answer") -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
    }


def _called(n: int, tool: str = "run_cell", **arguments: Any) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{n}",
        "call_id": f"call_{n}",
        "name": tool,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


def _reply(*output: dict[str, Any], **over: Any) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": list(output),
        "service_tier": "default",
        "usage": _used(100, 40, thinking=20),
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        **over,
    }


def _used(
    given: int, written: int, *, cached: int = 0, writes: int = 0, thinking: int = 0
) -> dict[str, Any]:
    return {
        "input_tokens": given,
        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": writes},
        "output_tokens": written,
        "output_tokens_details": {"reasoning_tokens": thinking},
        "total_tokens": given + written,
    }


def _cut(*output: dict[str, Any], **over: Any) -> dict[str, Any]:
    why = {"reason": "max_output_tokens"}
    return _reply(*output, status="incomplete", incomplete_details=why, **over)


def _refused(error: dict[str, Any], status: int = 400) -> httpx.Response:
    return httpx.Response(status, json={"error": error})


def _busy(headers: dict[str, str] | None = None, status: int = 429) -> httpx.Response:
    return httpx.Response(status, headers=headers, json={"error": {"message": "try later"}})


_NO_ANSWER = httpx.ReadTimeout("no answer in time")


def _result(n: int, output: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": f"call_{n}", "output": output}


def _ran(call: ToolCall, result: str) -> list[Message]:
    """All a role sends back of a reply: the call it ran, and what came of it."""
    return [
        Message(role="assistant", tool_calls=[call]),
        Message(role="tool", name=call.name, tool_call_id=call.id, content=result),
    ]


def _kinds(body: dict[str, Any]) -> list[str]:
    return [item.get("type") or item["role"] for item in body["input"]]


def _logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == openai_harness.__name__]


@pytest.fixture
def connect(monkeypatch: pytest.MonkeyPatch) -> Callable[[Any], OpenAIHarnessClient]:
    """The harness's client as the CLI builds it, with ``server`` where OpenAI is. The wait
    before a next try is worked out and not spent."""

    def build(server: Any) -> OpenAIHarnessClient:
        def library(**given: Any) -> OpenAI:
            wire = httpx.Client(transport=httpx.MockTransport(server))
            return OpenAI(**given, http_client=wire)

        monkeypatch.setattr(openai_harness, "OpenAI", library)
        retrying = OpenAIHarnessClient._create.retry  # type: ignore[attr-defined]
        monkeypatch.setattr(retrying, "sleep", server.slept.append)
        client = build_client("openai", model="gpt-6-luna", api_key="k")
        assert isinstance(client, OpenAIHarnessClient)
        return client

    return build


# ─── the request ─────────────────────────────────────────────────────────────


def test_a_request_holds_what_a_model_that_thinks_takes_and_nothing_else(connect: Any) -> None:
    """No temperature though the role gives one, no effort, no include, and nothing said of
    the prompt cache, which is on by default."""
    server = _OpenAIs(_reply(_said("ok")))
    client = connect(server)

    client.chat(_ASK, tools=_TOOLS, temperature=0.4, max_tokens=256)

    assert isinstance(client, LLMClient)
    assert client.model == "gpt-6-luna"
    assert server.sent == [
        {
            "model": "gpt-6-luna",
            "input": [
                {"role": "developer", "content": "You are the coder."},
                {"role": "user", "content": "The brief."},
            ],
            "max_output_tokens": 25_256,
            "store": False,
            "service_tier": "default",
            "tools": [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                    "strict": False,
                }
                for tool in _TOOLS
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }
    ]


def test_with_no_tools_a_request_says_nothing_of_them(connect: Any) -> None:
    server = _OpenAIs(_reply(_said("ok")))
    connect(server).chat(_ASK)
    assert set(server.sent[0]) == {"model", "input", "max_output_tokens", "store", "service_tier"}


def test_what_the_model_said_with_no_call_goes_back_as_its_words(connect: Any) -> None:
    server = _OpenAIs(_reply(_said("ok")))
    turns = [Message(role="assistant", content=said) for said in ("Noted.", "", None)]
    connect(server).chat([*_ASK, *turns, Message(role="user", content="Go on.")])
    assert server.sent[0]["input"][2:] == [
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Go on."},
    ]


@pytest.mark.parametrize(("asked", "sent"), [(None, 29_096), (256, 25_256), (4096, 29_096)])
def test_a_roles_cap_gets_room_to_think_on_top(connect: Any, asked: int | None, sent: int) -> None:
    server = _OpenAIs(_reply(_said("ok")))
    connect(server).chat(_ASK, max_tokens=asked)
    assert server.sent[0]["max_output_tokens"] == sent


@pytest.mark.parametrize(
    ("limit", "waited"), [(120.0, 29_096 * 3600 / 128_000), (3600.0, 3600.0)], ids=["short", "long"]
)
def test_the_room_to_think_comes_with_the_time_to_use_it(
    connect: Any, limit: float, waited: float
) -> None:
    server = _OpenAIs(_reply(_said("ok")))
    connect(server)
    client = OpenAIHarnessClient(
        model="gpt-6-luna", api_key="k", base_url="https://api.openai.com/v1", timeout=limit
    )
    client.chat(_ASK)
    assert server.waits == [pytest.approx(waited)]


def test_the_users_own_limit_on_a_reply_reaches_this_client(
    connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ITERATE_BACKEND_TIMEOUT", "5000")
    get_settings.cache_clear()
    server = _OpenAIs(_reply(_said("ok")))
    try:
        connect(server).chat(_ASK)
    finally:
        get_settings.cache_clear()
    assert server.waits == [5000]


# ─── a project that does not allow the standard tier ─────────────────────────

_NO_STANDARD_TIER = {
    "message": "Invalid `service_tier` argument: The requested service tier is not allowed for "
    "this project.",
    "type": "invalid_request_error",
    "param": "service_tier",
    "code": None,
}
_TIER_LINE = (
    "this OpenAI project does not allow the standard tier, so gpt-6-luna is asked at the "
    "project's own, and each reply is counted at the tier it names"
)


def test_a_project_that_does_not_allow_the_standard_tier_is_asked_at_its_own(
    connect: Any, caplog: pytest.LogCaptureFixture
) -> None:
    server = _OpenAIs(
        _refused(_NO_STANDARD_TIER),
        _reply(_said("one"), service_tier="flex"),
        _reply(_said("two"), service_tier="priority"),
    )
    client = connect(server)

    used = [client.chat(_ASK).usage for _ in range(2)]

    first, again, later = server.sent
    assert first == {**again, "service_tier": "default"}
    assert "service_tier" not in again
    assert later == again
    assert [(usage.tier, usage.rate) for usage in used] == [("flex", 0.5), ("priority", 2.5)]
    assert _logged(caplog) == [_TIER_LINE]


def test_a_tier_refused_when_none_was_sent_is_raised(connect: Any) -> None:
    server = _OpenAIs(lambda body: _refused(_NO_STANDARD_TIER))
    client = connect(server)
    for sent in (2, 3):
        with pytest.raises(BadRequestError, match="not allowed for this project"):
            client.chat(_ASK)
        assert len(server.sent) == sent


# ─── what goes back with a call ──────────────────────────────────────────────


def test_a_call_goes_back_with_everything_its_reply_held(connect: Any) -> None:
    """In the order OpenAI sent it: the sealed thinking, the text with its phase, and an
    item of a type no library knows yet. The role sends back the call alone."""
    newer = {"type": "a_newer_item", "id": "new_1", "content": "text", "steps": [{"n": 1}, None]}
    came = [
        _thought(1),
        _said("I will look first.", phase="commentary"),
        newer,
        _thought(2),
        _called(1, code="print(1)"),
    ]
    server = _OpenAIs(_reply(*came), _reply(_thought(3), _said("done")))
    client = connect(server)

    (call,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    client.chat([*_ASK, *_ran(call, "1")], tools=_TOOLS)

    assert server.sent[1]["input"][2:] == [*came, _result(1, "1")]
    assert server.refused == []


def test_an_item_newer_than_the_library_is_kept_with_no_warning(
    connect: Any, recwarn: pytest.WarningsRecorder
) -> None:
    newer = {"type": "a_newer_item", "id": "new_1", "content": "text", "steps": [{"n": 1}, None]}
    client = connect(_OpenAIs(_reply(_thought(1), newer, _called(1, code="a"))))
    recwarn.clear()
    client.chat(_ASK, tools=_TOOLS)
    assert [str(warned.message) for warned in recwarn] == []


@pytest.mark.parametrize(
    "changed",
    [{"arguments": {"code": "print(2)"}}, {"name": "finish"}],
    ids=["other arguments", "another name"],
)
def test_a_call_that_no_longer_says_what_the_reply_said_goes_back_as_it_is_now(
    connect: Any, changed: dict[str, Any]
) -> None:
    """With no item id, and none of the thinking behind the call the model wrote."""
    server = _OpenAIs(
        _reply(_thought(1), _called(1, code="print(1)")), _reply(_said("ok")), takes_plain=True
    )
    client = connect(server)

    (call,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    call = call.model_copy(update=changed)
    client.chat([*_ASK, *_ran(call, "2")], tools=_TOOLS)

    assert server.sent[1]["input"][2:] == [
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": call.name,
            "arguments": json.dumps(call.arguments),
        },
        _result(1, "2"),
    ]


def test_a_call_this_client_never_saw_goes_back_from_its_message(connect: Any) -> None:
    server = _OpenAIs(_reply(_said("ok")))
    call = ToolCall(id="call_7", name="run_cell", arguments={"code": "print(1)"})
    turn = [
        Message(role="assistant", content="I will look.", tool_calls=[call]),
        _ran(call, "1")[1],
    ]

    connect(server).chat([*_ASK, *turn], tools=_TOOLS)

    assert server.sent[0]["input"][2:] == [
        {"role": "assistant", "content": "I will look."},
        {
            "type": "function_call",
            "call_id": "call_7",
            "name": "run_cell",
            "arguments": '{"code": "print(1)"}',
        },
        _result(7, "1"),
    ]


@pytest.mark.parametrize("ran", [0, 1])
def test_a_reply_with_two_calls_goes_back_whole_with_a_result_for_each(
    connect: Any, ran: int
) -> None:
    """A role runs one call of a reply and sends that one back. OpenAI refuses a call with
    no result, so the other is said not to have run."""
    came = [_thought(1), _called(1, code="a"), _called(2, code="b")]
    server = _OpenAIs(_reply(*came), _reply(_said("ok")))
    client = connect(server)

    call = client.chat(_ASK, tools=_TOOLS).tool_calls[ran]
    client.chat([*_ASK, *_ran(call, "it ran")], tools=_TOOLS)

    not_run = _result(2 - ran, "not run: one tool call is run at a time")
    assert server.sent[1]["input"][2:] == [*came, not_run, _result(1 + ran, "it ran")]
    assert server.refused == []


def test_a_call_with_no_result_in_the_conversation_is_given_one(connect: Any) -> None:
    server = _OpenAIs(_reply(_thought(1), _called(1, code="a")), _reply(_said("ok")))
    client = connect(server)

    (call,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    stopped = [
        *_ASK,
        Message(role="assistant", tool_calls=[call]),
        Message(role="user", content="?"),
    ]
    client.chat(stopped, tools=_TOOLS)

    assert _kinds(server.sent[1])[2:] == [
        "reasoning",
        "function_call",
        "function_call_output",
        "user",
    ]
    assert server.refused == []


def test_only_the_newest_replies_are_kept(connect: Any) -> None:
    kept = openai_harness._KEPT_CALLS
    asked = iter(range(kept + 1))
    server = _OpenAIs(
        lambda body: (
            _reply(_thought(n := next(asked)), _called(n, code=str(n)))
            if len(body["input"]) == 2
            else _reply(_said("ok"))
        ),
        takes_plain=True,
    )
    client = connect(server)

    calls = [client.chat(_ASK, tools=_TOOLS).tool_calls[0] for _ in range(kept + 1)]
    for call in (calls[0], calls[1], calls[-1]):
        client.chat([*_ASK, *_ran(call, "")], tools=_TOOLS)

    assert [_kinds(body)[2] for body in server.sent[-3:]] == [
        "function_call",
        "reasoning",
        "reasoning",
    ]
    assert len(client._kept) == kept


def test_two_threads_on_one_client_each_get_their_own_thinking_back(connect: Any) -> None:
    """Thirty turns each. The server refuses a call that comes back without the thinking it
    left with."""

    def answer(body: dict[str, Any]) -> dict[str, Any]:
        n = int(body["input"][1]["content"]) + len(body["input"])
        return _reply(_thought(n), _called(n, code=str(n)))

    server = _OpenAIs(answer)
    client = connect(server)
    talks = [[_ASK[0], Message(role="user", content=str(start))] for start in (0, 1000)]
    together = threading.Barrier(2)
    failed: list[BaseException] = []

    def talk(messages: list[Message]) -> None:
        together.wait()
        try:
            for _ in range(30):
                (call,) = client.chat(messages, tools=_TOOLS).tool_calls
                messages += _ran(call, call.arguments["code"])
        except BaseException as exc:
            failed.append(exc)

    threads = [threading.Thread(target=talk, args=(messages,)) for messages in talks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert (failed, server.refused, len(server.sent)) == ([], [], 60)
    for messages in talks:
        body = [b for b in server.sent if b["input"][1]["content"] == messages[1].content][-1]
        assert _kinds(body)[2:] == ["reasoning", "function_call", "function_call_output"] * 29


# ─── thinking OpenAI cannot read back ────────────────────────────────────────

_PLAIN_1 = {
    "type": "function_call",
    "call_id": "call_1",
    "name": "run_cell",
    "arguments": '{"code": "a"}',
}
# The first is OpenAI's own answer, met on 2026-12-23.
_UNREADABLE = [
    (
        400,
        {
            "code": "invalid_encrypted_content",
            "param": None,
            "message": "The encrypted content for item rs_1 could not be verified. Reason: "
            "Encrypted content could not be decrypted or parsed.",
        },
    ),
    (400, {"code": "invalid_encrypted_content", "message": "It could not be verified."}),
    (400, {"code": None, "message": "Encrypted content could not be decrypted or parsed."}),
    (400, {"param": "input[2].encrypted_content", "message": "Invalid value."}),
    (400, {"code": None, "message": "Item 'rs_1' was provided without the item after it."}),
    (404, {"code": None, "message": "Item with id 'rs_1' not found."}),
]
_THINKING_LINE = (
    "OpenAI could not read back the thinking gpt-6-luna sent with an earlier tool call, so it "
    "was asked again without it"
)


@pytest.mark.parametrize(
    ("status", "error"),
    _UNREADABLE,
    ids=["OpenAI's own", "its code", "its content", "its field", "its id", "its id, not found"],
)
def test_thinking_openai_cannot_read_is_left_out_and_asked_once_more(
    connect: Any, status: int, error: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    refusal = _refused(error, status)
    server = _OpenAIs(
        _reply(_thought(1), _called(1, code="a")),
        refusal,
        _reply(_thought(2), _called(2, code="b")),
        refusal,
        _reply(_said("ok")),
        takes_plain=True,
    )
    client = connect(server)

    (first,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    talk = [*_ASK, *_ran(first, "1")]
    (second,) = client.chat(talk, tools=_TOOLS).tool_calls
    assert _kinds(server.sent[1])[2:] == ["reasoning", "function_call", "function_call_output"]
    assert server.sent[2] == {
        **server.sent[1],
        "input": [*server.sent[0]["input"], _PLAIN_1, _result(1, "1")],
    }

    talk += _ran(second, "2")
    assert client.chat(talk, tools=_TOOLS).content == "ok"
    assert len(server.sent) == 5
    assert "reasoning" not in _kinds(server.sent[4])
    assert _logged(caplog) == [_THINKING_LINE]


def test_every_earlier_reply_in_a_refused_talk_loses_its_thinking(connect: Any) -> None:
    """The refusal names one item, and the others were sealed for the same key."""
    server = _OpenAIs(
        _reply(_thought(1), _called(1, code="a")),
        _reply(_thought(2), _called(2, code="b")),
        _refused(_UNREADABLE[0][1]),
        _reply(_said("ok")),
        takes_plain=True,
    )
    client = connect(server)
    talk = [*_ASK]

    for output in ("1", "2"):
        (call,) = client.chat(talk, tools=_TOOLS).tool_calls
        talk += _ran(call, output)
    client.chat(talk, tools=_TOOLS)

    assert [_kinds(body).count("reasoning") for body in server.sent] == [0, 1, 2, 0]


def test_only_the_refused_requests_own_thinking_is_dropped_and_all_of_it(connect: Any) -> None:
    """The refused reply held two calls, of which the second ran."""
    refusal = _refused(_UNREADABLE[0][1])
    server = _OpenAIs(
        _reply(_thought(1), _called(1, code="a"), _called(2, code="b")),
        _reply(_thought(3), _called(3, code="c")),
        refusal,
        _reply(_said("ok")),
        _reply(_said("ok")),
        takes_plain=True,
    )
    client = connect(server)

    refused, other = (client.chat(_ASK, tools=_TOOLS).tool_calls[-1] for _ in range(2))
    client.chat([*_ASK, *_ran(refused, "2")], tools=_TOOLS)
    client.chat([*_ASK, *_ran(other, "3")], tools=_TOOLS)

    kinds = [_kinds(body)[2:] for body in server.sent[2:]]
    calls = ["function_call", "function_call_output"]
    assert kinds == [
        ["reasoning", "function_call", *calls, "function_call_output"],
        calls,
        ["reasoning", *calls],
    ]


# What OpenAI answers a prompt its usage policy flags: the link names the reasoning guide.
_FLAGGED = {
    "message": "Invalid prompt: your prompt was flagged as potentially violating our usage "
    "policy. Please try again with a different prompt: "
    "https://platform.openai.com/docs/guides/reasoning#advice-on-prompting",
    "type": "invalid_request_error",
    "param": None,
    "code": "invalid_prompt",
}
_NOT_ALLOWED = {"message": "This key may not use reasoning or its encrypted content."}


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, {"message": "Invalid schema for function 'a'."}),
        (400, _FLAGGED),
        (
            400,
            {
                "message": "No tool output found for function call call_9.",
                "param": "input",
                "code": "validation_error",
            },
        ),
        (401, _NOT_ALLOWED),
        (403, _NOT_ALLOWED),
        (403, _NO_STANDARD_TIER),
        (
            400,
            {
                "message": "Unknown parameter: 'filters_applied'.",
                "param": "filters_applied",
                "code": "unknown_parameter",
            },
        ),
    ],
    ids=[
        "a tool",
        "a flagged prompt",
        "a call",
        "the key",
        "the project",
        "the project's tier",
        "a field with rs_ in its name",
    ],
)
def test_a_refusal_about_anything_else_is_raised_and_nothing_is_dropped(
    connect: Any, status: int, error: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    server = _OpenAIs(
        _reply(_thought(1), _called(1, code="a")), _refused(error, status), _reply(_said("ok"))
    )
    client = connect(server)

    (call,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    talk = [*_ASK, *_ran(call, "1")]
    with pytest.raises(APIStatusError) as raised:
        client.chat(talk, tools=_TOOLS)
    assert raised.value.status_code == status
    assert error["message"] in str(raised.value)
    assert len(server.sent) == 2
    assert _logged(caplog) == []

    client.chat(talk, tools=_TOOLS)
    assert server.sent[2] == server.sent[1]


def test_a_request_with_no_thinking_in_it_is_never_asked_again_for_it(connect: Any) -> None:
    server = _OpenAIs(_refused(_UNREADABLE[0][1]))
    with pytest.raises(BadRequestError):
        connect(server).chat(_ASK, tools=_TOOLS)
    assert len(server.sent) == 1


@pytest.mark.parametrize("tier_first", [True, False])
def test_a_request_refused_for_its_tier_and_for_its_thinking_is_sent_without_either(
    connect: Any, tier_first: bool, caplog: pytest.LogCaptureFixture
) -> None:
    refusals = [_refused(_NO_STANDARD_TIER), _refused(_UNREADABLE[0][1])]
    server = _OpenAIs(
        _reply(_thought(1), _called(1, code="a")),
        *(refusals if tier_first else refusals[::-1]),
        _reply(_said("ok")),
        takes_plain=True,
    )
    client = connect(server)

    (call,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    assert client.chat([*_ASK, *_ran(call, "1")], tools=_TOOLS).content == "ok"

    asked = [("service_tier" in body, "reasoning" in _kinds(body)) for body in server.sent[1:]]
    assert asked == [(True, True), (not tier_first, tier_first), (False, False)]
    lines = [_TIER_LINE, _THINKING_LINE]
    assert _logged(caplog) == (lines if tier_first else lines[::-1])


def test_a_second_refusal_is_raised(connect: Any) -> None:
    refusal = _refused(_UNREADABLE[0][1])
    server = _OpenAIs(_reply(_thought(1), _called(1, code="a")), refusal, refusal, takes_plain=True)
    client = connect(server)
    (call,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    with pytest.raises(BadRequestError):
        client.chat([*_ASK, *_ran(call, "1")], tools=_TOOLS)
    assert len(server.sent) == 3


# ─── the reply ───────────────────────────────────────────────────────────────


def test_a_reply_is_its_text_its_call_and_what_it_used(connect: Any) -> None:
    used = _used(2000, 300, cached=1200, writes=700, thinking=250)
    output = [
        _thought(1),
        _said("I will look first.", phase="commentary"),
        _said("Let me ", phase=None),
        _said("look."),
        _called(1, code="a"),
    ]
    got = connect(_OpenAIs(_reply(*output, usage=used, service_tier="priority"))).chat(_ASK)

    assert got.content == "Let me look."
    assert got.tool_calls == [ToolCall(id="call_1", name="run_cell", arguments={"code": "a"})]
    assert (got.model, got.finish_reason, got.refusal, got.thought) == (
        "gpt-6-luna",
        "tool_calls",
        None,
        True,
    )
    usage = got.usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (2000, 300, 2300)
    assert (usage.cached_tokens, usage.cache_write_tokens, usage.thinking_tokens) == (
        1200,
        700,
        250,
    )
    assert (usage.tier, usage.rate) == ("priority", 2.5)


_NOTE = _said("I will read run 3.", phase="commentary")


@pytest.mark.parametrize(
    ("output", "text"),
    [
        ([_thought(1), _NOTE, _called(1, code="a")], None),
        ([_NOTE, _said("It scored 0.60.")], "It scored 0.60."),
        ([_NOTE, _said("It scored 0.60.", phase=None)], "It scored 0.60."),
        ([_said("It scored 0.60."), _NOTE, _called(1, code="a")], "It scored 0.60."),
        ([_thought(1), _NOTE], "I will read run 3."),
        ([_NOTE, _said(" Then run 4.", phase="commentary")], "I will read run 3. Then run 4."),
    ],
    ids=["a call", "an answer", "words of no phase", "both", "nothing else", "another note"],
)
def test_a_note_on_the_way_is_the_replys_text_only_where_it_is_all_it_says(
    connect: Any, output: list[dict[str, Any]], text: str | None
) -> None:
    got = connect(_OpenAIs(_reply(*output))).chat(_ASK, tools=_TOOLS)
    assert got.content == text
    assert len(got.tool_calls) == sum(item["type"] == "function_call" for item in output)


def test_a_note_in_the_second_try_at_a_cut_reply_is_not_its_text(connect: Any) -> None:
    server = _OpenAIs(_cut(_thought(1)), _reply(_NOTE, _said("It scored 0.60.")))
    assert connect(server).chat(_ASK, tools=_TOOLS).content == "It scored 0.60."


def test_the_model_under_tests_reply_keeps_its_notes() -> None:
    reply = _reply(_NOTE, _said(" It scored 0.60."), _called(1, code="a"))
    assert chat_response(reply, "gpt-6-luna").content == "I will read run 3. It scored 0.60."


def test_a_reply_with_no_text_says_none(connect: Any) -> None:
    got = connect(_OpenAIs(_reply(_thought(1), _called(1, code="a")))).chat(_ASK)
    assert got.content is None


def test_a_reply_that_names_no_model_is_the_one_asked(connect: Any) -> None:
    got = connect(_OpenAIs(_reply(_said("ok"), model=None))).chat(_ASK)
    assert got.model == "gpt-6-luna"


def test_a_refusal_is_named_and_no_call_or_text_is_kept(connect: Any) -> None:
    declined = _said("")
    declined["content"] = [{"type": "refusal", "refusal": "I can't help with that."}]
    got = connect(_OpenAIs(_reply(_thought(1), declined, _called(1, code="a")))).chat(_ASK)
    assert (got.refusal, got.tool_calls, got.content) == ("refusal", [], None)


def test_a_reply_cut_short_is_asked_once_more_with_double_the_room(
    connect: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The call it had half written is dropped, and both tries are paid for, at the dearer
    of the two rates they were served at."""
    server = _OpenAIs(
        _cut(
            _thought(1),
            _called(1, code="half"),
            usage=_used(1000, 25_256, cached=100, writes=300, thinking=25_000),
            service_tier="priority",
        ),
        _reply(
            _thought(2),
            _called(2, code="whole"),
            usage=_used(1000, 900, cached=600, writes=50, thinking=700),
        ),
        _reply(_said("ok")),
    )
    client = connect(server)

    got = client.chat(_ASK, tools=_TOOLS, max_tokens=256)

    assert [body["max_output_tokens"] for body in server.sent] == [25_256, 50_256]
    assert server.waits[1] == pytest.approx(50_256 * 3600 / 128_000)
    assert {**server.sent[0], "max_output_tokens": 50_256} == server.sent[1]
    assert [call.arguments for call in got.tool_calls] == [{"code": "whole"}]
    assert got.finish_reason == "tool_calls"
    usage = got.usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        2000,
        26_156,
        28_156,
    )
    assert (usage.cached_tokens, usage.cache_write_tokens, usage.thinking_tokens) == (
        700,
        350,
        25_700,
    )
    assert (usage.tier, usage.rate) == ("default", 2.5)
    assert _logged(caplog) == [
        "gpt-6-luna ran out of room before it finished its reply, so it was asked again with "
        "more room"
    ]
    client.chat([*_ASK, *_ran(got.tool_calls[0], "1")], tools=_TOOLS)
    assert server.sent[2]["input"][2] == _thought(2)


@pytest.mark.parametrize("tiers", [("priority", "default"), ("default", "priority")])
def test_two_tries_at_a_reply_are_counted_at_the_dearer_rate_whichever_it_was(
    connect: Any, tiers: tuple[str, str]
) -> None:
    server = _OpenAIs(_cut(service_tier=tiers[0]), _reply(_said("ok"), service_tier=tiers[1]))
    usage = connect(server).chat(_ASK).usage
    assert (usage.tier, usage.rate) == (tiers[1], 2.5)


def test_a_reply_cut_twice_is_no_call_and_is_not_asked_a_third_time(connect: Any) -> None:
    half = _cut(_thought(1), _said("I was"), _called(1, code="half"))
    server = _OpenAIs(half, half)
    client = connect(server)

    got = client.chat(_ASK, tools=_TOOLS)

    assert (got.tool_calls, got.content, got.finish_reason) == ([], None, "length")
    assert (got.usage.prompt_tokens, got.usage.completion_tokens) == (200, 80)
    assert len(server.sent) == 2
    assert client._kept == {}


_FAILED = _reply(
    status="failed",
    error={"code": "server_error", "message": "The model hit an error."},
    usage=None,
)


def test_a_failed_reply_is_asked_again_as_a_server_error_is(connect: Any) -> None:
    server = _OpenAIs(_FAILED, _FAILED, _reply(_said("ok")))
    assert connect(server).chat(_ASK).content == "ok"
    assert len(server.sent) == 3


def test_a_reply_that_keeps_failing_is_raised_in_openais_words(connect: Any) -> None:
    server = _OpenAIs(lambda body: _FAILED)
    with pytest.raises(FailedReplyError, match=r"^The model hit an error\.$"):
        connect(server).chat(_ASK)
    assert len(server.sent) == 5


def test_a_failed_reply_that_says_nothing_still_says_so(connect: Any) -> None:
    server = _OpenAIs(lambda body: _reply(status="failed", error=None))
    with pytest.raises(FailedReplyError, match="OpenAI gave no reason"):
        connect(server).chat(_ASK)
    assert len(server.sent) == 5


@pytest.mark.parametrize("code", ["invalid_prompt", "bio_policy", "misalignment_policy_violation"])
def test_a_reply_that_failed_on_openais_policy_is_not_asked_for_again(
    connect: Any, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    error = {"code": code, "message": _FLAGGED["message"]}
    server = _OpenAIs(
        _reply(_thought(1), _called(1, code="a")), _reply(status="failed", error=error)
    )
    client = connect(server)
    (call,) = client.chat(_ASK, tools=_TOOLS).tool_calls
    with pytest.raises(FailedReplyError, match="flagged"):
        client.chat([*_ASK, *_ran(call, "1")], tools=_TOOLS)
    assert len(server.sent) == 2
    assert _logged(caplog) == []


@pytest.mark.parametrize(
    ("status", "error", "raised", "tries"),
    [
        (500, {"message": "try later"}, InternalServerError, 5),
        (429, {"message": "slow down", "code": "rate_limit_exceeded"}, RateLimitError, 5),
        (429, {"message": "out of money", "code": "insufficient_quota"}, RateLimitError, 1),
        (400, {"message": "too long", "code": "context_length_exceeded"}, BadRequestError, 1),
    ],
)
def test_an_error_is_tried_again_only_where_a_wait_may_lift_it(
    connect: Any, status: int, error: dict[str, Any], raised: type[APIStatusError], tries: int
) -> None:
    """Five tries in all: the library's own are off, or each would be three."""
    server = _OpenAIs(lambda body: _refused(error, status))
    with pytest.raises(raised):
        connect(server).chat(_ASK)
    assert len(server.sent) == tries


@pytest.mark.parametrize(
    "answers",
    [[_NO_ANSWER], [_busy(), _NO_ANSWER], [_NO_ANSWER, *[_busy()] * 4]],
    ids=["at once", "after an error", "before four errors"],
)
def test_a_request_that_timed_out_is_asked_once_more(connect: Any, answers: list[Any]) -> None:
    server = _OpenAIs(*answers, _reply(_said("ok")))
    assert connect(server).chat(_ASK).content == "ok"
    assert len(server.sent) == len(answers) + 1


@pytest.mark.parametrize(
    "answers", [[_NO_ANSWER] * 2, [_NO_ANSWER, _busy(), _NO_ANSWER]], ids=["in a row", "apart"]
)
def test_a_request_that_timed_out_twice_is_given_up(connect: Any, answers: list[Any]) -> None:
    """Each of those waits is many minutes."""
    server = _OpenAIs(*answers, _reply(_said("too late")))
    with pytest.raises(APITimeoutError):
        connect(server).chat(_ASK)
    assert len(server.sent) == len(answers)


# ─── the wait before the next try ────────────────────────────────────────────


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize(
    ("headers", "waited"),
    [
        ({"retry-after": "20"}, 20.0),
        ({"retry-after-ms": "4200", "retry-after": "5"}, 4.2),
        ({"retry-after-ms": "soon", "retry-after": "7"}, 7.0),
        ({"retry-after-ms": "0", "retry-after": "7"}, 7.0),
        ({"retry-after-ms": "-1", "retry-after": "7"}, 7.0),
        ({"retry-after-ms": "nan", "retry-after": "7"}, 7.0),
        ({"retry-after-ms": "inf", "retry-after": "7"}, 7.0),
        ({"retry-after": "240"}, 60.0),
        ({}, 1.0),
        ({"retry-after-ms": "120"}, 1.0),
        ({"retry-after": "0"}, 1.0),
        ({"retry-after": "-7"}, 1.0),
        ({"retry-after": "nan"}, 1.0),
        ({"retry-after": "inf"}, 1.0),
        ({"retry-after": "Wed, 23 Dec 2026 09:00:00 GMT"}, 1.0),
        ({"retry-after": "Wed, 23 Dec 2099 09:00:00"}, 1.0),
        ({"retry-after": f"Wed, 23 Dec 2099 {'9' * 20}:00:00 GMT"}, 1.0),
    ],
)
def test_the_next_try_waits_as_long_as_openai_asks_up_to_a_minute(
    connect: Any, status: int, headers: dict[str, str], waited: float
) -> None:
    server = _OpenAIs(_busy(headers, status), _reply(_said("ok")))
    assert connect(server).chat(_ASK).content == "ok"
    assert server.slept == [waited]


def _from_now(seconds: float) -> str:
    """The time ``seconds`` from now as `Retry-After` may give it, to the whole second."""
    return format_datetime(datetime.now(UTC) + timedelta(seconds=seconds), usegmt=True)


@pytest.mark.parametrize("beside", [{}, {"retry-after-ms": "-1"}], ids=["alone", "beside no wait"])
@pytest.mark.parametrize("status", [429, 503])
def test_a_wait_openai_gives_as_a_date_is_waited_and_said(
    connect: Any, status: int, beside: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    server = _OpenAIs(
        lambda body: (
            _busy({**beside, "retry-after": _from_now(40)}, status)
            if len(server.sent) == 1
            else _reply(_said("ok"))
        )
    )
    assert connect(server).chat(_ASK).content == "ok"
    (waited,) = server.slept
    assert 30 < waited <= 40
    assert _logged(caplog) == [
        f"OpenAI asked to wait {waited:.0f} s before gpt-6-luna is asked again"
    ]


@pytest.mark.parametrize(
    "headers",
    [{}, {"retry-after-ms": "120"}, {"x-should-retry": "true"}],
    ids=["nothing", "a moment", "to be asked again"],
)
def test_the_five_tries_wait_longer_each_time_whatever_openai_asks(
    connect: Any, headers: dict[str, str]
) -> None:
    """A refused request counts in the rate limit too, so five in half a second would keep
    it up."""
    server = _OpenAIs(lambda body: _busy(headers))
    with pytest.raises(RateLimitError):
        connect(server).chat(_ASK)
    assert (len(server.sent), server.slept) == (5, [1, 2, 4, 8])


def test_a_wait_of_five_seconds_or_more_is_said(
    connect: Any, caplog: pytest.LogCaptureFixture
) -> None:
    asked = [_busy({"retry-after": seconds}) for seconds in ("45", "4.9", "5")]
    connect(_OpenAIs(*asked, _reply(_said("ok")))).chat(_ASK)
    assert _logged(caplog) == [
        "OpenAI asked to wait 45 s before gpt-6-luna is asked again",
        "OpenAI asked to wait 5 s before gpt-6-luna is asked again",
    ]


@pytest.mark.parametrize("headers", [{}, {"retry-after": "3"}], ids=["nothing", "less"])
def test_a_long_wait_that_is_not_what_openai_asked_is_not_said_to_be(
    connect: Any, headers: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    server = _OpenAIs(*[_busy(headers, 500)] * 4, _reply(_said("ok")))
    connect(server).chat(_ASK)
    assert server.slept[-1] == 8
    assert _logged(caplog) == ["OpenAI could not answer, so gpt-6-luna is asked again in 8 s"]


def test_a_wait_of_minutes_is_waited_a_minute_at_a_time_and_said_whole(
    connect: Any, caplog: pytest.LogCaptureFixture
) -> None:
    asked = [_busy({"retry-after": seconds}) for seconds in ("240", "180", "120", "60")]
    server = _OpenAIs(*asked, _reply(_said("ok")))
    assert connect(server).chat(_ASK).content == "ok"
    assert server.slept == [60] * 4
    assert _logged(caplog) == [
        *(
            f"OpenAI asked to wait {left} s, and gpt-6-luna is asked again every 60 s until then"
            for left in (240, 180, 120)
        ),
        "OpenAI asked to wait 60 s before gpt-6-luna is asked again",
    ]


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize(
    ("headers", "waits"),
    [
        ({"retry-after": "241"}, 0),
        ({"retry-after-ms": "86400000", "retry-after": "86400"}, 0),
        ({"retry-after": "Wed, 23 Dec 2099 09:00:00 GMT"}, 0),
        ({"retry-after": "150"}, 2),
        ({"x-should-retry": "false"}, 0),
        ({"x-should-retry": "false", "retry-after": "5"}, 0),
    ],
    ids=["over four minutes", "a day", "a date", "never less", "a no", "a no and a wait"],
)
def test_a_request_is_given_up_once_no_try_left_can_be_answered(
    connect: Any, status: int, headers: dict[str, str], waits: int
) -> None:
    """The tries left wait a minute each at most, and OpenAI can say not to ask again."""
    server = _OpenAIs(lambda body: _busy(headers, status))
    with pytest.raises(APIStatusError, match="try later"):
        connect(server).chat(_ASK)
    assert (len(server.sent), server.slept) == (waits + 1, [60] * waits)


def test_no_wait_is_said_after_the_last_try(connect: Any, caplog: pytest.LogCaptureFixture) -> None:
    server = _OpenAIs(lambda body: _busy({"retry-after": "30"}))
    with pytest.raises(RateLimitError):
        connect(server).chat(_ASK)
    assert len(server.sent) == 5
    assert len(_logged(caplog)) == 4


# ─── what a reply cost ───────────────────────────────────────────────────────


def test_both_tries_of_a_cut_reply_are_priced_as_one_call(connect: Any) -> None:
    """At gpt-6-luna's $0.10 in and $0.50 out: 2,000 tokens in with 400 of them written to
    the cache at a quarter more, and 30,000 out."""
    price = HarnessPrice.priced(0.10, 0.50, source="a page", read_on="2026-12-23")
    tally = OperatingTally(Harness("openai", "openai", "gpt-6-luna", price=price))
    server = _OpenAIs(
        _cut(_thought(1), usage=_used(1000, 29_000, writes=400, thinking=29_000)),
        _reply(_said("ok"), usage=_used(1000, 1000, cached=800, thinking=900)),
    )

    RoleClient(connect(server), CODER, tally).chat(_ASK)

    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 0, 0)
    assert (counts.tokens_in, counts.tokens_out) == (2000, 30_000)
    assert (counts.tokens_cached, counts.tokens_thinking) == (800, 29_900)
    assert counts.usd == pytest.approx((2100 * 0.10 + 30_000 * 0.50) / 1e6)


@pytest.mark.parametrize(
    ("then", "raised"),
    [
        ([_busy(status=500)] * 5, InternalServerError),
        ([_refused({"message": "too long", "code": "context_length_exceeded"})], BadRequestError),
        ([_FAILED] * 5, FailedReplyError),
        ([_NO_ANSWER] * 2, APITimeoutError),
        ([KeyboardInterrupt()], KeyboardInterrupt),
    ],
    ids=["an outage", "a refusal", "a failed reply", "no answer", "a Ctrl-C"],
)
def test_a_cut_reply_is_paid_for_when_the_second_ask_does_not_come_back(
    connect: Any, then: list[Any], raised: type[BaseException]
) -> None:
    price = HarnessPrice.priced(0.10, 0.50, source="a page", read_on="2026-12-23")
    tally = OperatingTally(Harness("openai", "openai", "gpt-6-luna", price=price))
    cut = _cut(_thought(1), usage=_used(1000, 29_000, cached=300, thinking=29_000))

    with pytest.raises(raised):
        RoleClient(connect(_OpenAIs(cut, *then)), CODER, tally).chat(_ASK)

    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 1, 0)
    assert (counts.tokens_in, counts.tokens_out) == (1000, 29_000)
    assert (counts.tokens_cached, counts.tokens_thinking) == (300, 29_000)
    assert counts.usd == pytest.approx((1000 * 0.10 + 29_000 * 0.50) / 1e6)


# ─── the loop's own roles over it ────────────────────────────────────────────


def test_a_coding_session_runs_over_it_from_the_first_cell_to_the_finish(
    connect: Any, tmp_path: Path
) -> None:
    """The real coder, with what a model may do on the way: words before a call, a reply
    with no call, and a call to a tool it was not given beside one it was."""
    server = _OpenAIs(
        _reply(
            _thought(1),
            _said("The columns first.", phase="commentary"),
            _called(1, code="print(X_train.shape)"),
        ),
        _reply(_thought(2), _said("Now a model.")),
        _reply(_thought(3), _called(3, code="fit_and_write()")),
        _reply(_thought(4), _called(4, "python", code="1"), _called(5, "finish")),
        _reply(_thought(6), _called(6, "finish")),
    )
    dataset = _dataset(tmp_path)
    kernel = _FakeKernel(
        [CellResult("loaded", ""), CellResult("(96, 2)", ""), CellResult("wrote 24", "")],
        predictions=b"0\n" * dataset.n_test,
    )

    out = CodingAgent(connect(server), kernel, metric="f1", max_cells=8).run(
        dataset=dataset, brief="b", experiment_id="e1"
    )

    assert out.result.succeeded, out.result.error
    assert [c.code for c in out.cells if c.source == "agent"] == [
        "print(X_train.shape)",
        "fit_and_write()",
    ]
    assert server.refused == []
    assert len(server.sent) == 5
    for body in server.sent:
        assert (body["store"], body["service_tier"]) == (False, "default")
    # Each request opens with the whole of the one before it: from GPT-6.2 OpenAI drops the
    # thinking that follows a turn that changed, and any model's prompt cache ends there.
    for before, after in zip(server.sent, server.sent[1:], strict=False):
        assert after["input"][: len(before["input"])] == before["input"]
    last = server.sent[-1]["input"]
    assert _kinds(server.sent[-1]) == [
        "developer",
        "user",
        *("reasoning", "message", "function_call", "function_call_output"),
        "user",
        *("reasoning", "function_call", "function_call_output"),
        *("reasoning", "function_call", "function_call", "function_call_output"),
        "function_call_output",
    ]
    assert last[4] == _called(1, code="print(X_train.shape)")
    assert "(96, 2)" in last[5]["output"]
    assert last[13] == _result(4, "not run: one tool call is run at a time")
    assert last[14]["call_id"] == "call_5"


def test_the_supervisor_plans_and_answers_a_question_over_it(connect: Any) -> None:
    server = _OpenAIs(
        _reply(
            _thought(1),
            _called(1, "plan_next", title="encode", brief="next: target-encoding: the plan."),
        ),
        _reply(_thought(2), _called(2, "read_notebook", iteration=1)),
        _reply(_thought(3), _said("Run 1 scored 0.60.")),
    )
    supervisor = Supervisor(connect(server), metric="f1")

    plan = supervisor.decide(data_summary="120 rows", baseline=_baseline(), history=[])
    said = supervisor.answer(
        "what did run 1 do?", history=[_qa_experiment(1, 0.60)], baseline=_baseline()
    )

    assert plan.title == "encode"
    assert "target-encoding" in plan.brief
    assert said == "Run 1 scored 0.60."
    assert server.refused == []
    assert _kinds(server.sent[2])[2:] == ["reasoning", "function_call", "function_call_output"]
    assert "validation f1 0.61" in server.sent[2]["input"][-1]["output"]


def test_a_question_is_not_answered_by_the_note_before_a_third_read(connect: Any) -> None:
    """A question gets two reads, and a third is told so. The model says before each what it
    is about to do."""
    reads = [
        _reply(_thought(n), _NOTE, _called(n, "read_notebook", iteration=n)) for n in (1, 2, 3)
    ]
    server = _OpenAIs(*reads, _reply(_thought(4), _said("Run 1 scored 0.60.")))

    said = Supervisor(connect(server), metric="f1").answer(
        "which run is best?", history=[_qa_experiment(1, 0.60)], baseline=_baseline()
    )

    assert said == "Run 1 scored 0.60."
    assert server.refused == []
    assert _kinds(server.sent[3])[2:6] == [
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
    ]
