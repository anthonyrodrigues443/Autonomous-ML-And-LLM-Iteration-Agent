"""What Ollama answers when it cannot read the tool call a model wrote, and a stand-in for
its server that answers through httpx's own client, so no test reaches a real one."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

# The bodies gemma4:12b's calls got from Ollama 0.40.21 on 2026-12-22, unedited: three
# cells of a coder's session, and an answer of the model under test.
GARBLED_CELLS = (
    r"""{"error":"invalid arguments in call to tool \"run_cell\": invalid character '#' after top-level value\nrepair failed to produce valid JSON arguments"}""",
    r"""{"error":"invalid arguments in call to tool \"run_cell\": invalid character 'r' in literal false (expecting 'a')\nrepair failed to produce valid JSON arguments"}""",
    r"""{"error":"invalid arguments in call to tool \"run_cell\": invalid character 'X' looking for beginning of value\nrepair failed to produce valid JSON arguments"}""",
)
GARBLED_ANSWER = """{"error":"expected '{' in tool call"}"""

# What the parsers of Ollama 0.40.21, and of the llama.cpp in it, say of a call they cannot
# read, their blanks filled. Two of them can also give a bare JSON error, which is not here.
UNREADABLE = (
    "expected '{' in tool call",
    "expected 'call:' prefix",
    "invalid arguments in call to tool \"answer\": invalid character 'X' looking for "
    "beginning of value\nrepair failed to produce valid JSON arguments",
    "error parsing tool call: raw='{\"value\": toxic}', err=invalid character 'o' in "
    "literal true (expecting 'r')",
    "invalid tool call: no opening parenthesis",
    "invalid tool call: no matching closing parenthesis",
    "invalid tool call: empty function name",
    "unterminated tool call",
    "ripple: unterminated tool call",
    "ripple: invalid tool call JSON: unexpected end of JSON input",
    "ripple: invalid tool arguments: unexpected end of JSON input",
    'llama-server returned invalid tool call arguments for "answer": unexpected end of JSON input',
    "failed to parse Laguna JSON tool call: unexpected end of JSON input",
    "failed to parse Laguna JSON tool call arguments: unexpected end of JSON input",
    "empty Laguna tool call name",
    "incomplete GLM tool call: <tool_call>answer",
    "invalid Inkling2 tool call: unexpected end of JSON input",
    "failed to parse JSON: invalid character 't' looking for beginning of value",
    "failed to parse XML: XML syntax error on line 1: unexpected EOF",
    "XML syntax error on line 3: element <parameter> closed by </function>",
    "expected element type <function> but have <answer>",
    "mismatched arg_key and arg_value counts: 2 keys, 1 values",
    "empty function name",
    "empty Glimmer function name",
    "parse Glimmer call to answer: unexpected end of JSON input",
    'undeclared Glimmer function "answers"',
    'Glimmer recipient "answer" does not match ATEM invoke "answers"',
    'invalid Inkling2 tool name "" for header "answer"',
    'missing Inkling2 tool name for header "answer"',
    "ripple: tool arguments must be a JSON object",
    "tool 'answer\nit's toxic' not found",
    "llama-server chat error: The model produced output that does not match the expected "
    "peg-native format",
    "llama-server chat error: map[code:500 message:The model produced output that does not "
    "match the expected peg-native format type:server_error]",
)

# Its other 500s: no room for the model, one that would not load, one whose file is broken,
# one that crashed; a tool call named in passing, in the request or the model's files; the
# user's record, quoted.
OTHER_500S = (
    "llama-server reported out-of-memory during startup: exit status 1",
    "llama-server process has terminated: exit status 2",
    "invalid character 'm' looking for beginning of value",
    "llama-server chat error: map[code:500 message:Compute error. type:server_error]",
    "model runner has unexpectedly stopped, this may be due to resource limitations or an "
    "internal error, check ollama server logs for details",
    'render Qwen4 tool call "run_cell" argument "code": unsupported value',
    "assistant name run_cell does not match its tool call answer",
    "failed to parse config.json: tool call format is not a string",
    "an error was encountered while running the model: \"why expected '{' in tool call?\"",
    "an error was encountered while running the model: 'error parsing tool call: help'",
    "llama-server chat error: invalid tool call",
)


def body_of(said: str) -> str:
    """The body Ollama sends with this error."""
    return json.dumps({"error": said})


def error_of(body: str, status: int = 500) -> httpx.HTTPStatusError:
    """The error httpx raises for this answer."""
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    try:
        httpx.Response(status, content=body, request=request).raise_for_status()
    except httpx.HTTPStatusError as raised:
        return raised
    raise AssertionError(f"httpx raises nothing for HTTP {status}")


def in_turn(*answers: tuple[int, str] | Exception) -> Callable[[dict[str, Any]], tuple[int, str]]:
    """Each request gets the next of ``answers``: a status and a body, or an error raised."""
    left = iter(answers)

    def answer(payload: dict[str, Any]) -> tuple[int, str]:
        found = next(left, None)
        assert found is not None, "asked more often than the test has answers for"
        if isinstance(found, Exception):
            raise found
        return found

    return answer


def stand_in(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[dict[str, Any]], tuple[int, str]]
) -> list[bytes]:
    """Answer every request `OllamaClient` makes with ``answer(payload)``. The list it
    returns fills with the requests, as the bytes that were sent."""
    sent: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        status, body = answer(json.loads(request.content))
        return httpx.Response(status, content=body, headers={"content-type": "application/json"})

    def post(url: str, **kwargs: Any) -> httpx.Response:
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            return client.post(url, **kwargs)

    monkeypatch.setattr("iterate.llm.ollama_client.httpx.post", post)
    return sent
