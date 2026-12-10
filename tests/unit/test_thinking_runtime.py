"""A pass over records at settings that think, on every wire, through each real client
with a fake transport: a reply the cap cut while the model thought is never asked
again, a 400 naming a field iterate sent is asked once, and the ledger keeps the
thinking tokens."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from openai import OpenAI

from iterate.core.call_settings import CallSettings
from iterate.core.prompt_runtime import UNPARSEABLE, AnswerCache, AskStats, ask, refused_field
from iterate.core.prompting import Prompt
from iterate.core.spend import PriceRow, SpendLedger
from iterate.llm.ollama_client import OllamaClient
from iterate.llm.openai_compatible import OpenAICompatibleClient
from iterate.llm.openai_responses import OpenAIResponsesClient

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from iterate.llm.base import LLMClient

PROMPT = Prompt(system="say toxic or clean", user_template="{text}")
ROWS = [{"text": "you are awful"}]
THINKS = CallSettings(
    max_tokens=512, temperature=None, effort="low", thinking="adaptive", tool="auto", strict=True
)


def _counted(answer: Callable[[httpx.Request], httpx.Response]) -> tuple[httpx.Client, list[Any]]:
    sent: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return answer(request)

    return httpx.Client(transport=httpx.MockTransport(handler)), sent


def _groq(answer: Callable[[httpx.Request], httpx.Response]) -> tuple[LLMClient, list[Any]]:
    http, sent = _counted(answer)
    client = OpenAICompatibleClient(
        model="openai/gpt-oss-20b",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk",
        provider="groq",
        settings=THINKS,
    )
    client._client = OpenAI(
        api_key="gsk", base_url="https://api.groq.com/openai/v1", http_client=http, max_retries=0
    )
    return client, sent


def _responses(answer: Callable[[httpx.Request], httpx.Response]) -> tuple[LLMClient, list[Any]]:
    http, sent = _counted(answer)
    client = OpenAIResponsesClient(
        model="gpt-6.2-sol", api_key="sk", base_url="https://api.openai.com/v1", settings=THINKS
    )
    client._client = OpenAI(
        api_key="sk", base_url="https://api.openai.com/v1", http_client=http, max_retries=0
    )
    return client, sent


def _ask(client: LLMClient, **kw: Any) -> tuple[list[str], AskStats]:
    stats = AskStats()
    answers = ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=["toxic", "clean"],
        stats=stats,
        settings=kw.pop("settings", THINKS),
        strict=False,
        **kw,
    )
    return answers, stats


def _chat_cut(request: httpx.Request) -> httpx.Response:
    """Groq's gpt-oss cut at the cap while it reasoned: its count reads 0, its text not."""
    return httpx.Response(
        200,
        json={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": None, "reasoning": "The user"},
                }
            ],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 512,
                "total_tokens": 632,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        },
    )


def _responses_cut(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "r",
            "object": "response",
            "created_at": 0,
            "model": "gpt-6.2-sol",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "reasoning", "id": "rs", "summary": []}],
            "service_tier": "default",
            "usage": {
                "input_tokens": 120,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 512,
                "output_tokens_details": {"reasoning_tokens": 512},
                "total_tokens": 632,
            },
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        },
    )


@pytest.mark.parametrize("wire", [_groq, _responses])
def test_a_reply_cut_while_thinking_is_never_asked_again(wire: Any) -> None:
    client, sent = wire(_chat_cut if wire is _groq else _responses_cut)
    answers, stats = _ask(client)
    assert answers == [UNPARSEABLE]
    assert len(sent) == 1
    assert stats.cut == 1
    assert stats.errors[0].startswith("the model thought until the 512-token cap")


def test_an_ollama_reply_cut_while_thinking_is_never_asked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []

    def post(url: str, *, json: dict[str, Any], timeout: float) -> httpx.Response:
        sent.append(json)
        body = {
            "model": "qwen3:14b",
            "message": {"role": "assistant", "content": "", "thinking": "Hmm, the record"},
            "done_reason": "length",
            "prompt_eval_count": 50,
            "eval_count": 512,
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr("iterate.llm.ollama_client.httpx.post", post)
    client = OllamaClient(host="http://localhost:11434", model="qwen3:14b", settings=THINKS)
    answers, stats = _ask(client)
    assert (answers, len(sent), stats.cut) == ([UNPARSEABLE], 1, 1)
    assert sent[0]["think"] == "low"


def test_a_reply_cut_with_no_thinking_and_a_forced_tool_is_still_asked_again() -> None:
    """Day 7's rule stands where the model did not think: a forced call cut short may be
    a fluke of the cap's edge."""

    def plain_cut(request: httpx.Request) -> httpx.Response:
        reply = json.loads(_chat_cut(request).content)
        reply["choices"][0]["message"].pop("reasoning")
        return httpx.Response(200, json=reply)

    client, sent = _groq(plain_cut)
    forced = CallSettings(max_tokens=64, thinking="disabled")
    answers, _ = _ask(client, settings=forced)
    assert answers == [UNPARSEABLE]
    assert len(sent) == 3


@pytest.mark.parametrize(
    ("param", "setting"),
    [
        ("temperature", "temperature"),
        ("reasoning.effort", "effort"),
        ("reasoning_effort", "effort"),
        ("tool_choice", "tool"),
        ("max_tokens", "cap"),
    ],
)
def test_a_400_naming_a_field_iterate_sent_is_asked_once(param: str, setting: str) -> None:
    error = {
        "message": f"Unsupported value: '{param}'",
        "type": "invalid_request_error",
        "param": param,
    }

    def refuses(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": error})

    client, sent = _responses(refuses)
    answers, stats = _ask(client)
    assert answers == [UNPARSEABLE]
    assert len(sent) == 1
    assert refused_field(stats.errors[0]) == setting


def test_a_400_for_the_models_own_bad_tool_call_is_still_asked_again() -> None:
    """Groq's 400 when the model wrote a call it could not parse: the model's answer, not
    the request, and resent it may be written well."""
    body = {
        "error": {
            "message": "Failed to call a function. reasoning was long",
            "type": "invalid_request_error",
            "code": "tool_use_failed",
        }
    }
    client, sent = _groq(lambda request: httpx.Response(400, json=body))
    _ask(client)
    assert len(sent) == 3


def test_a_400_that_names_no_field_is_none_of_iterates() -> None:
    assert refused_field("BadRequestError: Error code: 400 - context length exceeded") is None
    assert refused_field("RateLimitError: Error code: 429 - temperature") is None


def test_the_ledger_keeps_a_passes_thinking_tokens(tmp_path: Path) -> None:
    def answered(request: httpx.Request) -> httpx.Response:
        reply = json.loads(_responses_cut(request).content)
        reply.update(
            status="completed",
            incomplete_details=None,
            output=[
                {"type": "reasoning", "id": "rs", "summary": []},
                {
                    "type": "function_call",
                    "id": "fc",
                    "call_id": "c1",
                    "name": "answer",
                    "arguments": '{"value": "toxic"}',
                    "status": "completed",
                },
            ],
            usage={
                "input_tokens": 120,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 90,
                "output_tokens_details": {"reasoning_tokens": 70},
                "total_tokens": 210,
            },
            service_tier="priority",
        )
        return httpx.Response(200, json=reply)

    scope = "openai|api.openai.com/v1"
    row = PriceRow(scope, "gpt-6.2-sol", "openai", 2.0, 10.0, "2026-12-10", fast_rate=2.0)
    ledger = SpendLedger.open(
        AnswerCache(tmp_path / "a.db"),
        uuid.uuid4().hex,
        provider="",
        model="",
        usd_per_1m_in=None,
        usd_per_1m_out=None,
        prices_read_on=None,
        budget_usd=1.0,
        cap_usd=1.0,
        reserve_usd=0.0,
        call_usd=None,
        prices=[row],
    )
    client, _ = _responses(answered)
    answers, _ = _ask(client, ledger=ledger, cache_scope=scope, model="gpt-6.2-sol")
    assert answers == ["toxic"]
    assert ledger.thinking_tokens(scope, "gpt-6.2-sol") == 70
    # Served Fast: the row's own Fast rate, not the stored one.
    assert ledger.spent() == pytest.approx((120 * 2.0 + 90 * 10.0) / 1e6 * 2.0)


class _WordedError(Exception):
    """A 400 as the newer OpenAI library words it: the field it names is an attribute,
    and not in its words."""

    status_code = 400
    param = "temperature"

    def __str__(self) -> str:
        return "Error code: 400 - Unsupported value: 0 is not supported with this model."


class _Raises:
    model = "gpt-5.5"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise _WordedError


def test_the_field_a_400_names_is_read_off_the_error_not_only_its_words() -> None:
    client = _Raises()
    answers, stats = _ask(client)  # type: ignore[arg-type]
    assert answers == [UNPARSEABLE]
    assert client.calls == 1
    assert stats.refused_field == "temperature"


class _Left:
    """A Groq model whose replies say how many requests its key has left today."""

    model = "openai/gpt-oss-20b"

    def __init__(self, *left: int) -> None:
        self.left = iter(left)

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall, Usage

        return ChatResponse(
            model=self.model,
            content=None,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})],
            usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
            finish_reason="tool_calls",
            requests_left=next(self.left),
        )


def test_a_pass_keeps_the_fewest_requests_left_any_reply_said() -> None:
    client = _Left(50, 40, 45)
    stats = AskStats()
    ask(
        Prompt(system="say toxic or clean", user_template="{text}"),
        [{"text": "a"}, {"text": "b"}, {"text": "c"}],
        client_factory=lambda: client,  # type: ignore[arg-type,return-value]
        columns=["text"],
        labels=["toxic", "clean"],
        stats=stats,
        settings=CallSettings(max_tokens=64, thinking="disabled"),
        strict=False,
    )
    assert stats.requests_left == 40
