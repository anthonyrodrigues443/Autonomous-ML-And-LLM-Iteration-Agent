"""LLMClient over OpenAI's Responses API, for a model under test of OpenAI's that thinks
first. The harness on one has its own client, `openai_harness`, which reads a reply and
shapes a tool as this one does.

Chat Completions takes iterate's answer tool on these models only with thinking off,
and on five of them not at all, so every OpenAI model that reasons is called here at
every effort, none included; gpt-4.x stays on Chat Completions. Built through the same
OpenAI library and the same client as a Chat call, with the same headers kept home.

Every request asks for the standard price tier and asks OpenAI not to store it. On a
model whose prompt-cache writes are billed (a price row with a cache-write price), the
cache is turned off: a record is asked once, so a write is never read back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from iterate.config import get_settings
from iterate.core.tuning import tier_rate
from iterate.llm.openai_compatible import (
    _parse_arguments,
    _worth_retrying,
    count,
    field,
    keep_openais_own_at_home,
    warn_unknown_tier,
)
from iterate.schemas.llm import ChatResponse, ToolCall, Usage

if TYPE_CHECKING:
    from iterate.core.call_settings import CallSettings
    from iterate.schemas.llm import Message, ToolSpec

# The least max_output_tokens the API takes.
MIN_OUTPUT_TOKENS = 16
# A request is given an hour for 128,000 tokens out, as Claude's is, where the fixed
# timeout is shorter: a thinking request it cuts is sent again, and a failed try carries
# no usage to count.
_SECONDS_PER_TOKEN_OUT = 3600 / 128_000
_ROLES = {"system": "developer", "user": "user", "assistant": "assistant"}


class OpenAIResponsesClient:
    """Calls one OpenAI model through the Responses API. ``settings`` decide the
    request: the effort (none where thinking is off), the answer tool forced or left to
    the model, whether it is strict, a temperature where one is taken, and the cap.
    ``cache_writes`` names a model whose cache writes are billed, sent with its prompt
    cache off."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        settings: CallSettings,
        cache_writes: bool = False,
        timeout: float | None = None,
    ) -> None:
        self._model = model
        self._settings = settings
        self._cache_writes = cache_writes
        self._timeout = timeout if timeout is not None else get_settings().iterate_backend_timeout
        # The library's own retries are off: each would run inside tenacity's 3 tries.
        self._client = keep_openais_own_at_home(
            OpenAI(base_url=base_url, api_key=api_key, timeout=self._timeout, max_retries=0),
            base_url,
        )

    @property
    def model(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        params = self.request(messages, tools=tools, max_tokens=max_tokens)
        if (needed := params["max_output_tokens"] * _SECONDS_PER_TOKEN_OUT) > self._timeout:
            params["timeout"] = needed
        return self._to_chat_response(self._create(params))

    def request(
        self, messages: list[Message], *, tools: list[ToolSpec] | None, max_tokens: int | None
    ) -> dict[str, Any]:
        """The body one chat sends, as the library is handed it."""
        shape = self._settings
        cap = max(MIN_OUTPUT_TOKENS, max_tokens if max_tokens is not None else shape.max_tokens)
        params: dict[str, Any] = {
            "model": self._model,
            # The system text as a developer message: from GPT-6.2 top-level
            # instructions are billed uncached, after the input.
            "input": [
                {"role": _ROLES.get(m.role, "user"), "content": m.content or ""} for m in messages
            ],
            "max_output_tokens": cap,
            "store": False,
            "service_tier": "default",
        }
        if tools:
            params["tools"] = [function_tool(t, strict=shape.strict) for t in tools]
            params["tool_choice"] = (
                {"type": "function", "name": tools[0].name}
                if len(tools) == 1 and shape.tool == "forced"
                else "auto"
            )
            params["parallel_tool_calls"] = False
        effort = _effort(shape)
        if effort is not None:
            params["reasoning"] = {"effort": effort}
        if shape.temperature is not None:
            params["temperature"] = shape.temperature
        if self._cache_writes:
            # Explicit mode with no breakpoint writes nothing and reads nothing.
            params["extra_body"] = {"prompt_cache_options": {"mode": "explicit"}}
        return params

    def close(self) -> None:
        self._client.close()

    @retry(
        retry=retry_if_exception(_worth_retrying),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=10),
        reraise=True,
    )
    def _create(self, params: dict[str, Any]) -> Any:
        return self._client.responses.create(**params)

    def _to_chat_response(self, reply: Any) -> ChatResponse:
        return chat_response(reply, self._model)


def function_tool(tool: ToolSpec, *, strict: bool) -> dict[str, Any]:
    """One of iterate's tools as the Responses API takes it."""
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
        # Always sent: left out, Responses makes the schema strict by itself, and quietly
        # leaves one it cannot loose.
        "strict": strict,
    }


def chat_response(reply: Any, model: str) -> ChatResponse:
    """A reply of the Responses API in iterate's own shape. ``model`` is the one asked,
    for a reply that names none."""
    status = field(reply, "status")
    reason = field(field(reply, "incomplete_details"), "reason")
    calls: list[ToolCall] = []
    texts: list[str] = []
    refusal: str | None = None
    for item in field(reply, "output") or []:
        kind = field(item, "type")
        if kind == "function_call":
            calls.append(
                ToolCall(
                    id=str(field(item, "call_id") or field(item, "id") or ""),
                    name=str(field(item, "name") or ""),
                    arguments=_parse_arguments(field(item, "arguments")),
                )
            )
        elif kind == "message":
            for part in field(item, "content") or []:
                part_kind = field(part, "type")
                if part_kind == "output_text":
                    texts.append(str(field(part, "text") or ""))
                elif part_kind == "refusal":
                    refusal = "refusal"
        # Reasoning items, and any item a newer API adds, are not the answer.
    cut = status == "incomplete" and reason == "max_output_tokens"
    if status == "incomplete" and reason == "content_filter":
        refusal = "content_filter"
    # A reply cut at the cap may hold a call written half way, which is not the
    # answer the model was heading to; a refusal's words may name a label.
    if cut or refusal is not None:
        calls, texts = [], []
    usage = field(reply, "usage")
    given, written = count(field(usage, "input_tokens")), count(field(usage, "output_tokens"))
    took = field(usage, "input_tokens_details")
    thought = count(field(field(usage, "output_tokens_details"), "reasoning_tokens"))
    said_tier = field(reply, "service_tier")
    tier = str(said_tier) if isinstance(said_tier, str) else None
    warn_unknown_tier(tier)
    finish = (
        "length"
        if cut
        else refusal
        if refusal is not None
        else "tool_calls"
        if calls
        else str(reason or "stop")
    )
    return ChatResponse(
        content="".join(texts) or None,
        tool_calls=calls,
        usage=Usage(
            prompt_tokens=given,
            completion_tokens=written,
            total_tokens=given + written,
            rate=tier_rate(tier),
            thinking_tokens=thought,
            cached_tokens=count(field(took, "cached_tokens")),
            cache_write_tokens=count(field(took, "cache_write_tokens")),
            tier=tier,
        ),
        model=str(field(reply, "model") or model),
        finish_reason=finish,
        refusal=refusal,
        thought=thought > 0,
    )


def _effort(shape: CallSettings) -> str | None:
    """The reasoning effort a request sends: none where thinking is off, the settings'
    level where the model thinks first, nothing where the settings say neither."""
    if shape.thinking == "disabled":
        return "none"
    if shape.thinking == "adaptive" and shape.effort not in (None, "none"):
        return shape.effort
    return None


__all__ = ["MIN_OUTPUT_TOKENS", "OpenAIResponsesClient", "chat_response", "function_tool"]
