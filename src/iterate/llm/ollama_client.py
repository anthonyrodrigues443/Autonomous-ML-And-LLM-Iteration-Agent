"""LLMClient over Ollama's NATIVE `/api/chat` endpoint.

Ollama gets its own adapter — separate from `OpenAICompatibleClient` — because its
OpenAI-compatible `/v1` layer cannot disable qwen3's thinking mode. Only the native
endpoint honors `think: false`, and that's the difference between a ~20s and a ~128s
tool call (thinking-on is also less reliable at emitting the call at all). This
client speaks the native wire format and implements the same `LLMClient` protocol,
so the agent swaps to it by config like any other backend.

Verified 2026-05-29: `/v1` ignores `think:false`, the `/no_think` soft prompt, and
`chat_template_kwargs` alike; the native endpoint is the only lever.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from iterate.config import get_settings
from iterate.schemas.llm import ChatResponse, ToolCall, Usage

if TYPE_CHECKING:
    from iterate.core.call_settings import CallSettings
    from iterate.schemas.llm import Message, ToolSpec

log = logging.getLogger(__name__)

# Transient connection/timeout failures worth retrying; HTTP 4xx/5xx are not.
_RETRYABLE = (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError)

# How many more times the harness asks when Ollama could not read its tool call.
_ASKS_AGAIN = 2

# How Ollama's error starts when it could not read a tool call: each model's parser has
# its own words, and what the model or the user wrote never comes first. A bare JSON error
# and a bare EOF are left out: Ollama can send the same for a broken model file.
_UNREADABLE = re.compile(
    r"(?:\w+: |llama-server returned )?"
    r"(?:(?:error parsing|failed to parse|invalid|incomplete|unterminated|empty) "
    r"(?:[A-Z]\w+ )*tool (?:call|arguments)\b"
    r"|invalid arguments in call to tool "
    r"|expected '[^']+' in tool call"
    r"|expected 'call:' prefix"
    r"|failed to parse (?:JSON|XML): "
    r"|XML syntax error on line "
    r"|expected element type <"
    r"|mismatched arg_key and arg_value counts"
    r"|empty (?:Glimmer )?function name"
    r"|(?:parse Glimmer call to|Glimmer recipient|undeclared Glimmer function) "
    r"|(?:invalid|missing) Inkling2 tool name"
    r"|tool arguments must be a JSON object"
    r"|tool '(?s:.*)' not found"
    r"|llama-server chat error: (?:map\[code:500 message:)?"
    r"The model produced output that does not match)"
)


class OllamaClient:
    """Calls Ollama's native `/api/chat`. Disables thinking by default (`think=False`).

    Any constructor argument left ``None`` falls back to the central ``Settings``
    (env / .env), so deployment overrides happen via secrets, not code.
    """

    def __init__(
        self,
        *,
        host: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        think: bool = False,
        num_ctx: int | None = None,
        settings: CallSettings | None = None,
        under_test: bool = False,
    ) -> None:
        defaults = get_settings()
        self._host = (host if host is not None else defaults.ollama_host).rstrip("/")
        self._model = model if model is not None else defaults.iterate_model
        self._timeout = timeout if timeout is not None else defaults.ollama_timeout
        self._think = think
        self._num_ctx = num_ctx if num_ctx is not None else defaults.ollama_num_ctx
        # The model under test's settings, which decide its thinking on every call; the
        # harness's own client passes none and thinks as ``think`` says.
        self._settings = settings
        # Not read off the settings: a notebook delivered before Day 8 passes none.
        self._under_test = under_test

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
        payload: dict[str, Any] = {
            "model": self._model,
            "think": think_for(self._settings, default=self._think),
            "stream": False,
            "messages": [self._to_message(m) for m in messages],
        }
        if tools:
            payload["tools"] = [self._to_tool(t) for t in tools]
        # Always pin num_ctx: Ollama's 4096 default front-truncates long sessions,
        # silently dropping the system prompt and tool schema.
        options: dict[str, Any] = {"num_ctx": self._num_ctx}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload["options"] = options
        return self._to_chat_response(self._ask(payload))

    def _ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ollama's reply, asked for again when it could not read the model's tool call.
        Never for the model under test: a garbled call is the answer its prompt earned."""
        for again in range(1, _ASKS_AGAIN + 1):
            try:
                return self._post(payload)
            except httpx.HTTPStatusError as exc:
                if self._under_test or not unreadable_tool_call(exc):
                    raise
                log.warning(
                    "%s wrote a tool call Ollama could not read; asking again (%d of %d)",
                    self._model,
                    again,
                    _ASKS_AGAIN,
                )
        return self._post(payload)

    @retry(
        retry=retry_if_exception_type(_RETRYABLE),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=10),
        reraise=True,
    )
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = httpx.post(f"{self._host}/api/chat", json=payload, timeout=self._timeout)
        response.raise_for_status()
        return cast("dict[str, Any]", response.json())

    @staticmethod
    def _to_message(m: Message) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": m.role, "content": m.content or ""}
        if m.tool_calls:
            # Native format: arguments is an object, not a JSON string.
            msg["tool_calls"] = [
                {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in m.tool_calls
            ]
        if m.role == "tool" and m.name is not None:
            msg["tool_name"] = m.name
        return msg

    @staticmethod
    def _to_tool(t: ToolSpec) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }

    @staticmethod
    def _to_chat_response(data: dict[str, Any]) -> ChatResponse:
        message = data.get("message") or {}
        tool_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            tool_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{uuid4().hex[:8]}"),
                    name=str(fn.get("name") or ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        thinking = message.get("thinking") or None
        return ChatResponse(
            content=message.get("content") or None,
            thinking=thinking,
            tool_calls=tool_calls,
            usage=usage,
            model=str(data.get("model") or ""),
            finish_reason="tool_calls" if tool_calls else data.get("done_reason"),
            thought=bool(thinking),
        )


def think_for(settings: CallSettings | None, *, default: bool | str = False) -> bool | str:
    """Ollama's think field for a request at ``settings``: false with thinking off,
    the level where the model thinks at one, true where it thinks at none; ``default``
    with no settings, or settings that say nothing of thinking."""
    if settings is None or settings.thinking is None:
        return default
    if settings.thinking != "adaptive":
        return False
    return settings.effort if settings.effort is not None and settings.effort != "none" else True


def unreadable_tool_call(exc: BaseException) -> bool:
    """Whether Ollama answered HTTP 500 because it could not read the tool call the model
    wrote, on its own API or the OpenAI-compatible one."""
    response: Any = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 500:
        return False
    try:
        error = response.json()["error"]
    except Exception:
        return False
    # Every 500 of Ollama's OpenAI-compatible API has this type. Another provider's can start
    # with the same words.
    if isinstance(error, dict) and error.get("type") == "api_error":
        error = error.get("message")
    return isinstance(error, str) and _UNREADABLE.match(error) is not None


__all__ = ["OllamaClient", "think_for", "unreadable_tool_call"]
