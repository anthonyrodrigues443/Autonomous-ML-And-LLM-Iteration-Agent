"""LLMClient over Anthropic's Messages API, for Claude as the model under test.

Imported only when a prompt run names the anthropic provider: the SDK is an optional
extra (`pip install 'iterate-ai[anthropic]'`), and every other provider runs without it.

The client reads nothing from the environment, on the host and in a cell alike, so the
two call one place the same way. The SDK reads ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN,
ANTHROPIC_BASE_URL, profiles on disk and ANTHROPIC_CUSTOM_HEADERS by itself; the key
and the address are always passed, and the custom headers are taken off once the
client is built. A copy of the client (`with_options`) reads the environment again, so
iterate makes none.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import anthropic
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from iterate.core.call_settings import legacy
from iterate.llm.claude_models import Served
from iterate.schemas.llm import ChatResponse, ToolCall, Usage

if TYPE_CHECKING:
    from iterate.core.call_settings import CallSettings
    from iterate.schemas.llm import Message, ToolSpec

PUBLIC_ADDRESS = "https://api.anthropic.com"


_BACKOFF = wait_exponential(min=1, max=10)
_LONGEST_WAIT = 60.0
# What Anthropic bills a reply served in the US only, on every kind of token.
_US_ONLY_RATE = 1.1
# A timeout passed by hand turns off the SDK's own guard on a long request, which allows
# an hour for 128,000 tokens out: a request is given that long for its cap, or more.
_SECONDS_PER_TOKEN_OUT = 3600 / 128_000
_DEFAULT_MAX_TOKENS = 1024
# What of a request the free token count takes.
_COUNTED = frozenset(
    ("model", "messages", "system", "tools", "tool_choice", "thinking", "output_config")
)


def _worth_retrying(exc: BaseException) -> bool:
    # Read off the status, not the class: the SDK names 529 OverloadedError, apart from
    # its InternalServerError.
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status == 429 and _spend_limit(exc):
            return False
        return status in (408, 409, 429) or status >= 500
    return isinstance(exc, anthropic.APIConnectionError)


def _spend_limit(exc: BaseException) -> bool:
    """A 429 for the spend limit the organisation has reached, which no wait lifts."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    code = details.get("error_code") if isinstance(details, dict) else None
    return code == "enforced_spend_limit_reached"


def _wait(state: RetryCallState) -> float:
    """As long as the provider asked, up to a minute, else a growing backoff."""
    exc = state.outcome.exception() if state.outcome is not None else None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    try:
        asked = float(headers.get("retry-after")) if headers is not None else None
    except (TypeError, ValueError):
        asked = None
    if asked is not None and asked >= 0:
        return min(asked, _LONGEST_WAIT)
    return float(_BACKOFF(state))


def keep_the_environment_out(client: anthropic.Anthropic) -> anthropic.Anthropic:
    """The client without the headers the SDK read from ANTHROPIC_CUSTOM_HEADERS, which
    a cell never holds."""
    client._custom_headers = {}
    return client


def build_sdk_client(
    *, base_url: str, api_key: str, timeout: float, max_retries: int = 0
) -> anthropic.Anthropic:
    """The SDK's client, given everything it would otherwise look for."""
    return keep_the_environment_out(
        anthropic.Anthropic(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
        )
    )


class AnthropicClient:
    """Calls Claude through the Messages API. One request per chat, no streaming.

    ``settings`` decide the request: the thinking, the effort, the forced or auto answer
    tool and whether it is strict. A temperature is never sent. With none, a notebook
    delivered before Day 8, the request is `legacy`'s: Day 7's, except on Haiku 4.5, which
    Day 7 sent temperature 0 and no thinking field, and which is now sent thinking
    disabled at Anthropic's default temperature, its answers filed under Day 7's key."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = PUBLIC_ADDRESS,
        timeout: float = 120.0,
        settings: CallSettings | None = None,
    ) -> None:
        self._model = model
        self._settings = settings
        self._timeout = timeout
        # The SDK's own retries are off: tenacity's 3 tries run inside each of the
        # runtime's 3, and a record left unanswered is asked once more, so a steady 429
        # costs a record 18 requests at most.
        self._client = build_sdk_client(base_url=base_url, api_key=api_key, timeout=timeout)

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
        params = self._request(messages, tools=tools, max_tokens=max_tokens)
        if (needed := params["max_tokens"] * _SECONDS_PER_TOKEN_OUT) > self._timeout:
            params["timeout"] = needed
        return self._to_chat_response(self._create(params))

    def count_tokens(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> int:
        """The input tokens `chat` would send for these messages, counted by Anthropic
        for free on the model's own tokenizer, the tool prompt it adds included."""
        params = self._request(messages, tools=tools, max_tokens=max_tokens)
        counted = {key: value for key, value in params.items() if key in _COUNTED}
        return int(self._count(counted).input_tokens)

    def close(self) -> None:
        self._client.close()

    def _request(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        cap = max_tokens if max_tokens is not None else _DEFAULT_MAX_TOKENS
        shape = self._settings or legacy("anthropic", self._model, cap)
        system = "\n\n".join(m.content or "" for m in messages if m.role == "system")
        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": cap,
            "messages": [self._to_message(m) for m in messages if m.role != "system"],
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                    **({"strict": True} if shape.strict else {}),
                }
                for t in tools
            ]
            # Forced where the model takes it: left to choose, Claude often writes a line
            # before the call, and an answer allowed 64 tokens can end in that line.
            params["tool_choice"] = (
                {"type": "tool", "name": tools[0].name, "disable_parallel_tool_use": True}
                if len(tools) == 1 and shape.tool == "forced"
                else {"type": "auto", "disable_parallel_tool_use": True}
            )
        if shape.thinking is not None:
            params["thinking"] = {"type": shape.thinking}
        if shape.effort not in (None, "none"):
            params["output_config"] = {"effort": shape.effort}
        return params

    @retry(
        retry=retry_if_exception(_worth_retrying),
        stop=stop_after_attempt(3),
        wait=_wait,
        reraise=True,
    )
    def _create(self, params: dict[str, Any]) -> Any:
        return self._client.messages.create(**params)

    @retry(
        retry=retry_if_exception(_worth_retrying),
        stop=stop_after_attempt(3),
        wait=_wait,
        reraise=True,
    )
    def _count(self, params: dict[str, Any]) -> Any:
        return self._client.messages.count_tokens(**params)

    @staticmethod
    def _to_message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id,
                        "content": m.content or "",
                    }
                ],
            }
        if m.role == "assistant" and m.tool_calls:
            blocks: list[dict[str, Any]] = (
                [{"type": "text", "text": m.content}] if m.content else []
            )
            blocks += [
                {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                for tc in m.tool_calls
            ]
            return {"role": "assistant", "content": blocks}
        text = m.content or ""
        if m.role == "user" and not text.strip():
            # The API refuses a turn with no text, on every try, and a record left
            # unanswered fails the pass: an empty record is shown as empty.
            text = "(empty)"
        return {"role": m.role, "content": text}

    def _to_chat_response(self, message: Any) -> ChatResponse:
        stop = getattr(message, "stop_reason", None)
        blocks = list(getattr(message, "content", None) or [])
        calls = [
            ToolCall(id=str(b.id), name=str(b.name), arguments=dict(b.input or {}))
            for b in blocks
            if getattr(b, "type", None) == "tool_use"
        ]
        text = "".join(str(b.text) for b in blocks if getattr(b, "type", None) == "text")
        # A refusal and a reply cut off at the cap are the model's answers, scored as
        # unusable: were they errors, a prompt that provoked them would leave its hard
        # records out of the score. A refusal's words may name a label, and a sentence
        # or a tool call cut off mid-way is not the answer the model was heading to.
        if stop in ("refusal", "max_tokens"):
            calls, text = [], ""
        refusal = None
        if stop == "refusal":
            category = _field(getattr(message, "stop_details", None), "category")
            refusal = str(category) if category else "uncategorized"
        usage = getattr(message, "usage", None)
        prompt_tokens = sum(
            int(getattr(usage, name, 0) or 0)
            for name in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        completion_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        # A typed object on the SDK's 1.x line, a plain dict on the 0.x line.
        thinking = _field(getattr(usage, "output_tokens_details", None), "thinking_tokens")
        # Where the workspace keeps inference in the US, the reply says so.
        us_only = getattr(usage, "inference_geo", None) == "us"
        return ChatResponse(
            content=text or None,
            tool_calls=calls,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                rate=_US_ONLY_RATE if us_only else 1.0,
                thinking_tokens=int(thinking or 0),
            ),
            model=str(getattr(message, "model", None) or self._model),
            finish_reason=str(stop) if stop is not None else None,
            refusal=refusal,
        )


def _field(value: object, name: str) -> Any:
    """A field of a typed SDK object or of the plain dict an older SDK leaves it as."""
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _card(found: object) -> dict[str, Any] | None:
    """The Models API record as plain JSON values, which both SDK lines give the same."""
    to_dict = getattr(found, "to_dict", None)
    if not callable(to_dict):
        return None
    card = to_dict(mode="json")
    return dict(card) if isinstance(card, Mapping) else None


def served(model: str | None, *, base_url: str, api_key: str, timeout: float) -> Served | None:
    """What one free call tells of the model: the names this key is served it under,
    the name asked for and its full ID, with the Models API record of it; no names and
    no record when it is not served (404); None when no model was asked for. A bad key
    raises, with status 401."""
    client = build_sdk_client(base_url=base_url, api_key=api_key, timeout=timeout)
    if model is None:
        client.models.list(limit=1)
        return None
    try:
        found = client.models.retrieve(model)
    except anthropic.NotFoundError:
        # A 404 names a model not served only where the list itself is found.
        client.models.list(limit=1)
        return Served([])
    return Served([model, str(getattr(found, "id", model))], _card(found))


def listed(*, base_url: str, api_key: str, timeout: float) -> list[dict[str, Any]]:
    """Every model the Models API lists for this key, active and deprecated, each with
    its full record, read page after page in one free call each. A bad key raises, with
    status 401."""
    client = build_sdk_client(base_url=base_url, api_key=api_key, timeout=timeout)
    return [card for found in client.models.list(limit=1000) if (card := _card(found)) is not None]


def count_tokens(
    model: str,
    messages: list[Message],
    *,
    tools: list[ToolSpec] | None,
    settings: CallSettings,
    base_url: str,
    api_key: str,
    timeout: float = 10.0,
) -> int:
    """The input tokens one call at ``settings`` would be billed for, counted free on
    the model's own tokenizer: the system text, the tools and the tool prompt Anthropic
    adds for them, the tool choice, the thinking and the effort."""
    client = AnthropicClient(
        model=model, api_key=api_key, base_url=base_url, timeout=timeout, settings=settings
    )
    try:
        return client.count_tokens(messages, tools=tools, max_tokens=settings.max_tokens)
    finally:
        client.close()


__all__ = [
    "PUBLIC_ADDRESS",
    "AnthropicClient",
    "build_sdk_client",
    "count_tokens",
    "keep_the_environment_out",
    "listed",
    "served",
]
