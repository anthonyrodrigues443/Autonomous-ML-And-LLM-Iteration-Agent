"""LLMClient over any OpenAI-compatible endpoint.

One client for Ollama (default), Groq, Together, Deepseek, OpenAI, vLLM, and
friends — they all speak the OpenAI chat-completions wire format, so swapping
backends is just ``base_url`` + ``model`` + ``api_key``. This class is the
translation layer: it maps our provider-agnostic types to the OpenAI request
shape and the response back to a normalized ``ChatResponse``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from iterate.config import get_settings
from iterate.schemas.llm import ChatResponse, ToolCall, Usage

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

    from iterate.schemas.llm import Message, ToolSpec

# Transient failures worth retrying; bad requests / auth errors are not.
_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
# The 429s OpenAI sends once the account's spend limit or quota is reached: no wait
# lifts them.
_SPEND_LIMIT_CODES = frozenset(
    {
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "credit_balance_exhausted",
        "insufficient_quota",
    }
)
# No OpenAI model bills its Fast tier (once named Priority) at more than twice its
# standard row.
_FAST_TIER_RATE = 2.0
_FAST_TIERS = ("priority", "fast")


def _worth_retrying(exc: BaseException) -> bool:
    if isinstance(exc, RateLimitError) and (
        getattr(exc, "code", None) in _SPEND_LIMIT_CODES
        or getattr(exc, "type", None) in _SPEND_LIMIT_CODES
    ):
        return False
    return isinstance(exc, _RETRYABLE)


def keep_openais_own_at_home(client: OpenAI, base_url: str) -> OpenAI:
    """The client, sending only this host what is this host's.

    The OpenAI library reads OPENAI_ORG_ID, OPENAI_PROJECT_ID and OPENAI_CUSTOM_HEADERS
    inside its constructor, for every client it builds, wherever that client points. The
    two ids are OpenAI's alone. The custom headers are for OpenAI or for a gateway the
    user put in front of it, so an address the user gave keeps them and the public
    address of another company iterate knows is sent none.

    Taken off the client once it is built, not marked as left out when it is built: what
    a mark removes differs between versions of the library. A copy of the client
    (`with_options`) reads the environment again, so iterate makes none.
    """
    # Imported here: the factory imports this module.
    from iterate.llm.factory import alias_for_base_url

    company = alias_for_base_url(base_url)
    if company == "openai":
        return client
    if company is not None:
        client.organization = None
        client.project = None
        client._custom_headers = {}
        return client
    # A gateway the user named: the two ids the library read from OPENAI_ORG_ID and
    # OPENAI_PROJECT_ID stay home, and a line the user wrote for one of them in
    # OPENAI_CUSTOM_HEADERS goes through. It is moved into the field the library sends
    # it from, since the library's own mark for the field can outrank a line written
    # in another case.
    written = {name.lower(): name for name in client._custom_headers}
    ids = {}
    for field, header in (("organization", "openai-organization"), ("project", "openai-project")):
        name = written.get(header)
        ids[field] = str(client._custom_headers[name]) if name is not None else None
    client._custom_headers = {
        name: value
        for name, value in client._custom_headers.items()
        if name.lower() not in ("openai-organization", "openai-project")
    }
    client.organization = ids["organization"]
    client.project = ids["project"]
    return client


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    """Tool-call arguments as a dict, whatever the backend sent. Groq emits the
    string "null" for no-arg tools; weak models can emit malformed JSON — both
    must degrade to {} (the loop nudges a retry), never crash the run."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class OpenAICompatibleClient:
    """Calls an OpenAI-compatible chat endpoint. Defaults come from config (local Ollama).

    Any constructor argument left ``None`` falls back to the central ``Settings``
    (env / .env), so deployment overrides happen via secrets, not code.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model if model is not None else settings.iterate_model
        url = base_url if base_url is not None else settings.iterate_backend_url
        key = api_key if api_key is not None else settings.iterate_backend_api_key
        self._client = keep_openais_own_at_home(
            OpenAI(
                base_url=url,
                api_key=key,
                timeout=timeout if timeout is not None else settings.iterate_backend_timeout,
            ),
            url,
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
        oai_messages = cast(
            "list[ChatCompletionMessageParam]",
            [self._to_openai_message(m) for m in messages],
        )
        # Only forward params the caller actually set, so backend defaults apply otherwise.
        params: dict[str, Any] = {}
        if tools:
            params["tools"] = [self._to_openai_tool(t) for t in tools]
        if temperature is not None:
            params["temperature"] = temperature
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        return self._to_chat_response(self._create(oai_messages, params))

    @retry(
        retry=retry_if_exception(_worth_retrying),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=10),
        reraise=True,
    )
    def _create(
        self,
        messages: list[ChatCompletionMessageParam],
        params: dict[str, Any],
    ) -> ChatCompletion:
        # **params yields an ambiguous (streaming?) overload → Any; we never stream.
        return cast(
            "ChatCompletion",
            self._client.chat.completions.create(model=self._model, messages=messages, **params),
        )

    @staticmethod
    def _to_openai_message(m: Message) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.name is not None:
            msg["name"] = m.name
        if m.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in m.tool_calls
            ]
        if m.tool_call_id is not None:
            msg["tool_call_id"] = m.tool_call_id
        return msg

    @staticmethod
    def _to_openai_tool(t: ToolSpec) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }

    @staticmethod
    def _to_chat_response(completion: ChatCompletion) -> ChatResponse:
        choice = completion.choices[0]
        message = choice.message
        tool_calls: list[ToolCall] = []
        for tc in message.tool_calls or []:
            if tc.type != "function":  # ignore non-function tool calls (e.g. custom)
                continue
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=_parse_arguments(tc.function.arguments),
                )
            )
        # The tier the reply was served on, whatever was asked: a project can default
        # to Fast.
        rate = _FAST_TIER_RATE if getattr(completion, "service_tier", None) in _FAST_TIERS else 1.0
        usage = Usage(rate=rate)
        if completion.usage is not None:
            usage = Usage(
                prompt_tokens=completion.usage.prompt_tokens,
                completion_tokens=completion.usage.completion_tokens,
                total_tokens=completion.usage.total_tokens,
                rate=rate,
            )
        return ChatResponse(
            content=message.content,
            tool_calls=tool_calls,
            usage=usage,
            model=completion.model,
            finish_reason=choice.finish_reason,
        )


__all__ = ["OpenAICompatibleClient", "keep_openais_own_at_home"]
