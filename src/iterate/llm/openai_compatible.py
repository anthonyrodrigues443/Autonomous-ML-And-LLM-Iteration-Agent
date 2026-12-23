"""LLMClient over any OpenAI-compatible endpoint.

One client for Ollama (default), Groq, Together, Deepseek, OpenAI's older models,
vLLM, and friends. They all speak the OpenAI chat-completions wire format, so swapping
backends is just ``base_url`` + ``model`` + ``api_key``. This class is the
translation layer: it maps our provider-agnostic types to the OpenAI request
shape and the response back to a normalized ``ChatResponse``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from iterate.config import get_settings
from iterate.core.tuning import tier_rate, unknown_tier
from iterate.schemas.llm import ChatResponse, ToolCall, Usage

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

    from iterate.core.call_settings import CallSettings
    from iterate.schemas.llm import Message, ToolSpec

log = logging.getLogger(__name__)

# Transient failures worth retrying; bad requests / auth errors are not.
_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
# The 429s OpenAI sends once the account's spend limit or quota is reached: no wait
# lifts them.
_SPEND_LIMIT_CODES = frozenset(
    {
        "organization_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
        "project_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "credit_balance_exhausted",
        "insufficient_quota",
    }
)
# What a harness model that takes no temperature gets on top of a reply's cap: it may
# think before it answers, and its thinking counts in max_tokens.
_ROOM_TO_THINK = 4096
# The seconds it gets for each token of that cap, where they pass the client's timeout:
# Anthropic's own library allows an hour for 128,000 tokens out.
_SECONDS_PER_TOKEN_OUT = 3600 / 128_000
# Groq's header for the requests a key has left today.
_REQUESTS_LEFT = "x-ratelimit-remaining-requests"
# Said once by each of the harness's clients that is refused it.
TIER_REFUSED = (
    "this OpenAI project does not allow the standard tier, so %s is asked at the project's "
    "own, and each reply is counted at the tier it names"
)


def _worth_retrying(exc: BaseException) -> bool:
    if isinstance(exc, RateLimitError) and (
        getattr(exc, "code", None) in _SPEND_LIMIT_CODES
        or getattr(exc, "type", None) in _SPEND_LIMIT_CODES
    ):
        return False
    return isinstance(exc, _RETRYABLE)


def _refuses_temperature(exc: BadRequestError) -> bool:
    """Whether a 400 refuses the temperature sent: by the field it names, or by its words
    where it names none, as Anthropic's OpenAI-compatible address does."""
    if exc.param:
        return exc.param == "temperature"
    said = str(field(exc.body, "message"))
    # A 400's words can quote other text: on Groq the tool call the model wrote, on vLLM
    # the whole request, its temperature beside its messages.
    return "temperature" in said and exc.code != "tool_use_failed" and "'messages'" not in said


def refuses_the_tier(exc: APIStatusError) -> bool:
    """Whether a request is refused for the tier it names, which a project can allow only
    some of."""
    return exc.status_code == 400 and exc.param == "service_tier"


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


def field(value: object, name: str) -> Any:
    """A field of a reply read three ways: a typed attribute, an extra field the library
    kept beside its types (a newer API field on an older library), or a plain dict."""
    if isinstance(value, Mapping):
        return value.get(name)
    found = getattr(value, name, None)
    if found is not None:
        return found
    extra = getattr(value, "model_extra", None)
    return extra.get(name) if isinstance(extra, Mapping) else None


def count(value: object) -> int:
    """A token count, 0 where the reply gives none."""
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


def thinking_fields(provider: str | None, shape: CallSettings | None) -> dict[str, Any]:
    """The request fields that switch a model's thinking, in its provider's own words:
    Groq's reasoning_effort (none turns it off), DeepSeek's thinking switch and effort,
    Together's reasoning switch or effort. Nothing for a model that does not think, or
    a provider iterate knows no switch of."""
    if shape is None or shape.thinking not in ("disabled", "adaptive"):
        return {}
    off = shape.thinking == "disabled"
    effort = shape.effort if shape.effort not in (None, "none") else None
    if provider == "groq":
        level = "none" if off else effort
        return {"reasoning_effort": level} if level is not None else {}
    if provider == "deepseek":
        if off:
            return {"thinking": {"type": "disabled"}}
        return {"thinking": {"type": "enabled"}, **({"reasoning_effort": effort} if effort else {})}
    if provider == "together":
        if off:
            return {"reasoning": {"enabled": False}}
        return {"reasoning_effort": effort} if effort else {"reasoning": {"enabled": True}}
    return {}


def warn_unknown_tier(tier: str | None) -> None:
    if unknown_tier(tier):
        log.warning(
            "the provider says it served a reply at its %r tier, which iterate did not ask "
            "for; the spend counts it at %gx the standard price",
            tier,
            tier_rate(tier),
        )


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
        provider: str | None = None,
        settings: CallSettings | None = None,
    ) -> None:
        # The model under test's provider and settings: the fields that switch its
        # thinking, OpenAI's tier and storage, Groq's requests left. The harness's own
        # client passes neither.
        self._provider = provider
        self._settings = settings
        self._takes_temperature = True
        self._takes_tier = True
        settings_ = get_settings()
        self._model = model if model is not None else settings_.iterate_model
        url = base_url if base_url is not None else settings_.iterate_backend_url
        key = api_key if api_key is not None else settings_.iterate_backend_api_key
        self._timeout = timeout if timeout is not None else settings_.iterate_backend_timeout
        self._client = keep_openais_own_at_home(
            OpenAI(base_url=url, api_key=key, timeout=self._timeout),
            url,
        )
        # Imported here: the factory imports this module.
        from iterate.llm.factory import alias_for_base_url

        # The harness's client names no provider, so its address says it is OpenAI's.
        harness = provider is None and settings is None
        self._on_openai = provider == "openai" or (harness and alias_for_base_url(url) == "openai")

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
        if temperature is not None and self._takes_temperature:
            params["temperature"] = temperature
        if max_tokens is not None:
            # max_tokens on every provider: DeepSeek and Together take nothing else.
            params |= self._capped(max_tokens)
        if self._on_openai:
            # The standard tier wherever the project allows it, so one set to Fast is not
            # billed at its rate, and nothing kept on OpenAI's side.
            if self._takes_tier:
                params["service_tier"] = "default"
            params["store"] = False
        if switch := thinking_fields(self._provider, self._settings):
            params["extra_body"] = switch
        # Only OpenAI's tier names are priced: Groq names its default on_demand.
        tiers = self._on_openai
        if self._provider == "groq":
            completion, left = self._create_counted(oai_messages, params)
            reply = self._to_chat_response(completion, tiers=tiers)
            return reply.model_copy(update={"requests_left": left}) if left is not None else reply
        # For the harness alone. The model under test is measured at the temperature and the
        # tier it is sent, so its refusal is raised.
        harness = self._provider is None and self._settings is None
        while True:
            try:
                completion = self._create(oai_messages, params)
            except BadRequestError as exc:
                if harness and "temperature" in params and _refuses_temperature(exc):
                    self._takes_temperature = False
                    log.warning(
                        "%s does not take a temperature, so the harness sends it none",
                        self._model,
                    )
                    del params["temperature"]
                    if max_tokens is not None:
                        params |= self._capped(max_tokens)
                elif harness and "service_tier" in params and refuses_the_tier(exc):
                    self._takes_tier = False
                    log.warning(TIER_REFUSED, self._model)
                    del params["service_tier"]
                else:
                    raise
            else:
                return self._to_chat_response(completion, tiers=tiers)

    def _capped(self, asked: int) -> dict[str, Any]:
        """A reply's cap: with room to think, and time to use it, where the model needs it."""
        if self._takes_temperature:
            return {"max_tokens": asked}
        cap = asked + _ROOM_TO_THINK
        return {"max_tokens": cap, "timeout": max(self._timeout, cap * _SECONDS_PER_TOKEN_OUT)}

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

    @retry(
        retry=retry_if_exception(_worth_retrying),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=10),
        reraise=True,
    )
    def _create_counted(
        self,
        messages: list[ChatCompletionMessageParam],
        params: dict[str, Any],
    ) -> tuple[ChatCompletion, int | None]:
        """The reply and the requests the key has left today, read from the reply's
        headers, which only the library's raw response keeps."""
        raw: Any = self._client.chat.completions.with_raw_response.create(
            model=self._model, messages=messages, **params
        )
        said = raw.headers.get(_REQUESTS_LEFT)
        left = int(said) if isinstance(said, str) and said.strip().isdigit() else None
        return cast("ChatCompletion", raw.parse()), left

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
    def _to_chat_response(completion: ChatCompletion, *, tiers: bool = True) -> ChatResponse:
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
        said_tier = field(completion, "service_tier") if tiers else None
        tier = str(said_tier) if isinstance(said_tier, str) else None
        warn_unknown_tier(tier)
        usage = Usage(rate=tier_rate(tier), tier=tier)
        # Groq and Together return the thinking as text, DeepSeek and some of Together's
        # as reasoning_content; Groq's count of it may read 0.
        said = field(message, "reasoning") or field(message, "reasoning_content")
        thinking = said if isinstance(said, str) and said else None
        found = completion.usage
        if found is not None:
            # Nested as OpenAI nests it, or flat on some of Together's models.
            thought = count(field(field(found, "completion_tokens_details"), "reasoning_tokens"))
            took = field(found, "prompt_tokens_details")
            usage = Usage(
                prompt_tokens=found.prompt_tokens,
                completion_tokens=found.completion_tokens,
                total_tokens=found.total_tokens,
                rate=usage.rate,
                thinking_tokens=thought or count(field(found, "reasoning_tokens")),
                cached_tokens=count(field(took, "cached_tokens")),
                cache_write_tokens=count(field(took, "cache_write_tokens")),
                tier=tier,
            )
        return ChatResponse(
            content=message.content,
            thinking=thinking,
            tool_calls=tool_calls,
            usage=usage,
            model=completion.model,
            finish_reason=choice.finish_reason,
            thought=usage.thinking_tokens > 0 or thinking is not None,
        )


__all__ = [
    "TIER_REFUSED",
    "OpenAICompatibleClient",
    "count",
    "field",
    "keep_openais_own_at_home",
    "refuses_the_tier",
    "thinking_fields",
]
