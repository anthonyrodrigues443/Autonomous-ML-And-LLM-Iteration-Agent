"""LLMClient for the harness on OpenAI's models that think first, over the Responses API.

These models take no max_tokens, and from GPT-5.4 on Chat Completions refuses them tools
beside thinking, so the loop calls them here, at OpenAI's own default effort. OpenAI's
older chat models stay on Chat Completions. A reply is read, and a tool is shaped, as for
the model under test, in `openai_responses`.

Nothing is stored at OpenAI, so the thinking behind a tool call comes back sealed and has
to go back with the call's result. A role sends back the call alone: the client keeps the
rest of each reply that made one, and puts it back where the call is.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any

from openai import APIStatusError, APITimeoutError, OpenAI
from tenacity import retry, retry_if_exception, wait_exponential

from iterate.config import get_settings
from iterate.llm.openai_compatible import (
    TIER_REFUSED,
    _worth_retrying,
    field,
    keep_openais_own_at_home,
    refuses_the_tier,
)
from iterate.llm.openai_responses import (
    _ROLES,
    _SECONDS_PER_TOKEN_OUT,
    chat_response,
    function_tool,
)
from iterate.schemas.llm import Usage

if TYPE_CHECKING:
    from tenacity import RetryCallState

    from iterate.schemas.llm import ChatResponse, Message, ToolCall, ToolSpec

log = logging.getLogger(__name__)

# A reply's cap where a role gives none.
_REPLY_TOKENS = 4096
# What it gets on top to think in, since thinking counts in the cap: OpenAI's advice, and
# room not used is not billed.
_ROOM_TO_THINK = 25_000
# How many calls have their reply kept, the newest. A coding session puts back a few dozen.
_KEPT_CALLS = 256
# The result of a call no role ran: OpenAI refuses a call that has none.
_NOT_RUN = "not run: one tool call is run at a time"
# How a refusal names the thinking put back: by what is sealed, or by the id of its item.
# Not by the word reasoning: a prompt OpenAI's policy flags is refused with a link to its
# reasoning guide.
_ABOUT_THINKING = re.compile(r"encrypted[ _]content|\brs_", re.IGNORECASE)
_TRIES = 5
_BACKOFF = wait_exponential(min=1, max=10)
_LONGEST_WAIT = 60.0
# A wait this long is said, since a silent one looks like a hang.
_SAID_WAIT = 5.0


class FailedReplyError(RuntimeError):
    """OpenAI answered that the reply failed. The message is its own, and so is the code."""

    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(message)
        self.code = code


def _headers(exc: BaseException | None) -> Any:
    """The headers of the answer an error came with. Empty where it came with none."""
    return getattr(getattr(exc, "response", None), "headers", {})


def _worth_asking_again(exc: BaseException) -> bool:
    """Whether a wait may lift it. No wait lifts what OpenAI's policy refused or what OpenAI
    says not to send again, and a request that timed out is asked again by `_ask`, once."""
    if isinstance(exc, FailedReplyError):
        return exc.code != "invalid_prompt" and "policy" not in exc.code
    if _headers(exc).get("x-should-retry") == "false":
        return False
    return _worth_retrying(exc) and not isinstance(exc, APITimeoutError)


def _asked_wait(state: RetryCallState) -> float:
    """The seconds OpenAI's answer says to wait. 0 where it names no wait."""
    headers = _headers(state.outcome.exception() if state.outcome is not None else None)
    for name, in_a_second in (("retry-after-ms", 1000), ("retry-after", 1)):
        said = headers.get(name, "")
        try:
            wait = float(said) / in_a_second
        except ValueError:
            wait = _seconds_until(said)
        if 0 < wait < math.inf:
            return wait
    return 0.0


def _seconds_until(date: str) -> float:
    """The seconds from now to the date `Retry-After` may hold in their place. 0 for a text
    that is no date, or a date with no time zone."""
    try:
        return (parsedate_to_datetime(date) - datetime.now(UTC)).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _wait(state: RetryCallState) -> float:
    """As long as OpenAI asked, up to a minute, and never less than a growing backoff: a
    refused request counts in the rate limit too."""
    return max(float(_BACKOFF(state)), min(_asked_wait(state), _LONGEST_WAIT))


def _give_up(state: RetryCallState) -> bool:
    """After the last try, or where OpenAI asks for a longer wait than the tries left cover,
    a minute each: a limit that lasts hours is raised at once."""
    left = _TRIES - state.attempt_number
    return left <= 0 or _asked_wait(state) > left * _LONGEST_WAIT


def _say_a_long_wait(state: RetryCallState) -> None:
    wait, asked, model = state.upcoming_sleep, _asked_wait(state), state.args[0].model
    if wait < _SAID_WAIT:
        return
    if asked > _LONGEST_WAIT:
        log.warning(
            "OpenAI asked to wait %.0f s, and %s is asked again every %.0f s until then",
            asked,
            model,
            wait,
        )
    elif wait > _BACKOFF(state):
        log.warning("OpenAI asked to wait %.0f s before %s is asked again", wait, model)
    else:
        log.warning("OpenAI could not answer, so %s is asked again in %.0f s", model, wait)


@dataclass(frozen=True)
class _Reply:
    """A reply that called a tool: its items as OpenAI sent them, and its calls as read."""

    items: list[dict[str, Any]]
    calls: list[ToolCall]


class OpenAIHarnessClient:
    """Runs the loop on one OpenAI model that thinks first. One client serves every role,
    and is safe from two threads at once."""

    def __init__(
        self, *, model: str, api_key: str, base_url: str, timeout: float | None = None
    ) -> None:
        self._model = model
        self._timeout = timeout if timeout is not None else get_settings().iterate_backend_timeout
        # The library's own retries are off: they would run inside each of tenacity's tries.
        self._client = keep_openais_own_at_home(
            OpenAI(base_url=base_url, api_key=api_key, timeout=self._timeout, max_retries=0),
            base_url,
        )
        self._lock = threading.Lock()
        self._kept: dict[str, _Reply] = {}
        self._said_unreadable = False
        self._takes_tier = True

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
        """One reply, asked for once more where the first ran out of room. An error that
        ends the second ask has the first's ``usage``, which is billed all the same.
        ``temperature`` is the interface's and is never sent: a model that thinks refuses
        one."""
        asked = max_tokens if max_tokens is not None else _REPLY_TOKENS
        reply = self._ask(messages, tools, asked + _ROOM_TO_THINK)
        answer = chat_response(_without_notes(reply), self._model)
        if answer.finish_reason == "length":
            spent = answer.usage
            try:
                log.warning(
                    "%s ran out of room before it finished its reply, so it was asked again "
                    "with more room",
                    self._model,
                )
                reply = self._ask(messages, tools, asked + 2 * _ROOM_TO_THINK)
                answer = chat_response(_without_notes(reply), self._model)
                answer = answer.model_copy(update={"usage": _both(spent, answer.usage)})
            except BaseException as exc:
                exc.usage = spent  # type: ignore[attr-defined]
                raise
        if answer.tool_calls:
            self._keep(reply, answer.tool_calls)
        return answer

    def _ask(self, messages: list[Message], tools: list[ToolSpec] | None, cap: int) -> Any:
        items, put_back = self._input(messages)
        params: dict[str, Any] = {
            "model": self._model,
            "input": items,
            "max_output_tokens": cap,
            "store": False,
            "timeout": max(self._timeout, cap * _SECONDS_PER_TOKEN_OUT),
        }
        if self._takes_tier:
            params["service_tier"] = "default"
        if tools:
            params["tools"] = [function_tool(t, strict=False) for t in tools]
            params["tool_choice"] = "auto"
            params["parallel_tool_calls"] = False
        timed_out = False
        while True:
            try:
                return self._create(params)
            except APITimeoutError:
                # Each of these waited many minutes, so a second is raised.
                if timed_out:
                    raise
                timed_out = True
            except APIStatusError as exc:
                if "service_tier" in params and refuses_the_tier(exc):
                    self._send_no_tier()
                    del params["service_tier"]
                elif put_back and _refuses_the_thinking(exc):
                    self._forget(put_back)
                    params["input"], put_back = self._input(messages)
                else:
                    raise

    @retry(
        retry=retry_if_exception(_worth_asking_again),
        stop=_give_up,
        wait=_wait,
        before_sleep=_say_a_long_wait,
        reraise=True,
    )
    def _create(self, params: dict[str, Any]) -> Any:
        reply = self._client.responses.create(**params)
        if field(reply, "status") == "failed":
            error = field(reply, "error")
            said = field(error, "message") or "the reply failed, and OpenAI gave no reason"
            raise FailedReplyError(str(said), str(field(error, "code") or ""))
        return reply

    def _input(self, messages: list[Message]) -> tuple[list[dict[str, Any]], list[str]]:
        """The conversation as the API's items, and the calls whose whole reply is in it."""
        answered = {m.tool_call_id for m in messages if m.role == "tool"}
        items: list[dict[str, Any]] = []
        put_back: list[str] = []
        for message in messages:
            if message.role == "tool":
                items.append(_result(message.tool_call_id, message.content or ""))
                continue
            calls = message.tool_calls
            reply = self._reply_with(calls)
            if reply is not None:
                items += reply.items
                calls = reply.calls
                put_back += [call.id for call in calls]
            else:
                if message.content:
                    role = _ROLES.get(message.role, "user")
                    items.append({"role": role, "content": message.content})
                items += [_plain(call) for call in calls]
            items += [_result(call.id, _NOT_RUN) for call in calls if call.id not in answered]
        return items, put_back

    def _reply_with(self, calls: list[ToolCall]) -> _Reply | None:
        """The kept reply these calls came in. None where none is kept, or where a call no
        longer says what the reply said."""
        with self._lock:
            reply = self._kept.get(calls[0].id) if calls else None
        return reply if reply is not None and all(c in reply.calls for c in calls) else None

    def _keep(self, reply: Any, calls: list[ToolCall]) -> None:
        # The library reads a type newer than itself as another, which it would warn of.
        items = [item.to_dict(warnings=False) for item in reply.output]
        with self._lock:
            self._kept |= dict.fromkeys((call.id for call in calls), _Reply(items, calls))
            for oldest in list(self._kept)[:-_KEPT_CALLS]:
                del self._kept[oldest]

    def _forget(self, call_ids: list[str]) -> None:
        with self._lock:
            for call_id in call_ids:
                self._kept.pop(call_id, None)
            said, self._said_unreadable = self._said_unreadable, True
        if not said:
            log.warning(
                "OpenAI could not read back the thinking %s sent with an earlier tool call, "
                "so it was asked again without it",
                self._model,
            )

    def _send_no_tier(self) -> None:
        with self._lock:
            said, self._takes_tier = not self._takes_tier, False
        if not said:
            log.warning(TIER_REFUSED, self._model)


def _without_notes(reply: Any) -> Any:
    """The reply without the notes the model wrote on the way to its answer or its call. A
    reply that is notes alone keeps them: they are all it says."""
    output = field(reply, "output") or []
    kept = [item for item in output if field(item, "phase") != "commentary"]
    if not any(field(item, "type") in ("message", "function_call") for item in kept):
        return reply
    return reply.model_copy(update={"output": kept})


def _plain(call: ToolCall) -> dict[str, Any]:
    """A call as its message tells it, with no item id: OpenAI asks for the thinking that
    came with an id it gave."""
    return {
        "type": "function_call",
        "call_id": call.id,
        "name": call.name,
        "arguments": json.dumps(call.arguments),
    }


def _result(call_id: str | None, output: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def _refuses_the_thinking(exc: APIStatusError) -> bool:
    """Whether a request is refused for the thinking put back in it: a 400, or the 404 of
    an item OpenAI cannot find."""
    said = f"{exc.code} {exc.param} {field(exc.body, 'message')}"
    return exc.status_code in (400, 404) and bool(_ABOUT_THINKING.search(said))


def _both(first: Usage, second: Usage) -> Usage:
    """What two tries at one reply used. Served at two rates, they are counted at the
    dearer, so the cost never reads low."""
    return Usage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
        rate=max(first.rate, second.rate),
        thinking_tokens=first.thinking_tokens + second.thinking_tokens,
        cached_tokens=first.cached_tokens + second.cached_tokens,
        cache_write_tokens=first.cache_write_tokens + second.cache_write_tokens,
        tier=second.tier,
    )


__all__ = ["FailedReplyError", "OpenAIHarnessClient"]
