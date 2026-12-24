"""`ask()`: one prompt across every record, from inside a session cell.

The harness owns the call so the model, temperature and endpoint cannot change
between experiments. Calls run concurrently and every answer is cached. The
allowed answers are a tool schema, not an instruction. A row the model answered
unusably is retried, then recorded as unparseable and scored as wrong. A row the
provider never answered is not the model's answer: it is asked once more after the
pass, and if it is still unanswered it comes back as NO_REPLY and is left out of the
score, or, past one row in five, the pass raises.

In a run with a spend ledger every billed reply is counted as it lands, and a call or a
pass the tuning budget cannot pay for is never sent.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from iterate.core.call_settings import lower_effort_taken
from iterate.llm.claude_models import forced_tool_refused
from iterate.schemas.llm import Message, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from iterate.core.call_settings import CallSettings
    from iterate.core.prompting import Prompt
    from iterate.core.spend import SpendLedger
    from iterate.llm.base import LLMClient
    from iterate.schemas.llm import Usage

log = logging.getLogger(__name__)

# What a row's answer is when the model could not be made to produce a usable one.
# A distinct sentinel rather than an empty string or a guessed label: it must score
# as wrong, and it must be countable afterwards.
UNPARSEABLE = "__unparseable__"
# What a row's answer is when the provider never answered it, asked twice. Not the
# model's answer: left out of the score, and out of the score it is compared with.
NO_REPLY = "__no_reply__"

_ANSWER_TOOL = "answer"
_DEFAULT_WORKERS = 8
_DEFAULT_RETRIES = 2

_ANSWER_MAX_TOKENS = 64
_FREE_TEXT_MAX_TOKENS = 512
# A free-text answer's cap: its longest training answer at one token a byte, this many
# times over, and room for the answer tool's call around it.
_FREE_TEXT_SAFETY = 2
_TOOL_CALL_ROOM = 32
# Long enough for a rate limit's minute or a short outage to pass.
_SECOND_ASK_WAIT = 30.0

# What Groq and what Ollama say when they turn down the model's own tool call. The model
# answered. Ollama's other words for it are in `unreadable_tool_call`.
_TURNED_DOWN = ("tool_use_failed", "error parsing tool call")
# A request the provider will not take as it was sent: too long for the context, a
# tool call the model malformed (groq's 400). Left out, a prompt that provoked it would
# drop its hard records from its own score.
_REFUSED_AS_SENT = (400, 413, 422)

# What a provider says when the account's own spend limit is reached, which no wait
# lifts: Anthropic's tier cap (429), Groq's cap (400) and OpenAI's caps and quota (429)
# name it in a code, and a limit set on an Anthropic account says it in words (400).
# A 402 is a bill the account has not paid, on every provider.
_SPEND_LIMIT_CODES = frozenset(
    {
        "enforced_spend_limit_reached",
        "blocked_api_access",
        "organization_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
        "project_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "credit_balance_exhausted",
        "insufficient_quota",
    }
)
_SPEND_LIMIT_WORDS = ("You have reached your specified API usage limits",)
_UNPAID = 402
_DETAIL_CHARS = 120

# The kernel's environment variable holding the token of the run it belongs to.
TUNING_RUN_ENV = "ITERATE_TUNING_RUN"
# The refusal category Claude names for a prompt that asks for its reasoning.
_REASONING_EXTRACTION = "reasoning_extraction"
# The finish reasons of a reply the answer cap cut off, Claude's and the OpenAI wire's.
_CUT = ("max_tokens", "length")
# A request field iterate sends that a provider's 400 can name, by the words it names it
# with, and the setting it is: the request as sent is refused the same on every try.
_SENT_FIELDS = (
    ("max_tokens", "cap"),
    ("max_completion_tokens", "cap"),
    ("max_output_tokens", "cap"),
    ("tool_choice", "tool"),
    ("temperature", "temperature"),
    ("top_p", "temperature"),
    ("reasoning_effort", "effort"),
    ("reasoning", "effort"),
    ("effort", "effort"),
    ("thinking", "effort"),
)
_PARAM = re.compile(r"""['"]param['"]\s*:\s*['"]([^'"]+)['"]""")


class NoReplyError(RuntimeError):
    """The provider answered none of the tries for more than one record in five, asked
    twice: an outage, a rate limit that outlasted the retries, a key or a model it
    refuses. Too few records are left to score the pass on."""


class TuningBudgetSpent(NoReplyError):  # noqa: N818
    """The tuning budget cannot pay for the next call, or the next pass, to the model
    under test.

    A NoReplyError, so a pass it cuts is not scored, on the host and in a session
    alike. Nothing it stops is asked again or left out as a record never answered.
    """

    code = "tuning_budget"


class ProviderSpendLimit(TuningBudgetSpent):
    """The provider said the account's own spend limit is reached. No wait lifts it,
    and what it turns away is not the model's answer."""

    code = "provider_spend_limit"


class PassTooBig(TuningBudgetSpent):
    """Pass admission: what is left cannot pay for this pass, though it may pay for a
    smaller one, so no stop is stored. ``fits`` is about how many of its calls it pays
    for, and ``calls`` how many it needed."""

    def __init__(self, message: str, fits: int = 0, calls: int = 0) -> None:
        super().__init__(message)
        self.fits = fits
        self.calls = calls


@dataclass
class AskStats:
    """What one pass over the data cost."""

    calls: int = 0
    cached: int = 0
    unparseable: int = 0
    no_reply: int = 0
    # Where, in the pass, the provider never answered: what submit() reports.
    no_reply_rows: list[int] = field(default_factory=list)
    # Paid: every billed try, retries of an unusable answer included.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: list[str] = field(default_factory=list)
    # Served: the one call whose reply became each record's answer, over the records
    # where it is known. What serving the prompt costs per record, never the spend.
    served_prompt_tokens: int = 0
    served_completion_tokens: int = 0
    served_records: int = 0
    # Paid for the tries whose reply did not become the record's answer: what asking
    # the same records again costs beyond the served tokens.
    retried_prompt_tokens: int = 0
    retried_completion_tokens: int = 0
    # Answered fresh by a reply that carried no usage: no tokens to measure, not none spent.
    unmetered: int = 0
    # Records the provider's safety check declined, by the category it named. Each is
    # scored unparseable and never asked again.
    refusals: dict[str, int] = field(default_factory=dict)
    # Records whose reply the cap cut where the same cap cuts it again: the model thought,
    # or was left to call the answer tool itself.
    cut: int = 0
    # A lower --target-effort is one the pass's settings can take.
    lower_effort: bool = False
    # The requests the key has left today, the fewest any reply of the pass said (Groq).
    requests_left: int | None = None
    # The setting the first 400 that named a field iterate sent refused: tool,
    # temperature, effort or cap.
    refused_field: str | None = None

    def summary(self) -> str:
        parts = [f"{self.calls} calls", f"{self.cached} cached"]
        if self.unparseable:
            parts.append(f"{self.unparseable} unparseable")
        if self.no_reply:
            parts.append(f"{self.no_reply} not answered by the provider")
        if self.refusals:
            named = ", ".join(f"{n} {c}" for c, n in sorted(self.refusals.items()))
            who = _refuser(*self.refusals)
            parts.append(f"{sum(self.refusals.values())} refused by {who} ({named})")
        if self.cut:
            parts.append(f"{self.cut} cut at the answer cap ({_cut_remedy(self.lower_effort)})")
        said = ", ".join(parts)
        if _REASONING_EXTRACTION in self.refusals:
            said += (
                f"; {_REASONING_EXTRACTION} means the prompt asks the model to write out its "
                "reasoning, which Claude declines: ask for the answer alone"
            )
        return said


def _cut_remedy(lower_effort: bool) -> str:
    return "raise --target-max-tokens" + (" or lower --target-effort" if lower_effort else "")


class AnswerCache:
    """Answers keyed by (who answered, model, prompt, rendered record).

    File-backed so the cache survives across experiments in a run: the baseline
    prompt gets re-run, and a session re-tries a prompt it has already scored. Both
    become free. Falls back to memory if the path cannot be opened, because a broken
    cache must never stop a run.

    The same file keeps the tokens of the call behind each answer, the category of each
    refusal, and each run's tuning spend: it is the one file a confined kernel may write
    outside its folder.
    """

    def __init__(self, path: Path | str | None) -> None:
        from iterate.core.spend import SPEND_TABLES

        self._lock = threading.Lock()
        self._memory: dict[str, str] = {}
        self._tokens: dict[str, tuple[int, int]] = {}
        self._refusals: dict[str, str] = {}
        self._conn: sqlite3.Connection | None = None
        self._path = path
        # Each side table is a feature of its own: one that cannot be made on this db
        # turns off, and the answers are still served.
        self._tokens_ok = False
        self._refusals_ok = False
        self._warned = False
        if path is None:
            return
        try:
            conn = sqlite3.connect(str(path), check_same_thread=False)
            conn.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT)")
            conn.commit()
            self._conn = conn
        except sqlite3.Error as exc:
            log.info("answer cache unavailable at %s (%s); using memory only", path, exc)
            return
        self._tokens_ok = self._create(conn, _ANSWER_TOKENS_TABLE)
        self._refusals_ok = self._create(conn, _ANSWER_REFUSALS_TABLE)
        for statement in SPEND_TABLES:
            self._create(conn, statement)

    @property
    def path(self) -> Path | str | None:
        return self._path

    @property
    def opened(self) -> bool:
        """Whether the answers are on disk, not in memory only."""
        return self._conn is not None

    def _create(self, conn: sqlite3.Connection, statement: str) -> bool:
        try:
            conn.execute(statement)
            conn.commit()
        except sqlite3.Error as exc:
            self._rollback()
            log.info("answer cache at %s cannot hold a side table (%s)", self._path, exc)
            return False
        return True

    def _rollback(self) -> None:
        # A failed write left open holds its lock, and every other process's read then
        # waits it out and fails.
        if self._conn is None:
            return
        with contextlib.suppress(sqlite3.Error):
            self._conn.rollback()

    def get(self, key: str) -> str | None:
        with self._lock:
            if key in self._memory:
                return self._memory[key]
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    "SELECT value FROM answers WHERE key = ?", (key,)
                ).fetchone()
            except sqlite3.Error as exc:
                log.info("answer cache read failed at %s (%s); asking the model", self._path, exc)
                return None
            if row is None:
                return None
            self._memory[key] = str(row[0])
            return self._memory[key]

    def tokens(self, key: str) -> tuple[int, int] | None:
        """The (prompt, completion) tokens of the one call that produced the answer
        filed under ``key``, or None where they were never stored."""
        with self._lock:
            if key in self._tokens:
                return self._tokens[key]
            if self._conn is None or not self._tokens_ok:
                return None
            try:
                row = self._conn.execute(
                    "SELECT prompt_tokens, completion_tokens FROM answer_tokens WHERE key = ?",
                    (key,),
                ).fetchone()
            except sqlite3.Error as exc:
                log.info("answer cache read failed at %s (%s)", self._path, exc)
                return None
            if row is None:
                return None
            self._tokens[key] = (int(row[0]), int(row[1]))
            return self._tokens[key]

    def refusal(self, key: str) -> str | None:
        """The category the provider's safety check named when it declined the record
        whose answer is filed under ``key``, or None where it did not decline it."""
        with self._lock:
            if key in self._refusals:
                return self._refusals[key]
            if self._conn is None or not self._refusals_ok:
                return None
            try:
                row = self._conn.execute(
                    "SELECT category FROM answer_refusals WHERE key = ?", (key,)
                ).fetchone()
            except sqlite3.Error as exc:
                log.info("answer cache read failed at %s (%s)", self._path, exc)
                return None
            if row is None:
                return None
            self._refusals[key] = str(row[0])
            return self._refusals[key]

    def put(
        self,
        key: str,
        value: str,
        tokens: tuple[int, int] | None = None,
        refusal: str | None = None,
    ) -> None:
        with self._lock:
            self._memory[key] = value
            if tokens is not None:
                self._tokens[key] = tokens
            if refusal is not None:
                self._refusals[key] = refusal
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO answers (key, value) VALUES (?, ?)", (key, value)
                )
                if tokens is not None and self._tokens_ok:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO answer_tokens "
                        "(key, prompt_tokens, completion_tokens) VALUES (?, ?, ?)",
                        (key, *tokens),
                    )
                if refusal is not None and self._refusals_ok:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO answer_refusals (key, category) VALUES (?, ?)",
                        (key, refusal),
                    )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._rollback()
                if not self._warned:
                    self._warned = True
                    log.info(
                        "answer cache write failed at %s (%s); kept in memory", self._path, exc
                    )

    def write(self, statement: str, params: Sequence[Any]) -> str | None:
        """One statement, committed: None, or what the db could not do."""
        with self._lock:
            if self._conn is None:
                return "cannot be opened"
            try:
                self._conn.execute(statement, params)
                self._conn.commit()
            except sqlite3.Error as exc:
                self._rollback()
                return f"cannot be written ({exc})"
            return None

    def write_many(self, statement: str, rows: Sequence[Sequence[Any]]) -> str | None:
        """One statement over every row, committed as one: None, or what the db could
        not do, in which case no row is written."""
        with self._lock:
            if self._conn is None:
                return "cannot be opened"
            try:
                self._conn.executemany(statement, rows)
                self._conn.commit()
            except sqlite3.Error as exc:
                self._rollback()
                return f"cannot be written ({exc})"
            return None

    def read(self, statement: str, params: Sequence[Any]) -> list[Any]:
        """Every row, read to the end so no cursor is left holding the db. Raises
        sqlite3.Error, including when there is no db."""
        with self._lock:
            if self._conn is None:
                raise sqlite3.OperationalError("the db cannot be opened")
            return self._conn.execute(statement, params).fetchall()


# Tokens beside each answer in a table of their own: an older iterate's INSERT OR
# REPLACE into answers rewrites the answers row whole and leaves this one standing.
_ANSWER_TOKENS_TABLE = (
    "CREATE TABLE IF NOT EXISTS answer_tokens ("
    "key TEXT PRIMARY KEY, prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL"
    ") WITHOUT ROWID"
)
# The category of a refused answer, which UNPARSEABLE does not keep, in a table of its
# own for the same reason.
_ANSWER_REFUSALS_TABLE = (
    "CREATE TABLE IF NOT EXISTS answer_refusals ("
    "key TEXT PRIMARY KEY, category TEXT NOT NULL"
    ") WITHOUT ROWID"
)


def _key(
    scope: str,
    model: str,
    prompt: Prompt,
    rendered: str,
    call: Mapping[str, object] | None = None,
) -> str:
    # With no scope the key is the one every answer before v0.7 was filed under, and
    # with no call the one every answer before Day 8 was.
    fields: dict[str, object] = {"model": model, "system": prompt.system, "user": rendered}
    if scope:
        fields["scope"] = scope
    if call:
        fields["call"] = dict(call)
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def call_key_for(
    settings: CallSettings | None, *, provider: str, model: str, default_cap: int
) -> dict[str, object]:
    """The part of ``settings`` an answer is filed under: the fields that differ from
    the request Day 7 sent this model."""
    if settings is None:
        return {}
    from iterate.core.call_settings import legacy

    return settings.key_fields(legacy(provider, model, default_cap, like=settings))


# A number the model wrote, possibly wrapped in prose: "4", "4.5", "I'd say 3".
# Anchored to a token boundary so the 5 in "5 stars" is read and the 3 in "GPT-3"
# is not — a stray identifier scoring as a rating is a silent wrong answer.
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])")


def numeric_answer_tool(
    low: float | None, high: float | None, *, strict: bool = False
) -> ToolSpec:
    """The tool for a NUMERIC target: a number, bounded where bounds are known.

    Same idea as the enum. A rating outside the observed range is not something the
    model can express, so the commonest scoring failure — answering 7 on a 1-to-5
    scale — is structurally impossible rather than something to catch afterwards.

    ``strict`` is the schema a strict tool takes: no numeric bounds, which it refuses,
    so the range is said in words and `coerce_number` still checks it.
    """
    value: dict[str, Any] = {"type": "number", "description": "The value for this record."}
    if strict:
        if low is not None or high is not None:
            value["description"] = f"The value for this record{_range_words(low, high)}."
    else:
        if low is not None:
            value["minimum"] = low
        if high is not None:
            value["maximum"] = high
    return ToolSpec(
        name=_ANSWER_TOOL,
        description="Give your answer for this record as a number. Call this exactly once.",
        parameters=_schema(value, strict=strict),
    )


def _range_words(low: float | None, high: float | None) -> str:
    if low is not None and high is not None:
        return f", from {low:g} to {high:g}"
    return f", {low:g} or more" if low is not None else f", {high:g} or less"


def _schema(value: dict[str, Any], *, strict: bool) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": {"value": value}, "required": ["value"]}
    if strict:
        schema["additionalProperties"] = False
    return schema


def coerce_number(text: str | None, low: float | None, high: float | None) -> str:
    """A number out of a reply, or the sentinel.

    A reply containing more than one number is UNPARSEABLE rather than
    first-wins: "somewhere between 3 and 4" names two and picking either invents a
    precision the model did not express. Same rule as a reply naming two labels.
    """
    if text is None:
        return UNPARSEABLE
    found = _NUMBER.findall(text.strip())
    if len(found) != 1:
        return UNPARSEABLE
    value = float(found[0])
    if low is not None and value < low:
        return UNPARSEABLE
    if high is not None and value > high:
        return UNPARSEABLE
    return repr(value)


def answer_tool(labels: Sequence[str] | None, *, strict: bool = False) -> ToolSpec:
    """The one tool the model under test may call.

    With a known label set the argument is an enum, so an out-of-vocabulary answer is
    not something the model can express. Without one (a free-text target) it is a
    plain string and parsing does the work instead. ``strict`` closes the schema, as a
    strict tool needs.
    """
    value: dict[str, Any] = {"type": "string", "description": "The answer for this record."}
    if labels:
        value["enum"] = [str(label) for label in labels]
    return ToolSpec(
        name=_ANSWER_TOOL,
        description="Give your answer for this record. Call this exactly once.",
        parameters=_schema(value, strict=strict),
    )


def coerce(text: str | None, labels: Sequence[str] | None) -> str:
    """Map a free-text reply onto the label set, or report it unparseable.

    Only used when the model answered with prose instead of calling the tool. Exact
    match first, then a UNIQUE substring match — "I think this is toxic" resolves,
    while a reply naming two labels does not, because guessing which one it meant is
    how a wrong answer becomes a right one by accident.
    """
    if text is None:
        return UNPARSEABLE
    cleaned = text.strip()
    if not cleaned:
        return UNPARSEABLE
    if not labels:
        return cleaned

    normalised = cleaned.casefold()
    for label in labels:
        if normalised == str(label).strip().casefold():
            return str(label)

    # Scanned by POSITION, longest alternative first, with word boundaries. Label
    # comparison gets both of these wrong: "the intent is timer" must not read as
    # ambiguous with "time", and "toxic or not toxic" must.
    ordered = sorted((str(label).strip() for label in labels), key=len, reverse=True)
    pattern = "|".join(re.escape(label.casefold()) for label in ordered)
    found = re.findall(rf"(?<!\w)(?:{pattern})(?!\w)", normalised)
    distinct = set(found)
    if len(distinct) != 1:
        return UNPARSEABLE
    matched = distinct.pop()
    return next(str(label) for label in labels if str(label).strip().casefold() == matched)


class _Asked(NamedTuple):
    answer: str
    # Paid: every try that got a reply.
    prompt_tokens: int
    completion_tokens: int
    error: str | None
    # False when no try got a reply from the provider.
    replied: bool
    # The one call whose reply became the answer, where the reply said what it cost.
    served: tuple[int, int] | None
    # That reply came and said nothing of its tokens.
    unmetered: bool = False
    # A reply landed: an unusable answer is then the model's own, and kept.
    landed: bool = False
    # The category the provider's safety check named, where it declined the record.
    refusal: str | None = None
    # The cap cut the reply, and the same cap cuts it again.
    cut: bool = False
    # The requests the key has left today, where the reply said.
    requests_left: int | None = None
    # The setting a 400 refused, where it named a field iterate sent.
    refused_field: str | None = None


def _answer_cap(
    labels: Sequence[str] | None, numeric_range: tuple[float | None, float | None] | None
) -> int:
    return _ANSWER_MAX_TOKENS if labels or numeric_range else _FREE_TEXT_MAX_TOKENS


@dataclass(frozen=True)
class FreeTextCap:
    """The tokens a free-text answer may take, and the longest training answer they were
    sized from: its characters, and its bytes as `answer_bytes` counts them."""

    tokens: int
    longest_chars: int
    longest_bytes: int

    @property
    def at_ceiling(self) -> bool:
        """Whether the longest answer asks for more than the 512 a free-text answer gets."""
        return _FREE_TEXT_SAFETY * self.longest_bytes + _TOOL_CALL_ROOM > self.tokens


def cap_from_answers(answers: Iterable[object]) -> FreeTextCap:
    """The cap for a free-text answer, from the training answers alone: twice the
    longest, as `answer_bytes` counts it, and 32 tokens for the answer tool's call
    around it, at least the 64 a label gets and at most 512. With no answer, 512."""
    longest = max((str(answer) for answer in answers), key=answer_bytes, default=None)
    if longest is None:
        return FreeTextCap(_FREE_TEXT_MAX_TOKENS, 0, 0)
    size = answer_bytes(longest)
    sized = _FREE_TEXT_SAFETY * size + _TOOL_CALL_ROOM
    return FreeTextCap(
        min(_FREE_TEXT_MAX_TOKENS, max(_ANSWER_MAX_TOKENS, sized)), len(longest), size
    )


def answer_bytes(answer: str) -> int:
    """The bytes of ``answer`` written as a JSON string, quotes included, with every
    character outside ASCII as an escape: never fewer than the tokens the answer takes,
    as the answer tool's argument or as plain text, on a tokenizer whose every token
    holds at least a byte, as byte-level and byte-fallback ones do. An escape is longer
    than its character's UTF-8 bytes, so the count holds whether a model writes such a
    character as itself or as its escape."""
    return len(json.dumps(answer))


def _tool_for(
    labels: Sequence[str] | None,
    numeric_range: tuple[float | None, float | None] | None,
    *,
    strict: bool = False,
) -> ToolSpec:
    if numeric_range:
        return numeric_answer_tool(*numeric_range, strict=strict)
    return answer_tool(labels, strict=strict)


def _one(
    client: LLMClient,
    prompt: Prompt,
    rendered: str,
    labels: Sequence[str] | None,
    retries: int,
    numeric_range: tuple[float | None, float | None] | None = None,
    *,
    before_try: Callable[[], None] | None = None,
    on_reply: Callable[[Usage], None] | None = None,
    on_spend_limit: Callable[[str], None] | None = None,
    settings: CallSettings | None = None,
) -> _Asked:
    """One record.

    ``before_try`` runs before every call, outside the try, so a budget it refuses
    stops the record. ``on_reply`` sees the usage of every reply, unusable ones
    included: each was billed. With no ``settings`` the request is Day 7's.

    A refusal is not asked again: resent, it is refused again, and billed again. Nor is
    a reply the cap cut where the model thought, or, with ``settings``, was left to call
    the answer tool itself or was asked for free text: the same cap cuts it again, on
    any wire. Nor is a 400 that names a field iterate sent (a temperature, an effort, a
    forced answer tool): the request as sent is refused the same on every try, and the
    probe settles it in one more call. A label or a number cut at a forced tool is
    asked again, as on Day 7.
    """
    messages = [
        Message(role="system", content=prompt.system),
        Message(role="user", content=rendered),
    ]
    tools = [_tool_for(labels, numeric_range, strict=settings is not None and settings.strict)]
    last_error: str | None = None
    replied = False
    prompt_tokens = 0
    completion_tokens = 0
    served: tuple[int, int] | None = None
    # Unlike replied, never set by a request the provider turned down: no reply landed.
    landed = False
    left: int | None = None
    refused: str | None = None

    cap = settings.max_tokens if settings is not None else _answer_cap(labels, numeric_range)
    temperature = settings.temperature if settings is not None else 0.0

    for _ in range(retries + 1):
        if before_try is not None:
            before_try()
        try:
            reply = client.chat(messages, tools=tools, temperature=temperature, max_tokens=cap)
        except Exception as exc:
            if (why := _spend_limit(exc)) is not None:
                if on_spend_limit is not None:
                    on_spend_limit(why)
                raise ProviderSpendLimit(why) from exc
            last_error = _why(exc)
            replied = replied or _turned_down(exc)
            # Read off the error and the body the provider sent: a newer OpenAI library
            # leaves the field it names out of the error's words.
            refused = "tool" if forced_tool_refused(last_error) else _refused_by(exc)
            if refused is not None:
                # The request as sent is what is refused, the same on every try.
                break
            continue
        replied = landed = True
        if reply.requests_left is not None:
            left = reply.requests_left
        if on_reply is not None:
            on_reply(reply.usage)
        # Counted even on a retry: a run that burned three calls to get one answer
        # spent three calls, and cost that only counts successes is not cost.
        prompt_tokens += reply.usage.prompt_tokens
        completion_tokens += reply.usage.completion_tokens
        # A reply with no usage block reads as zero tokens, which is unknown, not free.
        served = (
            (reply.usage.prompt_tokens, reply.usage.completion_tokens)
            if reply.usage.prompt_tokens or reply.usage.completion_tokens
            else None
        )
        if reply.refusal is not None:
            return _Asked(
                UNPARSEABLE,
                prompt_tokens,
                completion_tokens,
                f"{_refuser(reply.refusal)} refused ({reply.refusal})",
                True,
                served,
                served is None,
                True,
                refusal=reply.refusal,
                requests_left=left,
            )
        raw = reply.tool_calls[0].arguments.get("value") if reply.tool_calls else reply.content
        text = None if raw is None else str(raw)
        answer = coerce_number(text, *numeric_range) if numeric_range else coerce(text, labels)
        if answer != UNPARSEABLE:
            return _Asked(
                answer,
                prompt_tokens,
                completion_tokens,
                None,
                True,
                served,
                served is None,
                True,
                requests_left=left,
            )
        # Read from the count where the reply gives one, else from thinking it returned
        # as text, which Groq's count may leave at 0.
        thought = reply.usage.thinking_tokens > 0 or reply.thought
        free_text = not labels and not numeric_range
        if reply.finish_reason in _CUT and (
            thought or (settings is not None and (settings.tool == "auto" or free_text))
        ):
            return _Asked(
                UNPARSEABLE,
                prompt_tokens,
                completion_tokens,
                f"the model {'thought' if thought else 'wrote'} until the {cap}-token cap and "
                "its answer was cut: "
                + _cut_remedy(settings is not None and lower_effort_taken(settings)),
                True,
                served,
                served is None,
                True,
                cut=True,
                requests_left=left,
            )
        last_error = "model did not produce a usable answer"

    return _Asked(
        UNPARSEABLE,
        prompt_tokens,
        completion_tokens,
        last_error,
        replied,
        served,
        landed and served is None,
        landed,
        requests_left=left,
        refused_field=refused,
    )


# The categories OpenAI's client names a refusal by; Claude names its own.
_OPENAI_REFUSALS = ("refusal", "content_filter")


def _refuser(*categories: str) -> str:
    """Who declined a record, in words, read off the categories it was declined under."""
    return "the model" if any(c in _OPENAI_REFUSALS for c in categories) else "Claude"


def _refused_by(exc: BaseException) -> str | None:
    """The setting a provider's 400 refused, read off the field it names, its words and
    the body it sent."""
    param = getattr(exc, "param", None)
    named = f"'param': '{param}'" if isinstance(param, str) and param else ""
    status = _status(exc)
    return refused_field(f"{status} {named} {exc} {_said(exc)}") if status == 400 else None


def refused_field(said: str) -> str | None:
    """The setting a provider's 400 refused, where the error names a field iterate sent:
    tool for a forced answer tool, temperature, effort for the thinking level or switch,
    or cap. None for any other error."""
    if "400" not in said or any(words in said for words in _TURNED_DOWN):
        return None
    named = _PARAM.search(said)
    where = named.group(1).lower() if named else said.lower()
    return next((setting for words, setting in _SENT_FIELDS if words in where), None)


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _said(exc: BaseException) -> str:
    """The error's words and the body the provider sent with it."""
    try:
        body = str(getattr(getattr(exc, "response", None), "text", "") or "")
    except Exception:
        body = ""
    return f"{exc} {body}"


def _why(exc: BaseException) -> str:
    """Why a call failed, as the user reads it. For a tool call Ollama could not read,
    httpx's own words are those of a server that broke."""
    from iterate.llm.ollama_client import unreadable_tool_call

    if unreadable_tool_call(exc):
        return "the model wrote a tool call Ollama could not read"
    return f"{type(exc).__name__}: {exc}"


def _turned_down(exc: BaseException) -> bool:
    """The provider replied, and what it refused was the request as sent or the
    model's own tool call: an answer the prompt earned, not a record left unanswered."""
    from httpx import HTTPStatusError

    from iterate.llm.ollama_client import unreadable_tool_call

    if _status(exc) in _REFUSED_AS_SENT or unreadable_tool_call(exc):
        return True
    # httpx's own error comes from Ollama's client alone, and its body can quote the record.
    if isinstance(exc, HTTPStatusError):
        return False
    said = _said(exc)
    return any(words in said for words in _TURNED_DOWN)


def _spend_limit(exc: BaseException) -> str | None:
    """Why the provider takes no more calls from this account, or None when the error
    says nothing of the account's spend limit."""
    status = _status(exc)
    body = getattr(exc, "body", None)
    # Anthropic's body wraps the error; the OpenAI library hands over the error itself.
    error = body.get("error") if isinstance(body, dict) else None
    fields: dict[str, Any] = (
        error if isinstance(error, dict) else body if isinstance(body, dict) else {}
    )
    details = fields.get("details")
    named = (
        getattr(exc, "code", None),
        fields.get("code"),
        fields.get("type"),
        details.get("error_code") if isinstance(details, dict) else None,
    )
    said = _said(exc)
    code = next((c for c in named if isinstance(c, str) and c in _SPEND_LIMIT_CODES), None)
    code = code or next((c for c in sorted(_SPEND_LIMIT_CODES) if c in said), None)
    worded = any(words in said for words in _SPEND_LIMIT_WORDS)
    if status != _UNPAID and code is None and not worded:
        return None
    message = str(fields.get("message") or getattr(exc, "message", None) or exc)
    detail = code or " ".join(message.split())
    if len(detail) > _DETAIL_CHARS:
        detail = detail[: _DETAIL_CHARS - 3].rstrip() + "..."
    if status is not None:
        detail = f"HTTP {status}: {detail}"
    return f"the provider says this account's spend limit is reached ({detail})"


def _humanise(seconds: float) -> str:
    """A duration a person can act on, not a float."""
    if seconds < 90:
        return f"{int(seconds)}s"
    minutes = seconds / 60
    if minutes < 90:
        return f"{minutes:.0f} min"
    return f"{minutes / 60:.1f} hours"


def ask(
    prompt: Prompt,
    rows: Sequence[Mapping[str, Any]],
    *,
    client_factory: Callable[[], LLMClient],
    columns: Sequence[str],
    labels: Sequence[str] | None = None,
    numeric_range: tuple[float | None, float | None] | None = None,
    cache: AnswerCache | None = None,
    cache_scope: str = "",
    model: str | None = None,
    max_workers: int = _DEFAULT_WORKERS,
    retries: int = _DEFAULT_RETRIES,
    stats: AskStats | None = None,
    strict: bool = True,
    ledger: SpendLedger | None = None,
    settings: CallSettings | None = None,
    call_key: Mapping[str, object] | None = None,
    after: int = 0,
    call_usd: float | None = None,
) -> list[str]:
    """Run `prompt` over every record and return one answer per record, in order.

    ``strict`` raises NoReplyError past one record in five never answered; a pass
    that is not scored, a sample looked at in a session, returns NO_REPLY for them.

    ``settings`` are the request's, Day 7's with none; ``call_key`` is what of them
    each answer is filed under (`call_key_for`).

    With a ``ledger``, a pass whose uncached records the tuning budget cannot pay for,
    beside the ``after`` calls that must follow it, is refused before any call, every
    billed reply is counted, and a call that would not fit under the cap is never sent:
    TuningBudgetSpent leaves the pass, which is not scored. A provider's own spend limit
    (ProviderSpendLimit) leaves it the same way, ledger or none. ``call_usd`` admits the
    pass at that price a call in place of the model's average: a settings search's pass
    at its own probe's.

    A fresh client per worker thread: the backends are HTTP clients that were never
    promised to be thread-safe, and one shared connection quietly serialising the
    whole pass would silently undo the concurrency this exists for.
    """
    from iterate.core.prompting import render

    counters = stats if stats is not None else AskStats()
    counters.lower_effort = settings is not None and lower_effort_taken(settings)
    answers: list[str | None] = [None] * len(rows)
    missed: dict[int, str] = {}
    local = threading.local()
    cap = settings.max_tokens if settings is not None else _answer_cap(labels, numeric_range)
    tool = _tool_for(labels, numeric_range, strict=settings is not None and settings.strict)
    # Set by the first record the provider turns away for the account's spend limit:
    # every record after it stops before its call.
    halted: list[str] = []
    # The dearest uncached call of the pass at its worst: the room each call in flight
    # beside another is kept at.
    pass_worst: list[float] = [0.0]

    def client() -> LLMClient:
        existing = getattr(local, "client", None)
        if existing is None:
            existing = client_factory()
            local.client = existing
        return existing

    def model_name() -> str:
        return model if model is not None else client().model

    def halt(why: str) -> None:
        halted.append(why)
        if ledger is not None:
            ledger.stop(ProviderSpendLimit.code, why, scope=cache_scope)

    def guard(worst: float | None) -> None:
        if halted:
            raise ProviderSpendLimit(halted[0])
        if ledger is not None:
            ledger.check(worst, pass_worst[0], scope=cache_scope, model=model_name())

    def record(usage: Usage, worst: float | None) -> None:
        if ledger is not None:
            ledger.record(
                cache_scope,
                model_name(),
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.rate,
                worst_usd=worst,
                thinking_tokens=usage.thinking_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                tier=usage.tier,
            )

    def handle(index: int, *, again: bool = False) -> None:
        rendered = render(prompt.user_template, rows[index], columns)
        # With the model's name in hand no client is built for an answer already
        # cached, so a pass served whole from the cache needs no key.
        key = _key(cache_scope, model_name(), prompt, rendered, call_key)

        if cache is not None and (hit := cache.get(key)) is not None:
            # A twin of a record the provider missed can have been answered since.
            answers[index] = hit
            missed.pop(index, None)
            if not again:
                counters.cached += 1
            if hit == UNPARSEABLE:
                counters.unparseable += 1
                if (refused := cache.refusal(key)) is not None:
                    counters.refusals[refused] = counters.refusals.get(refused, 0) + 1
            if (tokens := cache.tokens(key)) is not None:
                counters.served_prompt_tokens += tokens[0]
                counters.served_completion_tokens += tokens[1]
                counters.served_records += 1
            return

        # The record's worst case: its input sized as the estimate sizes a call, and
        # the answer cap out.
        worst = (
            ledger.worst_call_usd(
                len(prompt.system) + len(rendered), tool, model_name(), cap, scope=cache_scope
            )
            if ledger is not None
            else None
        )
        asked = _one(
            client(),
            prompt,
            rendered,
            labels,
            retries,
            numeric_range,
            before_try=lambda: guard(worst),
            on_reply=lambda usage: record(usage, worst),
            on_spend_limit=halt,
            settings=settings,
        )
        answers[index] = asked.answer
        if not again:
            counters.calls += 1
        counters.prompt_tokens += asked.prompt_tokens
        counters.completion_tokens += asked.completion_tokens
        served = asked.served or (0, 0)
        if asked.served is not None:
            counters.served_prompt_tokens += served[0]
            counters.served_completion_tokens += served[1]
            counters.served_records += 1
        counters.retried_prompt_tokens += asked.prompt_tokens - served[0]
        counters.retried_completion_tokens += asked.completion_tokens - served[1]
        counters.unmetered += asked.unmetered
        if asked.refusal is not None:
            counters.refusals[asked.refusal] = counters.refusals.get(asked.refusal, 0) + 1
        counters.cut += asked.cut
        if asked.refused_field is not None and counters.refused_field is None:
            counters.refused_field = asked.refused_field
        if asked.requests_left is not None:
            counters.requests_left = min(
                asked.requests_left,
                counters.requests_left
                if counters.requests_left is not None
                else asked.requests_left,
            )
        if not asked.replied:
            missed[index] = asked.error or "no reply"
            return
        missed.pop(index, None)
        if asked.answer == UNPARSEABLE:
            counters.unparseable += 1
            if asked.error:
                counters.errors.append(asked.error)
        # An unusable answer a reply brought is the model's, and asked again it is billed
        # again. One the provider turned away is not cached.
        if cache is not None and (asked.answer != UNPARSEABLE or asked.landed):
            cache.put(key, asked.answer, asked.served, asked.refusal)

    if rows and ledger is not None:
        # Admitted whole or not started, so the budget does not cut a pass half way.
        # Every record that misses is billed, twins included.
        name = model_name()
        unasked = [
            text
            for text in (render(prompt.user_template, row, columns) for row in rows)
            if cache is None or cache.get(_key(cache_scope, name, prompt, text, call_key)) is None
        ]
        pass_worst[0] = max(
            (
                ledger.worst_call_usd(
                    len(prompt.system) + len(text), tool, name, cap, scope=cache_scope
                )
                or 0.0
                for text in unasked
            ),
            default=0.0,
        )
        ledger.note_workers(max(1, min(max_workers, len(rows))))
        try:
            ledger.admit(
                len(unasked),
                pass_worst[0],
                after=after,
                scope=cache_scope,
                model=name,
                each=call_usd,
            )
        except PassTooBig as refused:
            refused.calls = len(unasked)
            raise

    if rows:
        # A pass over a few hundred records is minutes of model calls with nothing
        # to show for it. The first live run printed NOTHING for nine minutes while
        # the baseline scored, which reads as a hang; a heartbeat every 10% costs
        # nothing and tells the user it is moving.
        step = max(1, len(rows) // 10)
        # Enough completed calls to project from without waiting long to say
        # anything. The first few are the slowest (a cold model loads), so this is a
        # pessimistic estimate, which is the right direction to be wrong in.
        probe = min(5, len(rows))
        started = time.monotonic()
        done = 0
        lock = threading.Lock()

        def tracked(index: int) -> None:
            handle(index)
            nonlocal done
            with lock:
                done += 1
                if done == probe and len(rows) > probe:
                    # An unbounded wait is the actual pain; a known 16 minutes is a
                    # decision the user can make. Measured per pass rather than
                    # guessed for the whole run, because how many passes the agent
                    # will take is not knowable up front.
                    per_call = (time.monotonic() - started) / done
                    log.info(
                        "prompt pass: %d records at ~%.1fs each -> about %s remaining",
                        len(rows),
                        per_call,
                        _humanise(per_call * (len(rows) - done)),
                    )
                if done % step == 0 or done == len(rows):
                    log.info("prompt pass: %d/%d records", done, len(rows))

        # A reply the db would not take is written once the pass ends: a kernel's last
        # pass has no later write to carry it.
        try:
            with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(rows)))) as pool:
                list(pool.map(tracked, range(len(rows))))
        finally:
            if ledger is not None:
                ledger.flush()

    if missed:
        log.warning(
            "prompt pass: the provider did not answer %d records; asking them once more in %ds",
            len(missed),
            int(_SECOND_ASK_WAIT),
        )
        time.sleep(_SECOND_ASK_WAIT)
        try:
            with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(missed)))) as pool:
                list(pool.map(lambda index: handle(index, again=True), sorted(missed)))
        finally:
            if ledger is not None:
                ledger.flush()
    if missed:
        counters.no_reply += len(missed)
        counters.no_reply_rows.extend(sorted(missed))
        counters.errors.extend(missed.values())
        if strict and len(missed) * 5 > len(rows):
            first = missed[min(missed)]
            raise NoReplyError(
                f"the provider did not answer {len(missed)} of {len(rows)} records, each "
                f"asked twice ({first}); more than one in five is too many to score"
            )
        for index in missed:
            answers[index] = NO_REPLY
    return [a if a is not None else UNPARSEABLE for a in answers]


def scorer_for(
    metric: str, task_kind: str, *, median: float | None = None
) -> Callable[[Sequence[Any], Sequence[Any]], float]:
    """``score(truth, answers)``: the session's `evaluate` number for ``metric``, negated
    when lower is better, so higher is always better. Only the one metric is computed:
    the replay's close call scores a thousand resamples."""
    import numpy as np

    from iterate.core.scoring import (
        PANEL,
        REGISTRY,
        Inputs,
        direction,
        resolve_average,
        split_name,
    )

    name, label = split_name(metric)
    spec = PANEL.get(name) or REGISTRY[name]
    sign = 1.0 if direction(metric) == "maximize" else -1.0

    def score(truth: Sequence[Any], answers: Sequence[Any]) -> float:
        if task_kind == "regression":
            expected: list[Any] = [float(t) for t in truth]
            given: list[Any] = [median if str(a) == UNPARSEABLE else float(a) for a in answers]
        else:
            expected, given = [str(t) for t in truth], [str(a) for a in answers]
        classes = np.unique(np.asarray(expected))
        inputs = Inputs(
            y_true=expected,
            y_pred=given,
            y_proba=None,
            classes=classes,
            average=resolve_average(None, binary=len(classes) <= 2),
            open_vocabulary=task_kind != "regression",
            label=label,
        )
        return sign * float(spec.compute(inputs))

    return score


def make_ask(
    *,
    columns: Sequence[str],
    labels: Sequence[str] | None,
    numeric_range: tuple[float | None, float | None] | None = None,
    backend: str,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    cache_path: Path | str | None = None,
    max_workers: int = _DEFAULT_WORKERS,
    scoped: bool = False,
    run: str | None = None,
    settings: Mapping[str, object] | None = None,
) -> Callable[..., list[str]]:
    """Build the `ask` a session cell calls. Bound to ONE model, on purpose.

    The client is the model under test's own: its endpoint is the one given or the
    provider's public address, and its key is the provider's. Neither ever comes from
    the harness's settings.

    The host passes ``api_key``. A cell passes none: its kernel holds the one key it was
    handed, as `ITERATE_TARGET_API_KEY`. A delivered notebook run by hand finds the
    provider's own variable (`GROQ_API_KEY` for groq). The key is never written into
    meta.json, so it does not land on disk beside data the generated code reads.

    ``scoped`` files each answer under the provider and the host that gave it. A
    notebook delivered before v0.7 passes nothing, and finds the answers it paid for
    where it left them.

    ``run`` is the token of the run whose tuning spend this ask counts and whose cap it
    obeys, found in the answer cache. With none, or a run that has ended (a delivered
    notebook run by hand, the evals), nothing is counted or capped.

    ``settings`` is `CallSettings.as_dict()`. A notebook delivered before Day 8 passes
    none and sends Day 7's request, except to Claude Haiku 4.5 (`AnthropicClient`).

    ``cached_only`` answers from the answer cache alone, NO_REPLY where it has none: no
    call, no key, nothing counted; ``stats`` then holds what the cached replies served.
    ``after`` and ``call_usd`` are `ask`'s.
    """
    from iterate.core.call_settings import CallSettings
    from iterate.core.spend import SpendLedger
    from iterate.llm import factory

    cache = AnswerCache(cache_path)
    scope = factory.cache_scope(backend, base_url) if scoped else ""
    ledger = SpendLedger.attach(cache, run) if run and cache_path is not None else None
    asked = None if settings is None else CallSettings.from_dict(settings)
    filed = call_key_for(
        asked,
        provider=factory.provider_name(backend, base_url),
        model=model,
        default_cap=_answer_cap(labels, numeric_range),
    )

    # A row with no write price may be a page read that failed: the name decides then.
    writes = (ledger.cache_writes(scope, model) or None) if ledger is not None else None

    def client_factory() -> LLMClient:
        key = (
            api_key
            or (os.environ.get(factory.TARGET_KEY_ENV) or "").strip()
            or factory.own_key_for(factory.provider_name(backend, base_url))
        )
        return factory.build_target_client(
            backend,
            model=model,
            base_url=base_url,
            api_key=key,
            settings=asked,
            cache_writes=writes,
        )

    def bound(
        prompt: Prompt,
        rows: Sequence[Mapping[str, Any]],
        *,
        stats: AskStats | None = None,
        strict: bool = True,
        cached_only: bool = False,
        after: int = 0,
        call_usd: float | None = None,
    ) -> list[str]:
        if cached_only:
            from iterate.core.prompting import render

            keys = (
                _key(scope, model, prompt, render(prompt.user_template, row, columns), filed)
                for row in rows
            )
            found: list[str] = []
            for key in keys:
                hit = cache.get(key)
                found.append(hit or NO_REPLY)
                if stats is None or hit is None:
                    continue
                stats.cached += 1
                if (tokens := cache.tokens(key)) is not None:
                    stats.served_prompt_tokens += tokens[0]
                    stats.served_completion_tokens += tokens[1]
                    stats.served_records += 1
            return found
        return ask(
            prompt,
            rows,
            client_factory=client_factory,
            columns=columns,
            labels=labels,
            numeric_range=numeric_range,
            cache=cache,
            cache_scope=scope,
            model=model,
            max_workers=max_workers,
            stats=stats,
            strict=strict,
            ledger=ledger,
            settings=asked,
            call_key=filed,
            after=after,
            call_usd=call_usd,
        )

    return bound


__all__ = [
    "NO_REPLY",
    "TUNING_RUN_ENV",
    "UNPARSEABLE",
    "AnswerCache",
    "AskStats",
    "FreeTextCap",
    "NoReplyError",
    "PassTooBig",
    "ProviderSpendLimit",
    "TuningBudgetSpent",
    "answer_bytes",
    "answer_tool",
    "ask",
    "call_key_for",
    "cap_from_answers",
    "coerce",
    "make_ask",
    "refused_field",
    "scorer_for",
]
