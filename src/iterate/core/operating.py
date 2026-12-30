"""What the harness's own calls cost a run: each role's calls counted as they land,
written to the run's memory db, and read back by `iterate cost`.

Operating cost is reported, never a limit: nothing here decides anything in the loop,
and no number from here goes into a prompt. The model under test's calls never pass
through here; they are the tuning spend, counted in `core/spend.py`.

A call is counted under the role whose object made it, the iteration the loop was in
(0 before the loop), and the model asked. Calls made before the run has an id wait in
memory, so under `--fresh` they land in the new db, never the archive. Rows are written
as totals, so writing one twice is harmless, and a write the db refuses stays in memory
for the next one.
"""

from __future__ import annotations

import itertools
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from iterate.core.tuning import per_call_usd

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from iterate.llm.base import LLMClient
    from iterate.schemas.llm import ChatResponse, Message, ToolSpec
    from iterate.schemas.serving import Host

log = logging.getLogger(__name__)

# The roles, in the order a run reaches them.
LINKER = "linker"
SETUP = "setup"
EVAL_BUILDER = "eval builder"
RECONSTRUCTOR = "reconstructor"
PROPOSER = "proposer"
RESEARCHER = "researcher"
SUPERVISOR = "supervisor"
CODER = "coder"
SUMMARIZER = "summarizer"
CRITIC = "critic"
ROLES = (
    LINKER,
    SETUP,
    EVAL_BUILDER,
    RECONSTRUCTOR,
    PROPOSER,
    RESEARCHER,
    SUPERVISOR,
    CODER,
    SUMMARIZER,
    CRITIC,
)

BEFORE_THE_LOOP = 0
NO_API_FEES = "no API fees"
NOT_READ = "no price was read"
# Short, so a write behind a busy db never holds a call up for long: what it could not
# write goes out with the next one.
WRITE_TIMEOUT = 1.0
READ_TIMEOUT = 2.0
# What a token OpenAI writes to its prompt cache is billed at, against the input price and
# in place of it: GPT-5.6 and later, for the 30 minutes it keeps one by default.
_CACHE_WRITE_RATE = 1.25

PriceState = Literal["free", "priced", "unpriced"]


# ─── The price ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class HarnessPrice:
    """The harness model's price for one run: no API fees, a live price per million
    tokens with the page it was read from and the day, or none, with why."""

    state: PriceState
    usd_per_1m_in: float | None = None
    usd_per_1m_out: float | None = None
    source: str | None = None
    read_on: str | None = None
    reason: str | None = None

    @classmethod
    def free(cls, reason: str = NO_API_FEES) -> HarnessPrice:
        return cls("free", reason=reason)

    @classmethod
    def priced(
        cls, usd_per_1m_in: float, usd_per_1m_out: float, *, source: str, read_on: str
    ) -> HarnessPrice:
        return cls("priced", usd_per_1m_in, usd_per_1m_out, source=source, read_on=read_on)

    @classmethod
    def unpriced(cls, reason: str) -> HarnessPrice:
        return cls("unpriced", reason=reason)

    def usd(self, tokens_in: float, tokens_out: float) -> float | None:
        """What the tokens cost: 0.0 with no API fees, None with no price."""
        if self.state == "free":
            return 0.0
        if self.usd_per_1m_in is None or self.usd_per_1m_out is None:
            return None
        return per_call_usd(tokens_in, tokens_out, self.usd_per_1m_in, self.usd_per_1m_out)


@dataclass(frozen=True)
class Harness:
    """The client that runs the loop: its backend, the provider that adds up to, its
    model and price, the model of the second client ``--think`` builds for the coder,
    and the run's tuning token and answer cache, where it has a model under test."""

    backend: str
    provider: str
    model: str
    price: HarnessPrice = field(default_factory=lambda: HarnessPrice.unpriced(NOT_READ))
    coder_model: str | None = None
    think: bool = False
    tuning_run: str | None = None
    answer_cache: str | None = None

    @classmethod
    def of(
        cls,
        backend: str,
        model: str,
        address: str | None,
        *,
        price: HarnessPrice | None = None,
        think: bool = False,
        coder_model: str | None = None,
    ) -> Harness:
        """The harness called at ``address``: `openai-compatible` aimed at OpenAI's host
        is the provider openai."""
        from iterate.llm import factory

        return cls(
            backend=backend,
            provider=factory.provider_name(backend, address),
            model=model,
            price=price if price is not None else HarnessPrice.unpriced(NOT_READ),
            think=think,
            coder_model=coder_model,
        )


def harness_price(
    backend: str,
    model: str,
    address: str | None,
    *,
    read: Callable[[str, str], Host] | None = None,
) -> tuple[HarnessPrice, str | None]:
    """The harness model's price, read now from its provider's own page, and the one dim
    line to print, None with no API fees (Ollama, or a server on this machine or a
    private network), which reads nothing. The pages price the provider's public host:
    a regional or custom one may bill more, so it has no price. Never raises; a failed
    read is a price of none, with why."""
    from iterate.core import api_prices
    from iterate.core.tuning import per_million

    provider = backend
    try:
        from iterate.llm import factory

        provider = factory.provider_name(backend, address)
        if factory.has_no_api_fees(factory.Provider(name=provider, base_url=address)):
            return HarnessPrice.free(), None
        off_the_page = api_prices.unpriced_address(provider, address)
        if off_the_page is not None:
            raise api_prices.NoLivePrice(off_the_page)
        host = (read or api_prices.read)(provider, model)
        if host.usd_per_1m_in is None or host.usd_per_1m_out is None:
            raise api_prices.NoLivePrice(f"{host.source} lists no price for {model}")
        price = HarnessPrice.priced(
            host.usd_per_1m_in, host.usd_per_1m_out, source=host.source, read_on=host.read_on
        )
        return price, (
            f"harness price: {model} on {provider}, {per_million(host.usd_per_1m_in)} in "
            f"and {per_million(host.usd_per_1m_out)} out per million tokens, read live "
            f"from {host.source}"
        )
    except api_prices.NoLivePrice as exc:
        reason = str(exc)
    except Exception as exc:
        reason = f"the price could not be read ({type(exc).__name__}: {exc})"
    return HarnessPrice.unpriced(reason), (
        f"harness price: no live price for {model} on {provider} ({reason}); its calls and "
        "tokens are counted, with no dollars"
    )


# ─── The counts ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CallCounts:
    """Calls and what they used. ``failed`` calls raised: they have seconds, and tokens
    only where a reply was billed before the error. ``no_usage`` calls answered with no
    token counts, so their tokens are unknown, not zero. Thinking tokens are part of
    ``tokens_out`` and billed with it; cached tokens are part of ``tokens_in``, counted at
    the full input price, and tokens written to a prompt cache at what the write costs.
    ``usd`` is 0.0 with no API fees and None with no price."""

    calls: int = 0
    failed: int = 0
    no_usage: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0
    tokens_thinking: int = 0
    seconds: float = 0.0
    usd: float | None = None


@dataclass(frozen=True)
class UsageRow:
    """One (iteration, role, model) row of a run."""

    iteration: int
    role: str
    model: str
    counts: CallCounts


@dataclass
class _Sum:
    calls: int = 0
    failed: int = 0
    no_usage: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0
    tokens_thinking: int = 0
    seconds: float = 0.0
    # The tokens times the rate each reply was billed at, cache writes at their own, so a
    # price set after the calls still prices them right.
    rated_in: float = 0.0
    rated_out: float = 0.0

    def add(self, other: _Sum) -> None:
        self.calls += other.calls
        self.failed += other.failed
        self.no_usage += other.no_usage
        self.tokens_in += other.tokens_in
        self.tokens_out += other.tokens_out
        self.tokens_cached += other.tokens_cached
        self.tokens_thinking += other.tokens_thinking
        self.seconds += other.seconds
        self.rated_in += other.rated_in
        self.rated_out += other.rated_out

    def counts(self, price: HarnessPrice) -> CallCounts:
        return CallCounts(
            calls=self.calls,
            failed=self.failed,
            no_usage=self.no_usage,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            tokens_cached=self.tokens_cached,
            tokens_thinking=self.tokens_thinking,
            seconds=self.seconds,
            usd=price.usd(self.rated_in, self.rated_out),
        )


def _whole(value: object) -> int:
    return int(value) if isinstance(value, int | float) and value > 0 else 0


def _tokens(usage: object) -> tuple[int, int, int, int, int, float] | None:
    """A reply's tokens in, out, read from the prompt cache, written to it and thinking,
    and the rate it was billed at; None when it carries no counts. Every client counts
    thinking inside its completion tokens, so it is billed once, as output."""
    if usage is None:
        return None
    tokens_in = _whole(getattr(usage, "prompt_tokens", 0))
    tokens_out = _whole(getattr(usage, "completion_tokens", 0))
    if not (tokens_in or tokens_out):
        return None
    rate = getattr(usage, "rate", 1.0)
    return (
        tokens_in,
        tokens_out,
        _whole(getattr(usage, "cached_tokens", 0)),
        min(_whole(getattr(usage, "cache_write_tokens", 0)), tokens_in),
        _whole(getattr(usage, "thinking_tokens", 0)),
        float(rate) if isinstance(rate, int | float) and rate > 0 else 1.0,
    )


def _role_order(role: str) -> tuple[int, str]:
    return (ROLES.index(role) if role in ROLES else len(ROLES), role)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ─── The store ───────────────────────────────────────────────────────────────

_RUNS_TABLE = (
    "CREATE TABLE IF NOT EXISTS operating_runs ("
    "run_id TEXT NOT NULL DEFAULT '' PRIMARY KEY, backend TEXT, provider TEXT, model TEXT, "
    "coder_model TEXT, think INTEGER NOT NULL DEFAULT 0, price_state TEXT, "
    "usd_per_1m_in REAL, usd_per_1m_out REAL, price_source TEXT, price_read_on TEXT, "
    "price_reason TEXT, tuning_run TEXT, answer_cache TEXT, created_at TEXT)"
)
_USAGE_TABLE = (
    "CREATE TABLE IF NOT EXISTS operating_usage ("
    "run_id TEXT NOT NULL DEFAULT '', iteration INTEGER NOT NULL DEFAULT 0, "
    "role TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '', "
    "calls INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0, "
    "no_usage INTEGER NOT NULL DEFAULT 0, tokens_in INTEGER NOT NULL DEFAULT 0, "
    "tokens_out INTEGER NOT NULL DEFAULT 0, tokens_cached INTEGER NOT NULL DEFAULT 0, "
    "tokens_thinking INTEGER NOT NULL DEFAULT 0, seconds REAL NOT NULL DEFAULT 0, usd REAL, "
    "PRIMARY KEY (run_id, iteration, role, model))"
)
OPERATING_TABLES = (_RUNS_TABLE, _USAGE_TABLE)
_RUN_COLUMNS = (
    "run_id",
    "backend",
    "provider",
    "model",
    "coder_model",
    "think",
    "price_state",
    "usd_per_1m_in",
    "usd_per_1m_out",
    "price_source",
    "price_read_on",
    "price_reason",
    "tuning_run",
    "answer_cache",
    "created_at",
)
_USAGE_COUNTS = (
    "calls",
    "failed",
    "no_usage",
    "tokens_in",
    "tokens_out",
    "tokens_cached",
    "tokens_thinking",
    "seconds",
    "usd",
)
_USAGE_COLUMNS = ("run_id", "iteration", "role", "model", *_USAGE_COUNTS)
_UPSERT_RUN = (
    f"INSERT INTO operating_runs ({', '.join(_RUN_COLUMNS)}) "
    f"VALUES ({', '.join('?' * len(_RUN_COLUMNS))}) "
    "ON CONFLICT(run_id) DO UPDATE SET "
    + ", ".join(f"{name} = excluded.{name}" for name in _RUN_COLUMNS[1:-1])
)
_UPSERT_USAGE = (
    f"INSERT INTO operating_usage ({', '.join(_USAGE_COLUMNS)}) "
    f"VALUES ({', '.join('?' * len(_USAGE_COLUMNS))}) "
    "ON CONFLICT(run_id, iteration, role, model) DO UPDATE SET "
    + ", ".join(f"{name} = excluded.{name}" for name in _USAGE_COUNTS)
)


def _run_values(run_id: str, harness: Harness, created_at: str) -> tuple[Any, ...]:
    price = harness.price
    return (
        run_id,
        harness.backend,
        harness.provider,
        harness.model,
        harness.coder_model,
        int(harness.think),
        price.state,
        price.usd_per_1m_in,
        price.usd_per_1m_out,
        price.source,
        price.read_on,
        price.reason,
        harness.tuning_run,
        harness.answer_cache,
        created_at,
    )


class OperatingStore:
    """The two operating tables in a run's memory db. A connection is made on each
    thread that writes, when it first writes, since a sqlite connection belongs to the
    thread that made it. Never raises: a write the db refuses returns False."""

    def __init__(self, path: str | Path, *, timeout: float = WRITE_TIMEOUT) -> None:
        self._path = Path(path)
        self._timeout = timeout
        self._local = threading.local()

    @property
    def path(self) -> Path:
        return self._path

    def _connection(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._path, timeout=self._timeout)
            self._local.conn, self._local.ready = conn, False
        if not self._local.ready:
            for table in OPERATING_TABLES:
                conn.execute(table)
            conn.commit()
            self._local.ready = True
        return conn

    def write(
        self,
        run_id: str,
        run: tuple[Harness, str] | None,
        rows: Sequence[UsageRow],
    ) -> bool:
        """The run's row, where ``run`` gives its harness and when it started, and
        each usage row, as totals, in one commit."""
        try:
            conn = self._connection()
            with conn:
                if run is not None:
                    conn.execute(_UPSERT_RUN, _run_values(run_id, *run))
                conn.executemany(
                    _UPSERT_USAGE,
                    [
                        (
                            run_id,
                            row.iteration,
                            row.role,
                            row.model,
                            row.counts.calls,
                            row.counts.failed,
                            row.counts.no_usage,
                            row.counts.tokens_in,
                            row.counts.tokens_out,
                            row.counts.tokens_cached,
                            row.counts.tokens_thinking,
                            row.counts.seconds,
                            row.counts.usd,
                        )
                        for row in rows
                    ],
                )
        except Exception as exc:
            log.debug(
                "the harness's calls could not be written to %s (%s); kept for the next write",
                self._path,
                exc,
            )
            return False
        return True

    def close(self) -> None:
        """Closes the calling thread's connection, if it made one."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                log.debug("the operating store at %s did not close", self._path)


# ─── The tally ───────────────────────────────────────────────────────────────

_Key = tuple[int, str, str]


class OperatingTally:
    """One run's harness calls, summed by (iteration, role, model) under a lock: the
    summary reads it from the chat thread while the loop thread counts.

    Before `at` gives the run id, calls wait in memory under iteration 0 and the db is
    never opened. From then on, each call's row is written as it lands. The run's row
    keeps when the tally was built as when the run started: the command builds it before
    its first harness call."""

    def __init__(
        self,
        harness: Harness,
        *,
        memory_path: str | Path | None = None,
        store: OperatingStore | None = None,
    ) -> None:
        # Re-entrant: a second Ctrl-C reads and flushes the tally from a signal handler,
        # on the thread that may be holding either lock when it lands.
        self._lock = threading.RLock()
        # Held across a snapshot and its write, so rows reach the db in the order their
        # totals were taken.
        self._write_lock = threading.RLock()
        self._harness = harness
        self._store = store
        if store is None and memory_path is not None:
            self._store = OperatingStore(memory_path)
        self._run_id: str | None = None
        self._created_at = _now()
        self._iteration = BEFORE_THE_LOOP
        self._sums: dict[_Key, _Sum] = {}
        self._marks = itertools.count(1)
        self._dirty: dict[_Key, int] = {}
        self._run_dirty = 0

    @property
    def harness(self) -> Harness:
        with self._lock:
            return self._harness

    @property
    def run_id(self) -> str | None:
        with self._lock:
            return self._run_id

    @property
    def current_iteration(self) -> int:
        with self._lock:
            return self._iteration

    @property
    def memory_path(self) -> Path | None:
        """The memory db the rows go to; None for a tally that keeps them in memory only."""
        with self._lock:
            return self._store.path if self._store is not None else None

    def set_harness(self, harness: Harness) -> None:
        """A harness learned after the tally was built; every row is priced again."""
        with self._lock:
            self._harness = harness
            self._mark_all()
        self._write()

    def set_price(self, price: HarnessPrice) -> None:
        with self._lock:
            self._harness = replace(self._harness, price=price)
            self._mark_all()
        self._write()

    def set_tuning(self, run_token: str | None, answer_cache: str | Path | None) -> None:
        """The run's tuning token and answer cache, which `iterate cost` reads the tuning
        spend from."""
        with self._lock:
            self._harness = replace(
                self._harness,
                tuning_run=run_token,
                answer_cache=str(answer_cache) if answer_cache is not None else None,
            )
            if self._run_id is not None:
                self._run_dirty = next(self._marks)
        self._write()

    def set_memory_path(self, path: str | Path) -> None:
        """Where the rows go, for a tally built before the memory db was known. Ignored
        once the run has an id."""
        with self._lock:
            if self._run_id is None:
                self._store = OperatingStore(path)

    def _mark_all(self) -> None:
        if self._run_id is not None:
            mark = self._run_dirty = next(self._marks)
            self._dirty.update(dict.fromkeys(self._sums, mark))

    def record(
        self,
        role: str,
        model: str,
        usage: object,
        seconds: float,
        *,
        failed: bool = False,
    ) -> None:
        """One harness call: a reply's usage, or a call that raised, with the usage of a
        reply billed before the error where there was one."""
        tokens = _tokens(usage)
        with self._lock:
            key = (self._iteration, role, model)
            row = self._sums.setdefault(key, _Sum())
            # Marked before it is counted: a Ctrl-C between the two leaves a row to
            # write again, never a counted call the db will not get.
            if self._run_id is not None:
                self._dirty[key] = next(self._marks)
            row.calls += 1
            row.seconds += max(float(seconds), 0.0)
            if failed:
                row.failed += 1
            elif tokens is None:
                row.no_usage += 1
            if tokens is not None:
                tokens_in, tokens_out, cached, written, thinking, rate = tokens
                row.tokens_in += tokens_in
                row.tokens_out += tokens_out
                row.tokens_cached += cached
                row.tokens_thinking += thinking
                row.rated_in += (tokens_in + written * (_CACHE_WRITE_RATE - 1)) * rate
                row.rated_out += tokens_out * rate
            if self._run_id is None:
                return
        self._write()

    def at(self, run_id: str) -> None:
        """The run's id, right after it starts: opens the db on the calling thread,
        writes the run's row, and the calls made before the loop."""
        with self._lock:
            # The id last: a Ctrl-C before it leaves a run with no id and nothing said,
            # never an id whose row and earlier calls are not marked to be written.
            mark = next(self._marks)
            self._dirty.update(dict.fromkeys(self._sums, mark))
            self._run_dirty = mark
            self._run_id = run_id
        self._write()

    def iteration(self, n: int) -> None:
        """The loop's pass: every call from here is booked to experiment ``n``."""
        with self._lock:
            self._iteration = n

    def flush(self) -> bool:
        """Writes every row the db refused before, on a connection for the calling
        thread. True when nothing is left unwritten."""
        return self._write()

    def close(self) -> None:
        """Flushes, then closes the calling thread's connection."""
        self._write()
        if self._store is not None:
            self._store.close()

    def _write(self) -> bool:
        # A row leaves the dirty set only once its write commits, and only if it has not
        # changed since: a Ctrl-C can land anywhere in here, and a second Ctrl-C's stop
        # flushes from inside this write, on this thread, before os._exit.
        with self._write_lock:
            with self._lock:
                store, run_id = self._store, self._run_id
                if store is None or run_id is None:
                    return True
                marked, run_marked = dict(self._dirty), self._run_dirty
                if not marked and not run_marked:
                    return True
                price = self._harness.price
                rows = [UsageRow(*key, self._sums[key].counts(price)) for key in sorted(marked)]
                run = (self._harness, self._created_at) if run_marked else None
            if not store.write(run_id, run, rows):
                return False
            with self._lock:
                for key, mark in marked.items():
                    if self._dirty.get(key) == mark:
                        del self._dirty[key]
                if self._run_dirty == run_marked:
                    self._run_dirty = 0
            return True

    def usd(self, iteration: int) -> float | None:
        """The harness's dollars in one iteration: 0.0 with no API fees, None with no
        price. What an experiment's ``cost_usd`` holds."""
        with self._lock:
            whole = _Sum()
            for (at, _, _), row in self._sums.items():
                if at == iteration:
                    whole.add(row)
            return whole.counts(self._harness.price).usd

    def totals(self) -> CallCounts:
        with self._lock:
            whole = _Sum()
            for row in self._sums.values():
                whole.add(row)
            return whole.counts(self._harness.price)

    def never_answered(self) -> bool:
        """Whether the harness was asked and every call to it failed."""
        whole = self.totals()
        return 0 < whole.calls == whole.failed

    def by_role(self) -> dict[str, CallCounts]:
        """Each role that called, in the order a run reaches them."""
        with self._lock:
            sums: dict[str, _Sum] = {}
            for (_, role, _), row in self._sums.items():
                sums.setdefault(role, _Sum()).add(row)
            price = self._harness.price
            return {role: sums[role].counts(price) for role in sorted(sums, key=_role_order)}

    def rows(self) -> list[UsageRow]:
        with self._lock:
            price = self._harness.price
            return [UsageRow(*key, self._sums[key].counts(price)) for key in sorted(self._sums)]


_UNSET: Any = object()


class RoleClient:
    """One role's harness client: the same ``model`` and ``chat`` as the client it
    wraps, with every call counted in the run's tally under the role it was built for.
    The reply, or the exception, comes back unchanged."""

    def __init__(self, inner: LLMClient, role: str, tally: OperatingTally) -> None:
        self._inner = inner
        self._role = role
        self._tally = tally

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def role(self) -> str:
        return self._role

    @property
    def inner(self) -> LLMClient:
        return self._inner

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = _UNSET,
        temperature: float | None = _UNSET,
        max_tokens: int | None = _UNSET,
    ) -> ChatResponse:
        given: dict[str, Any] = {
            name: value
            for name, value in (
                ("tools", tools),
                ("temperature", temperature),
                ("max_tokens", max_tokens),
            )
            if value is not _UNSET
        }
        started = time.monotonic()
        try:
            reply = self._inner.chat(messages, **given)
        except BaseException as exc:
            self._count(exc, time.monotonic() - started, failed=True)
            raise
        self._count(reply, time.monotonic() - started, failed=False)
        return reply

    def _count(self, came: object, seconds: float, *, failed: bool) -> None:
        """``came`` is the reply, or the exception, which has a ``usage`` of its own where a
        reply was billed before it."""
        try:
            usage = getattr(came, "usage", None)
            self._tally.record(self._role, str(self._inner.model), usage, seconds, failed=failed)
        except Exception:
            log.debug("a %s call could not be counted", self._role, exc_info=True)


def silent(client: LLMClient, tally: OperatingTally) -> bool:
    """Whether the harness has answered none of its calls and fails on the smallest question
    too, so that one bad moment, or one reply nobody could read, ends no run."""
    from iterate.schemas.llm import Message

    if not tally.never_answered():
        return False
    try:
        client.chat([Message(role="user", content="Say ok.")], max_tokens=16)
    except Exception:
        return True
    return False


# ─── Reading a run back ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class OperatingRun:
    """A run's operating row: its harness and the price read when it started."""

    run_id: str
    backend: str | None
    provider: str | None
    model: str | None
    coder_model: str | None
    think: bool
    price_state: str | None
    usd_per_1m_in: float | None
    usd_per_1m_out: float | None
    price_source: str | None
    price_read_on: str | None
    price_reason: str | None
    tuning_run: str | None
    answer_cache: str | None
    created_at: str | None


@dataclass(frozen=True)
class ExperimentFact:
    """One recorded experiment, read from its raw json. ``model`` is the estimator a
    spec run named, else the description; ``switch`` marks the loop's switch."""

    iteration: int
    status: str
    score: float | None
    error: str | None
    model: str
    cost_usd: float | None
    rejected: bool = False
    thrown_out: bool = False
    switch: bool = False


@dataclass(frozen=True)
class FailureFact:
    """Why an iteration recorded no experiment: who failed (supervisor, coder, or the
    spec path's model), and the error."""

    iteration: int
    who: str
    error: str


@dataclass(frozen=True)
class IterationCost:
    """One iteration's calls, with each role's calls in the order a run reaches them,
    its experiments, and its failures."""

    iteration: int
    counts: CallCounts
    roles: tuple[tuple[str, int], ...]
    experiments: tuple[ExperimentFact, ...]
    failures: tuple[FailureFact, ...]


def combine(counts: Iterable[CallCounts], price_state: str | None) -> CallCounts:
    """Counts added up, the dollars as the run's price says: 0.0 with no API fees, None
    with no price; with no price state known, the dollars any row has."""
    rows = list(counts)
    priced = [row.usd for row in rows if row.usd is not None]
    usd: float | None
    if price_state == "free":
        usd = 0.0
    elif price_state == "priced":
        usd = sum(priced)
    else:
        usd = sum(priced) if priced else None
    return CallCounts(
        calls=sum(row.calls for row in rows),
        failed=sum(row.failed for row in rows),
        no_usage=sum(row.no_usage for row in rows),
        tokens_in=sum(row.tokens_in for row in rows),
        tokens_out=sum(row.tokens_out for row in rows),
        tokens_cached=sum(row.tokens_cached for row in rows),
        tokens_thinking=sum(row.tokens_thinking for row in rows),
        seconds=sum(row.seconds for row in rows),
        usd=usd,
    )


def _began(counted_from: object, loop_started: object) -> str | None:
    """When a run started: when its command began counting the harness's calls, where
    it recorded that, else when its loop started."""
    return _text(counted_from or loop_started or None)


@dataclass(frozen=True)
class RunChoice:
    """One run of a db, as a list of runs names it, with when it started."""

    run_id: str
    target: str
    started_at: str | None


@dataclass(frozen=True)
class RunCost:
    """Everything `iterate cost` prints for one run. ``started_at`` is when its loop
    started, after the calls made before it; ``finished_at`` is None while the run is
    still going; ``operating`` is None for a run made before iterate recorded the
    harness's calls; ``others`` are the db's other runs, newest first."""

    path: str
    run_id: str
    target: str
    started_at: str | None
    finished_at: str | None
    stopped_because: str | None
    metric: str
    baseline_score: float | None
    experiments: tuple[ExperimentFact, ...]
    operating: OperatingRun | None
    usage: tuple[UsageRow, ...]
    failures: tuple[FailureFact, ...]
    others: tuple[RunChoice, ...] = ()

    @property
    def short_id(self) -> str:
        return self.run_id[:8]

    @property
    def other_runs(self) -> int:
        return len(self.others)

    @property
    def began_at(self) -> str | None:
        """When the run started: before its loop, where it recorded the harness's calls."""
        return _began(self.operating.created_at if self.operating else None, self.started_at)

    @property
    def in_progress(self) -> bool:
        return self.finished_at is None

    @property
    def recorded(self) -> bool:
        return self.operating is not None or bool(self.usage)

    @property
    def price_state(self) -> str | None:
        return self.operating.price_state if self.operating is not None else None

    def total(self) -> CallCounts:
        return combine((row.counts for row in self.usage), self.price_state)

    def by_role(self) -> list[tuple[str, CallCounts]]:
        """Each role that called, dearest first, then most calls."""
        roles: dict[str, list[CallCounts]] = {}
        for row in self.usage:
            roles.setdefault(row.role, []).append(row.counts)
        summed = [(role, combine(found, self.price_state)) for role, found in roles.items()]
        summed = [(role, counts) for role, counts in summed if counts.calls]
        return sorted(
            summed,
            key=lambda item: (-(item[1].usd or 0.0), -item[1].calls, _role_order(item[0])),
        )

    def by_iteration(self) -> list[IterationCost]:
        """Before the loop first, then every iteration that called, recorded an
        experiment, or recorded why it has none."""
        seen = {BEFORE_THE_LOOP}
        seen.update(row.iteration for row in self.usage)
        seen.update(exp.iteration for exp in self.experiments)
        seen.update(failure.iteration for failure in self.failures)
        found: list[IterationCost] = []
        for iteration in sorted(seen):
            rows = [row for row in self.usage if row.iteration == iteration]
            calls: dict[str, int] = {}
            for row in rows:
                calls[row.role] = calls.get(row.role, 0) + row.counts.calls
            found.append(
                IterationCost(
                    iteration=iteration,
                    counts=combine((row.counts for row in rows), self.price_state),
                    roles=tuple(
                        (role, calls[role])
                        for role in sorted(calls, key=_role_order)
                        if calls[role]
                    ),
                    experiments=tuple(e for e in self.experiments if e.iteration == iteration),
                    failures=tuple(f for f in self.failures if f.iteration == iteration),
                )
            )
        return found


CostErrorKind = Literal[
    "missing", "unreadable", "no_runs", "unknown", "ambiguous", "busy", "half_written"
]


@dataclass(frozen=True)
class CostError:
    """Why no run could be read, in words for the user; ``candidates`` are the runs an
    ambiguous id start fits."""

    kind: CostErrorKind
    message: str
    candidates: tuple[RunChoice, ...] = ()


def _open_read_only(path: Path, timeout: float) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout)
    conn.row_factory = sqlite3.Row
    return conn


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(row[0]) for row in rows}


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _busy(exc: BaseException) -> bool:
    said = str(exc).lower()
    return "locked" in said or "busy" in said


def _half_written(exc: BaseException) -> bool:
    """A db holding a write its process never finished (it died between the journal's
    sync and its commit), which only a connection that may write can undo."""
    return getattr(exc, "sqlite_errorname", "") == "SQLITE_READONLY_ROLLBACK"


def _float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _text(value: object) -> str | None:
    return str(value) if value is not None else None


def _json(text: object) -> dict[str, Any]:
    try:
        found = json.loads(str(text))
    except (TypeError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _primary(metrics: object) -> tuple[str, float | None]:
    """The primary metric's name and value, as the run recorded them."""
    if not isinstance(metrics, dict):
        return "", None
    primary = metrics.get("primary")
    values = metrics.get("values")
    if not isinstance(primary, str):
        return "", None
    value = values.get(primary) if isinstance(values, dict) else None
    return primary, _float(value)


def _experiment_fact(payload: dict[str, Any]) -> ExperimentFact:
    result = payload.get("result")
    result = result if isinstance(result, dict) else {}
    candidate = payload.get("candidate")
    candidate = candidate if isinstance(candidate, dict) else {}
    changes = candidate.get("changes")
    changes = changes if isinstance(changes, dict) else {}
    named = changes.get("model")
    model = (
        named.strip()
        if isinstance(named, str) and named.strip()
        else str(candidate.get("description") or "generated code")
    )
    iteration = payload.get("iteration")
    return ExperimentFact(
        iteration=iteration
        if isinstance(iteration, int) and not isinstance(iteration, bool)
        else 0,
        status=str(payload.get("status") or ""),
        score=_primary(result.get("metrics"))[1],
        error=_text(result.get("error")),
        model=model,
        cost_usd=_float(result.get("cost_usd")),
        rejected=bool(changes.get("critic_rejected")),
        thrown_out=bool(changes.get("failed_eval")),
        switch=isinstance(changes.get("switch"), dict),
    )


def _operating_run(row: dict[str, Any]) -> OperatingRun:
    return OperatingRun(
        run_id=str(row.get("run_id") or ""),
        backend=_text(row.get("backend")),
        provider=_text(row.get("provider")),
        model=_text(row.get("model")),
        coder_model=_text(row.get("coder_model")),
        think=bool(row.get("think")),
        price_state=_text(row.get("price_state")),
        usd_per_1m_in=_float(row.get("usd_per_1m_in")),
        usd_per_1m_out=_float(row.get("usd_per_1m_out")),
        price_source=_text(row.get("price_source")),
        price_read_on=_text(row.get("price_read_on")),
        price_reason=_text(row.get("price_reason")),
        tuning_run=_text(row.get("tuning_run")),
        answer_cache=_text(row.get("answer_cache")),
        created_at=_text(row.get("created_at")),
    )


def _usage_row(row: dict[str, Any]) -> UsageRow:
    def whole(name: str) -> int:
        value = row.get(name)
        return int(value) if isinstance(value, int | float) else 0

    return UsageRow(
        iteration=whole("iteration"),
        role=str(row.get("role") or ""),
        model=str(row.get("model") or ""),
        counts=CallCounts(
            calls=whole("calls"),
            failed=whole("failed"),
            no_usage=whole("no_usage"),
            tokens_in=whole("tokens_in"),
            tokens_out=whole("tokens_out"),
            tokens_cached=whole("tokens_cached"),
            tokens_thinking=whole("tokens_thinking"),
            seconds=_float(row.get("seconds")) or 0.0,
            usd=_float(row.get("usd")),
        ),
    )


def _select(
    conn: sqlite3.Connection,
    table: str,
    wanted: Sequence[str],
    key: tuple[str, str] | None = None,
    order: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """The rows of ``table`` whose ``key`` column holds its value, all of them with no
    key, with whichever of ``wanted`` and ``order`` the table has; none when it lacks
    the key column."""
    have = _columns(conn, table)
    picked = [name for name in wanted if name in have]
    if not picked or (key is not None and key[0] not in have):
        return []
    query = f"SELECT {', '.join(picked)} FROM {table}"
    if key is not None:
        query += f" WHERE {key[0]} = ?"
    if ordered := [name for name in order if name in have]:
        query += f" ORDER BY {', '.join(ordered)}"
    args = (key[1],) if key is not None else ()
    return [dict(row) for row in conn.execute(query, args).fetchall()]


def read_run(
    path: str | Path, run: str | None = None, *, timeout: float = READ_TIMEOUT
) -> RunCost | CostError:
    """One run of a memory db as `iterate cost` prints it: the run ``run`` names, by its
    id or a start of it no other run shares, else the latest. Opens the db read-only
    and never creates, alters or locks it for writing; parses the stored json raw, so a
    db any iterate wrote reads."""
    where = Path(path)
    if not where.is_file():
        return CostError("missing", f"no memory db at {where}")
    try:
        conn = _open_read_only(where, timeout)
    except (sqlite3.Error, OSError, ValueError) as exc:
        return _unread(where, exc)
    try:
        return _read_run(conn, where, run)
    except sqlite3.Error as exc:
        return _unread(where, exc)
    finally:
        conn.close()


def _unread(where: Path, exc: BaseException) -> CostError:
    if _busy(exc):
        return CostError("busy", f"a run is writing to {where}; try again in a moment")
    if _half_written(exc):
        return CostError(
            "half_written",
            f"{where} holds a write a run did not finish (it stopped mid-write); iterate "
            "cost only reads, and the next iterate run on this db undoes it, then try again",
        )
    return CostError("unreadable", f"{where} cannot be read as a memory db ({exc})")


def _read_run(conn: sqlite3.Connection, where: Path, asked: str | None) -> RunCost | CostError:
    tables = _tables(conn)
    if "runs" not in tables or "id" not in _columns(conn, "runs"):
        return CostError("unreadable", f"{where} is not an iterate memory db: it has no runs")
    runs = _select(
        conn,
        "runs",
        ("id", "target_name", "baseline_json", "started_at", "finished_at", "stopped_because"),
        order=("started_at",),
    )
    if not runs:
        return CostError("no_runs", f"no runs in {where} yet")
    counted_from: dict[str, object] = {}
    if "operating_runs" in tables:
        counted_from = {
            str(row.get("run_id")): row.get("created_at")
            for row in _select(conn, "operating_runs", ("run_id", "created_at"))
        }

    def choice(row: dict[str, Any]) -> RunChoice:
        return RunChoice(
            str(row["id"]),
            str(row.get("target_name") or ""),
            _began(counted_from.get(str(row["id"])), row.get("started_at")),
        )

    wanted = (asked or "").strip().lower()
    if not wanted:
        chosen = runs[-1]
    else:
        fits = [row for row in runs if str(row["id"]).lower().startswith(wanted)]
        if not fits:
            return CostError("unknown", f"no run in {where} has an id that starts with {asked}")
        if len(fits) > 1:
            return CostError(
                "ambiguous",
                f"{len(fits)} runs in {where} have an id that starts with {asked}; give more "
                "of the id",
                tuple(choice(row) for row in fits),
            )
        chosen = fits[0]
    run_id = str(chosen["id"])
    metric, baseline = _primary(_json(chosen.get("baseline_json")).get("metrics"))
    experiments: list[ExperimentFact] = []
    if "experiments" in tables:
        for row in _select(
            conn, "experiments", ("experiment_json",), ("run_id", run_id), ("created_at",)
        ):
            experiments.append(_experiment_fact(_json(row["experiment_json"])))
    operating: OperatingRun | None = None
    if "operating_runs" in tables:
        found = _select(conn, "operating_runs", _RUN_COLUMNS, ("run_id", run_id))
        operating = _operating_run(found[0]) if found else None
    usage: list[UsageRow] = []
    if "operating_usage" in tables:
        usage = [
            _usage_row(row)
            for row in _select(
                conn,
                "operating_usage",
                _USAGE_COLUMNS,
                ("run_id", run_id),
                ("iteration", "role", "model"),
            )
        ]
    failures: list[FailureFact] = []
    if "proposer_failures" in tables:
        failures = [
            FailureFact(
                iteration=int(row["iteration"]) if isinstance(row["iteration"], int) else 0,
                who=str(row.get("current_model") or ""),
                error=str(row.get("error") or ""),
            )
            for row in _select(
                conn,
                "proposer_failures",
                ("iteration", "current_model", "error"),
                ("run_id", run_id),
                ("created_at", "id"),
            )
            if "iteration" in row
        ]
    return RunCost(
        path=str(where),
        run_id=run_id,
        target=str(chosen.get("target_name") or ""),
        started_at=_text(chosen.get("started_at")),
        finished_at=_text(chosen.get("finished_at")),
        stopped_because=_text(chosen.get("stopped_because")),
        metric=metric,
        baseline_score=baseline,
        experiments=tuple(experiments),
        operating=operating,
        usage=tuple(usage),
        failures=tuple(failures),
        others=tuple(choice(row) for row in reversed(runs) if row is not chosen),
    )


# ─── Reading a run's tuning spend ────────────────────────────────────────────


@dataclass(frozen=True)
class TuningRow:
    """One (scope, model) row of a run's tuning spend; ``usd`` is None where the model
    has no price, and ``own`` marks the model under test's rows."""

    scope: str
    model: str
    calls: int
    tokens_in: int
    tokens_out: int
    tokens_thinking: int
    usd: float | None
    own: bool


@dataclass(frozen=True)
class TuningSpendRead:
    """A run's tuning spend, read from its answer cache, with the numbers the run's own
    `tuning spend:` line printed: its model's dollars, calls and tokens, then the other
    models it probed, screened or searched. Never added to the operating cost."""

    run: str
    provider: str
    model: str
    budget_usd: float | None
    free: bool
    priced: bool
    rows: tuple[TuningRow, ...]
    stopped: tuple[str, str] | None
    closed: bool

    @property
    def others(self) -> tuple[TuningRow, ...]:
        return tuple(row for row in self.rows if not row.own)

    @property
    def mine(self) -> tuple[TuningRow, ...]:
        return tuple(row for row in self.rows if row.own) if self.others else self.rows

    @property
    def calls_in_all(self) -> int:
        return sum(row.calls for row in self.rows)

    @property
    def calls(self) -> int:
        return sum(row.calls for row in self.mine)

    @property
    def tokens_in(self) -> int:
        return sum(row.tokens_in for row in self.mine)

    @property
    def tokens_out(self) -> int:
        return sum(row.tokens_out for row in self.mine)

    @property
    def usd(self) -> float | None:
        """The model under test's dollars, None with no API fees or no price."""
        priced = [row.usd for row in self.mine if row.usd is not None]
        if not self.mine and not self.free and self.priced:
            return 0.0
        return sum(priced) if priced else None

    @property
    def other_calls(self) -> int:
        return sum(row.calls for row in self.others)

    @property
    def other_usd(self) -> float | None:
        spent = [row.usd for row in self.others if row.usd is not None]
        return sum(spent) if spent else None

    @property
    def total_usd(self) -> float | None:
        """Every model's dollars, None when no row has a price."""
        spent = [row.usd for row in self.rows if row.usd is not None]
        if spent or (not self.rows and self.priced):
            return sum(spent)
        return None


TuningUnreadKind = Literal["gone", "no_ledger", "not_found", "busy", "half_written", "unreadable"]


@dataclass(frozen=True)
class TuningUnread:
    """Why a run's tuning spend could not be read, in words for the user."""

    kind: TuningUnreadKind
    message: str


def read_tuning(
    answer_cache: str | Path, run_token: str, *, timeout: float = READ_TIMEOUT
) -> TuningSpendRead | TuningUnread:
    """One run's tuning spend from its answer cache, opened read-only, with plain
    SELECTs that take whichever columns the db's era has: none before Day 7, then Day 7's,
    Day 8's (the call size), Day 9's (scope and one price per model) and Day 10's
    (thinking, tiers, the settings mark)."""
    where = Path(answer_cache)
    if not where.is_file():
        return TuningUnread(
            "gone", f"the answer cache at {where} is gone, so the tuning spend cannot be read"
        )
    try:
        conn = _open_read_only(where, timeout)
    except (sqlite3.Error, OSError, ValueError) as exc:
        return _tuning_unread(where, exc)
    try:
        return _read_tuning(conn, where, run_token)
    except sqlite3.Error as exc:
        return _tuning_unread(where, exc)
    finally:
        conn.close()


def _tuning_unread(where: Path, exc: BaseException) -> TuningUnread:
    if _busy(exc):
        return TuningUnread("busy", f"a run is writing to {where}; try again in a moment")
    if _half_written(exc):
        return TuningUnread(
            "half_written",
            f"the answer cache at {where} holds a write a run did not finish (it stopped "
            "mid-write); the next prompt run on it undoes it, then try again",
        )
    return TuningUnread("unreadable", f"the answer cache at {where} cannot be read ({exc})")


def _read_tuning(
    conn: sqlite3.Connection, where: Path, token: str
) -> TuningSpendRead | TuningUnread:
    tables = _tables(conn)
    if not {"tuning_runs", "tuning_spend"} <= tables:
        return TuningUnread(
            "no_ledger",
            f"the answer cache at {where} was made before iterate counted the tuning spend",
        )
    found = _select(
        conn,
        "tuning_runs",
        (
            "provider",
            "model",
            "scope",
            "usd_per_1m_in",
            "usd_per_1m_out",
            "budget_usd",
            "stopped_code",
            "stopped_why",
            "closed_at",
        ),
        ("run", token),
    )
    spend = _select(
        conn,
        "tuning_spend",
        (
            "scope",
            "model",
            "requests",
            "prompt_tokens",
            "completion_tokens",
            "usd",
            "thinking_tokens",
        ),
        ("run", token),
        ("scope", "model"),
    )
    if not found and not spend:
        return TuningUnread(
            "not_found", f"the answer cache at {where} holds no tuning spend for this run"
        )
    run = found[0] if found else {}
    listed: dict[tuple[str, str], dict[str, Any]] = {}
    if "tuning_prices" in tables:
        for row in _select(
            conn,
            "tuning_prices",
            ("scope", "model", "usd_per_1m_in", "usd_per_1m_out", "free"),
            ("run", token),
        ):
            listed[str(row.get("scope") or ""), str(row.get("model") or "")] = row
    run_in, run_out = _float(run.get("usd_per_1m_in")), _float(run.get("usd_per_1m_out"))
    provider = str(run.get("provider") or "")
    model = str(run.get("model") or "")
    chosen = _text(run.get("scope")) or None

    def priced(scope: str, named: str) -> bool:
        row = listed.get((scope, named))
        if row is not None:
            return (
                _float(row.get("usd_per_1m_in")) is not None
                and _float(row.get("usd_per_1m_out")) is not None
            )
        return run_in is not None and run_out is not None

    rows = tuple(
        TuningRow(
            scope=str(row.get("scope") or ""),
            model=str(row.get("model") or ""),
            calls=int(row.get("requests") or 0),
            tokens_in=int(row.get("prompt_tokens") or 0),
            tokens_out=int(row.get("completion_tokens") or 0),
            tokens_thinking=int(row.get("thinking_tokens") or 0),
            usd=(
                (_float(row.get("usd")) or 0.0)
                if priced(str(row.get("scope") or ""), str(row.get("model") or ""))
                else None
            ),
            own=str(row.get("model") or "") == model
            and chosen in (None, str(row.get("scope") or "")),
        )
        for row in spend
    )
    scope = chosen or next((row.scope for row in rows if row.model == model), "")
    own_listed = listed.get((scope, model))
    if own_listed is not None:
        free = bool(own_listed.get("free"))
        has_price = priced(scope, model)
    else:
        free = _no_api_fees(provider, scope)
        has_price = run_in is not None and run_out is not None
    code = run.get("stopped_code")
    return TuningSpendRead(
        run=token,
        provider=provider,
        model=model,
        budget_usd=_float(run.get("budget_usd")),
        free=free,
        priced=has_price,
        rows=rows,
        stopped=(str(code), str(run.get("stopped_why") or "")) if code is not None else None,
        closed=run.get("closed_at") is not None,
    )


def _no_api_fees(provider: str, scope: str) -> bool:
    """A run with no price per model: no API fees where its provider is Ollama, or a
    server you run at the address its cache scope names, on this machine or a private
    network."""
    from iterate.llm import factory

    address = scope.partition("|")[2]
    return factory.has_no_api_fees(
        factory.Provider(name=provider, base_url=f"http://{address}" if address else None)
    )


__all__ = [
    "BEFORE_THE_LOOP",
    "CODER",
    "CRITIC",
    "EVAL_BUILDER",
    "LINKER",
    "NO_API_FEES",
    "OPERATING_TABLES",
    "PROPOSER",
    "RECONSTRUCTOR",
    "RESEARCHER",
    "ROLES",
    "SETUP",
    "SUMMARIZER",
    "SUPERVISOR",
    "CallCounts",
    "CostError",
    "ExperimentFact",
    "FailureFact",
    "Harness",
    "HarnessPrice",
    "IterationCost",
    "OperatingRun",
    "OperatingStore",
    "OperatingTally",
    "RoleClient",
    "RunChoice",
    "RunCost",
    "TuningRow",
    "TuningSpendRead",
    "TuningUnread",
    "UsageRow",
    "combine",
    "harness_price",
    "read_run",
    "read_tuning",
]
