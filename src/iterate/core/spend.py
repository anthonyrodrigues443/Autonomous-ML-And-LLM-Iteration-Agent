"""One run's spend on the model under test: counted per billed reply in the answer-cache
db the host and its kernel share, and held under the run's cap.

A run that picks its model calls several before it chooses one. Each has its own price
row, each reply is priced at its own model's row, and the average call, the dearest
reply and the room for the calls in flight are each model's own, so a cheap model's
calls never make a dear one's passes look cheap. `choose` writes the chosen model's
price onto the run's row, which a kernel reads as before.

A settings search asks one model at several settings, each pass admitted at its own
probe's price. `choose(mark=True)` then marks the chosen model's calls so far, and its
average counts only the calls after the mark, the chosen setting's. When the loop switches
to another (model, setting), `switch_to` moves the row to that model and writes the mark
as the model's calls less that setting's own, so its average is that setting's alone.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from iterate.core.prompt_runtime import PassTooBig, ProviderSpendLimit, TuningBudgetSpent
from iterate.core.tuning import (
    TEMPLATE_TOKENS,
    budget_text,
    call_tokens_in,
    claude_tokens_in_at_most,
    pass_fits,
    per_call_usd,
    small_money,
    tier_rate,
)

if TYPE_CHECKING:
    from iterate.core.prompt_runtime import AnswerCache
    from iterate.schemas.llm import ToolSpec

log = logging.getLogger(__name__)

# budget_usd is the budget the user typed (NULL with none), the one every message names;
# cap_usd is what the calls may reach now, the budget less the re-score's share until the
# re-score itself. max_tokens and in_factor size a call at its worst alike everywhere.
_TUNING_RUNS_TABLE = (
    "CREATE TABLE IF NOT EXISTS tuning_runs ("
    "run TEXT PRIMARY KEY, provider TEXT, model TEXT, "
    "usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, "
    "budget_usd REAL, cap_usd REAL, reserve_usd REAL NOT NULL DEFAULT 0, call_usd REAL, "
    "host_pid INTEGER, opened_at REAL, closed_at REAL, "
    "stopped_code TEXT, stopped_why TEXT, max_tokens INTEGER, in_factor REAL, "
    "fast_rate REAL, usd_per_1m_cache_write REAL, mark_requests INTEGER, mark_usd REAL)"
)
_TUNING_SPEND_TABLE = (
    "CREATE TABLE IF NOT EXISTS tuning_spend ("
    "run TEXT NOT NULL, scope TEXT NOT NULL, model TEXT NOT NULL, "
    "requests INTEGER NOT NULL, prompt_tokens INTEGER NOT NULL, "
    "completion_tokens INTEGER NOT NULL, usd REAL, "
    "thinking_tokens INTEGER NOT NULL DEFAULT 0, "
    "PRIMARY KEY (run, scope, model)) WITHOUT ROWID"
)
# One price per model a run may call. A model with no row here is priced at the run's.
_TUNING_PRICES_TABLE = (
    "CREATE TABLE IF NOT EXISTS tuning_prices ("
    "run TEXT NOT NULL, scope TEXT NOT NULL, model TEXT NOT NULL, provider TEXT, "
    "usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, "
    "free INTEGER NOT NULL DEFAULT 0, max_tokens INTEGER, in_factor REAL, "
    "fast_rate REAL, usd_per_1m_cache_write REAL, "
    "PRIMARY KEY (run, scope, model)) WITHOUT ROWID"
)
SPEND_TABLES = (_TUNING_RUNS_TABLE, _TUNING_SPEND_TABLE, _TUNING_PRICES_TABLE)
# Columns an older db lacks, by table: added when a run opens on it, or a kernel
# attaches. scope is the chosen model's, written by choose(); fast_rate and the
# cache-write price are a price row's beyond its standard prices; thinking_tokens are
# the completion tokens a model spent thinking; the mark is the chosen model's calls and
# dollars when a settings search chose it.
_ADDED_COLUMNS = (
    ("tuning_runs", "max_tokens", "INTEGER"),
    ("tuning_runs", "in_factor", "REAL"),
    ("tuning_runs", "scope", "TEXT"),
    ("tuning_runs", "fast_rate", "REAL"),
    ("tuning_runs", "usd_per_1m_cache_write", "REAL"),
    ("tuning_prices", "fast_rate", "REAL"),
    ("tuning_prices", "usd_per_1m_cache_write", "REAL"),
    ("tuning_spend", "thinking_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("tuning_runs", "mark_requests", "INTEGER"),
    ("tuning_runs", "mark_usd", "REAL"),
)
_HELD_FOR_RESCORE = "the winner's re-score"
# A cache write on a row whose price page gives no write price is counted at the
# dearest write any OpenAI row lists, 2.5x input, so it is never counted under.
WRITE_RATE_UNKNOWN = 2.5
# One upsert per (scope, model) row, carrying the billed reply and any this process
# could not write before, so two processes adding at once lose nothing. A reply with no
# price adds tokens and no dollars.
_RECORD_SPEND = (
    "INSERT INTO tuning_spend "
    "(run, scope, model, requests, prompt_tokens, completion_tokens, usd, thinking_tokens) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(run, scope, model) DO UPDATE SET "
    "requests = requests + excluded.requests, "
    "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
    "completion_tokens = completion_tokens + excluded.completion_tokens, "
    "usd = CASE WHEN excluded.usd IS NULL THEN usd ELSE COALESCE(usd, 0) + excluded.usd END, "
    "thinking_tokens = thinking_tokens + excluded.thinking_tokens"
)
_RUN_STATE = (
    "SELECT stopped_code, stopped_why, cap_usd, budget_usd, "
    "(SELECT COALESCE(SUM(usd), 0) FROM tuning_spend WHERE run = ?) "
    "FROM tuning_runs WHERE run = ?"
)


@dataclass(frozen=True)
class PriceRow:
    """One model's price in a run: the cache scope and the model its replies are filed
    under, its provider, and its live price per million tokens in and out, None with no
    live price or, where ``free`` says so, no API fees. ``max_tokens`` and ``in_factor``
    size its call at its worst, the factor once its probe has measured it.
    ``fast_rate`` and ``usd_per_1m_cache_write`` are what its price page says a reply
    served Fast and a token written to the prompt cache cost, None where it says
    nothing."""

    scope: str
    model: str
    provider: str
    usd_per_1m_in: float | None
    usd_per_1m_out: float | None
    prices_read_on: str | None = None
    free: bool = False
    max_tokens: int | None = None
    in_factor: float | None = None
    fast_rate: float | None = None
    usd_per_1m_cache_write: float | None = None

    @property
    def priced(self) -> bool:
        return self.usd_per_1m_in is not None and self.usd_per_1m_out is not None


_PRICE_COLUMNS = (
    "scope, model, provider, usd_per_1m_in, usd_per_1m_out, prices_read_on, free, "
    "max_tokens, in_factor, fast_rate, usd_per_1m_cache_write"
)


def _price_row(found: Any) -> PriceRow:
    scope, model, provider, usd_in, usd_out, read_on, free, out_cap, factor, fast, write = found
    return PriceRow(
        scope=str(scope),
        model=str(model),
        provider=str(provider or ""),
        usd_per_1m_in=usd_in,
        usd_per_1m_out=usd_out,
        prices_read_on=read_on,
        free=bool(free),
        max_tokens=out_cap,
        in_factor=factor,
        fast_rate=fast,
        usd_per_1m_cache_write=write,
    )


@dataclass
class _Unsaved:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float | None = None
    thinking_tokens: int = 0


@dataclass
class _ProcessTally:
    """What this process knows of one run beyond the db. Shared by every ledger the
    process holds for the run, since the host builds one per pass."""

    unsaved: dict[tuple[str, str], _Unsaved] = field(default_factory=dict)
    # The dearest reply counted here, by (scope, model).
    priciest: dict[tuple[str, str], float] = field(default_factory=dict)
    workers: int = 0
    stop: tuple[str, str] | None = None
    # A provider's own spend limit met before the run chooses its model, by cache scope:
    # it stops that provider's calls, not the other candidates'.
    scope_stops: dict[str, tuple[str, str]] = field(default_factory=dict)
    # The last dollars read from the db, and what this process wrote since: the count
    # when a read fails.
    last_read: float = 0.0
    saved_since: float = 0.0
    warned: bool = False
    # The ledger this process opened where the db would not take its row, so uncapped:
    # every later attach here counts beside it instead of refusing.
    unstored: SpendLedger | None = None
    closed: bool = False
    # What the budget past the cap is held for, where not the winner's re-score.
    held_for: str | None = None
    # Held across a write of the run's spend and the room it raises, and across a read
    # of both, so this process never sees one without the other.
    lock: threading.Lock = field(default_factory=threading.Lock, compare=False)


class _Seen(NamedTuple):
    """One read of a run: its stop, the priced dollars so far, and this process's
    dearest reply and widest pass, which size the room for the calls in flight."""

    stop: tuple[str, str] | None
    spent: float
    priciest: float
    workers: int


def _add(into: _Unsaved, row: _Unsaved) -> None:
    into.requests += row.requests
    into.prompt_tokens += row.prompt_tokens
    into.completion_tokens += row.completion_tokens
    into.thinking_tokens += row.thinking_tokens
    if row.usd is not None:
        into.usd = (into.usd or 0.0) + row.usd


_TALLIES: dict[str, _ProcessTally] = {}
_TALLIES_LOCK = threading.Lock()


def _tally_for(run: str) -> _ProcessTally:
    with _TALLIES_LOCK:
        return _TALLIES.setdefault(run, _ProcessTally())


def _unmeasured_tokens_in(text_chars: float, tool: ToolSpec, provider: str) -> float:
    """A call's input tokens for a call no probe or count has measured (the probe's own,
    or a run Day 7 opened): on Claude, `claude_tokens_in_at_most`, its denser tokenizer
    and the largest tool prompt Anthropic's pricing page lists."""
    text = call_tokens_in(text_chars, tool) - TEMPLATE_TOKENS
    if provider != "anthropic":
        return text + TEMPLATE_TOKENS
    return claude_tokens_in_at_most(text) + TEMPLATE_TOKENS


def _add_run_columns(cache: AnswerCache) -> str | None:
    """What the db could not do adding the columns the spend tables have gained since
    Day 8, or None."""
    have: dict[str, set[str]] = {}
    for table in dict.fromkeys(table for table, _, _ in _ADDED_COLUMNS):
        try:
            have[table] = {str(row[1]) for row in cache.read(f"PRAGMA table_info({table})", ())}
        except sqlite3.Error as exc:
            return f"cannot be read ({exc})"
    for table, name, kind in _ADDED_COLUMNS:
        if name in have[table]:
            continue
        failed = cache.write(f"ALTER TABLE {table} ADD COLUMN {name} {kind}", ())
        # Another process may have added it since the read.
        if failed is not None and "duplicate column" not in failed:
            return failed
    return None


def _rows_of(cache: AnswerCache, run: str) -> dict[tuple[str, str], PriceRow]:
    """The run's price rows, none in a db made before they were kept."""
    try:
        found = cache.read(f"SELECT {_PRICE_COLUMNS} FROM tuning_prices WHERE run = ?", (run,))
    except sqlite3.Error:
        return {}
    rows = [_price_row(row) for row in found]
    return {(row.scope, row.model): row for row in rows}


def _stopped_error(stop: tuple[str, str]) -> TuningBudgetSpent:
    code, why = stop
    return ProviderSpendLimit(why) if code == ProviderSpendLimit.code else TuningBudgetSpent(why)


class SpendLedger:
    """One run's spend on the model under test, shared by the host and its kernel
    through the answer-cache db.

    Counted per billed reply as it lands, so a pass cut half way has still been counted.
    A cached answer costs nothing and is never counted. The harness's own calls never
    come here.
    """

    def __init__(
        self,
        cache: AnswerCache,
        run: str,
        *,
        provider: str,
        prices: tuple[float | None, float | None],
        budget: float | None,
        cap: float | None,
        reserve: float,
        call_usd: float | None,
        stored: bool,
        refuse: str | None = None,
        follow: bool = False,
        max_tokens: int | None = None,
        in_factor: float | None = None,
        rows: dict[tuple[str, str], PriceRow] | None = None,
        chosen: tuple[str | None, str | None] = (None, None),
        fast_rate: float | None = None,
        usd_per_1m_cache_write: float | None = None,
        mark: tuple[int, float] | None = None,
    ) -> None:
        self._cache = cache
        self._run = run
        self._provider = provider
        self._in, self._out = prices
        self._budget = budget
        self._cap = cap
        self._reserve = reserve
        self._call_usd = call_usd
        self._stored = stored
        self._refuse = refuse
        # A kernel's ledger takes the cap and the budget from the run's row at every
        # read, so a budget raised while a session runs holds in it at once.
        self._follow = follow
        self._max_tokens = max_tokens
        self._in_factor = in_factor
        self._fast = fast_rate
        self._write = usd_per_1m_cache_write
        self._rows = dict(rows or {})
        # The model the run's row is priced at: one pinned at open, or chosen.
        self._chosen = chosen
        # Its calls and dollars when a settings search chose it: its average is of the
        # calls after these.
        self._mark = mark
        self._pass_calls = 0
        self._tally = _tally_for(run)

    @classmethod
    def open(
        cls,
        cache: AnswerCache,
        run: str,
        *,
        provider: str,
        model: str,
        usd_per_1m_in: float | None,
        usd_per_1m_out: float | None,
        prices_read_on: str | None,
        budget_usd: float | None,
        cap_usd: float | None,
        reserve_usd: float,
        call_usd: float | None,
        max_tokens: int | None = None,
        in_factor: float | None = None,
        prices: list[PriceRow] | None = None,
        fast_rate: float | None = None,
        usd_per_1m_cache_write: float | None = None,
    ) -> SpendLedger:
        """The host's ledger for a run, written where its kernel will find it.
        ``budget_usd`` is the budget as the user typed it, which every message names;
        ``cap_usd`` is the loop's share of it. Opened before the probe, so the cap, the
        room and the average can come later from `plan`. With a cap and nowhere to
        count, raises: a run that cannot count cannot be capped.

        ``prices`` is one row per model a run may call before it chooses one; the run's
        own row then holds no model and no price until `choose`."""
        rows = {(row.scope, row.model): row for row in prices or ()}
        failed = _add_run_columns(cache) if cache.opened else None
        if failed is None and rows:
            failed = cache.write_many(
                f"INSERT OR REPLACE INTO tuning_prices (run, {_PRICE_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        run,
                        row.scope,
                        row.model,
                        row.provider,
                        row.usd_per_1m_in,
                        row.usd_per_1m_out,
                        row.prices_read_on,
                        int(row.free),
                        row.max_tokens,
                        row.in_factor,
                        row.fast_rate,
                        row.usd_per_1m_cache_write,
                    )
                    for row in rows.values()
                ],
            )
        if failed is None:
            failed = cache.write(
                "INSERT INTO tuning_runs (run, provider, model, usd_per_1m_in, "
                "usd_per_1m_out, prices_read_on, budget_usd, cap_usd, reserve_usd, call_usd, "
                "host_pid, opened_at, max_tokens, in_factor, fast_rate, usd_per_1m_cache_write) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run,
                    provider,
                    model,
                    usd_per_1m_in,
                    usd_per_1m_out,
                    prices_read_on,
                    budget_usd,
                    cap_usd,
                    reserve_usd,
                    call_usd,
                    os.getpid(),
                    time.time(),
                    max_tokens,
                    in_factor,
                    fast_rate,
                    usd_per_1m_cache_write,
                ),
            )
        if failed is not None and cap_usd is not None:
            raise TuningBudgetSpent(
                f"the tuning budget cannot be counted: the answer cache at {cache.path} {failed}"
            )
        if failed is not None:
            log.info(
                "the tuning spend is counted in this process only: the answer cache at %s %s",
                cache.path,
                failed,
            )
        ledger = cls(
            cache,
            run,
            provider=provider,
            prices=(usd_per_1m_in, usd_per_1m_out),
            budget=budget_usd,
            cap=cap_usd,
            reserve=reserve_usd,
            call_usd=call_usd,
            stored=failed is None,
            max_tokens=max_tokens,
            in_factor=in_factor,
            rows=rows,
            chosen=(None, model or None),
            fast_rate=fast_rate,
            usd_per_1m_cache_write=usd_per_1m_cache_write,
        )
        if failed is not None:
            with _TALLIES_LOCK:
                ledger._tally.unstored = ledger
        return ledger

    @classmethod
    def attach(cls, cache: AnswerCache, run: str | None) -> SpendLedger | None:
        """The ledger of a run still open, for its kernel or any later process. None
        with no run, or when the run is unknown here or closed: a notebook run by hand
        is never counted against a run that has ended.

        A run it cannot read may carry a cap, and a capped run it cannot write to would
        spend where the host never sees it: every call is refused. The process that
        opened an uncapped run the db would not take counts beside its own ledger.
        """
        if not run:
            return None
        with _TALLIES_LOCK:
            known = _TALLIES.get(run)
            closed = known is not None and known.closed
            host = known.unstored if known is not None else None
        if closed:
            return None
        if host is not None:
            return cls(
                cache,
                run,
                provider=host._provider,
                prices=(host._in, host._out),
                budget=host._budget,
                cap=None,
                reserve=host._reserve,
                call_usd=host._call_usd,
                stored=False,
                max_tokens=host._max_tokens,
                in_factor=host._in_factor,
                rows=host._rows,
                chosen=host._chosen,
                fast_rate=host._fast,
                usd_per_1m_cache_write=host._write,
                mark=host._mark,
            )

        def refused(why: str) -> SpendLedger:
            return cls(
                cache,
                run,
                provider="",
                prices=(None, None),
                budget=None,
                cap=None,
                reserve=0.0,
                call_usd=None,
                stored=False,
                refuse=f"the tuning spend cannot be counted: the answer cache at {cache.path} {why}",
            )

        def read() -> list[Any]:
            return cache.read(
                "SELECT usd_per_1m_in, usd_per_1m_out, cap_usd, reserve_usd, call_usd, "
                "closed_at, provider, budget_usd, max_tokens, in_factor, model, scope, "
                "fast_rate, usd_per_1m_cache_write, mark_requests, mark_usd FROM tuning_runs "
                "WHERE run = ?",
                (run,),
            )

        try:
            try:
                rows = read()
            except sqlite3.Error as exc:
                # A db made before Day 8 that no run has opened since lacks the columns.
                if "no such column" not in str(exc) or _add_run_columns(cache) is not None:
                    raise
                rows = read()
        except sqlite3.Error as exc:
            if cache.opened and "no such table" in str(exc):
                return None
            return refused(f"cannot be read ({exc})" if cache.opened else "cannot be opened")
        if not rows or rows[0][5] is not None:
            return None
        (
            usd_in,
            usd_out,
            cap,
            reserve,
            call_usd,
            _,
            provider,
            budget,
            out_cap,
            factor,
            model,
            scope,
            fast,
            write,
            marked_requests,
            marked_usd,
        ) = rows[0]
        if cap is not None:
            unwritable = cache.write(
                "UPDATE tuning_runs SET host_pid = host_pid WHERE run = ?", (run,)
            )
            if unwritable is not None:
                return refused(unwritable)
        return cls(
            cache,
            run,
            provider=str(provider or ""),
            prices=(usd_in, usd_out),
            budget=budget,
            cap=cap,
            reserve=float(reserve or 0.0),
            call_usd=call_usd,
            stored=True,
            follow=True,
            max_tokens=out_cap,
            in_factor=factor,
            rows=_rows_of(cache, run),
            chosen=(scope, model),
            fast_rate=fast,
            usd_per_1m_cache_write=write,
            mark=(
                (int(marked_requests), float(marked_usd or 0.0))
                if marked_requests is not None
                else None
            ),
        )

    @property
    def run(self) -> str:
        return self._run

    @property
    def chosen(self) -> tuple[str | None, str | None]:
        """The (scope, model) the run's row is priced at: one pinned at open, with no
        scope, or the one chosen."""
        return self._chosen

    @property
    def stored(self) -> bool:
        """Whether the run's row is in the db, where another process can find it."""
        return self._stored

    def _row(self, scope: str | None, model: str | None) -> PriceRow | None:
        """The price row of the model asked, by its scope where known."""
        if model is None:
            return None
        if scope is not None:
            return self._rows.get((scope, model))
        return next((row for (_, named), row in self._rows.items() if named == model), None)

    def _prices(self, scope: str | None, model: str | None) -> tuple[float | None, float | None]:
        row = self._row(scope, model)
        if row is not None:
            return row.usd_per_1m_in, row.usd_per_1m_out
        return self._in, self._out

    def _tiers(self, scope: str | None, model: str | None) -> tuple[float | None, float | None]:
        """The model's Fast rate and cache-write price, the run's own with no row."""
        row = self._row(scope, model)
        if row is not None:
            return row.fast_rate, row.usd_per_1m_cache_write
        return self._fast, self._write

    def rate_for(
        self, tier: str | None, *, scope: str | None = None, model: str | None = None
    ) -> float:
        """What a reply the provider says it served at ``tier`` is billed at, against
        the model's standard row: its own Fast row where its price page lists one."""
        return tier_rate(tier, fast=self._tiers(scope, model)[0])

    def cache_write_usd(self, scope: str | None = None, model: str | None = None) -> float | None:
        """The price a million prompt-cache writes of the model cost, where its page
        lists one."""
        return self._tiers(scope, model)[1]

    def cache_writes(self, scope: str | None = None, model: str | None = None) -> bool | None:
        """Whether the model's price row bills prompt-cache writes, which such a model is
        called with its cache off for; None where it has no live price to say."""
        if not self._is_priced(scope, model):
            return None
        return self.cache_write_usd(scope, model) is not None

    def _usd(
        self,
        prompt_tokens: float,
        completion_tokens: float,
        rate: float = 1.0,
        *,
        scope: str | None = None,
        model: str | None = None,
        cache_write_tokens: float = 0,
    ) -> float | None:
        usd_in, usd_out = self._prices(scope, model)
        if usd_in is None or usd_out is None:
            return None
        written = min(max(cache_write_tokens, 0), prompt_tokens)
        usd = per_call_usd(prompt_tokens - written, completion_tokens, usd_in, usd_out, rate)
        if written:
            listed = self._tiers(scope, model)[1]
            each = listed if listed is not None else WRITE_RATE_UNKNOWN * usd_in
            usd += written * max(each, usd_in) / 1e6 * rate
        return usd

    def worst_call_usd(
        self,
        text_chars: float,
        tool: ToolSpec,
        model: str,
        answer_cap: int,
        *,
        scope: str | None = None,
    ) -> float | None:
        """One call at its worst: ``text_chars`` of prompt and record sized as the
        estimate sizes a call, at the input factor of ``model``, the one asked, and the
        larger of ``answer_cap`` and its own cap out, so the host and its kernel size it
        alike. With no factor measured yet (a probe's own call, or a run Day 7 opened),
        sized as Day 7 sized it. None when the model has no price."""
        row = self._row(scope, model)
        provider = row.provider if row is not None else self._provider
        factor = row.in_factor if row is not None else self._in_factor
        out_cap = row.max_tokens if row is not None else self._max_tokens
        tokens_in = (
            _unmeasured_tokens_in(text_chars, tool, provider)
            if factor is None
            else call_tokens_in(text_chars, tool, in_factor=factor)
        )
        return self._usd(tokens_in, max(answer_cap, out_cap or 0), scope=scope, model=model)

    def note_workers(self, workers: int) -> None:
        """A pass about to send up to ``workers`` calls at once in this process."""
        with _TALLIES_LOCK:
            self._tally.workers = max(self._tally.workers, workers)

    def _room(self, seen: _Seen, pass_worst: float | None = None) -> float:
        # Room for every other call in flight, each as dear as the dearest reply seen
        # here or the dearest call of the pass being sent: a new process has seen none.
        return max(
            self._reserve,
            seen.workers * seen.priciest,
            (seen.workers - 1) * (pass_worst or 0.0),
        )

    def reserve(self) -> float:
        """The dollars a pass must leave beside its own calls to be admitted: room for
        the calls in flight."""
        return self._room(self._state())

    def record(
        self,
        scope: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        rate: float = 1.0,
        *,
        worst_usd: float | None = None,
        thinking_tokens: int = 0,
        cache_write_tokens: int = 0,
        tier: str | None = None,
    ) -> None:
        """One billed reply. A reply the db will not take is still counted, in this
        process, and written with the next write the db takes, since a cap that loses
        spend lets a run past it. A reply that says nothing of its tokens is billed all
        the same, so it is counted at ``worst_usd``. A reply that names the ``tier`` it
        was served at is counted at that tier's rate; its cache writes at the write
        price."""
        if tier is not None:
            rate = self.rate_for(tier, scope=scope, model=model)
        usd = self._usd(
            prompt_tokens,
            completion_tokens,
            rate,
            scope=scope,
            model=model,
            cache_write_tokens=cache_write_tokens,
        )
        if usd is not None and not (prompt_tokens or completion_tokens) and worst_usd is not None:
            usd = worst_usd * rate
        self._save(
            {
                (scope, model): _Unsaved(
                    1, prompt_tokens, completion_tokens, usd, max(thinking_tokens, 0)
                )
            },
            usd,
            (scope, model),
        )

    def flush(self) -> None:
        """Writes what this process could not write before, so other processes see it."""
        self._save({})

    def _save(
        self,
        fresh: dict[tuple[str, str], _Unsaved],
        dearest: float | None = None,
        key: tuple[str, str] | None = None,
    ) -> None:
        # Under the run's lock, so no read of the run here falls between the take and the
        # commit, and the room ``dearest`` raises is never seen without its dollars.
        cache = self._cache
        with self._tally.lock:
            with _TALLIES_LOCK:
                batch, self._tally.unsaved = self._tally.unsaved, {}
            for where, row in fresh.items():
                _add(batch.setdefault(where, _Unsaved()), row)
            if not batch:
                return
            failed: str | None = "not stored"
            if self._stored:
                failed = cache.write_many(
                    _RECORD_SPEND,
                    [
                        (
                            self._run,
                            scope,
                            model,
                            row.requests,
                            row.prompt_tokens,
                            row.completion_tokens,
                            row.usd,
                            row.thinking_tokens,
                        )
                        for (scope, model), row in batch.items()
                    ],
                )
            with _TALLIES_LOCK:
                tally = self._tally
                if (
                    dearest is not None
                    and key is not None
                    and dearest > tally.priciest.get(key, 0.0)
                ):
                    tally.priciest[key] = dearest
                if failed is None:
                    tally.saved_since += sum(row.usd or 0.0 for row in batch.values())
                    return
                for where, row in batch.items():
                    _add(tally.unsaved.setdefault(where, _Unsaved()), row)
                warn = self._stored and not tally.warned
                tally.warned = tally.warned or warn
        if warn:
            log.warning(
                "the answer cache at %s %s; counting the tuning spend in this process only",
                cache.path,
                failed,
            )

    def _priciest(self, tally: _ProcessTally, scope: str | None, model: str | None) -> float:
        """The dearest reply of the model asked, by default the run's own: every model's
        before one is chosen."""
        if model is None:
            scope, model = self._chosen
        if model is None:
            return max(tally.priciest.values(), default=0.0)
        return max(
            (
                usd
                for (filed, named), usd in tally.priciest.items()
                if named == model and (scope is None or filed == scope)
            ),
            default=0.0,
        )

    def _state(self, scope: str | None = None, model: str | None = None) -> _Seen:
        """The stop, if any, the priced dollars so far and the room's measures for the
        model asked, in one read under the run's lock."""
        stop: tuple[str, str] | None = None
        read: float | None = None
        with self._tally.lock:
            if self._stored:
                try:
                    rows = self._cache.read(_RUN_STATE, (self._run, self._run))
                except sqlite3.Error as exc:
                    log.info("the tuning spend could not be read (%s); counting what is known", exc)
                else:
                    if rows:
                        code, why, cap, budget, total = rows[0]
                        if code is not None:
                            stop = (str(code), str(why or ""))
                        read = float(total or 0.0)
                        if self._follow:
                            self._cap, self._budget = cap, budget
            with _TALLIES_LOCK:
                tally = self._tally
                if read is not None:
                    tally.last_read, tally.saved_since = read, 0.0
                else:
                    read = tally.last_read + tally.saved_since
                unsaved = sum(kept.usd or 0.0 for kept in tally.unsaved.values())
                scoped = tally.scope_stops.get(scope) if scope is not None else None
                return _Seen(
                    stop or tally.stop or scoped,
                    read + unsaved,
                    self._priciest(tally, scope, model),
                    tally.workers,
                )

    def spent(self) -> float:
        """The priced dollars the run has spent so far, by every process."""
        return self._state().spent

    def totals(self) -> dict[str, Any]:
        """Calls, tokens and dollars so far, in all and by provider and model, each row's
        dollars at its own model's price (None where it has none; in all, None when no
        row is priced)."""
        rows: dict[tuple[str, str], _Unsaved] = {}
        with self._tally.lock:
            if self._stored:
                try:
                    found = self._cache.read(
                        "SELECT scope, model, requests, prompt_tokens, completion_tokens, usd "
                        "FROM tuning_spend WHERE run = ? ORDER BY scope, model",
                        (self._run,),
                    )
                except sqlite3.Error as exc:
                    log.info("the tuning spend could not be read (%s)", exc)
                    found = []
                for scope, model, requests, prompt_tokens, completion_tokens, usd in found:
                    rows[str(scope), str(model)] = _Unsaved(
                        int(requests), int(prompt_tokens), int(completion_tokens), usd
                    )
            with _TALLIES_LOCK:
                for where, kept in self._tally.unsaved.items():
                    _add(rows.setdefault(where, _Unsaved()), kept)
        by_model: list[dict[str, Any]] = [
            {
                "scope": scope,
                "model": model,
                "requests": row.requests,
                "prompt_tokens": row.prompt_tokens,
                "completion_tokens": row.completion_tokens,
                "usd": (row.usd or 0.0) if self._is_priced(scope, model) else None,
            }
            for (scope, model), row in sorted(rows.items())
        ]
        priced = [row["usd"] for row in by_model if row["usd"] is not None]
        anything = priced or (not by_model and self._is_priced(None, None))
        return {
            "requests": sum(row["requests"] for row in by_model),
            "prompt_tokens": sum(row["prompt_tokens"] for row in by_model),
            "completion_tokens": sum(row["completion_tokens"] for row in by_model),
            "usd": sum(priced) if anything else None,
            "by_model": by_model,
        }

    def _is_free(self, scope: str | None, model: str | None) -> bool:
        row = self._row(scope, model)
        return row is not None and row.free

    def _refused_by(self, stop: tuple[str, str], scope: str | None, model: str | None) -> bool:
        """Whether a stored stop refuses a call to ``model``. A spent tuning budget never
        refuses a call that costs nothing; any other stop refuses every call."""
        return stop[0] != TuningBudgetSpent.code or not self._is_free(scope, model)

    def _is_priced(self, scope: str | None, model: str | None) -> bool:
        usd_in, usd_out = self._prices(scope, model)
        return usd_in is not None and usd_out is not None

    def _of(self, scope: str | None, model: str | None) -> tuple[int, float | None]:
        """The requests and the priced dollars of the model asked, by default the run's
        own; every model's before one is chosen."""
        if model is None:
            scope, model = self._chosen
        totals = self.totals()
        rows = [
            row
            for row in totals["by_model"]
            if model is None or (row["model"] == model and (scope is None or row["scope"] == scope))
        ]
        requests = sum(int(row["requests"]) for row in rows)
        usd = [row["usd"] for row in rows if row["usd"] is not None]
        return requests, (sum(usd) if usd else None)

    def cap(self) -> float | None:
        return self._cap

    def budget(self) -> float | None:
        """The budget as the user typed it, or None when the run has none."""
        return self._budget

    def _budget_words(self) -> tuple[str, str]:
        """The budget as the user typed it, and a clause saying what of it is held back
        from the calls, and for what, empty when nothing is."""
        cap = self._cap or 0.0
        budget = self._budget if self._budget is not None else cap
        held = budget - cap
        held_for = self._tally.held_for or _HELD_FOR_RESCORE
        clause = f", and {small_money(held)} more is held for {held_for}" if held > 0 else ""
        return budget_text(budget), clause

    def set_cap(self, cap: float | None, *, held_for: str | None = None) -> str | None:
        """A new cap for the rest of the run. A stop for the tuning budget was measured
        against the old cap and is lifted; a provider's stop stays. ``held_for`` says what
        the budget past the cap is held for, by default the winner's re-score. Returns why
        the db did not take it, or None."""
        self._cap = cap
        with _TALLIES_LOCK:
            self._tally.held_for = held_for
            if self._tally.stop is not None and self._tally.stop[0] == TuningBudgetSpent.code:
                self._tally.stop = None
        if self._stored:
            failed = self._cache.write(
                "UPDATE tuning_runs SET cap_usd = ?, budget_usd = ?, "
                "stopped_why = CASE WHEN stopped_code = ? THEN NULL ELSE stopped_why END, "
                "stopped_code = CASE WHEN stopped_code = ? THEN NULL ELSE stopped_code END "
                "WHERE run = ?",
                (cap, self._budget, TuningBudgetSpent.code, TuningBudgetSpent.code, self._run),
            )
            if failed is not None:
                log.warning(
                    "the tuning budget's new cap was not saved: the answer cache %s", failed
                )
                return failed
        return None

    def raise_budget(self, budget: float) -> str | None:
        """A higher budget for the rest of the run, typed while it runs. The share held
        for the winner's re-score stays held, so the loop's cap rises by the difference;
        a stop for the tuning budget is lifted, a provider's stays. A raise the db does
        not take is undone, since a kernel reads the cap from the db: returns why."""
        held = (
            self._budget - self._cap if self._budget is not None and self._cap is not None else 0.0
        )
        before = self._budget, self._cap
        with _TALLIES_LOCK:
            stop = self._tally.stop
        self._budget = budget
        failed = self.set_cap(budget - held)
        if failed is not None:
            self._budget, self._cap = before
            with _TALLIES_LOCK:
                self._tally.stop = stop
        return failed

    def plan(
        self,
        *,
        cap: float | None,
        reserve: float,
        call_usd: float | None,
        pass_calls: int,
        in_factor: float,
    ) -> None:
        """The estimate's numbers, set once the probe has measured a call: the loop's
        cap, the room for the calls in flight, the first average, the calls one more
        experiment is weighed at, and the input factor every worst call is sized by.
        With a cap and nowhere to write them, raises, as `open` does. A settings search's
        mark keeps the chosen setting's own measured call as the first average."""
        if self._mark is not None and self._call_usd is not None:
            call_usd = self._call_usd
        self._cap, self._reserve, self._call_usd = cap, reserve, call_usd
        self._in_factor = in_factor
        self.set_pass_size(pass_calls)
        if not self._stored:
            return
        failed = self._cache.write(
            "UPDATE tuning_runs SET cap_usd = ?, reserve_usd = ?, call_usd = ?, in_factor = ? "
            "WHERE run = ?",
            (cap, reserve, call_usd, in_factor, self._run),
        )
        if failed is not None and cap is not None:
            raise TuningBudgetSpent(
                f"the tuning budget cannot be counted: the answer cache at {self._cache.path} "
                f"{failed}"
            )
        if failed is not None:
            log.warning("the tuning spend's estimate was not saved: the answer cache %s", failed)

    def set_pass_size(self, calls: int) -> None:
        """The calls one more experiment of the loop is weighed at in stop_reason()."""
        self._pass_calls = max(0, calls)

    def dearest_reply_usd(self, scope: str | None = None, model: str | None = None) -> float:
        """The dearest reply this process has counted for the model asked, by default
        the run's own, which the room for its calls in flight is sized by."""
        return self._state(scope, model).priciest

    def _marked(self, scope: str | None, model: str | None) -> tuple[int, float] | None:
        """The mark, where the model asked is the one a settings search chose."""
        if self._mark is None:
            return None
        if model is None:
            return self._mark
        chosen_scope, chosen_model = self._chosen
        if model != chosen_model or (None not in (scope, chosen_scope) and scope != chosen_scope):
            return None
        return self._mark

    def average_call_usd(self, scope: str | None = None, model: str | None = None) -> float | None:
        """The dollars of one call of the model asked, by default the run's own: its own
        calls' average once any is measured, else the run's estimate for the run's
        own model. Once a settings search chose the model, only its calls after the mark
        are averaged."""
        requests, usd = self._of(scope, model)
        if (mark := self._marked(scope, model)) is not None:
            requests -= mark[0]
            usd = usd - mark[1] if usd is not None else None
        if requests > 0 and usd is not None:
            return usd / requests
        own = model is None or model == self._chosen[1]
        return self._call_usd if own else None

    def counted(self, scope: str | None = None, model: str | None = None) -> tuple[int, float]:
        """The calls and dollars of the model asked that its average counts: every one,
        or once a settings search chose the model, those after the mark."""
        requests, usd = self._of(scope, model)
        if (mark := self._marked(scope, model)) is not None:
            return max(0, requests - mark[0]), max(0.0, (usd or 0.0) - mark[1])
        return requests, usd or 0.0

    def call_usd_of(
        self, tokens_in: float, tokens_out: float, *, scope: str | None, model: str | None
    ) -> float | None:
        """One call of ``model`` at these tokens, at its own row's list price."""
        return self._usd(tokens_in, tokens_out, scope=scope, model=model)

    def choose(
        self, scope: str, model: str, *, mark: bool = False, call_usd: float | None = None
    ) -> None:
        """The run's row priced at the chosen model's row, before any kernel attaches,
        so every later attach and every stop reads its price. Under a cap, a db that will
        not take it ends the run, as `open` does. A scope its provider's spend limit
        stopped is refused.

        ``mark`` when a settings search chose the model at one of several settings: its
        calls and dollars so far are marked, its average counts only the calls after them,
        and the dearest reply this process saw of it is forgotten, so the other settings'
        passes weigh nothing in the loop's admission or its stop. ``call_usd`` is the
        chosen setting's own measured call, the average until one is made."""
        with _TALLIES_LOCK:
            stopped = self._tally.scope_stops.get(scope)
        if stopped is not None:
            raise _stopped_error(stopped)
        if mark:
            requests, usd = self._of(scope, model)
            self._mark = (requests, usd or 0.0)
            self._call_usd = call_usd
            with _TALLIES_LOCK:
                self._tally.priciest.pop((scope, model), None)
        row = self._rows[scope, model]
        self._provider = row.provider
        self._in, self._out = row.usd_per_1m_in, row.usd_per_1m_out
        self._max_tokens = row.max_tokens or self._max_tokens
        self._in_factor = row.in_factor
        self._fast, self._write = row.fast_rate, row.usd_per_1m_cache_write
        self._chosen = (scope, model)
        if not self._stored:
            return
        failed = self._cache.write(
            "UPDATE tuning_runs SET provider = ?, model = ?, scope = ?, usd_per_1m_in = ?, "
            "usd_per_1m_out = ?, prices_read_on = ?, max_tokens = ?, in_factor = ?, "
            "fast_rate = ?, usd_per_1m_cache_write = ?"
            + (", mark_requests = ?, mark_usd = ?, call_usd = ?" if mark else "")
            + " WHERE run = ?",
            (
                row.provider,
                model,
                scope,
                row.usd_per_1m_in,
                row.usd_per_1m_out,
                row.prices_read_on,
                self._max_tokens,
                row.in_factor,
                row.fast_rate,
                row.usd_per_1m_cache_write,
                *((*self._mark, self._call_usd) if mark and self._mark is not None else ()),
                self._run,
            ),
        )
        if failed is not None and self._cap is not None:
            raise TuningBudgetSpent(
                f"the tuning budget cannot be counted: the answer cache at {self._cache.path} "
                f"{failed}"
            )
        if failed is not None:
            log.warning("the chosen model's price was not saved: the answer cache %s", failed)

    def mark(
        self,
        scope: str | None,
        model: str,
        *,
        call_usd: float | None,
        max_tokens: int | None = None,
        in_factor: float | None = None,
    ) -> None:
        """A settings search chose the setting of the model a run pinned: as
        `choose(mark=True)` on the run's own row, which already holds the model, with the
        chosen setting's cap and input factor."""
        requests, usd = self._of(scope, model)
        self._write_mark(
            (requests, usd or 0.0),
            model,
            call_usd=call_usd,
            max_tokens=max_tokens,
            in_factor=in_factor,
            what="the chosen setting's mark",
        )

    def switch_to(
        self,
        scope: str,
        model: str,
        *,
        own: tuple[int, float],
        call_usd: float | None,
        max_tokens: int | None = None,
        in_factor: float | None = None,
    ) -> None:
        """The loop goes on at one setting of ``model``, after a switch: the run's row is
        priced at that model's row where the model changes, and its mark becomes the
        model's calls and dollars so far less ``own``, that setting's own, so its average
        counts exactly that setting's calls, earlier ones included. The setting's cap and
        input factor are written with it, and the dearest reply this process saw of the
        model is forgotten. ``call_usd`` is its average until it has made a call."""
        if model != self._chosen[1] or (
            None not in (scope, self._chosen[0]) and scope != self._chosen[0]
        ):
            self.choose(scope, model)
        requests, usd = self._of(scope, model)
        self._write_mark(
            (max(0, requests - own[0]), max(0.0, (usd or 0.0) - own[1])),
            model,
            call_usd=call_usd,
            max_tokens=max_tokens,
            in_factor=in_factor,
            what="the switched setting's mark",
        )

    def _write_mark(
        self,
        mark: tuple[int, float],
        model: str,
        *,
        call_usd: float | None,
        max_tokens: int | None,
        in_factor: float | None,
        what: str,
    ) -> None:
        self._mark = mark
        self._call_usd = call_usd
        self._max_tokens = max_tokens or self._max_tokens
        self._in_factor = in_factor if in_factor is not None else self._in_factor
        with _TALLIES_LOCK:
            for key in [key for key in self._tally.priciest if key[1] == model]:
                del self._tally.priciest[key]
        if not self._stored:
            return
        failed = self._cache.write(
            "UPDATE tuning_runs SET mark_requests = ?, mark_usd = ?, call_usd = ?, "
            "max_tokens = ?, in_factor = ? WHERE run = ?",
            (*self._mark, call_usd, self._max_tokens, self._in_factor, self._run),
        )
        if failed is not None and self._cap is not None:
            raise TuningBudgetSpent(
                f"the tuning budget cannot be counted: the answer cache at {self._cache.path} "
                f"{failed}"
            )
        if failed is not None:
            log.warning("%s was not saved: the answer cache %s", what, failed)

    def measure(
        self, scope: str, model: str, *, in_factor: float, max_tokens: int | None = None
    ) -> None:
        """What a model's probe measured: the input factor its worst call is sized by,
        and the cap its calls are now sent at."""
        row = self._rows.get((scope, model))
        if row is None:
            return
        row = dataclasses.replace(row, in_factor=in_factor, max_tokens=max_tokens or row.max_tokens)
        self._rows[scope, model] = row
        if not self._stored:
            return
        failed = self._cache.write(
            "UPDATE tuning_prices SET in_factor = ?, max_tokens = ? "
            "WHERE run = ? AND scope = ? AND model = ?",
            (row.in_factor, row.max_tokens, self._run, scope, model),
        )
        if failed is not None:
            log.warning("a model's measured call was not saved: the answer cache %s", failed)

    def price_row(self, scope: str, model: str) -> PriceRow | None:
        return self._rows.get((scope, model))

    def admit(
        self,
        calls: int,
        pass_worst: float | None = None,
        *,
        after: int = 0,
        scope: str | None = None,
        model: str | None = None,
        each: float | None = None,
    ) -> None:
        """Pass admission: a pass of ``calls`` uncached calls to ``model`` is started
        only when what is left pays for it at that model's average, or at ``each`` a call
        where the caller measured the pass's own (a settings search's probe), beside room
        for its calls in flight, each up to ``pass_worst``, the pass's dearest call, and
        for the ``after`` calls that must follow it. So the budget never cuts a pass half
        way unless the average was wrong. A pass refused here raises PassTooBig and stops
        nothing: a smaller one may fit."""
        if calls <= 0:
            return
        if self._refuse is not None:
            raise TuningBudgetSpent(self._refuse)
        seen = self._state(scope, model)
        if seen.stop is not None and self._refused_by(seen.stop, scope, model):
            raise _stopped_error(seen.stop)
        if self._cap is None or self._is_free(scope, model):
            return
        spent = seen.spent
        if each is None:
            each = self.average_call_usd(scope, model) or 0.0
        standing = self._room(seen)
        room = self._room(seen, pass_worst)
        after = max(after, 0)
        if pass_fits(spent, room, calls + after, each, self._cap):
            return
        free = max(0.0, self._cap - spent - room)
        budget, held = self._budget_words()
        dear = ""
        if room > standing:
            dear = (
                f", with room for {seen.workers - 1} more in flight at up to "
                f"{small_money(pass_worst or 0.0)} each"
            )
        left = max(0.0, self._cap - spent - (0.0 if dear else room))
        more = f" and {after:,} more after it" if after else ""
        raise PassTooBig(
            f"the tuning budget of {budget} cannot pay for this pass: {calls:,} calls{more} at "
            f"about {small_money(each)} each{dear}; {small_money(left)} is left{held}",
            fits=max(0, int(free // each) - after) if each > 0 else 0,
        )

    def check(
        self,
        worst_call_usd: float | None = None,
        pass_worst: float | None = None,
        *,
        scope: str | None = None,
        model: str | None = None,
    ) -> None:
        """Before each call: raises when the run is stopped, by any process, or when
        this call at its worst would not fit under the cap beside the calls in flight,
        each up to ``pass_worst`` or the dearest reply of ``model`` seen. A capped call to
        a model with no price is never sent: nothing could count it."""
        if self._refuse is not None:
            raise TuningBudgetSpent(self._refuse)
        seen = self._state(scope, model)
        if seen.stop is not None and self._refused_by(seen.stop, scope, model):
            raise _stopped_error(seen.stop)
        if self._cap is None or self._is_free(scope, model):
            return
        if (
            model is not None
            and not self._is_priced(scope, model)
            and not self._is_free(scope, model)
        ):
            raise TuningBudgetSpent(
                f"{model} has no live price in this run, so the tuning budget cannot count it"
            )
        room = self._room(seen, max(pass_worst or 0.0, worst_call_usd or 0.0))
        if seen.spent + room + (worst_call_usd or 0.0) > self._cap:
            budget, held = self._budget_words()
            why = (
                f"the tuning budget of {budget} cannot pay for another call: "
                f"{small_money(seen.spent)} spent so far{held}"
            )
            self.stop(TuningBudgetSpent.code, why)
            raise _stopped_error(self.stopped() or (TuningBudgetSpent.code, why))

    def stop(self, code: str, why: str, *, scope: str | None = None) -> None:
        """Stops the run for every process. The first stop is the one kept. Given the
        ``scope`` it was met at before the run chooses its model, it stops that scope
        alone: the other candidates are still asked, and `choose` refuses that scope."""
        if scope is not None and not self._chosen[1]:
            with _TALLIES_LOCK:
                self._tally.scope_stops.setdefault(scope, (code, why))
            return
        with _TALLIES_LOCK:
            if self._tally.stop is None:
                self._tally.stop = (code, why)
        if not self._stored:
            return
        failed = self._cache.write(
            "UPDATE tuning_runs SET stopped_code = ?, stopped_why = ? "
            "WHERE run = ? AND stopped_code IS NULL",
            (code, why, self._run),
        )
        if failed is not None:
            log.warning("the tuning spend's stop was not saved: the answer cache %s", failed)

    def stopped(self) -> tuple[str, str] | None:
        """(code, why) of the run's stop, or None."""
        return self._state().stop

    def scope_stopped(self, scope: str) -> bool:
        """Whether a provider's spend limit stopped ``scope`` before the run chose."""
        with _TALLIES_LOCK:
            return scope in self._tally.scope_stops

    def stopped_code(self) -> str | None:
        """The code of the stop the run holds, never one stop_reason() would predict."""
        stop = self._state().stop
        return stop[0] if stop is not None else None

    def stop_reason(self) -> str | None:
        """Why the loop should stop for money: the stored stop, else the tuning budget
        when what is left cannot pay one more experiment of set_pass_size() calls at the
        average (which then stops the run), else None."""
        if self._refuse is not None:
            return TuningBudgetSpent.code
        seen = self._state()
        if seen.stop is not None:
            return seen.stop[0]
        if self._cap is None:
            return None
        each = self.average_call_usd() or 0.0
        if seen.spent + self._room(seen) + self._pass_calls * each <= self._cap:
            return None
        budget, held = self._budget_words()
        why = (
            f"the tuning budget of {budget} cannot pay for another experiment of about "
            f"{self._pass_calls:,} calls at about {small_money(each)} each: "
            f"{small_money(seen.spent)} spent so far{held}"
        )
        self.stop(TuningBudgetSpent.code, why)
        return (self.stopped() or (TuningBudgetSpent.code, why))[0]

    def close(self) -> None:
        """Ends the run: no later process attaches to it. Host only."""
        with _TALLIES_LOCK:
            self._tally.closed = True
        if not self._stored:
            return
        self.flush()
        failed = self._cache.write(
            "UPDATE tuning_runs SET closed_at = ? WHERE run = ? AND closed_at IS NULL",
            (time.time(), self._run),
        )
        if failed is not None:
            log.warning("the tuning spend's run was not closed: the answer cache %s", failed)

    def thinking_tokens(self, scope: str | None = None, model: str | None = None) -> int:
        """The completion tokens the model asked spent thinking, by every process; every
        model's with none asked."""
        query = "SELECT COALESCE(SUM(thinking_tokens), 0) FROM tuning_spend WHERE run = ?"
        params: list[Any] = [self._run]
        if model is not None:
            query += " AND model = ?"
            params.append(model)
        if scope is not None:
            query += " AND scope = ?"
            params.append(scope)
        with _TALLIES_LOCK:
            unsaved = sum(
                kept.thinking_tokens
                for (filed, named), kept in self._tally.unsaved.items()
                if (model is None or named == model) and (scope is None or filed == scope)
            )
        if not self._stored:
            return unsaved
        try:
            found = self._cache.read(query, params)
        except sqlite3.Error as exc:
            log.info("the thinking tokens could not be read (%s)", exc)
            return unsaved
        return int(found[0][0] or 0) + unsaved if found else unsaved


__all__ = ["SPEND_TABLES", "WRITE_RATE_UNKNOWN", "PriceRow", "SpendLedger"]
