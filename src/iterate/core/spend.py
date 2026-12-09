"""One run's spend on the model under test: counted per billed reply in the answer-cache
db the host and its kernel share, and held under the run's cap.
"""

from __future__ import annotations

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
    pass_fits,
    per_call_usd,
    small_money,
)
from iterate.llm.claude_models import rules_for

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
    "stopped_code TEXT, stopped_why TEXT, max_tokens INTEGER, in_factor REAL)"
)
# Columns a db made before Day 8 lacks: added when a run opens on it, or a kernel attaches.
_ADDED_RUN_COLUMNS = (("max_tokens", "INTEGER"), ("in_factor", "REAL"))
# Claude families whose tokenizer makes more tokens of the same text, as Day 7 sized them.
_DENSER_TOKENIZER = ("claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5")
_DENSER_TOKENIZER_FACTOR = 1.3
_TUNING_SPEND_TABLE = (
    "CREATE TABLE IF NOT EXISTS tuning_spend ("
    "run TEXT NOT NULL, scope TEXT NOT NULL, model TEXT NOT NULL, "
    "requests INTEGER NOT NULL, prompt_tokens INTEGER NOT NULL, "
    "completion_tokens INTEGER NOT NULL, usd REAL, "
    "PRIMARY KEY (run, scope, model)) WITHOUT ROWID"
)
SPEND_TABLES = (_TUNING_RUNS_TABLE, _TUNING_SPEND_TABLE)
# One upsert per (scope, model) row, carrying the billed reply and any this process
# could not write before, so two processes adding at once lose nothing. A reply with no
# price adds tokens and no dollars.
_RECORD_SPEND = (
    "INSERT INTO tuning_spend "
    "(run, scope, model, requests, prompt_tokens, completion_tokens, usd) "
    "VALUES (?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(run, scope, model) DO UPDATE SET "
    "requests = requests + excluded.requests, "
    "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
    "completion_tokens = completion_tokens + excluded.completion_tokens, "
    "usd = CASE WHEN excluded.usd IS NULL THEN usd ELSE COALESCE(usd, 0) + excluded.usd END"
)
_RUN_STATE = (
    "SELECT stopped_code, stopped_why, cap_usd, budget_usd, "
    "(SELECT COALESCE(SUM(usd), 0) FROM tuning_spend WHERE run = ?) "
    "FROM tuning_runs WHERE run = ?"
)


@dataclass
class _Unsaved:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float | None = None


@dataclass
class _ProcessTally:
    """What this process knows of one run beyond the db. Shared by every ledger the
    process holds for the run, since the host builds one per pass."""

    unsaved: dict[tuple[str, str], _Unsaved] = field(default_factory=dict)
    priciest: float = 0.0
    workers: int = 0
    stop: tuple[str, str] | None = None
    # The last dollars read from the db, and what this process wrote since: the count
    # when a read fails.
    last_read: float = 0.0
    saved_since: float = 0.0
    warned: bool = False
    # The ledger this process opened where the db would not take its row, so uncapped:
    # every later attach here counts beside it instead of refusing.
    unstored: SpendLedger | None = None
    closed: bool = False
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
    if row.usd is not None:
        into.usd = (into.usd or 0.0) + row.usd


_TALLIES: dict[str, _ProcessTally] = {}
_TALLIES_LOCK = threading.Lock()


def _tally_for(run: str) -> _ProcessTally:
    with _TALLIES_LOCK:
        return _TALLIES.setdefault(run, _ProcessTally())


def _unmeasured_tokens_in(text_chars: float, tool: ToolSpec, provider: str, model: str) -> float:
    """A call's input tokens as Day 7 sized them, for a run no probe has measured: the
    denser tokenizers, and the tool prompt Anthropic adds to every call with a tool."""
    text = call_tokens_in(text_chars, tool) - TEMPLATE_TOKENS
    if model.startswith(_DENSER_TOKENIZER):
        text *= _DENSER_TOKENIZER_FACTOR
    tool_prompt = rules_for(model).tool_prompt_tokens if provider == "anthropic" else 0
    return text + TEMPLATE_TOKENS + tool_prompt


def _add_run_columns(cache: AnswerCache) -> str | None:
    """What the db could not do adding the columns a run row has since Day 8, or None."""
    try:
        have = {str(row[1]) for row in cache.read("PRAGMA table_info(tuning_runs)", ())}
    except sqlite3.Error as exc:
        return f"cannot be read ({exc})"
    for name, kind in _ADDED_RUN_COLUMNS:
        if name in have:
            continue
        failed = cache.write(f"ALTER TABLE tuning_runs ADD COLUMN {name} {kind}", ())
        # Another process may have added it since the read.
        if failed is not None and "duplicate column" not in failed:
            return failed
    return None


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
    ) -> SpendLedger:
        """The host's ledger for a run, written where its kernel will find it.
        ``budget_usd`` is the budget as the user typed it, which every message names;
        ``cap_usd`` is the loop's share of it. Opened before the probe, so the cap, the
        room and the average can come later from `plan`. With a cap and nowhere to
        count, raises: a run that cannot count cannot be capped."""
        failed = _add_run_columns(cache) if cache.opened else None
        if failed is None:
            failed = cache.write(
                "INSERT INTO tuning_runs (run, provider, model, usd_per_1m_in, "
                "usd_per_1m_out, prices_read_on, budget_usd, cap_usd, reserve_usd, call_usd, "
                "host_pid, opened_at, max_tokens, in_factor) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                "closed_at, provider, budget_usd, max_tokens, in_factor "
                "FROM tuning_runs WHERE run = ?",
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
        usd_in, usd_out, cap, reserve, call_usd, _, provider, budget, out_cap, factor = rows[0]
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
        )

    @property
    def run(self) -> str:
        return self._run

    @property
    def stored(self) -> bool:
        """Whether the run's row is in the db, where another process can find it."""
        return self._stored

    def _usd(
        self, prompt_tokens: float, completion_tokens: float, rate: float = 1.0
    ) -> float | None:
        if self._in is None or self._out is None:
            return None
        return per_call_usd(prompt_tokens, completion_tokens, self._in, self._out, rate)

    def worst_call_usd(
        self, text_chars: float, tool: ToolSpec, model: str, answer_cap: int
    ) -> float | None:
        """One call at its worst: ``text_chars`` of prompt and record sized as the
        estimate sizes a call, at the run's input factor, and the larger of
        ``answer_cap`` and the run's own cap out, so the host and its kernel size it
        alike. With no factor measured yet (the probe's own call, or a run Day 7 opened),
        sized as Day 7 sized it. None when the run has no price. ``model`` is the one
        asked."""
        tokens_in = (
            _unmeasured_tokens_in(text_chars, tool, self._provider, model)
            if self._in_factor is None
            else call_tokens_in(text_chars, tool, in_factor=self._in_factor)
        )
        return self._usd(tokens_in, max(answer_cap, self._max_tokens or 0))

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
    ) -> None:
        """One billed reply. A reply the db will not take is still counted, in this
        process, and written with the next write the db takes, since a cap that loses
        spend lets a run past it. A reply that says nothing of its tokens is billed all
        the same, so it is counted at ``worst_usd``."""
        usd = self._usd(prompt_tokens, completion_tokens, rate)
        if usd is not None and not (prompt_tokens or completion_tokens) and worst_usd is not None:
            usd = worst_usd * rate
        self._save({(scope, model): _Unsaved(1, prompt_tokens, completion_tokens, usd)}, usd)

    def flush(self) -> None:
        """Writes what this process could not write before, so other processes see it."""
        self._save({})

    def _save(self, fresh: dict[tuple[str, str], _Unsaved], dearest: float | None = None) -> None:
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
                        )
                        for (scope, model), row in batch.items()
                    ],
                )
            with _TALLIES_LOCK:
                tally = self._tally
                if dearest is not None and dearest > tally.priciest:
                    tally.priciest = dearest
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

    def _state(self) -> _Seen:
        """The stop, if any, the priced dollars so far and the room's measures, in one
        read under the run's lock."""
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
                return _Seen(stop or tally.stop, read + unsaved, tally.priciest, tally.workers)

    def spent(self) -> float:
        """The priced dollars the run has spent so far, by every process."""
        return self._state().spent

    def totals(self) -> dict[str, Any]:
        """Calls, tokens and dollars so far (dollars None when the run has no price),
        in all and by provider and model."""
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
        priced = self._in is not None and self._out is not None
        by_model: list[dict[str, Any]] = [
            {
                "scope": scope,
                "model": model,
                "requests": row.requests,
                "prompt_tokens": row.prompt_tokens,
                "completion_tokens": row.completion_tokens,
                "usd": (row.usd or 0.0) if priced else None,
            }
            for (scope, model), row in sorted(rows.items())
        ]
        return {
            "requests": sum(row["requests"] for row in by_model),
            "prompt_tokens": sum(row["prompt_tokens"] for row in by_model),
            "completion_tokens": sum(row["completion_tokens"] for row in by_model),
            "usd": sum(row["usd"] for row in by_model) if priced else None,
            "by_model": by_model,
        }

    def cap(self) -> float | None:
        return self._cap

    def budget(self) -> float | None:
        """The budget as the user typed it, or None when the run has none."""
        return self._budget

    def _budget_words(self) -> tuple[str, str]:
        """The budget as the user typed it, and a clause saying what of it is held back
        from the calls for the winner's re-score, empty when nothing is."""
        cap = self._cap or 0.0
        budget = self._budget if self._budget is not None else cap
        held = budget - cap
        clause = (
            f", and {small_money(held)} more is held for the winner's re-score" if held > 0 else ""
        )
        return budget_text(budget), clause

    def set_cap(self, cap: float | None) -> str | None:
        """A new cap for the rest of the run. A stop for the tuning budget was measured
        against the old cap and is lifted; a provider's stop stays. Returns why the db
        did not take it, or None."""
        self._cap = cap
        with _TALLIES_LOCK:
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
        With a cap and nowhere to write them, raises, as `open` does."""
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

    def dearest_reply_usd(self) -> float:
        """The dearest reply this process has counted for the run, which the room for
        the calls in flight is sized by."""
        return self._state().priciest

    def average_call_usd(self) -> float | None:
        """The dollars of one call: measured once any is, else the run's estimate."""
        totals = self.totals()
        if totals["requests"] and totals["usd"] is not None:
            return float(totals["usd"]) / int(totals["requests"])
        return self._call_usd

    def admit(self, calls: int, pass_worst: float | None = None, *, after: int = 0) -> None:
        """Pass admission: a pass of ``calls`` uncached calls is started only when what
        is left pays for it at the run's average, beside room for the calls in flight,
        each up to ``pass_worst``, the pass's dearest call, and for the ``after`` calls
        that must follow it. So the budget never cuts a pass half way unless the average
        was wrong. A pass refused here raises PassTooBig and stops nothing: a smaller one
        may fit."""
        if calls <= 0:
            return
        if self._refuse is not None:
            raise TuningBudgetSpent(self._refuse)
        seen = self._state()
        if seen.stop is not None:
            raise _stopped_error(seen.stop)
        if self._cap is None:
            return
        spent = seen.spent
        each = self.average_call_usd() or 0.0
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

    def check(self, worst_call_usd: float | None = None, pass_worst: float | None = None) -> None:
        """Before each call: raises when the run is stopped, by any process, or when
        this call at its worst would not fit under the cap beside the calls in flight,
        each up to ``pass_worst`` or the dearest reply seen."""
        if self._refuse is not None:
            raise TuningBudgetSpent(self._refuse)
        seen = self._state()
        if seen.stop is not None:
            raise _stopped_error(seen.stop)
        if self._cap is None:
            return
        room = self._room(seen, max(pass_worst or 0.0, worst_call_usd or 0.0))
        if seen.spent + room + (worst_call_usd or 0.0) > self._cap:
            budget, held = self._budget_words()
            why = (
                f"the tuning budget of {budget} cannot pay for another call: "
                f"{small_money(seen.spent)} spent so far{held}"
            )
            self.stop(TuningBudgetSpent.code, why)
            raise _stopped_error(self.stopped() or (TuningBudgetSpent.code, why))

    def stop(self, code: str, why: str) -> None:
        """Stops the run for every process. The first stop is the one kept."""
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


__all__ = ["SPEND_TABLES", "SpendLedger"]
