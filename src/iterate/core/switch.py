"""The switch: the loop asks the best prompt so far, unchanged, at another (model, setting)
pair of the run's pool, and goes on at that pair when it wins.

The pool is the leaderboard's pairs in rank order, every one already through the money,
time and serving rules. A switch is tried at the top of an iteration, in place of a
session: after a session sets a new best prompt, at the first pool pair not yet asked
with it (the runner-up, or after a switch the pair the run came from); and after
min(2, patience - 1) experiments in a row with no gain, at the next pair down not yet
asked with the best prompt. The baseline is not a new best, and a switch that wins sets
none: its prompt is the same. A session the serving wall stamped over the budget whose
prompt out-scored the best is asked once, in place of the best prompt, at the first pair
whose estimate for it is under the budget.

Before any call a pair must fit what is left of the tuning budget (the switch's passes
and one session after it, each at its own pair's price), one session's time, the serving
budget at the best prompt's estimated tokens there, and the requests its key has left
today. A pair that fails one is marked asked for this prompt, with one line, and the
next is tried; when none is left, the iteration is a session.

A switch wins only when the prompt at the new pair scores higher on the holdout the best
was judged on, paired on the records both answered, then higher, alone, on a fresh chunk
of training rows neither pair was picked on (the next base-sized chunk of the sample's
order past the rows the session ranks and checks; each win moves the next switch to the
next chunk; with no rows left for one, the rows the session ranked and checked), and the
serving wall did not stamp it. An equal score on a pass goes to the cheaper to serve; at
an equal price, the run stays. A switch that loses the holdout makes no second pass.

What a run calls a provider with is the caller's (`Hooks`): this module decides when, the
checks, the bar and the record, and imports no SDK.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, Protocol

from iterate.core import call_settings, codegen, tuning
from iterate.core.evals import STAMP
from iterate.core.prompt_runtime import NO_REPLY
from iterate.core.prompting import Prompt
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult
from iterate.schemas.serving import money

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from iterate.core.call_settings import CallSettings

Trigger = Literal["new_best", "no_gain", "over_budget"]

# Measured free by evals/replay_switch.py on the Day 8 to 10 caches.
SAME_PAIR_SWITCHES = (4, 26)
SAME_PAIR_SOURCE = (
    "two draws of one pair on the holdout and the check chunk, in the recorded runs "
    "replayed free; forced-tool models at temperature 0 only"
)


def same_pair_rate() -> str:
    """The replay's same-pair switch rate, as a switch line prints it beside its scores."""
    won, of = SAME_PAIR_SWITCHES
    return f"{won} of {of} ({won / of:.0%})"


@dataclass(frozen=True)
class Pair:
    """One (model, setting) the loop may run at: its leaderboard name, the provider and
    model, the cache scope its spend is filed under, its settings, a call's own measured
    price (the average until it makes one), whether it has no API fees, and the name
    memory files its experiments under (the run's own when empty)."""

    name: str
    provider: str
    model: str
    scope: str
    settings: CallSettings | None
    call_usd: float | None = None
    free: bool = False
    memory_name: str = ""

    @property
    def label(self) -> str:
        """The setting in a few words: effort high, thinking off, its one setting."""
        return (
            call_settings.label(self.settings) if self.settings is not None else "its one setting"
        )

    def as_dict(self) -> dict[str, Any]:
        """What an experiment's ``changes["pair"]`` records of it."""
        return {
            "name": self.name,
            "provider": self.provider,
            "model": self.model,
            "settings": self.settings.as_dict() if self.settings is not None else None,
        }

    def against(self, other: Pair) -> str:
        """How a line names this pair beside ``other``: by its setting alone when both
        are one model, else by provider, model and setting."""
        if (self.provider, self.model) == (other.provider, other.model):
            return f"at {self.label}"
        return f"on {self.provider} {self.model} ({self.label})"


@dataclass(frozen=True)
class Chunks:
    """The training rows in the sample's order as a session reads train.csv, their
    answers, the base sample's end and the check rows', and the session's scorer
    (higher is better; ``sign`` turns it back into the metric). ``places``: where each row
    stands among the training rows."""

    rows: list[dict[str, Any]]
    truth: list[Any]
    base: int
    check: int
    score: Callable[[Sequence[Any], Sequence[Any]], float]
    sign: float = 1.0
    places: Sequence[int] = ()

    def fresh(self, k: int) -> tuple[int, int] | None:
        """The k-th chunk past the check rows, the base sample's size, or None when the
        training rows hold no whole one."""
        if self.base <= 0:
            return None
        lo = self.check + k * self.base
        hi = lo + self.base
        return (lo, hi) if hi <= len(self.rows) else None

    @cached_property
    def _own_texts(self) -> list[set[str]]:
        """Each row's text no other training row holds, as the session's quote warning
        reads it."""
        texts = [
            {str(v).strip() for v in row.values() if isinstance(v, str) and len(v.strip()) >= 12}
            for row in self.rows
        ]
        seen = Counter(v for cells in texts for v in cells)
        return [{v for v in cells if seen[v] == 1} for cells in texts]

    def unquoted(self, lo: int, hi: int, prompts: Sequence[Prompt]) -> list[int]:
        """The rows lo to hi that no prompt quotes word for word: the session's few-shot
        examples come from these rows, and a record a prompt holds with its answer says
        nothing of how a pair reads it."""
        text = "\n".join(f"{p.system}\n{p.user_template}" for p in prompts)
        return [
            i
            for i in range(lo, hi)
            if not any(
                v in text and re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text)
                for v in self._own_texts[i]
            )
        ]


class Hooks(Protocol):
    """What the switcher needs of the run: the passes at a pair, what they would cost
    and serve, the spend, and the lines."""

    def holdout(
        self, pair: Pair, prompt: Prompt, *, call_usd: float | None, experiment_id: str
    ) -> ExperimentResult:
        """The prompt over the holdout the best was judged on, at ``pair``, rendered as a
        session reads holdout.csv, admitted at ``call_usd`` a call, its prompt.json and
        answers kept (`PromptTarget.switch_pass`)."""
        ...

    def chunk(
        self,
        pair: Pair,
        prompt: Prompt,
        rows: Sequence[Mapping[str, Any]],
        *,
        call_usd: float | None,
    ) -> list[str]:
        """The prompt's answers on these training rows at ``pair``, NO_REPLY where none;
        an answer the cache holds costs no call (`PromptTarget.chunk_answers`)."""
        ...

    def uncached(self, pair: Pair, prompt: Prompt, rows: Sequence[Mapping[str, Any]] | None) -> int:
        """How many records a pass at ``pair`` would pay for: the holdout with None."""
        ...

    def spend(self, pair: Pair) -> tuple[int, float]:
        """The calls and priced dollars of ``pair``'s model so far, every setting's."""
        ...

    def left(self) -> float | None:
        """What is left of the tuning budget, None with no budget."""
        ...

    def session_usd(self, pair: Pair, call_usd: float | None) -> float | None:
        """One session at ``pair`` at ``call_usd`` a call, sized from the run's own row
        counts; None where it cannot be priced."""
        ...

    def pace(self, pair: Pair) -> tuple[float, int] | None:
        """``pair``'s measured seconds a record in a session, and the calls one
        experiment there makes; None where nothing was timed."""
        ...

    def serving_budget(self) -> float | None:
        """The serving budget standing now, None with none."""
        ...

    def pass_tokens(self, pair: Pair) -> tuple[float, float] | None:
        """The tokens in and out a record of the starting prompt's cached pass at
        ``pair``, read free; None with no pass."""
        ...

    def serving_usd(self, pair: Pair, tokens_in: float, tokens_out: float) -> float | None:
        """A month of serving at ``pair`` at these tokens a record, None unpriced."""
        ...

    def requests_left(self, pair: Pair) -> int | None:
        """The requests ``pair``'s key has left today, where its provider says."""
        ...

    def session_calls(self, pair: Pair) -> int | None:
        """The calls one experiment at ``pair`` makes, sized from the run's own row
        counts; None where it cannot be sized."""
        ...

    def moved(self, pair: Pair, *, own: tuple[int, float], call_usd: float | None) -> None:
        """The run goes on at ``pair``: the ledger's row marked at its own tally
        (`SpendLedger.switch_to`)."""
        ...

    def say(self, line: str) -> None: ...


@dataclass(frozen=True)
class Planned:
    """The switch the next iteration runs: the pair, the prompt asked there, why, and the
    experiment the prompt came from (None for the starting prompt)."""

    pair: Pair
    prompt: Prompt
    trigger: Trigger
    source: Experiment | None


@dataclass(frozen=True)
class Skipped:
    """A pair passed over before any call, and why."""

    iteration: int
    pair: str
    why: str


@dataclass
class Row:
    """One switch tried, for prompts.yaml and the end lines: where from and to, the
    prompt's iteration (0 for the starting prompt), the scores (the switch's first) on
    the holdout and on the training rows, which rows, the outcome, what it spent, and
    what the prompt serves for a month at the new pair."""

    iteration: int
    trigger: Trigger
    came_from: Pair
    to: Pair
    prompt_from: int
    holdout: tuple[float, float] | None = None
    chunk: tuple[float, float] | None = None
    rows: str = ""
    fresh: bool | None = None
    won: bool = False
    why: str = ""
    calls: int = 0
    usd: float = 0.0
    serving_usd: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "trigger": self.trigger,
            "from": self.came_from.as_dict(),
            "to": self.to.as_dict(),
            "prompt_from": self.prompt_from,
            "holdout": list(self.holdout) if self.holdout is not None else None,
            "chunk": list(self.chunk) if self.chunk is not None else None,
            "rows": self.rows,
            "fresh": self.fresh,
            "outcome": "switched" if self.won else "stayed",
            "why": self.why,
            "calls": self.calls,
            "usd": self.usd,
            "serving_usd": self.serving_usd,
            "same_pair_rate": same_pair_rate(),
        }


def prompt_of(experiment: Experiment | None) -> Prompt | None:
    """The prompt an experiment submitted, from its prompt.json; None with none."""
    if experiment is None or experiment.result is None:
        return None
    raw = experiment.result.artifacts.get(codegen.PROMPT_JSON)
    if not raw:
        return None
    try:
        record = json.loads(raw)
    except ValueError:
        return None
    return Prompt.from_dict(record) if isinstance(record, dict) else None


def served_tokens(experiment: Experiment | None) -> tuple[float, float] | None:
    """The tokens in and out a record an experiment's prompt served, from its
    prompt.json; None where it measured none."""
    if experiment is None or experiment.result is None:
        return None
    try:
        record = json.loads(experiment.result.artifacts.get(codegen.PROMPT_JSON) or "null")
    except ValueError:
        return None
    if not isinstance(record, dict) or not record.get("records_measured"):
        return None
    tokens_in, tokens_out = record.get("tokens_in_per_record"), record.get("tokens_out_per_record")
    if tokens_in is None or tokens_out is None:
        return None
    return float(tokens_in), float(tokens_out)


def make_switcher(
    pool: Sequence[Pair],
    *,
    at: Pair,
    hooks: Hooks,
    chunks: Chunks,
    starting_prompt: Prompt,
    patience: int,
    own: Mapping[str, tuple[int, float]] | None = None,
) -> Switcher | None:
    """The switcher for a run whose pool holds two pairs or more, ``at`` among them;
    None with one, and the loop is the one it was before switching."""
    names = [pair.name for pair in pool]
    if len(set(names)) < 2 or at.name not in names:
        return None
    return Switcher(
        pool,
        at=at,
        hooks=hooks,
        chunks=chunks,
        starting_prompt=starting_prompt,
        patience=patience,
        own=own,
    )


class Switcher:
    """The loop's switch between the pool's pairs: when to try one, the checks before
    any call, the two passes and the bar, each pair's own spend, and the rows the record
    lists. ``own`` is each pair's calls and dollars before the loop (its search passes),
    which its average counts."""

    def __init__(
        self,
        pool: Sequence[Pair],
        *,
        at: Pair,
        hooks: Hooks,
        chunks: Chunks,
        starting_prompt: Prompt,
        patience: int,
        own: Mapping[str, tuple[int, float]] | None = None,
    ) -> None:
        seen: set[str] = set()
        self.pool: list[Pair] = []
        for pair in pool:
            if pair.name not in seen:
                seen.add(pair.name)
                self.pool.append(pair)
        self._at = self._first = at
        self._hooks = hooks
        self._chunks = chunks
        self._starting = starting_prompt
        # After this many experiments in a row with no gain the next pair down is asked;
        # with patience 1 the run ends first, so never.
        self.after_no_gain = min(2, patience - 1)
        self._own: dict[str, tuple[int, float]] = {p.name: (0, 0.0) for p in self.pool}
        self._own.update(own or {})
        self._seen: dict[tuple[str, str], tuple[int, float]] = {}
        for pair in self.pool:
            self._seen.setdefault((pair.scope, pair.model), _spend(hooks, pair))
        self._asked: dict[Prompt, set[str]] = {starting_prompt: {at.name}}
        # The try that brought a new best prompt, until a switch asks it.
        self._fresh = ""
        self._dry = 0
        # A session the wall stamped over the serving budget whose prompt out-scored the
        # best: asked once, at the first pair whose estimate for it is under the budget.
        self._stamped: Experiment | None = None
        self._chunk = 0
        self._reached: str | None = None
        self.rows: list[Row] = []
        self.skipped: list[Skipped] = []

    @property
    def at(self) -> Pair:
        """The pair the best (prompt, pair) is at: where the next session runs."""
        return self._at

    def own(self, pair: Pair) -> tuple[int, float]:
        """The calls and dollars made at ``pair`` so far."""
        return self._own.get(pair.name, (0, 0.0))

    def call_usd(self, pair: Pair) -> float | None:
        """A call at ``pair``: its own calls' average once it made any, else its measured
        call; nothing for a pair with no API fees."""
        if pair.free:
            return 0.0
        calls, usd = self.own(pair)
        return usd / calls if calls > 0 else pair.call_usd

    def opening(self) -> str | None:
        """The line a session's opening cell prints after a switch moved the run: the
        model, its settings and how the loop reached them. None before any switch."""
        if self._reached is None:
            return None
        settings = (
            self._at.settings.describe(names_tool=False)
            if self._at.settings is not None
            else "as the provider sets them"
        )
        return (
            f"model: {self._at.provider} {self._at.model}; settings: {settings} ({self._reached})"
        )

    def follow(self, best: Experiment | None) -> None:
        """A typed line made another finished try the best, or none: the run goes on, and
        ends, at the pair that one is at."""
        pair = self._first
        if best is not None and isinstance(at := best.candidate.changes.get("pair"), dict):
            pair = next((p for p in self.pool if p.name == at.get("name")), pair)
        if pair.name == self._at.name:
            return
        self._at, self._reached = pair, None
        if best is not None and pair.name != self._first.name:
            self._reached = f"a typed line made iteration {best.iteration} the best again"
        self._hooks.moved(pair, own=self.own(pair), call_usd=self.call_usd(pair))

    # ─── the trigger ──────────────────────────────────────────────────────

    def next(self, best: Experiment | None, iteration: int) -> Planned | None:
        """The switch this iteration runs, or None for a session. Pairs that fail a check
        are marked asked for the prompt, each with its line."""
        source: Experiment | None = best
        # A line typed since can have thrown it out.
        if best is not None and best.id == self._fresh:
            trigger: Trigger = "new_best"
        elif self._stamped is not None:
            trigger, source = "over_budget", self._stamped
        elif self.after_no_gain > 0 and self._dry >= self.after_no_gain:
            trigger = "no_gain"
        else:
            return None
        prompt = self._starting if source is None else prompt_of(source)
        self._fresh, self._stamped = "", None
        if prompt is None:
            return None
        held = self._held(best)
        asked = self._asked.setdefault(prompt, {self._at.name})
        for pair in self.pool:
            if pair.name in asked:
                continue
            why = self._held_back(pair, prompt, held, source, under=trigger == "over_budget")
            if why is None:
                return Planned(pair, prompt, trigger, source)
            asked.add(pair.name)
            self.skipped.append(Skipped(iteration, pair.name, why))
            self._hooks.say(f"switch: {pair.name} not asked: {why}")
        if trigger == "over_budget":
            return self.next(best, iteration)
        self._dry = 0
        return None

    def after_session(
        self,
        experiment: Experiment | None,
        outcome: str,
        *,
        best: Experiment | None = None,
        baseline: ExperimentResult | None = None,
        paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None]
        | None = None,
    ) -> None:
        """A session (or a failed iteration) finished at the pair the run is at: its
        spend goes to that pair, a new best prompt asks the next switch, and a prompt the
        wall stamped over the serving budget that out-scored ``best`` (or the baseline)
        is asked once at a pair that may serve it under the budget."""
        self._attribute(self._at)
        prompt = prompt_of(experiment)
        if prompt is not None:
            self._asked.setdefault(prompt, set()).add(self._at.name)
        if outcome == "improved" and prompt is not None and experiment is not None:
            self._fresh = experiment.id
            self._dry = 0
            return
        self._dry += 1
        if (
            experiment is not None
            and prompt is not None
            and baseline is not None
            and "over_budget" in experiment.candidate.changes
            and _beats(experiment, best, baseline, paired)
        ):
            self._stamped = experiment

    def mark_session(self, experiment: Experiment) -> None:
        """Files the pair a session ran at on its record, which the wall prices it at."""
        experiment.candidate.changes["pair"] = self._at.as_dict()

    # ─── the checks before any call ───────────────────────────────────────

    def _held(self, best: Experiment | None) -> Prompt:
        """The prompt of the best (prompt, pair) a switch is judged against: the best's,
        or the starting prompt while nothing beat the baseline."""
        return prompt_of(best) or self._starting

    def _held_back(
        self,
        pair: Pair,
        prompt: Prompt,
        held: Prompt,
        source: Experiment | None,
        *,
        under: bool = False,
    ) -> str | None:
        """Why ``pair`` is not asked the prompt, from what is in hand, no call; None when
        it passes every check. ``held`` is the best's prompt, asked the training rows at
        the pair the run is at. ``under`` asks for an estimate under the serving budget,
        not only none over it."""
        lo, hi = self._span()
        rows = [self._chunks.rows[i] for i in self._chunks.unquoted(lo, hi, (prompt, held))]
        holdout = self._hooks.uncached(pair, prompt, None)
        chunk = self._hooks.uncached(pair, prompt, rows)
        theirs = self._hooks.uncached(self._at, held, rows)
        return (
            self._money(pair, holdout + chunk, theirs)
            or self._time(pair)
            or self._serving(pair, source, under=under)
            or self._requests(pair, holdout + chunk, theirs)
        )

    def _money(self, pair: Pair, mine: int, theirs: int) -> str | None:
        left = self._hooks.left()
        if left is None:
            return None
        each, incumbent = self.call_usd(pair), self.call_usd(self._at)
        if each is None:
            return f"{pair.model} has no live price, so the tuning budget cannot count its calls"
        switch = mine * each + theirs * (incumbent or 0.0)
        session = self._hooks.session_usd(pair, each) if not pair.free else 0.0
        if session is None:
            return None
        if switch + session <= left:
            return None
        return (
            f"what is left of the tuning budget, {tuning.small_money(left)}, does not carry "
            f"the switch ({mine + theirs:,} calls, about {tuning.small_money(switch)}) and one "
            f"session at it after (about {tuning.small_money(session)})"
        )

    def _time(self, pair: Pair) -> str | None:
        pace = self._hooks.pace(pair)
        if pace is None:
            return None
        each, calls = pace
        wall = codegen.PROMPT_SESSION_SECONDS
        if tuning.fits_session(each, calls, wall):
            return None
        took = tuning.minutes((each * calls, each * calls))
        return (
            f"at about {each:,.1f} s a record, one experiment of about {calls:,} calls takes "
            f"{took}, past the {wall / 60:.0f} minutes of a session"
        )

    def _serving(self, pair: Pair, source: Experiment | None, *, under: bool = False) -> str | None:
        """The prompt's month at ``pair``: the tokens it served at the pair the run is at,
        scaled by the two pairs' passes on the starting prompt."""
        budget = self._hooks.serving_budget()
        if budget is None:
            return None
        theirs = self._hooks.pass_tokens(self._at)
        mine = self._hooks.pass_tokens(pair)
        served = served_tokens(source) if source is not None else theirs
        usd: float | None = None
        if theirs is not None and mine is not None and served is not None and all(theirs):
            usd = self._hooks.serving_usd(
                pair, served[0] * mine[0] / theirs[0], served[1] * mine[1] / theirs[1]
            )
        if usd is None:
            return "its serving cost there cannot be estimated" if under else None
        if usd <= budget:
            return None
        return (
            f"the prompt would serve there for about ${usd:,.2f} a month (its tokens at "
            f"{self._at.name}, scaled by the two pairs' passes on the starting prompt), above "
            f"your --serving-budget of {money(budget)}"
        )

    def _requests(self, pair: Pair, mine: int, theirs: int) -> str | None:
        """The requests the keys have left today against the switch's calls: the pair's
        own and one experiment there after a win, and the incumbent's chunk calls, on one
        count where both pairs are one model."""
        same = (pair.scope, pair.model) == (self._at.scope, self._at.model)
        calls = mine + (self._hooks.session_calls(pair) or 0) + (theirs if same else 0)
        left = self._hooks.requests_left(pair)
        if left is not None and calls > left:
            return (
                f"{pair.provider} says its key has {left:,} requests left today, fewer than the "
                f"{calls:,} calls the switch and one experiment there after it make"
            )
        left = None if same or not theirs else self._hooks.requests_left(self._at)
        if left is not None and theirs > left:
            return (
                f"{self._at.provider} says the key of {self._at.name}, where the run is, has "
                f"{left:,} requests left today, fewer than the {theirs:,} calls the switch "
                "makes there"
            )
        return None

    # ─── the switch ───────────────────────────────────────────────────────

    def _span(self) -> tuple[int, int]:
        """The training rows the next switch's second pass reads: the next fresh chunk,
        else the rows the session ranked and checked."""
        return self._chunks.fresh(self._chunk) or (0, self._chunks.check)

    def attempt(
        self,
        planned: Planned,
        *,
        best: Experiment | None,
        baseline: ExperimentResult,
        iteration: int,
        target_name: str,
        paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None]
        | None = None,
        stamp: Callable[[Experiment], bool] | None = None,
    ) -> tuple[Experiment, bool]:
        """Runs the planned switch and returns its experiment and whether it won. The
        holdout first; only a switch that won it, and that ``stamp`` (the serving wall)
        left alone, is asked the training rows, against the best's prompt at the pair the
        run is at. A win moves the run to the new pair; either way the ledger is marked
        at the pair the run goes on at. Stopped by hand, the switch keeps its row and the
        ledger stays where it was."""
        pair, came_from = planned.pair, self._at
        against = best.result if best is not None and best.result is not None else baseline
        sign = (
            -1.0
            if baseline.metrics is not None and baseline.metrics.direction == "minimize"
            else 1.0
        )
        row = Row(iteration, planned.trigger, came_from, pair, _prompt_from(planned.source))
        spent: list[tuple[int, float]] = []
        try:
            try:
                result = self._hooks.holdout(
                    pair,
                    planned.prompt,
                    call_usd=self.call_usd(pair),
                    experiment_id=f"switch-{iteration:02d}",
                )
            except Exception as exc:
                result = ExperimentResult(
                    experiment_id=f"switch-{iteration:02d}", error=f"{type(exc).__name__}: {exc}"
                )
            finally:
                spent.append(self._attribute(pair))
            experiment = _switch_experiment(planned, came_from, result, iteration, target_name)

            def cheaper() -> bool:
                mine = served_tokens(experiment)
                theirs = (
                    served_tokens(best) if best is not None else self._hooks.pass_tokens(came_from)
                )
                if mine is None or theirs is None:
                    return False
                new = self._hooks.serving_usd(pair, *mine)
                old = self._hooks.serving_usd(came_from, *theirs)
                return new is not None and old is not None and new < old

            if not result.succeeded or result.metrics is None or against.metrics is None:
                row.why = f"its holdout pass failed: {(result.error or '').splitlines()[0][:80]}"
            else:
                new, bar = result.metrics.primary_value, against.metrics.primary_value
                if paired is not None and (both := paired(result, against)) is not None:
                    new, bar = both
                row.holdout = (new, bar)
                row.serving_usd = (
                    self._hooks.serving_usd(pair, *tokens)
                    if (tokens := served_tokens(experiment)) is not None
                    else None
                )
                stamped = stamp(experiment) if stamp is not None else False
                if stamped:
                    changes = experiment.candidate.changes
                    over = float(changes.get("over_budget") or 0.0)
                    row.why = (
                        f"it serves over the serving budget there (about ${over:,.0f} a month)"
                        if over
                        else f"it {changes.get(STAMP)}"
                    )
                elif not _wins(sign * new, sign * bar, cheaper):
                    row.why = "it did not beat the best on the holdout, so no second pass"
                else:
                    self._second_pass(
                        row, planned, came_from, self._held(best), spent, cheaper, tied=new == bar
                    )
        except KeyboardInterrupt:
            row.why = "stopped by hand"
            row.calls = sum(calls for calls, _ in spent)
            row.usd = sum(usd for _, usd in spent)
            self.rows.append(row)
            raise
        row.calls = sum(calls for calls, _ in spent)
        row.usd = sum(usd for _, usd in spent)
        experiment.candidate.changes["switch"] = row.as_dict()
        self._asked.setdefault(planned.prompt, {came_from.name}).add(pair.name)
        self._fresh = ""
        self._dry = 0
        if row.won:
            self._at = pair
            assert row.holdout is not None
            self._reached = (
                f"the loop switched to it at iteration {iteration}: {row.holdout[0]:.3f} on the "
                f"holdout against {row.holdout[1]:.3f} {came_from.against(pair)}"
                + ("; it serves for less here" if row.holdout[0] == row.holdout[1] else "")
            )
        self.rows.append(row)
        self._hooks.moved(self._at, own=self.own(self._at), call_usd=self.call_usd(self._at))
        return experiment, row.won

    def _second_pass(
        self,
        row: Row,
        planned: Planned,
        came_from: Pair,
        held: Prompt,
        spent: list[tuple[int, float]],
        cheaper: Callable[[], bool],
        *,
        tied: bool,
    ) -> None:
        """The training rows at both pairs: the prompt at the new pair against ``held``,
        the best's prompt, at the pair the run is at. A row either prompt quotes is left
        out. ``tied`` when the holdout was won on the price."""
        fresh = self._chunks.fresh(self._chunk) is not None
        lo, hi = self._span()
        kept = self._chunks.unquoted(lo, hi, (planned.prompt, held))
        quoted = (hi - lo) - len(kept)
        row.fresh = fresh
        row.rows = (
            f"training rows {lo:,} to {hi:,}, which neither pair was picked on"
            if fresh
            else f"the {hi:,} training rows the session ranked and checked, since no fresh "
            "chunk is left"
        ) + (f", less {quoted:,} a prompt quotes word for word" if quoted else "")
        rows = [self._chunks.rows[i] for i in kept]
        truth = [self._chunks.truth[i] for i in kept]
        answers: list[list[str]] = []
        try:
            for who, prompt in ((planned.pair, planned.prompt), (came_from, held)):
                try:
                    answers.append(
                        self._hooks.chunk(who, prompt, rows, call_usd=self.call_usd(who))
                    )
                finally:
                    spent.append(self._attribute(who))
        except Exception as exc:
            said = str(exc).splitlines()[0][:80] if str(exc) else type(exc).__name__
            row.why = f"its training pass failed: {said}"
            return
        common = [
            i for i in range(len(truth)) if answers[0][i] != NO_REPLY and answers[1][i] != NO_REPLY
        ]
        if not common:
            row.why = "no training record was answered at both pairs"
            return
        picked = [truth[i] for i in common]
        new = self._chunks.score(picked, [answers[0][i] for i in common])
        bar = self._chunks.score(picked, [answers[1][i] for i in common])
        row.chunk = (self._chunks.sign * new, self._chunks.sign * bar)
        where = where_read(row.rows)
        if not _wins(new, bar, cheaper):
            on_holdout = (
                "tied the best on the holdout and serves for less there,"
                if tied
                else "beat the best on the holdout"
            )
            row.why = f"it {on_holdout} but not on {where}"
            return
        row.won = True
        row.why = _won_words(tied, new == bar, where)
        if fresh:
            self._chunk += 1

    # ─── each pair's own spend ────────────────────────────────────────────

    def _attribute(self, pair: Pair) -> tuple[int, float]:
        """The calls and dollars ``pair``'s model made since last read, added to the pair:
        one pair is asked at a time."""
        key = (pair.scope, pair.model)
        now = _spend(self._hooks, pair)
        then = self._seen.get(key, now)
        self._seen[key] = now
        calls, usd = max(0, now[0] - then[0]), max(0.0, now[1] - then[1])
        had = self.own(pair)
        self._own[pair.name] = (had[0] + calls, had[1] + usd)
        return calls, usd


def _prompt_from(source: Experiment | None) -> int:
    """The iteration of the session that found the prompt, through any switch that carried
    it since; 0 for the starting prompt."""
    if source is None:
        return 0
    switch = source.candidate.changes.get("switch")
    if isinstance(switch, dict):
        return int(switch.get("prompt_from") or 0)
    return source.iteration


def _spend(hooks: Hooks, pair: Pair) -> tuple[int, float]:
    calls, usd = hooks.spend(pair)
    return int(calls), float(usd or 0.0)


def _beats(
    experiment: Experiment,
    best: Experiment | None,
    baseline: ExperimentResult,
    paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None] | None,
) -> bool:
    """Whether a session scored higher than the best so far, paired on the records both
    answered, as the loop weighs a session."""
    result = experiment.result
    against = best.result if best is not None and best.result is not None else baseline
    if result is None or result.metrics is None or against.metrics is None:
        return False
    new, bar = result.metrics.primary_value, against.metrics.primary_value
    if paired is not None and (both := paired(result, against)) is not None:
        new, bar = both
    if new != new or bar != bar:
        return False
    return new < bar if against.metrics.direction == "minimize" else new > bar


def where_read(rows: str) -> str:
    """Which training rows a switch's second pass read, from its row's words."""
    return rows.split(", ")[0]


def _won_words(holdout_tied: bool, chunk_tied: bool, where: str) -> str:
    """Why a switch won: each pass beaten, or tied where it serves for less."""
    if not (holdout_tied or chunk_tied):
        return f"it beat the best on the holdout and on {where}"
    if holdout_tied and chunk_tied:
        said = f"it tied the best on the holdout and on {where}"
    elif holdout_tied:
        said = f"it tied the best on the holdout and beat it on {where}"
    else:
        said = f"it beat the best on the holdout and tied it on {where}"
    return f"{said}, and serves for less there"


def _wins(new: float, bar: float, cheaper: Callable[[], bool]) -> bool:
    """A pass, higher is better: a higher score wins it, and an equal one only where the
    switch is cheaper to serve."""
    if new != new or bar != bar:
        return False
    if new != bar:
        return new > bar
    return cheaper()


def _switch_experiment(
    planned: Planned, came_from: Pair, result: ExperimentResult, iteration: int, target_name: str
) -> Experiment:
    """The switch as an experiment: the pair and the prompt asked, and the cells and code
    of the session the prompt came from, so the session after a win starts from them."""
    changes: dict[str, Any] = {"pair": planned.pair.as_dict(), "prompt": planned.prompt.as_dict()}
    if planned.source is not None:
        for kept in ("cells", "code"):
            if kept in planned.source.candidate.changes:
                changes[kept] = planned.source.candidate.changes[kept]
    found = _prompt_from(planned.source)
    whence = f"the prompt from iteration {found}" if found else "the starting prompt"
    why = {
        "new_best": "after a new best prompt",
        "no_gain": "after experiments in a row with no gain",
        "over_budget": "since it out-scored the best but serves over the serving budget there",
    }[planned.trigger]
    hypothesis = (
        f"{whence}, unchanged, asked at {planned.pair.name} in place of {came_from.name}, {why}"
    )
    candidate = Candidate(
        description=f"switch to {planned.pair.name}", changes=changes, rationale=hypothesis
    )
    experiment = Experiment(
        candidate=candidate,
        target=target_name,
        hypothesis=hypothesis,
        status="completed" if result.succeeded else "failed",
        iteration=iteration,
        result=result,
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
    )
    linked = result.model_copy(update={"experiment_id": experiment.id})
    return experiment.model_copy(update={"result": linked})


__all__ = [
    "SAME_PAIR_SOURCE",
    "SAME_PAIR_SWITCHES",
    "Chunks",
    "Hooks",
    "Pair",
    "Planned",
    "Row",
    "Skipped",
    "Switcher",
    "make_switcher",
    "prompt_of",
    "same_pair_rate",
    "served_tokens",
    "where_read",
]
