"""The settings search: the setting the chosen model is tuned at.

For the top 2 models of the model screen (or the one model a run pins, or the one left
after the probes) every setting the model takes is asked the starting prompt on the
same base sample: each thinking level up to high, then xhigh and max one at a time while
the level below leads that model (`call_settings.settings_list`). Every (model, setting)
pair is one entrant of one screen (`screen.run`), so pairs are compared on the records
every one answered, the top 2 are checked on the next chunk, the higher score over both
chunks wins and an equal score goes to the cheaper to serve. A setting the model screen
answered already is read from the answer cache, with no call: the one each model starts
at, and the thinking setting the screen asked beside it (`Screened`), which keeps the
screen's probe and price, or why the screen left it out. Where every setting but the
ones the models start at is left out, the search says so in one line and the model
screen's choice, or with no screen the setting the model starts at, stands
(`Found.stands`).

A setting not asked yet is probed first, one call on the base sample's first record,
which its pass then finds in the cache. A probe the cap cut is asked once more with four
times the room; cut again, that setting is left out. A setting is asked only when, were
it chosen, what is left of the tuning budget carries its baseline and first experiment
at its own probed price, and its seconds a record fit one experiment in a session; the
dearest are left out first. Its pass is admitted at its own probe's price. Its serving
price is read from that pass, at the tokens in and out it averaged a record, never from
the probe's one record, and a setting over the serving budget there is left out before
the check. The search never refuses a run: the starting settings are always in, and one
whose first pass serves over the serving budget ranks behind every setting under it.

What a run calls a provider with is the caller's (`Hooks`): this module decides the
order, the rules and the outcome, and imports no SDK.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from iterate.core import call_settings, screen, tuning
from iterate.core.prompt_runtime import NO_REPLY
from iterate.core.scoring import split_name

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from iterate.core.call_settings import AskedSettings, CallSettings, ModelRules
    from iterate.core.prompting import Prompt


@dataclass(frozen=True)
class Spread:
    """How far one setting's score moved from itself between two recorded runs that
    asked it, at most, on the base sample and over both chunks, and on how many pairs of
    runs each was measured, in which metric on which data."""

    on_100: float
    pairs_100: int
    on_200: float | None
    pairs_200: int
    metric: str = "f1"
    data: str = "tweet_irony"


# Measured free by evals/replay_settings.py on the Day 8 and Day 9 caches.
SAME_SETTING_SPREAD: dict[str, Spread] = {
    "anthropic": Spread(0.039, 4, 0.002, 1),
    "openai": Spread(0.045, 17, 0.038, 6),
    "ollama": Spread(0.0, 1, 0.0, 1),
}
SPREAD_SOURCE = "recorded runs that asked one setting twice, replayed free"


@dataclass(frozen=True)
class Screened:
    """A setting the model screen asked a model beside the one it starts at: the
    settings it answered at, its probe, its own price a call, its seconds a record,
    whether the screen asked it the check rows too, its serving price, whether its room
    was raised, and why the screen left it out, None while it is in."""

    settings: CallSettings
    probe: Any = None
    call_usd: float | None = None
    seconds: float | None = None
    checked: bool = False
    serving_usd: float | None = None
    serving_on: str = ""
    raised: bool = False
    left_out: str | None = None


@dataclass(frozen=True)
class Model:
    """One model the search asks: its name as the screen named it, its provider, the
    cache scope its spend is filed under, its rules, the setting it starts at, what the
    flags pinned, the room a model that thinks first gets, whether the tuning budget
    never pays for it, whether the model screen answered its starting setting, what a
    call at its starting setting cost before the search, and the other settings the
    model screen asked it."""

    name: str
    provider: str
    scope: str
    rules: ModelRules
    starting: CallSettings
    asked: AskedSettings
    think_cap: int
    free: bool = False
    from_screen: bool = False
    call_usd: float | None = None
    screened: tuple[Screened, ...] = ()


@dataclass
class Setting:
    """One (model, setting) pair, and what asking it found: its probe, its own price a
    call (its probe's, then its passes'), its seconds a record, its passes' spend, its
    serving price a month (its first pass's), whether its cap was raised after a cut
    probe, what its probes spent, whether its first pass came back, and, for a setting
    the pool keeps, why that pass serves over the serving budget: it then ranks behind
    every setting under it."""

    model: Model
    settings: CallSettings
    starting: bool = False
    above_high: bool = False
    probe: Any = None
    call_usd: float | None = None
    seconds: float | None = None
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float | None = None
    serving_usd: float | None = None
    serving_on: str = ""
    raised: bool = False
    probe_calls: int = 0
    probe_tokens_in: int = 0
    probe_tokens_out: int = 0
    probe_usd: float | None = None
    first_pass_in: bool = False
    over: str | None = None
    # Asked by the model screen beside the starting setting, and there the check rows too.
    screened: bool = False
    checked: bool = False

    @property
    def label(self) -> str:
        return call_settings.label(self.settings)

    @property
    def name(self) -> str:
        return f"{self.model.name} ({self.label})"

    @property
    def from_screen(self) -> bool:
        return (self.starting and self.model.from_screen) or self.screened

    @property
    def kept(self) -> bool:
        """Always in the pool: the setting the model starts at, or one the model screen
        answered."""
        return self.starting or self.screened


@dataclass(frozen=True)
class Probed:
    """One probe of a setting: the settings it answered at (a 400 it settled can change
    them), its answer's tokens out and its input factor for the estimate, the call's
    tokens where the reply said, what it cost a call, how long it took, and why it was
    no good, None when it answered. ``cut`` when the answer took the whole cap.
    ``probe`` is the caller's own record of it."""

    settings: CallSettings
    answer: float
    in_factor: float
    seconds: float
    calls: int
    call_usd: float | None = None
    tokens: tuple[int, int] | None = None
    why: str | None = None
    cut: bool = False
    probe: Any = None
    usd: float | None = None


class Hooks(Protocol):
    """What the search needs of the run: a probe, an ask, the money rule, the serving
    wall, a model's spend so far, the share and seconds a setting is reckoned at before
    its probe, and a line printed."""

    def probe(self, setting: Setting) -> Probed: ...

    def asker(self, setting: Setting) -> Callable[..., list[str]]: ...

    def carried(self, setting: Setting, probed: Probed) -> str | None: ...

    def too_slow(self, setting: Setting, seconds_a_call: float, *, alone: bool) -> str | None: ...

    def serving(
        self, setting: Setting, tokens_in: float, tokens_out: float
    ) -> tuple[float | None, str, str | None]: ...

    def spend(self, setting: Setting) -> tuple[int, int, int, float | None]: ...

    def share(self, setting: Setting) -> tuning.ScreenShare: ...

    def guess_seconds(self, setting: Setting) -> tuning.SettingTime: ...

    def say(self, line: str) -> None: ...


@dataclass
class Found:
    """What the search found: every setting in the pool, ranked as the screen ranked
    them, then the ones left out; why each was left out; the chosen; the screen's own
    outcome over the pairs; the models searched. ``stands`` when every setting but the
    ones the models start at was left out: the search chose nothing, and the model
    screen's choice, or the setting the model starts at, stands."""

    settings: list[Setting]
    outcome: screen.Outcome
    chosen: Setting
    searched: tuple[str, ...]
    left_out: dict[str, str] = field(default_factory=dict)
    stands: bool = False

    @property
    def ranked(self) -> list[Setting]:
        return [s for s in self.settings if s.name not in self.left_out]

    @property
    def by_name(self) -> dict[str, Setting]:
        return {s.name: s for s in self.settings}

    def standing(self, setting: Setting) -> screen.Standing | None:
        return next((s for s in self.outcome.standings if s.name == setting.name), None)


def asks(models: Sequence[Model]) -> list[tuple[Model, list[CallSettings], list[CallSettings]]]:
    """Each model with the settings the search would ask it: up to high, and above."""
    return [
        (m, *call_settings.settings_list(m.starting, m.rules, m.asked, think_cap=m.think_cap))
        for m in models
    ]


def searchable(models: Sequence[Model]) -> bool:
    """Whether any model takes a setting other than the one it starts at."""
    return any(len(low) > 1 or high for _, low, high in asks(models))


class Ask:
    """A setting's ask in a pool: probed and held to the money and time rules on its
    first call, or before it by `prepare`, then asked through the run's own ask at its own
    price, and priced and held to the serving budget once its first pass is in. The model
    screen asks a model's thinking setting through one too, so it is held to the same
    rules as the search's settings."""

    def __init__(self, setting: Setting, hooks: Hooks, left_out: dict[str, str]) -> None:
        self.setting = setting
        self.hooks = hooks
        self.left_out = left_out
        self.inner: Callable[..., list[str]] | None = None
        self.passes = 0

    def prepare(self) -> str | None:
        """The probe and the rules held at it, before any pass: why the setting is left
        out, or None, and its ask is then ready."""
        if self.inner is None:
            try:
                self._prepare()
            except screen.LeftOutError as exc:
                return str(exc)
        return None

    def _leave_out(self, why: str) -> screen.LeftOutError:
        self.left_out[self.setting.name] = why
        return screen.LeftOutError(why)

    def _probe(self) -> Probed:
        setting, hooks = self.setting, self.hooks
        before = hooks.spend(setting)
        probed = hooks.probe(setting)
        now = hooks.spend(setting)
        setting.probe_calls += now[0] - before[0]
        setting.probe_tokens_in += now[1] - before[1]
        setting.probe_tokens_out += now[2] - before[2]
        if now[3] is not None:
            setting.probe_usd = (setting.probe_usd or 0.0) + now[3] - float(before[3] or 0.0)
        return probed

    def _prepare(self) -> None:
        setting, hooks = self.setting, self.hooks
        if setting.kept:
            self.inner = hooks.asker(setting)
            return
        probed = self._probe()
        if probed.cut and probed.why is None:
            room = call_settings.raised(setting.settings, setting.model.rules, setting.model.asked)
            if room is None:
                raise self._leave_out(
                    f"it wrote all {setting.settings.max_tokens:,} tokens it is allowed on the "
                    "probe's record"
                    + (
                        ", the room --target-max-tokens pins"
                        if setting.model.asked.max_tokens is not None
                        else ", all the model writes"
                    )
                )
            hooks.say(
                f"probe of {setting.name}: it wrote all {setting.settings.max_tokens:,} tokens "
                f"it is allowed, so it is asked once more with room for {room.max_tokens:,}"
            )
            first = setting.settings.max_tokens
            setting.settings, setting.raised = room, True
            probed = self._probe()
            if probed.cut and probed.why is None:
                raise self._leave_out(
                    f"it thinks past the room iterate gives: its probe was cut at {first:,} "
                    f"tokens and again at {room.max_tokens:,}"
                )
        if probed.why is not None:
            raise self._leave_out(probed.why)
        setting.settings, setting.probe, setting.call_usd = (
            probed.settings,
            probed.probe,
            probed.call_usd,
        )
        if probed.calls and probed.seconds > 0:
            slow = hooks.too_slow(setting, probed.seconds / probed.calls, alone=True)
            if slow is not None:
                raise self._leave_out(slow)
        if (why := hooks.carried(setting, probed)) is not None:
            raise self._leave_out(why)
        self.inner = hooks.asker(setting)

    def __call__(
        self,
        prompt: Prompt,
        rows: Sequence[Mapping[str, Any]],
        *,
        stats: Any = None,
        strict: bool = True,
        cached_only: bool = False,
        after: int = 0,
    ) -> list[str]:
        setting, hooks = self.setting, self.hooks
        if self.inner is None:
            if cached_only and not setting.from_screen:
                return [NO_REPLY] * len(rows)
            self._prepare()
        assert self.inner is not None
        first = self.passes == 0 and (cached_only or not setting.from_screen)
        if cached_only:
            got = self.inner(prompt, rows, stats=stats, cached_only=True)
        else:
            before = hooks.spend(setting)
            began = time.monotonic()
            # A pass the money or a provider stops part way was billed for what it sent.
            try:
                got = self.inner(
                    prompt,
                    rows,
                    stats=stats,
                    strict=strict,
                    after=after,
                    call_usd=setting.call_usd,
                )
            finally:
                took = time.monotonic() - began
                now = hooks.spend(setting)
                calls = now[0] - before[0]
                setting.calls += calls
                setting.tokens_in += now[1] - before[1]
                setting.tokens_out += now[2] - before[2]
                if now[3] is not None:
                    setting.usd = (setting.usd or 0.0) + now[3] - float(before[3] or 0.0)
                    if setting.calls:
                        setting.call_usd = setting.usd / setting.calls
            if first and calls:
                setting.seconds = took / calls
                if not setting.kept:
                    slow = hooks.too_slow(setting, took / calls, alone=False)
                    if slow is not None:
                        raise self._leave_out(slow)
        self.passes += 1
        setting.first_pass_in = True
        if first and stats is not None and stats.served_records:
            usd, on, over = hooks.serving(
                setting,
                stats.served_prompt_tokens / stats.served_records,
                stats.served_completion_tokens / stats.served_records,
            )
            setting.serving_usd, setting.serving_on = usd, on
            if over is not None:
                if not setting.kept:
                    raise self._leave_out(over)
                setting.over = over
        return got


class _EveryOtherLeftOutError(Exception):
    """Every setting but the ones the models start at is left out once the first passes
    are in: the search stops before its check."""


def search(
    models: Sequence[Model],
    hooks: Hooks,
    *,
    prompt: Prompt,
    rows: Sequence[Mapping[str, Any]],
    truth: Sequence[Any],
    base: int,
    check: int,
    score: Callable[[Sequence[Any], Sequence[Any]], float],
    sign: float = 1.0,
    budget: float | None = None,
    spent: float = 0.0,
    retried: float = 1.0,
    on_pass: Callable[[Setting, screen.Standing, str], None] | None = None,
) -> Found | None:
    """Search the settings of ``models``, in the screen's order. The starting settings
    go in first, and the ones the model screen answered beside them; every other setting
    up to high is held to the money rule at the size its level is reckoned at, dearest
    left out first, then probed, held to the money and time rules again at its probed
    size, asked, and held to the serving budget at what its first pass averaged a record
    (a starting setting over it is kept, ranked behind every setting under it);
    above high, one level at a time while the level below leads its model, each held to
    the money rule at its level's size before its probe. A setting the model screen left
    out stays out with its reason, never probed again. ``budget`` and ``spent`` are the
    tuning budget and what the run has spent before the search; ``retried`` the high
    end's allowance for answers asked again. Where every other setting is left out, before
    its probe, at it or in its pass, one line says so and the outcome ``stands``, with no
    check asked. None, with a line, where no model takes another setting.
    KeyboardInterrupt is not caught."""
    left_out: dict[str, str] = {}
    # Left out by the model screen: named, and never said again.
    carried: set[str] = set()
    pool: list[Setting] = []
    climbs: dict[str, list[CallSettings]] = {}
    for model, low, high in asks(models):
        pool.append(Setting(model, low[0], starting=True, call_usd=model.call_usd))
        screened = {call_settings.shape(s.settings): s for s in model.screened}
        for found in low[1:]:
            seen = screened.pop(call_settings.shape(found), None)
            if seen is None:
                pool.append(Setting(model, found))
                continue
            setting = _from_screen(model, seen)
            pool.append(setting)
            if seen.left_out is not None:
                left_out[setting.name] = seen.left_out
                carried.add(setting.name)
        climbs[model.name] = list(high)
    shares = {s.name: hooks.share(s) for s in pool if s.name not in carried}
    if budget is not None:
        _, out = tuning.fit_screen(list(shares.values()), budget, spent)
        for share in out:
            left_out[share.name] = (
                f"needs about {tuning.small_money(share.alone)} for its probe, its pass, its "
                "baseline and its first experiment, and beside the other settings what is "
                f"left of your --tuning-budget of {tuning.budget_text(budget)} cannot carry it"
            )
    kept = [s for s in pool if s.name not in left_out]
    named = sorted({s.model.name for s in pool}, key=[m.name for m in models].index)
    # The level each model climbs from: its highest level up to high that thinks first.
    tops: dict[str, Setting | None] = {}
    for model in models:
        thinking = [s for s in pool if s.model is model and s.settings.thinking == "adaptive"]
        tops[model.name] = thinking[-1] if thinking and climbs[model.name] else None
    climbing = [m for m in models if (top := tops[m.name]) is not None and top in kept]

    def stands(outcome: screen.Outcome | None = None) -> Found:
        hooks.say(stands_line(models))
        return Found(
            settings=list(pool),
            outcome=outcome or screen.Outcome([], base, check, 0, asked=False),
            chosen=next(s for s in pool if s.starting),
            searched=tuple(named),
            left_out=left_out,
            stands=True,
        )

    if all(s.starting for s in kept) and not climbing:
        if not left_out:
            hooks.say(f"settings search: off. {_names(named)} takes no setting but its first")
            return None
        for s in pool:
            if s.name in left_out and s.name not in carried:
                hooks.say(f"settings search: {s.name} left out: {left_out[s.name]}")
        return stands()
    kept_shares = [shares[s.name] for s in kept]
    usd, seconds = tuning.search_span(kept_shares, [hooks.guess_seconds(s) for s in kept], retried)
    above = [Setting(m, found, above_high=True) for m in climbing for found in climbs[m.name]]
    if above:
        # The levels above high are asked only while the one below leads: the most counts
        # every one of them.
        (_, most), (_, longest) = tuning.search_span(
            kept_shares + [hooks.share(s) for s in above],
            [hooks.guess_seconds(s) for s in [*kept, *above]],
            retried,
        )
        usd, seconds = (usd[0], most), (seconds[0], longest)
    more = check - base
    line = (
        f"settings search: {len(kept)} setting{'' if len(kept) == 1 else 's'} of "
        f"{_names(named)} on the same {base:,} records"
        + (f", the top 2 on {more:,} more" if more > 0 and len(kept) > 1 else "")
    )
    costs = (
        [
            f"about {tuning.small_money(usd[0])}"
            + (f" to {tuning.small_money(usd[1])}" if usd[1] > usd[0] else "")
        ]
        if any(not s.model.free for s in kept)
        else []
    )
    if seconds[1] > 0:
        costs.append(tuning.minutes(seconds))
    hooks.say(line + (": " + " and ".join(costs) if costs else ""))
    for s in pool:
        if s.name in left_out and s.name not in carried:
            hooks.say(f"settings search: {s.name} left out: {left_out[s.name]}")
    by_name = {s.name: s for s in pool}

    def entrant(setting: Setting) -> screen.Entrant:
        return screen.Entrant(
            setting.name,
            setting.model.scope,
            Ask(setting, hooks, left_out),
            serving_usd=setting.serving_usd,
            free=setting.model.free,
            cached=setting.from_screen,
            group=setting.model.name,
        )

    def grow(lead: Callable[[Sequence[str]], str | None]) -> list[screen.Entrant]:
        added: list[screen.Entrant] = []
        for model in models:
            below = tops.get(model.name)
            if below is None or below.name in left_out or not climbs[model.name]:
                continue
            mine = [s.name for s in pool if s.model is model and s.name not in left_out]
            if lead(mine) != below.name:
                tops[model.name] = None
                continue
            above = Setting(model, climbs[model.name].pop(0), above_high=True)
            pool.append(above)
            by_name[above.name] = above
            if budget is not None and not model.free:
                share = hooks.share(above)
                paid = sum((s.usd or 0.0) + (s.probe_usd or 0.0) for s in pool)
                if spent + paid + share.alone > budget:
                    left_out[above.name] = (
                        f"needs about {tuning.small_money(share.alone)} for its probe, its "
                        "pass, its baseline and its first experiment, and what is left of your "
                        f"--tuning-budget of {tuning.budget_text(budget)} cannot carry it"
                    )
                    tops[model.name] = None
                    hooks.say(
                        f"settings search: {below.name} leads its model, but {above.label} is "
                        f"left out: {left_out[above.name]}"
                    )
                    continue
            tops[model.name] = above
            hooks.say(f"settings search: {below.name} leads its model, so {above.label} is tried")
            added.append(entrant(above))
        if not added and all(s.starting or s.name in left_out for s in pool):
            raise _EveryOtherLeftOutError
        return added

    def said(standing: screen.Standing, chunk: str) -> None:
        if standing.left_out is not None:
            left_out.setdefault(standing.name, str(standing.left_out))
        if on_pass is not None and standing.name in by_name:
            on_pass(by_name[standing.name], standing, chunk)

    def priced(name: str) -> float | None:
        found = by_name.get(name)
        return found.serving_usd if found is not None else None

    def behind(name: str) -> bool:
        found = by_name.get(name)
        return found is not None and found.over is not None

    try:
        outcome = screen.run(
            [entrant(s) for s in pool if s.name not in left_out],
            prompt,
            rows,
            truth,
            base=base,
            check=check,
            score=score,
            sign=sign,
            on_pass=said,
            grow=grow,
            priced=priced,
            behind=behind,
        )
    except _EveryOtherLeftOutError:
        return stands()
    for standing in outcome.left_out:
        left_out.setdefault(standing.name, str(standing.left_out))
    if all(s.starting or s.name in left_out for s in pool):
        return stands(outcome)
    ranked = [by_name[s.name] for s in outcome.ranked]
    order = ranked + [s for s in pool if s.name not in {r.name for r in ranked}]
    starting = next(s for s in pool if s.starting)
    return Found(
        settings=order,
        outcome=outcome,
        chosen=ranked[0] if ranked else starting,
        searched=tuple(named),
        left_out=left_out,
    )


def _from_screen(model: Model, seen: Screened) -> Setting:
    """A setting the model screen asked, as the search holds it: its first pass in the
    cache, its probe and its price kept."""
    return Setting(
        model,
        seen.settings,
        probe=seen.probe,
        call_usd=seen.call_usd,
        seconds=seen.seconds,
        serving_usd=seen.serving_usd,
        serving_on=seen.serving_on,
        raised=seen.raised,
        screened=True,
        checked=seen.checked,
    )


def stands_line(models: Sequence[Model]) -> str:
    """The one line a search that chose nothing prints."""
    said = "settings search: every other setting was left out, so "
    if any(m.from_screen for m in models):
        return said + "the model screen's choice stands"
    lone = models[0].name if len(models) == 1 else "each model"
    return said + f"{lone} goes on at the setting it starts at"


def spread(provider: str, metric: str | None = None) -> Spread | None:
    """How far a setting of ``provider`` moved from itself on recorded runs, in
    ``metric`` where one is named; None where no recorded run asked one setting twice,
    or where they were measured in another metric."""
    found = SAME_SETTING_SPREAD.get(provider)
    if found is None or (metric is not None and found.metric != split_name(metric)[0]):
        return None
    return found


def spread_words(provider: str, metric: str) -> str:
    """The same-setting spread in ``metric`` as a clause, or that it was never measured
    in it."""
    found = spread(provider, metric)
    if found is None:
        when = "yet" if provider not in SAME_SETTING_SPREAD else f"in {metric}"
        return f"how far a setting of {provider} moves from itself is not measured {when}"

    def pairs(n: int) -> str:
        return f"{n} pair{'' if n == 1 else 's'}"

    said = (
        f"a setting of {provider} moved from itself by up to {found.on_100:.3f} "
        f"{found.metric} on 100 {found.data} records ({pairs(found.pairs_100)})"
    )
    if found.on_200 is not None:
        said += f" and {found.on_200:.3f} on 200 ({pairs(found.pairs_200)})"
    return f"{said}, on {SPREAD_SOURCE}"


def _names(names: Sequence[str]) -> str:
    if len(names) < 2:
        return names[0] if names else "no model"
    providers = {n.split(" ", 1)[0] for n in names}
    if len(providers) == 1:
        (provider,) = providers
        rest = [n.split(" ", 1)[1] if " " in n else n for n in names]
        return f"{provider} {' and '.join(rest)}"
    return " and ".join(names)


__all__ = [
    "SAME_SETTING_SPREAD",
    "SPREAD_SOURCE",
    "Ask",
    "Found",
    "Hooks",
    "Model",
    "Probed",
    "Screened",
    "Setting",
    "Spread",
    "asks",
    "search",
    "searchable",
    "spread",
    "spread_words",
    "stands_line",
]
