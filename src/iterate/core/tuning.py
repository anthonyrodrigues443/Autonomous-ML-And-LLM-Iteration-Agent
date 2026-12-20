"""The tuning spend: what a prompt run is likely to pay the model under test.

Not the serving cost (what the winner costs a month to serve) and not the harness's
own calls: the one-off calls to the model under test during the run, the probe, the
baseline, the coder's ranks, checks and submits, the inspect sessions and, with
`--loop-holdout`, the winner's re-score.
`estimate` sizes them from the rendered records, the probe's measured call and the price
row before the run starts, `render` says it in plain lines, and `per_call_usd` is the one
arithmetic the Pricer and the spend counter share. A run that picks its model adds the
screen: each candidate's probe and sample, the top 2's check rows, and the rest of the
run for the dearest that may be chosen (`ScreenShare`, `screen_whole`, `fit_screen`), and
the settings search the same shares of each setting, with its minutes (`search_span`). It
runs above the archive, so it imports nothing heavy and never writes a file.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from iterate.core.slices import SAMPLE_RECORDS

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from iterate.schemas.llm import ToolSpec
    from iterate.schemas.serving import Host


@dataclass(frozen=True)
class ExperimentShape:
    """One experiment as a session makes it (low, typical, high): the prompts it ranks on
    the base sample, BASE among them, and its submit calls per holdout record judged."""

    ranked: tuple[float, float, float]
    submits: tuple[float, float, float]
    basis: str


# A local 12B's sessions. A run with no API fees has no price and prints no estimate, so
# only the checks against recorded runs size by this.
RECORDED_SHAPE = ExperimentShape(
    ranked=(2.3, 3.2, 8.0),
    submits=(1.04, 1.04, 2.0),
    basis="as the recorded sessions on a local 12B ran",
)
# Every submit is weighed as a fresh pass, a resubmit the cache answers included.
API_SHAPE = ExperimentShape(
    ranked=(8.0, 10.0, 14.0),
    submits=(1.0, 1.6, 2.0),
    basis="as sessions on paid APIs ran on 2026-12-09",
)
# The prompts best() asks on the check rows past the sample (low, typical, high): one
# fresh where the other was checked in an earlier experiment and is cached, both in a
# run's first experiment, even after a screen: its check rows are BASE's, cached only
# while BASE stays in the session's top 2.
PROMOTED_PER_EXPERIMENT = (1.0, 1.0, 2.0)
PROMOTED_IN_FIRST = 2.0
# An inspect session loads the same preamble, so it can ask too.
INSPECT_SESSIONS = 2
INSPECT_CALLS = 120
# A session call's input over the starting prompt's (typical, high), as tuning grew the
# prompts of the live sessions.
PROMPT_GROWTH = (1.2, 1.8)
# A heavily tuned prompt, which the high end is never under: few-shot training rows and
# the rules written around them.
FEW_SHOT_ROWS = 6
ADDED_RULE_CHARS = 800
CHARS_PER_TOKEN = 4.0
# The chat template around every call's text.
TEMPLATE_TOKENS = 10
# A Claude call no probe or count has measured: its denser tokenizer at 1.5x the tokens
# of the 4-characters-a-token guess, the largest tool prompt on the pricing page, 804
# tokens (Opus 4.7, a forced tool), and Anthropic's framing of a tool call, which counts
# above the template every call is given.
CLAUDE_TOKENIZER_AT_MOST = 1.5
CLAUDE_TOOL_PROMPT_AT_MOST = 804
CLAUDE_FRAMING_AT_MOST = 50


def claude_tokens_in_at_most(text_tokens: float) -> float:
    """A Claude call's input tokens at their most, from its text's tokens at 4
    characters a token: the denser tokenizer, the tool prompt Anthropic adds, and its
    framing of the call."""
    return (
        text_tokens * CLAUDE_TOKENIZER_AT_MOST + CLAUDE_TOOL_PROMPT_AT_MOST + CLAUDE_FRAMING_AT_MOST
    )


@dataclass(frozen=True)
class AnswerSize:
    """The tokens of a typical answer, and where the number comes from."""

    typical: float
    basis: str


# For a call the probe could not measure, and before any probe one where the model may
# write before it calls the answer tool, and Claude's forced answer tool's call.
ASSUMED_ANSWER = AnswerSize(16.0, "assumed")
ASSUMED_ANSWER_AUTO = AnswerSize(128.0, "assumed")
ASSUMED_ANSWER_CLAUDE_FORCED = AnswerSize(32.0, "assumed")

_KEYS_PER_QUERY = 500


def shape_for(*, api_fees: bool) -> ExperimentShape:
    """A model with API fees answers fast enough for a session to rank about three times
    the prompts one on a local model does."""
    return API_SHAPE if api_fees else RECORDED_SHAPE


def per_call_usd(
    tokens_in: float,
    tokens_out: float,
    usd_per_1m_in: float,
    usd_per_1m_out: float,
    rate: float = 1.0,
) -> float:
    """One request's price: its tokens at the list price per million, times the rate
    the provider billed it at."""
    return (tokens_in * usd_per_1m_in + tokens_out * usd_per_1m_out) / 1e6 * rate


# What a reply served at each of OpenAI's price tiers is billed at against the standard
# row. iterate asks for the standard tier; a project set to Fast is billed at the
# model's own Fast row where the price page lists it, else at the dearest Fast row the
# page lists (gpt-5.5's). Ultrafast, and any tier iterate does not know, at the dearest
# rate any row lists.
STANDARD_TIERS = ("default", "auto", "standard")
FAST_TIERS = ("priority", "fast")
FAST_RATE = 2.5
FLEX_RATE = 0.5
DEAREST_TIER_RATE = 6.0


def tier_rate(tier: str | None, *, fast: float | None = None) -> float:
    """The rate a reply the provider says it served at ``tier`` is billed at, against
    the standard row; ``fast`` is the model's own Fast row over its standard one."""
    if tier is None or tier in STANDARD_TIERS:
        return 1.0
    if tier in FAST_TIERS:
        return fast if fast is not None else FAST_RATE
    if tier == "flex":
        return FLEX_RATE
    return DEAREST_TIER_RATE


def unknown_tier(tier: str | None) -> bool:
    """A tier iterate neither asks for nor prices from a row of its own."""
    return tier is not None and tier not in (*STANDARD_TIERS, *FAST_TIERS, "flex")


def pass_fits(spent: float, room: float, calls: int, each: float, cap: float) -> bool:
    """Pass admission's one test, shared with the check made before a run starts so the
    two never disagree by a rounding: what is spent, room for the calls in flight and the
    pass's calls at ``each``, under the cap."""
    return spent + room + calls * each <= cap


def call_tokens_in(text_chars: float, tool: ToolSpec, *, in_factor: float = 1.0) -> float:
    """One request's input tokens from the characters of its system and record text, the
    answer tool's schema and the chat template, times ``in_factor``, the probe's measure
    of what the tokenizer and any tool prompt the provider adds make of that guess."""
    tool_chars = len(json.dumps(tool.parameters)) + len(tool.name) + len(tool.description)
    return ((text_chars + tool_chars) / CHARS_PER_TOKEN + TEMPLATE_TOKENS) * in_factor


def in_factor_of(billed_in: float, text_chars: float, tool: ToolSpec) -> float:
    """The probe's billed input tokens over `call_tokens_in`'s guess for the same call;
    1.0 when nothing was billed."""
    guess = call_tokens_in(text_chars, tool)
    return billed_in / guess if billed_in > 0 and guess > 0 else 1.0


def small_money(usd: float) -> str:
    """Dollars that may be a fraction of a cent: three significant digits under $1,
    cents to $1,000, whole dollars above, so $0.004 never prints as $0.00."""
    if not math.isfinite(usd):
        return f"${usd}"
    sign = "-" if usd < 0 else ""
    usd = abs(usd)
    if 0 < usd < 1:
        text = f"{usd:.{2 - math.floor(math.log10(usd))}f}"
        if float(text) < 1:
            whole, _, fraction = text.partition(".")
            return f"{sign}${whole}.{fraction.rstrip('0').ljust(2, '0')}"
        usd = float(text)
    if round(usd, 2) < 1000:
        return f"{sign}${usd:,.2f}"
    return f"{sign}${usd:,.0f}"


def budget_text(usd: float) -> str:
    """A budget as the user typed it: from a dollar up as `money` prints it, whole
    dollars whole, and under a dollar as `small_money` does, so the estimate and the
    summary name the same budget the same way."""
    from iterate.schemas.serving import money

    return money(usd) if usd >= 1 else small_money(usd)


def per_million(usd: float | None) -> str:
    """A price per million tokens as a provider's page lists it: $0.4, $0.075, $1.6; ?
    with none."""
    return f"${usd:,.4f}".rstrip("0").rstrip(".") if usd is not None else "?"


@dataclass(frozen=True)
class TuningEstimate:
    """What a prompt run is likely to spend on the model under test, before it starts.

    Calls are billed requests. The dollar fields (call, call_typ, baseline, experiment,
    first_experiment, rescore, rescore_reserve, in_flight, spent, room, call_weighed,
    fixed, whole) are 0.0 when `unpriced_because` says why nothing can be priced.
    """

    provider: str
    model: str
    read_on: str | None
    unpriced_because: str | None
    # One call's input: the starting prompt, and the high end (`estimate`).
    tokens_in: tuple[float, float]
    tokens_in_typ: float
    # One answer: typical, the answer cap.
    tokens_out: tuple[float, float]
    answer_basis: str
    in_factor: float
    shape: ExperimentShape
    # The base sample every prompt is ranked on, and the rows best() checks the top 2 on.
    sample_records: int
    check_records: int
    baseline_calls: int
    baseline_cached: int
    experiment_calls: tuple[int, int, int]
    # A typical experiment whose top 2 are both asked on the check rows: the run's first.
    first_experiment_calls: int
    experiments: tuple[int, int]
    rescore_calls: int
    inspect_calls_high: int
    calls: tuple[int, int]
    call: tuple[float, float]
    call_typ: float
    baseline: float
    experiment: float
    first_experiment: float
    rescore: float
    # Held out of the loop's share of a budget: the re-score at the high call.
    rescore_reserve: float
    # The calls a pass sends at once, and the room pass admission keeps for them before
    # any reply is measured.
    workers: int
    in_flight: float
    # What the run's ledger holds before the baseline, the probe's: the dollars spent, the
    # room admission keeps beside the baseline (every worker at the dearest reply, where
    # that is more than `in_flight`), and the call the baseline and the next experiment
    # are weighed at (the measured average where it is dearer than `call_typ`).
    spent: float
    room: float
    call_weighed: float
    # What a budget must hold before the baseline's first call: the re-score's share,
    # what is spent, the room, and the baseline's uncached calls at `call_weighed`.
    fixed: float
    whole: tuple[float, float]

    @property
    def priced(self) -> bool:
        return self.unpriced_because is None

    @property
    def baseline_uncached(self) -> int:
        return self.baseline_calls - self.baseline_cached

    def loop_cap(self, budget: float) -> float:
        """The loop's share of a budget: all of it less what is held for the re-score."""
        return budget - self.rescore_reserve

    def baseline_fits(self, budget: float) -> bool:
        """Whether pass admission starts the baseline under ``budget``, by admission's
        own test on what the ledger holds before it."""
        return pass_fits(
            self.spent,
            self.room,
            self.baseline_uncached,
            self.call_weighed,
            self.loop_cap(budget),
        )

    @property
    def needed(self) -> float:
        """What a budget must hold for the run to be worth starting: the fixed part and
        the first experiment after it, at the first's size, else the baseline is paid for
        and the run stops before anything can beat it."""
        return self.fixed + self.first_experiment_calls * self.call_weighed

    def run_fits(self, budget: float) -> bool:
        """Whether ``budget`` pays for the baseline and the first experiment, by the same
        test pass admission applies to the baseline, on what the ledger holds."""
        calls = self.baseline_uncached + self.first_experiment_calls
        return pass_fits(self.spent, self.room, calls, self.call_weighed, self.loop_cap(budget))


def estimate(
    *,
    provider: str,
    model: str,
    row: Host | None,
    unpriced_because: str | None,
    system: str,
    loop_records: Sequence[str],
    rest_records: Sequence[str],
    train_records: Sequence[str],
    tool: ToolSpec,
    answer_cap: int,
    cached_loop: int,
    max_iterations: int,
    patience: int,
    workers: int,
    api_fees: bool,
    sample_records: int = SAMPLE_RECORDS,
    check_records: int = 2 * SAMPLE_RECORDS,
    answer: AnswerSize = ASSUMED_ANSWER,
    in_factor: float = 1.0,
    spent: float = 0.0,
    measured_call: float | None = None,
    dearest_reply: float = 0.0,
    cached_first: int = 0,
) -> TuningEstimate:
    """The run's likely spend from what is in hand before it starts: the starting system
    text, the rendered holdout records every submit is judged on (the loop slice) and the
    rest of the holdout (none by default), a sample of training rows, the answer tool, the
    price row, how many calls a pass sends at once, the base sample and the check rows (by
    default those of 1,000 training rows or fewer), the probe's answer size and input
    factor, and what the run's ledger holds from the probe: the dollars spent, its average
    call and its dearest reply. ``api_fees`` picks the experiment's shape (`shape_for`).
    ``cached_first`` is how many of the first experiment's calls the answer cache already
    holds: the starting prompt's base sample, after a screen asked it.

    The low end is `patience` experiments at the low call count on the starting prompt,
    the first with both of the top 2 checked, and no re-score, since that runs only when a
    prompt beats the baseline. A typical call is the starting prompt grown by
    `PROMPT_GROWTH`'s typical figure. The high end is `max_iterations` experiments at the
    high call count, each call the larger of a heavily tuned prompt and the starting one
    at the high growth, with every answer at the cap, plus the inspect sessions and the
    re-score.
    """
    loop = len(loop_records)
    cached = min(max(cached_loop, 0), loop)
    uncached = loop - cached
    record_chars = _mean_chars([*loop_records, *rest_records, *train_records])
    example_chars = _mean_chars(train_records) if train_records else record_chars

    def tokens_in(added_chars: float) -> float:
        text = len(system) + added_chars + record_chars
        return call_tokens_in(text, tool, in_factor=in_factor)

    tin_low = tokens_in(0.0)
    tin_typ = tin_low * PROMPT_GROWTH[0]
    tin_high = max(
        tokens_in(FEW_SHOT_ROWS * example_chars + ADDED_RULE_CHARS), tin_low * PROMPT_GROWTH[1]
    )
    out_typ, out_high = float(min(answer.typical, answer_cap)), float(answer_cap)

    most = max(max_iterations, 0)
    experiments = (min(max(patience, 0), most), most)
    promoted = max(check_records - sample_records, 0)
    shape = shape_for(api_fees=api_fees)

    def calls_at(end: int, checked: float | None = None) -> int:
        both = PROMOTED_PER_EXPERIMENT[end] if checked is None else checked
        ranked = shape.ranked[end] * sample_records + both * promoted
        return round(ranked) + round(shape.submits[end] * loop)

    per_experiment = (calls_at(0), calls_at(1), calls_at(2))
    cached_first = max(cached_first, 0)
    first_low = max(calls_at(0, PROMOTED_IN_FIRST) - cached_first, 0)
    first_typ = max(calls_at(1, PROMOTED_IN_FIRST) - cached_first, 0)
    low_run = first_low + (experiments[0] - 1) * per_experiment[0] if experiments[0] else 0
    rescore_calls = len(rest_records)
    inspect_high = INSPECT_SESSIONS * INSPECT_CALLS
    calls = (
        uncached + low_run,
        uncached + experiments[1] * per_experiment[2] + inspect_high + rescore_calls,
    )

    if row is None and unpriced_because is None:
        unpriced_because = f"no live price for {model} on {provider}"
    call_typ = baseline = experiment = first = rescore = reserve = 0.0
    in_flight = room = weighed = held = 0.0
    call = whole = (0.0, 0.0)
    if row is not None and unpriced_because is None:
        price_in, price_out = row.usd_per_1m_in or 0.0, row.usd_per_1m_out or 0.0

        def usd(given: float, answered: float) -> float:
            return per_call_usd(given, answered, price_in, price_out)

        call_low, call_typ, call_high = (
            usd(tin_low, out_typ),
            usd(tin_typ, out_typ),
            usd(tin_high, out_high),
        )
        call = (call_low, call_high)
        baseline = uncached * call_low
        experiment = per_experiment[1] * call_typ
        first = first_typ * call_typ
        rescore = rescore_calls * call_typ
        reserve = rescore_calls * call_high
        # As ask() weighs the baseline pass before its first reply: every worker at the
        # dearest call, or the others beside the pass's own dearest record.
        dearest = max(
            (
                usd(call_tokens_in(len(system) + len(r), tool, in_factor=in_factor), out_high)
                for r in loop_records
            ),
            default=0.0,
        )
        in_flight = max(workers * call_high, (min(workers, loop) - 1) * dearest)
        room = max(in_flight, max(1, min(workers, loop)) * dearest_reply)
        weighed = max(call_typ, measured_call or 0.0)
        held = spent
        whole = (
            baseline + low_run * call_low,
            uncached * usd(tin_low, out_high)
            + (experiments[1] * per_experiment[2] + inspect_high) * call_high
            + reserve,
        )
    return TuningEstimate(
        provider=provider,
        model=model,
        read_on=row.read_on if row is not None else None,
        unpriced_because=unpriced_because,
        tokens_in=(tin_low, tin_high),
        tokens_in_typ=tin_typ,
        tokens_out=(out_typ, out_high),
        answer_basis=answer.basis,
        in_factor=in_factor,
        shape=shape,
        sample_records=sample_records,
        check_records=check_records,
        baseline_calls=loop,
        baseline_cached=cached,
        experiment_calls=per_experiment,
        first_experiment_calls=first_typ,
        experiments=experiments,
        rescore_calls=rescore_calls,
        inspect_calls_high=inspect_high,
        calls=calls,
        call=call,
        call_typ=call_typ,
        baseline=baseline,
        experiment=experiment,
        first_experiment=first,
        rescore=rescore,
        rescore_reserve=reserve,
        workers=workers,
        in_flight=in_flight,
        spent=held,
        room=room,
        call_weighed=weighed,
        fixed=reserve + held + room + uncached * weighed,
        whole=whole,
    )


def render(est: TuningEstimate, budget: float | None) -> list[str]:
    """The estimate as plain lines, no markup, for the caller to print."""

    def cost(usd: float) -> str:
        return f", {small_money(usd)}" if est.priced else ""

    basis = (
        f"price read live {est.read_on}" if est.priced else f"no dollars: {est.unpriced_because}"
    )
    loop = est.baseline_calls
    shape = est.shape
    ranked = (
        f"about {round(shape.ranked[1])} prompts ranked on the same "
        f"{est.sample_records:,} training records"
    )
    checked = est.check_records > est.sample_records
    if checked:
        ranked += f", the top 2 checked on {est.check_records:,}"
    submits = (
        "the submit"
        if _count(shape.submits[1]) == "1"
        else f"about {_count(shape.submits[1])} submits"
    )
    lines = [
        f"tuning spend estimate, calls to {est.provider} {est.model} only ({basis}):",
        f"  one answer: about {_tokens(est.tokens_out[0])} ({est.answer_basis}), at most "
        f"{est.tokens_out[1]:,.0f}",
        f"  baseline: {est.baseline_uncached:,} calls{cost(est.baseline)} "
        f"({est.baseline_cached:,} of {loop:,} already cached)",
        f"  each experiment: about {_about(est.experiment_calls[1])} calls"
        f"{cost(est.experiment)} ({ranked}, and {submits} over {loop:,} holdout records)",
        f"  an experiment's shape, {shape.basis}: {_span(shape.ranked)} prompts ranked and "
        f"{_span(shape.submits)} submits",
    ]
    if checked:
        lines.append(
            f"  the first experiment: about {_about(est.first_experiment_calls)} calls"
            f"{cost(est.first_experiment)}, since both of its top 2 are checked fresh; later "
            "ones usually check one, the other cached"
        )
    if est.rescore_calls:
        lines.append(
            f"  the winner's re-score: {est.rescore_calls:,} calls{cost(est.rescore)}, "
            "only if a prompt beats the baseline"
        )
    span = (
        f"{_experiments(est.experiments)}, about {_about(est.calls[0])} to "
        f"{_about(est.calls[1])} calls"
    )
    if not est.priced:
        lines.append(f"  whole run: {span}")
        if budget is not None:
            lines.append(f"  --tuning-budget {budget_text(budget)} has nothing to count")
        return lines
    lines.append(
        f"  whole run: about {small_money(est.whole[0])} to {small_money(est.whole[1])} "
        f"({span}); only --tuning-budget bounds it"
    )
    if budget is None:
        return lines
    stops = (
        "when what is left cannot pay for another experiment (after the first, the largest of a "
        "typical one, what this run's experiments averaged and what the last one made), a run "
        'on a terminal waits for "tuning $N" and one with no one to ask stops with its best so '
        "far"
    )
    if est.rescore_reserve > 0:
        lines.append(
            f"  --tuning-budget {budget_text(budget)}: about {small_money(est.rescore_reserve)} "
            f"of it is held for the winner's re-score; {stops}"
        )
    else:
        lines.append(f"  --tuning-budget {budget_text(budget)}: {stops}")
    left = budget - est.fixed
    first, each = est.first_experiment, est.experiment
    if est.whole[0] > budget and left > 0 and each > 0:
        larger = est.first_experiment_calls != est.experiment_calls[1]
        if left >= first:
            covered = 1 + math.floor((left - first) / each)
            if not larger:
                how = f" at about {small_money(each)} each"
            elif covered == 1:
                how = f", the first, at about {small_money(first)}"
            else:
                how = (
                    f", the first at about {small_money(first)} and the rest at about "
                    f"{small_money(each)} each"
                )
            lines.append(
                f"  {budget_text(budget)} covers about {_experiments((covered, covered))}{how}"
            )
        else:
            held = (
                "the baseline, the re-score and room"
                if est.rescore_reserve > 0
                else "the baseline and room"
            )
            short = (
                f"the first experiment at about {small_money(first)}"
                if larger
                else f"one experiment at about {small_money(each)}"
            )
            lines.append(
                f"  {budget_text(budget)} leaves about {small_money(left)} after {held} for the "
                f"calls in flight, less than {short}"
            )
    return lines


@dataclass(frozen=True)
class ScreenShare:
    """One candidate's share of a run that picks its model, at its own call's size: its
    probe (nothing once sent), the rest of the base sample, the check rows past it that
    the top 2 are asked, and, were it chosen, the rest of the run: its baseline, its
    first experiment and room for the calls in flight. ``cached`` is the part of that
    rest a screen pays for: the first experiment's rank of the starting prompt on the
    base sample, which the screen leaves in the cache. ``group`` is the model a share of
    the model screen belongs to, where it screens a model at two settings."""

    name: str
    probe: float
    screen: float
    check: float
    rest: float
    free: bool = False
    cached: float = 0.0
    group: str = ""

    @property
    def alone(self) -> float:
        """What it needs by itself: its probe, its screen, its check and its rest after
        the screen."""
        return self.probe + self.screen + self.check + self.rest - self.cached


def share_of(
    est: TuningEstimate,
    *,
    name: str,
    probe_sent: bool = False,
    free: bool = False,
    group: str = "",
) -> ScreenShare:
    """A candidate's share from its own estimate: the screen asks the starting prompt,
    so every screen call is its low call."""
    each = est.call[0]
    rest = max(est.needed - est.spent, 0.0)
    return ScreenShare(
        name=name,
        probe=0.0 if probe_sent else each,
        screen=max(est.sample_records - 1, 0) * each,
        check=max(est.check_records - est.sample_records, 0) * each,
        rest=rest,
        free=free,
        cached=min(est.sample_records * est.call_weighed, rest),
        group=group,
    )


def _checks(shares: Sequence[ScreenShare], pick: Callable[..., float]) -> list[float]:
    """One check per model: of a model's settings, the one ``pick`` takes, since the
    model screen checks two models, not two settings of one."""
    found: dict[str | int, float] = {}
    for i, share in enumerate(shares):
        key: str | int = share.group or i
        found[key] = pick(found[key], share.check) if key in found else share.check
    return list(found.values())


def screen_whole(shares: Sequence[ScreenShare], spent: float = 0.0) -> float:
    """What a run that picks among ``shares`` needs: what is spent, every probe and
    screen, the check rows of the two dearest models at it, and the dearest rest after
    the screen, since any may be chosen. One candidate is chosen with no screen: its probe and
    its whole rest."""
    if not shares:
        return spent
    if len(shares) == 1:
        return spent + shares[0].probe + shares[0].rest
    checks = sorted(_checks(shares, max), reverse=True)[:2]
    return (
        spent
        + sum(share.probe + share.screen for share in shares)
        + sum(checks)
        + max(share.rest - share.cached for share in shares)
    )


def screen_span(shares: Sequence[ScreenShare], retried: float = 1.0) -> tuple[float, float]:
    """What the screen of ``shares`` costs beyond what is spent: every probe and base
    sample, and the check rows of the two cheapest models at the least and of the two
    dearest at the most, since which two are checked is known only once they are ranked,
    that most times ``retried``, the calls a model kept with unusable answers asked again
    makes. One candidate has no screen."""
    if len(shares) < 2:
        return 0.0, 0.0
    screens = sum(share.probe + share.screen for share in shares)
    least, most = sorted(_checks(shares, min)), sorted(_checks(shares, max))
    return screens + sum(least[:2]), (screens + sum(most[-2:])) * max(retried, 1.0)


def fit_screen(
    shares: Sequence[ScreenShare],
    budget: float,
    spent: float = 0.0,
    *,
    first: Collection[str] = (),
) -> tuple[list[ScreenShare], list[ScreenShare]]:
    """The candidates ``budget`` carries, and the ones left out: the dearest by what it
    needs by itself goes first, until every screen and the dearest survivor's rest fit.
    The shares ``first`` names go before any other, the dearest of them first; once the
    rest fit, each of them whose own group is still in comes back, the cheapest first,
    where the budget carries it beside them. A free candidate is never left out; a tie
    leaves out the later one."""
    kept = list(shares)
    out: list[ScreenShare] = []
    while kept and screen_whole(kept, spent) > budget:
        paid = [share for share in kept if not share.free]
        if not paid:
            break
        early = [share for share in paid if share.name in first]
        dearest = max(reversed(early or paid), key=lambda share: share.alone)
        kept.remove(dearest)
        out.append(dearest)
    for share in sorted((s for s in out if s.name in first), key=lambda s: s.alone):
        if share.group and not any(k.group == share.group for k in kept):
            continue
        if screen_whole([*kept, share], spent) <= budget:
            kept.append(share)
            out.remove(share)
    return kept, out


@dataclass(frozen=True)
class SettingTime:
    """One setting's seconds in a settings search: its probe and its pass on the base
    sample, and the check rows were it one of the top 2."""

    name: str
    first: float
    check: float


def search_span(
    shares: Sequence[ScreenShare], times: Sequence[SettingTime], retried: float = 1.0
) -> tuple[tuple[float, float], tuple[float, float]]:
    """What a settings search over ``shares`` costs beyond what is spent, and how long it
    takes, low and high: every setting's probe and pass, the check rows of the two
    cheapest at the least and of the two dearest at the most, the most times
    ``retried``. A setting the model screen answered costs nothing and takes no time."""
    usd = screen_span(shares, retried)
    if len(times) < 2:
        return usd, (0.0, 0.0)
    firsts = sum(time.first for time in times)
    checks = sorted(time.check for time in times)
    return usd, (firsts + sum(checks[:2]), (firsts + sum(checks[-2:])) * max(retried, 1.0))


def fits_session(seconds_a_call: float, calls: int, wall: float) -> bool:
    """Whether one experiment of ``calls`` calls, each ``seconds_a_call`` of the
    session's time, ends inside the session's ``wall``."""
    return seconds_a_call * calls <= wall


def minutes(span: tuple[float, float]) -> str:
    """Seconds, low and high, as a reader says them: about 10 to 15 minutes."""
    low, high = (max(1, math.ceil(seconds / 60)) for seconds in span)
    if span[1] < 60:
        return "under a minute"
    if low == high:
        return f"about {high} minute{'' if high == 1 else 's'}"
    return f"about {low} to {high} minutes"


def cached_count(cache_path: Path, keys: Sequence[str]) -> int:
    """How many of these records the answer cache already answers, so they cost nothing.

    Read-only: a missing file, or one that cannot be read, counts 0, and the file is
    never created, because a refused run must leave nothing behind.
    """
    if not keys:
        return 0
    try:
        uri = Path(cache_path).resolve().as_uri() + "?mode=ro"
    except (OSError, RuntimeError, ValueError):
        return 0
    wanted = list(dict.fromkeys(keys))
    found: set[str] = set()
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error:
        return 0
    try:
        for start in range(0, len(wanted), _KEYS_PER_QUERY):
            chunk = wanted[start : start + _KEYS_PER_QUERY]
            marks = ",".join("?" * len(chunk))
            rows = conn.execute(f"SELECT key FROM answers WHERE key IN ({marks})", chunk)
            found.update(str(key) for (key,) in rows.fetchall())
    except sqlite3.Error:
        return 0
    finally:
        conn.close()
    return sum(1 for key in keys if key in found)


def _tokens(count: float) -> str:
    shown = f"{count:,.0f}"
    return f"{shown} token" if shown == "1" else f"{shown} tokens"


def _mean_chars(records: Sequence[str]) -> float:
    return sum(len(record) for record in records) / len(records) if records else 0.0


def _experiments(span: tuple[int, int]) -> str:
    low, high = span
    counted = f"{low} to {high}" if low != high else f"{high}"
    return f"{counted} experiment{'' if (low, high) == (1, 1) else 's'}"


def _count(value: float) -> str:
    return f"{round(value, 1):g}"


def _span(ends: tuple[float, float, float]) -> str:
    low, _, high = (_count(end) for end in ends)
    return low if low == high else f"{low} to {high}"


def _about(calls: int) -> str:
    if calls < 100:
        return f"{calls:,}"
    step = 10 ** (len(str(calls)) - 2)
    return f"{round(calls / step) * step:,}"


__all__ = [
    "API_SHAPE",
    "ASSUMED_ANSWER",
    "ASSUMED_ANSWER_AUTO",
    "ASSUMED_ANSWER_CLAUDE_FORCED",
    "PROMPT_GROWTH",
    "RECORDED_SHAPE",
    "AnswerSize",
    "ExperimentShape",
    "ScreenShare",
    "SettingTime",
    "TuningEstimate",
    "budget_text",
    "cached_count",
    "call_tokens_in",
    "claude_tokens_in_at_most",
    "estimate",
    "fit_screen",
    "fits_session",
    "in_factor_of",
    "minutes",
    "pass_fits",
    "per_call_usd",
    "per_million",
    "render",
    "screen_span",
    "screen_whole",
    "search_span",
    "shape_for",
    "share_of",
    "small_money",
    "tier_rate",
    "unknown_tier",
]
