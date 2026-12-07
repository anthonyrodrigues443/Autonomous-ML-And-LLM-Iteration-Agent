"""The tuning spend: what a prompt run is likely to pay the model under test.

Not the serving cost (what the winner costs a month to serve) and not the harness's
own calls: the one-off calls to the model under test during the run, the baseline,
the coder's samples and submits, the inspect sessions and the winner's re-score.
`estimate` sizes them from the rendered records and the price row before the run
starts, `render` says it in plain lines, and `per_call_usd` is the one arithmetic the
Pricer and the spend counter share. It runs above the archive, so it imports nothing
heavy and never writes a file.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from iterate.llm.claude_models import rules_for

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iterate.schemas.llm import ToolSpec
    from iterate.schemas.serving import Host

# One experiment as a session makes it today, and Day 8 changes how a pass is built:
# the coder's sample calls over training rows (low, typical, high), then its submit
# calls per record of the loop slice (typical, high).
SAMPLE_CALLS = (425, 500, 800)
SUBMIT_CALLS_PER_RECORD = (1.04, 2.0)
# An inspect session loads the same preamble, so it can ask too.
INSPECT_SESSIONS = 2
INSPECT_CALLS = 120
# Tokens in a label or number answer; the high end is the answer cap itself.
ANSWER_TOKENS = 16
# What tuning adds to the starting system text (typical, high): few-shot training rows,
# and the rules written around them.
FEW_SHOT_ROWS = (3, 6)
ADDED_RULE_CHARS = (150, 800)
CHARS_PER_TOKEN = 4.0
# Claude families whose tokenizer makes more tokens of the same text.
DENSER_TOKENIZER = ("claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5")
DENSER_TOKENIZER_FACTOR = 1.3
# The chat template around every call's text.
TEMPLATE_TOKENS = 10

_KEYS_PER_QUERY = 500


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


def pass_fits(spent: float, room: float, calls: int, each: float, cap: float) -> bool:
    """Pass admission's one test, shared with the check made before a run starts so the
    two never disagree by a rounding: what is spent, room for the calls in flight and the
    pass's calls at ``each``, under the cap."""
    return spent + room + calls * each <= cap


def call_tokens_in(text_chars: float, tool: ToolSpec, *, provider: str, model: str) -> float:
    """One request's input tokens from the characters of its system and record text:
    the answer tool's schema, the chat template and, on Anthropic, the tool prompt it
    adds to every call with a tool."""
    tool_chars = len(json.dumps(tool.parameters)) + len(tool.name) + len(tool.description)
    tool_prompt = rules_for(model).tool_prompt_tokens if provider == "anthropic" else 0
    text = text_chars + tool_chars
    return text / CHARS_PER_TOKEN * _tokenizer_factor(model) + TEMPLATE_TOKENS + tool_prompt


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


@dataclass(frozen=True)
class TuningEstimate:
    """What a prompt run is likely to spend on the model under test, before it starts.

    Calls are billed requests. The dollar fields (call, call_typ, baseline, experiment,
    rescore, rescore_reserve, in_flight, fixed, whole) are 0.0 when `unpriced_because`
    says why nothing can be priced.
    """

    provider: str
    model: str
    read_on: str | None
    unpriced_because: str | None
    # One call's input: the starting prompt, a heavily tuned one.
    tokens_in: tuple[float, float]
    tokens_in_typ: float
    # One answer: typical, the answer cap.
    tokens_out: tuple[float, float]
    baseline_calls: int
    baseline_cached: int
    experiment_calls: tuple[int, int, int]
    experiments: tuple[int, int]
    rescore_calls: int
    inspect_calls_high: int
    calls: tuple[int, int]
    call: tuple[float, float]
    call_typ: float
    baseline: float
    experiment: float
    rescore: float
    # Held out of the loop's share of a budget: the re-score at the high call.
    rescore_reserve: float
    # The calls a pass sends at once, and the room pass admission keeps for them before
    # any reply is measured.
    workers: int
    in_flight: float
    # What a budget must hold before the baseline's first call: the re-score's share, the
    # room for the calls in flight, and the baseline's uncached calls at `call_typ`, the
    # ledger's average until a reply is measured.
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
        own test on a run that has spent nothing."""
        return pass_fits(
            0.0, self.in_flight, self.baseline_uncached, self.call_typ, self.loop_cap(budget)
        )

    @property
    def needed(self) -> float:
        """What a budget must hold for the run to be worth starting: the fixed part and
        one typical experiment after it, else the baseline is paid for and the run stops
        before anything can beat it."""
        return self.fixed + self.experiment

    def run_fits(self, budget: float) -> bool:
        """Whether ``budget`` pays for the baseline and one typical experiment, by the
        same test pass admission applies, at the call the ledger starts from."""
        calls = self.baseline_uncached + self.experiment_calls[1]
        return pass_fits(0.0, self.in_flight, calls, self.call_typ, self.loop_cap(budget))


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
) -> TuningEstimate:
    """The run's likely spend from what is in hand before it starts: the starting system
    text, the rendered records of the loop slice, the rest of the holdout and a sample of
    training rows, the answer tool, the price row, and how many calls a pass sends at
    once.

    The low end is `patience` experiments at the low call count on the starting prompt,
    with no re-score, since that runs only when a prompt beats the baseline. The high end
    is `max_iterations` experiments at the high call count on a heavily tuned prompt with
    every answer at the cap, plus the inspect sessions and the re-score.
    """
    loop = len(loop_records)
    cached = min(max(cached_loop, 0), loop)
    uncached = loop - cached
    record_chars = _mean_chars([*loop_records, *rest_records, *train_records])
    example_chars = _mean_chars(train_records) if train_records else record_chars

    def tokens_in(added_chars: float) -> float:
        text = len(system) + added_chars + record_chars
        return call_tokens_in(text, tool, provider=provider, model=model)

    tin_low = tokens_in(0.0)
    tin_typ = tokens_in(FEW_SHOT_ROWS[0] * example_chars + ADDED_RULE_CHARS[0])
    tin_high = tokens_in(FEW_SHOT_ROWS[1] * example_chars + ADDED_RULE_CHARS[1])
    out_typ, out_high = float(min(ANSWER_TOKENS, answer_cap)), float(answer_cap)

    most = max(max_iterations, 0)
    experiments = (min(max(patience, 0), most), most)
    submit_typ = round(SUBMIT_CALLS_PER_RECORD[0] * loop)
    submit_high = round(SUBMIT_CALLS_PER_RECORD[1] * loop)
    per_experiment = (
        SAMPLE_CALLS[0] + submit_typ,
        SAMPLE_CALLS[1] + submit_typ,
        SAMPLE_CALLS[2] + submit_high,
    )
    rescore_calls = len(rest_records)
    inspect_high = INSPECT_SESSIONS * INSPECT_CALLS
    calls = (
        uncached + experiments[0] * per_experiment[0],
        uncached + experiments[1] * per_experiment[2] + inspect_high + rescore_calls,
    )

    if row is None and unpriced_because is None:
        unpriced_because = f"no live price for {model} on {provider}"
    call_typ = baseline = experiment = rescore = reserve = in_flight = 0.0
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
        rescore = rescore_calls * call_typ
        reserve = rescore_calls * call_high
        # As ask() weighs the baseline pass before its first reply: every worker at the
        # dearest call, or the others beside the pass's own dearest record.
        dearest = max(
            (
                usd(
                    call_tokens_in(len(system) + len(r), tool, provider=provider, model=model),
                    out_high,
                )
                for r in loop_records
            ),
            default=0.0,
        )
        in_flight = max(workers * call_high, (min(workers, loop) - 1) * dearest)
        whole = (
            baseline + experiments[0] * per_experiment[0] * call_low,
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
        baseline_calls=loop,
        baseline_cached=cached,
        experiment_calls=per_experiment,
        experiments=experiments,
        rescore_calls=rescore_calls,
        inspect_calls_high=inspect_high,
        calls=calls,
        call=call,
        call_typ=call_typ,
        baseline=baseline,
        experiment=experiment,
        rescore=rescore,
        rescore_reserve=reserve,
        workers=workers,
        in_flight=in_flight,
        fixed=reserve + in_flight + uncached * call_typ,
        whole=whole,
    )


def render(est: TuningEstimate, budget: float | None) -> list[str]:
    """The estimate as plain lines, no markup, for the caller to print."""

    def cost(usd: float) -> str:
        return f", {small_money(usd)}" if est.priced else ""

    basis = f"price read live {est.read_on}" if est.priced else f"no dollars: {est.unpriced_because}"
    loop = est.baseline_calls
    lines = [
        f"tuning spend estimate, calls to {est.provider} {est.model} only ({basis}):",
        f"  baseline: {est.baseline_uncached:,} calls{cost(est.baseline)} "
        f"({est.baseline_cached:,} of {loop:,} already cached)",
        f"  each experiment: about {_about(est.experiment_calls[1])} calls"
        f"{cost(est.experiment)} (the coder's sample passes over training rows, about "
        f"{SAMPLE_CALLS[1]} calls, and its submit over the {loop:,}-record slice)",
    ]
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
        "when what is left cannot pay for another experiment, a run on a terminal waits for "
        '"tuning $N" and one with no one to ask stops with its best so far'
    )
    if est.rescore_reserve > 0:
        lines.append(
            f"  --tuning-budget {budget_text(budget)}: about {small_money(est.rescore_reserve)} "
            f"of it is held for the winner's re-score; {stops}"
        )
    else:
        lines.append(f"  --tuning-budget {budget_text(budget)}: {stops}")
    left = budget - est.fixed
    if est.whole[0] > budget and left > 0 and est.experiment > 0:
        covered = math.floor(left / est.experiment)
        if covered >= 1:
            lines.append(
                f"  {budget_text(budget)} covers about {_experiments((covered, covered))} "
                f"at about {small_money(est.experiment)} each"
            )
        else:
            held = (
                "the baseline, the re-score and room"
                if est.rescore_reserve > 0
                else "the baseline and room"
            )
            lines.append(
                f"  {budget_text(budget)} leaves about {small_money(left)} after {held} for the "
                f"calls in flight, less than one experiment at about {small_money(est.experiment)}"
            )
    return lines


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


def _tokenizer_factor(model: str) -> float:
    return DENSER_TOKENIZER_FACTOR if model.startswith(DENSER_TOKENIZER) else 1.0


def _mean_chars(records: Sequence[str]) -> float:
    return sum(len(record) for record in records) / len(records) if records else 0.0


def _experiments(span: tuple[int, int]) -> str:
    low, high = span
    counted = f"{low} to {high}" if low != high else f"{high}"
    return f"{counted} experiment{'' if (low, high) == (1, 1) else 's'}"


def _about(calls: int) -> str:
    if calls < 100:
        return f"{calls:,}"
    step = 10 ** (len(str(calls)) - 2)
    return f"{round(calls / step) * step:,}"


__all__ = [
    "TuningEstimate",
    "budget_text",
    "cached_count",
    "call_tokens_in",
    "estimate",
    "pass_fits",
    "per_call_usd",
    "render",
    "small_money",
]
