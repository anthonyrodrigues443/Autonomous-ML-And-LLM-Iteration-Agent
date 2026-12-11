"""The screen: which model a prompt run that picks its model goes on to tune.

Every candidate is asked the starting prompt on the base sample, the training rows the
session ranks every prompt on, and the top 2 by that score are asked again on the check
rows past it, as the session's best() checks its top 2 prompts. The one with the higher
score over both chunks is chosen. The rows are the session's (`core.slices`), asked
through the answer cache under the keys the session files them by, so the chosen
model's first rank of the starting prompt costs nothing, and its check too when it was
one of the top 2 checked.

Models are compared on the records every compared model answered usably, and one that
left more than one record in five unanswered (refused, unusable or never answered) is
left out. Cost is never a weight on the score: an equal score goes to the cheaper to
serve, then to the one ranked first, then to candidate order.

The settings search screens (model, setting) pairs the same way: an entrant per pair,
named for it, the starting settings answered already by the model screen, and the
levels above high grown one at a time while the level below leads its model. The model
screen asks a model that can think at a second setting too, an entrant of its own, and
its top 2 are the top 2 models, each by its best entrant.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from iterate.core.prompt_runtime import (
    NO_REPLY,
    UNPARSEABLE,
    AskStats,
    PassTooBig,
    ProviderSpendLimit,
    TuningBudgetSpent,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from iterate.core.prompting import Prompt

    Score = Callable[[Sequence[Any], Sequence[Any]], float]

# More than this share of a model's records unanswered leaves it out.
UNANSWERED_SHARE = 0.2


def usable(answer: str) -> bool:
    """An answer the model gave and the metric can read."""
    return answer not in (NO_REPLY, UNPARSEABLE)


def paired(
    answers: Sequence[Sequence[str]], truth: Sequence[Any], score: Score
) -> tuple[list[float], int]:
    """Each model's score over the records every one of them answered usably, and how
    many those are; NaN for each when there are none. ``score`` is higher-is-better
    (`prompt_runtime.scorer_for`), as the session's `_paired` reads it."""
    kept = [i for i in range(len(truth)) if all(usable(a[i]) for a in answers)]
    if not kept:
        return [math.nan] * len(answers), 0
    picked = [truth[i] for i in kept]
    return [score(picked, [a[i] for i in kept]) for a in answers], len(kept)


class LeftOutError(Exception):
    """Raised by an entrant's ask to leave that entrant out alone, the screen going on:
    the message says why."""


@dataclass(frozen=True)
class Entrant:
    """One model the screen asks: its name, the cache scope its provider's spend limit
    stops, its `make_ask`, what its starting prompt costs to serve a month at the run's
    rate, None where that is not priced, and whether the tuning budget never pays for
    it. ``cached`` when its first pass was answered already, by the model screen: it is
    read from the answer cache alone, before any paid entrant, and never makes a call.
    ``group`` is the model a setting belongs to."""

    name: str
    scope: str
    ask: Callable[..., list[str]]
    serving_usd: float | None = None
    free: bool = False
    cached: bool = False
    group: str = ""


@dataclass
class Standing:
    """What the screen found of one model. ``first`` is its score on the base rows over
    ``compared`` records, ``both`` the top 2's over the rows both were asked, paired
    between the two, over ``compared_both``; both as the metric reads, None where not
    scored. ``requests_left`` is the fewest requests its key had left today that any
    reply said (Groq's). ``calls`` and ``seconds`` are the calls its first pass made and
    how long they took; ``tokens_in``, ``tokens_out`` and ``served`` the tokens of the
    replies its first pass's answers came from, cached ones included, and how many
    records those are; ``cut`` the answers the cap cut, in either pass."""

    name: str
    order: int
    first: float | None = None
    both: float | None = None
    compared: int = 0
    compared_both: int = 0
    asked: int = 0
    unanswered: int = 0
    checked: bool = False
    left_out: str | None = None
    requests_left: int | None = None
    calls: int = 0
    seconds: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    served: int = 0
    cut: int = 0


@dataclass
class Outcome:
    """Every model in order: the chosen first, the runner-up next, the rest by their
    score on the base rows, the ones left out last. ``stopped`` says why the screen
    ended before every model was asked, ``tie`` how a tie was broken. ``checked`` when
    the top 2 were both asked every check row, so ``both`` is over both chunks; else
    it is the two head to head on the rows both have. ``dropped`` names the top 2 left
    out on the check rows; one alone leaves the other first."""

    standings: list[Standing]
    base_rows: int
    check_rows: int
    paired: int
    stopped: str | None = None
    tie: str | None = None
    asked: bool = True
    checked: bool = False
    dropped: tuple[str, ...] = ()

    @property
    def ranked(self) -> list[Standing]:
        return [s for s in self.standings if s.left_out is None]

    @property
    def chosen(self) -> Standing | None:
        ranked = self.ranked
        return ranked[0] if ranked else None

    @property
    def top2(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.ranked[:2])

    @property
    def left_out(self) -> list[Standing]:
        return [s for s in self.standings if s.left_out is not None]


def run(
    entrants: Sequence[Entrant],
    prompt: Prompt,
    rows: Sequence[Mapping[str, Any]],
    truth: Sequence[Any],
    *,
    base: int,
    check: int,
    score: Score,
    sign: float = 1.0,
    more_money: Callable[[str], bool] | None = None,
    on_pass: Callable[[Standing, str], None] | None = None,
    grow: Callable[[Callable[[Sequence[str]], str | None]], Sequence[Entrant]] | None = None,
    priced: Callable[[str], float | None] | None = None,
    by_model: bool = False,
    behind: Callable[[str], bool] | None = None,
) -> Outcome:
    """Screen ``entrants``, the ones answered already first, then free ones, then in
    candidate order, on ``rows`` (the training records in the session's order, at least
    ``check`` of them) whose answers are ``truth``. ``base`` and ``check`` are the
    session's base sample and check rows; ``score`` is higher-is-better and ``sign``
    turns it into the metric as it reads.

    A provider's spend limit leaves out every model under its cache scope and the screen
    goes on. A model whose first pass what is left of the tuning budget cannot pay for is
    left out alone, and the models after it are still screened, as is one whose ask
    raises LeftOutError. When the tuning budget runs out, ``more_money`` is asked with why,
    and a True asks the pass again; with none, or a False, the screen chooses among the
    models already screened, and still checks the top 2 when neither costs anything.
    ``on_pass`` is told of each pass, "first" or "check", as it ends.

    Once every first pass is in, ``grow`` is handed ``lead``, which names the entrant
    that leads among the names given on the base rows (paired between them, an equal
    score to the cheaper to serve, then to the earlier), and returns the entrants to add;
    each is asked its first pass, and ``grow`` is asked again until it adds none.
    ``priced`` gives an entrant's serving price by name, in place of its own, once a
    pass has priced it. ``by_model`` when a model may have more than one entrant (its
    ``group``): the top 2 are then the top 2 models, each by its best entrant. An entrant
    ``behind`` names once its pass is in ranks behind every other, and is checked only
    where none of the others is left.
    The top 2 are fixed by the base rows: no third model is asked the check rows. When
    no record was answered by every model, the one that left the most unanswered is left
    out until one is. One entrant is chosen with nothing asked. KeyboardInterrupt is not
    caught."""
    pool = list(entrants)
    standings = [Standing(e.name, i) for i, e in enumerate(pool)]
    if len(pool) <= 1 and grow is None:
        return Outcome(standings, 0, 0, 0, asked=False)
    check = min(max(check, base), len(rows))
    base = min(base, check)
    held = [[NO_REPLY] * check for _ in pool]
    stopped: list[str] = []

    def leave_out(index: int, why: str) -> None:
        if standings[index].left_out is None:
            standings[index].left_out = why

    def ask(index: int, lo: int, hi: int) -> bool:
        """Asks one model rows[lo:hi]; True when the whole pass was asked."""
        first_pass = lo == 0
        entrant = pool[index]
        standing = standings[index]
        while True:
            stats = AskStats()
            began = time.monotonic()
            try:
                if first_pass and entrant.cached:
                    got = entrant.ask(prompt, rows[lo:hi], stats=stats, cached_only=True)
                else:
                    got = entrant.ask(prompt, rows[lo:hi], stats=stats, strict=False)
            except LeftOutError as exc:
                leave_out(index, str(exc))
                return False
            except ProviderSpendLimit as exc:
                for j, other in enumerate(pool):
                    if other.scope == entrant.scope:
                        leave_out(j, f"its provider's spend limit stopped the screen ({exc})")
                return False
            except TuningBudgetSpent as exc:
                if first_pass and isinstance(exc, PassTooBig):
                    leave_out(index, f"{exc}; the screen goes on without it")
                    return False
                if more_money is not None and more_money(str(exc)):
                    continue
                stopped.append(str(exc))
                with contextlib.suppress(Exception):
                    held[index][lo:hi] = entrant.ask(prompt, rows[lo:hi], cached_only=True)
                return False
            except Exception as exc:
                leave_out(index, f"it could not be asked ({type(exc).__name__}: {exc})")
                return False
            held[index][lo:hi] = got
            if first_pass:
                standing.calls += stats.calls
                standing.seconds += time.monotonic() - began if stats.calls else 0.0
                standing.tokens_in += stats.served_prompt_tokens
                standing.tokens_out += stats.served_completion_tokens
                standing.served += stats.served_records
            standing.cut += stats.cut
            if stats.requests_left is not None:
                standing.requests_left = min(
                    n for n in (stats.requests_left, standing.requests_left) if n is not None
                )
            standing.asked += hi - lo
            standing.unanswered += sum(not usable(a) for a in got)
            if standing.unanswered > UNANSWERED_SHARE * standing.asked:
                leave_out(
                    index,
                    f"it left {standing.unanswered:,} of the {standing.asked:,} records it was "
                    "asked unanswered (refused, unusable or never answered), more than 1 in 5",
                )
            return True

    def first_pass(index: int) -> None:
        if standings[index].left_out is not None:
            return
        if stopped:
            leave_out(index, f"not screened: the tuning budget ran out first ({stopped[0]})")
            return
        whole = ask(index, 0, base)
        if not whole and stopped:
            leave_out(index, f"not screened whole: the tuning budget ran out ({stopped[0]})")
        if on_pass is not None:
            on_pass(standings[index], "first")

    def serving(i: int) -> float:
        usd = priced(pool[i].name) if priced is not None else pool[i].serving_usd
        return usd if usd is not None else math.inf

    def last(i: int) -> bool:
        return behind is not None and behind(pool[i].name)

    def leader(names: Sequence[str]) -> str | None:
        at = {entrant.name: i for i, entrant in enumerate(pool)}
        live = [at[n] for n in names if n in at and standings[at[n]].left_out is None]
        if not live:
            return None
        signed, n = paired([held[i][:base] for i in live], truth[:base], score)
        if not n:
            return None
        ranked = sorted(
            zip(live, signed, strict=True),
            key=lambda pair: (
                last(pair[0]),
                -pair[1] if math.isfinite(pair[1]) else math.inf,
                serving(pair[0]),
                pair[0],
            ),
        )
        return pool[ranked[0][0]].name

    # A stored money stop refuses every later call, so the answered and the free go first.
    for index in sorted(range(len(pool)), key=lambda i: (not pool[i].cached, not pool[i].free)):
        first_pass(index)
    while grow is not None and not stopped:
        added = list(grow(leader))
        if not added:
            break
        for entrant in added:
            pool.append(entrant)
            standings.append(Standing(entrant.name, len(standings)))
            held.append([NO_REPLY] * check)
            first_pass(len(pool) - 1)

    first: dict[int, float] = {}

    def pairing() -> tuple[list[int], int]:
        live = [i for i, s in enumerate(standings) if s.left_out is None]
        signed, n = paired([held[i][:base] for i in live], truth[:base], score)
        first.clear()
        first.update(zip(live, signed, strict=True))
        for i in live:
            standings[i].first = _read(first[i], sign)
            standings[i].compared = n
        return live, n

    live, n = pairing()
    while len(live) > 1 and not n:
        worst = max(reversed(live), key=lambda i: standings[i].unanswered)
        standing = standings[worst]
        leave_out(
            worst,
            "no record was answered usably by every model, and it left the most unanswered "
            f"({standing.unanswered:,} of the {standing.asked:,} records it was asked)",
        )
        live, n = pairing()
    if not live:
        return Outcome(_order(standings, []), base, check, 0, stopped=_first(stopped))

    def first_key(i: int) -> tuple[bool, float, float, int]:
        value = first[i]
        return (last(i), -value if math.isfinite(value) else math.inf, serving(i), i)

    top: list[int] = []
    groups: set[str] = set()
    ahead = [i for i in live if not last(i)] or live
    for i in sorted(ahead, key=first_key):
        group = (pool[i].group or pool[i].name) if by_model else pool[i].name
        if group not in groups:
            groups.add(group)
            top.append(i)
    top = top[:2]
    # A spent tuning budget never refuses a free call, and checking one of the two alone
    # would compare them on different rows.
    both_free = all(pool[i].free for i in top)
    if len(top) == 2 and check > base and (not stopped or both_free):
        for i in top:
            if standings[i].left_out is not None:
                continue
            standings[i].checked = ask(i, base, check)
            if on_pass is not None:
                on_pass(standings[i], "check")
            if stopped and not both_free:
                break

    if any(standings[i].left_out is not None for i in live):
        live, n = pairing()
        if not live:
            return Outcome(_order(standings, []), base, check, 0, stopped=_first(stopped))
    kept_top = [i for i in top if standings[i].left_out is None]
    tie: str | None = None
    checked = False
    if len(kept_top) == 2:
        lead, other = kept_top
        checked = check > base and all(standings[i].checked for i in kept_top)
        (kept, theirs), both = paired(
            [held[lead][:check], held[other][:check]], truth[:check], score
        )
        for i, value in ((lead, kept), (other, theirs)):
            standings[i].both = _read(value, sign)
            standings[i].compared_both = both
        if math.isfinite(kept) and math.isfinite(theirs) and theirs >= kept:
            cheaper = serving(other) < serving(lead)
            if theirs > kept or cheaper:
                kept_top = [other, lead]
            if theirs == kept:
                chunks = " over both chunks" if checked else ""
                if math.isinf(serving(lead)) and math.isinf(serving(other)):
                    then = ", and with neither priced to the one ranked first"
                elif cheaper or serving(other) > serving(lead):
                    then = ""
                else:
                    then = ", and at an equal price to the one ranked first"
                tie = f"an equal score{chunks} goes to the cheaper to serve{then}"
    dropped = tuple(standings[i].name for i in top if standings[i].left_out is not None)
    rest = sorted((i for i in live if i not in kept_top), key=first_key)
    return Outcome(
        _order(standings, [*kept_top, *rest]),
        base,
        check,
        n,
        stopped=_first(stopped),
        tie=tie,
        checked=checked,
        dropped=dropped,
    )


def _read(value: float, sign: float) -> float | None:
    return sign * value if math.isfinite(value) else None


def _first(found: list[str]) -> str | None:
    return found[0] if found else None


def _order(standings: list[Standing], ranked: list[int]) -> list[Standing]:
    out = [standings[i] for i in ranked]
    return out + [s for s in standings if s.left_out is not None and s not in out]


__all__ = [
    "UNANSWERED_SHARE",
    "Entrant",
    "LeftOutError",
    "Outcome",
    "Standing",
    "paired",
    "run",
    "usable",
]
