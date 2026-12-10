"""The models a prompt run may pick among, as data: every chat model the allowed
providers serve this key, read free from each provider's own list, priced live from its
own page, and checked against what its own docs page says of it. Each model left out
keeps the plain reason it was left out for.

Free calls only: the lists, the pages and Anthropic's token count cost nothing. Imports
no provider's library, so it runs before any is installed.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from iterate.core import api_prices
from iterate.core.call_settings import ModelRules, SettingsRefused, Thinks, rules_for_run
from iterate.core.tuning import PROMPT_GROWTH, small_money
from iterate.llm import claude_models, factory
from iterate.schemas.llm import Message

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from iterate.core.call_settings import CallSettings
    from iterate.schemas.llm import ToolSpec
    from iterate.schemas.serving import Host

RETIRING_SOON = timedelta(days=30)
# A newer model within this much of an older one's cost per record still wins the tie.
TIE = 0.03
# The second count's text: the call's characters grown this much with the system's own
# words, enough added text to read the tokenizer's density on it.
READ_GROWTH = 1.8
# A typical answer's characters, sized on each model's own tokenizer: a forced answer
# tool's call, and a reply where the model may write before it calls the tool.
ANSWER_CHARS_FORCED = 100.0
ANSWER_CHARS_AUTO = 512.0
_CHARS_PER_TOKEN = 4.0
_COUNTERS = 8


class KeyRefusedError(ValueError):
    """A provider refused the key it was given (401): the run is refused, naming it."""


class _ProviderOutError(Exception):
    """Every model of one provider is left out, for the one reason given."""


@dataclass(frozen=True)
class Candidate:
    """One model a run may pick, or one it left out and why."""

    provider: str
    model: str
    price: Host | None = None
    rules: ModelRules = field(default_factory=ModelRules)
    card: Mapping[str, Any] | None = field(default=None, compare=False, repr=False)
    flags: tuple[str, ...] = ()
    left_out_because: str | None = None
    # No API fees: Ollama, or a server you run on this machine or a private network.
    free: bool = False
    unpriced_because: str | None = None
    created: datetime | None = None
    settings: CallSettings | None = None
    # What its replies cost off its standard row: a Fast rate, a cache-write price.
    tiers: api_prices.Tiers = field(default_factory=api_prices.Tiers)

    @property
    def display(self) -> str:
        return f"{self.provider} {self.model}"

    @property
    def line(self) -> str | None:
        """The model line its Models API record names, never read off the ID."""
        named = (self.card or {}).get("line")
        return named if isinstance(named, str) and named else None

    @property
    def paid(self) -> bool:
        """Priced with API fees: what a --tuning-budget has to bound."""
        return not self.free and self.price is not None

    def leave_out(self, why: str) -> Candidate:
        return replace(self, left_out_because=why)

    def flag(self, word: str) -> Candidate:
        return self if word in self.flags else replace(self, flags=(*self.flags, word))


@dataclass
class Found:
    """The candidates of a run: the ones kept in the providers' order, the ones left out
    with their reasons, the providers left out whole, and names in --target-model no
    allowed provider serves."""

    kept: list[Candidate] = field(default_factory=list)
    left_out: list[Candidate] = field(default_factory=list)
    providers_out: dict[str, str] = field(default_factory=dict)
    unmatched: list[str] = field(default_factory=list)

    def drop(self, candidate: Candidate, why: str) -> None:
        self.kept = [c for c in self.kept if c is not candidate]
        self.left_out.append(candidate.leave_out(why))

    def keep_only(self, keep: Callable[[Candidate], str | None]) -> None:
        """Leaves out every kept candidate ``keep`` gives a reason for."""
        for candidate in list(self.kept):
            if (why := keep(candidate)) is not None:
                self.drop(candidate, why)


def list_candidates(
    providers: Sequence[factory.Provider],
    *,
    named: Sequence[str] | None = None,
    budgeted: bool = False,
    today: date | None = None,
    pages: api_prices.Pages | None = None,
    timeout: float = 10.0,
    lister: Callable[[factory.Provider, float], list[factory.Listed]] | None = None,
    alone: bool = False,
) -> Found:
    """Every chat model the providers serve their keys, priced and checked, in the
    providers' order and each provider's own list order. ``named`` narrows them to those
    names, a model so named keeps a retirement within 30 days with a flag; ``budgeted``
    leaves out a model with no live price, which with no budget is kept and flagged.
    ``alone`` for the one provider --target-backend names, whose key may be the exported
    target key. Raises KeyRefusedError for a key a provider refuses."""
    day = today or datetime.now(UTC).date()
    read = pages or api_prices.Pages()
    listing = lister or (lambda provider, wait: factory.list_served(provider, timeout=wait))
    found = Found()
    wanted = [n.strip() for n in named] if named is not None else None
    matched: set[str] = set()
    for provider in providers:
        try:
            served = listing(provider, timeout)
        except Exception as exc:
            why = _unlisted(provider, exc, alone=alone)
            if provider.name != "together":
                found.providers_out[provider.name] = why
                continue
            served = []
        try:
            models = _classify(provider, served, read)
        except _ProviderOutError as out:
            found.providers_out[provider.name] = str(out)
            continue
        if wanted is not None:
            narrowed: list[Candidate] = []
            for candidate in models:
                if hits := _named(candidate, wanted):
                    matched.update(hits)
                    narrowed.append(candidate)
            models = narrowed
        else:
            models = [_pro_out(candidate) for candidate in models]
        for candidate in models:
            candidate = _lifecycle(candidate, day, named=wanted is not None)
            if candidate.left_out_because is None and not candidate.free:
                candidate = _priced(candidate, budgeted=budgeted)
            if candidate.left_out_because is None:
                found.kept.append(candidate)
            else:
                found.left_out.append(candidate)
    if wanted is not None:
        found.unmatched = [n for n in wanted if n not in matched]
    return found


def _unlisted(provider: factory.Provider, exc: Exception, *, alone: bool = False) -> str:
    """Why a provider's list could not be read; raises KeyRefusedError for a refused key."""
    where = factory.shown(provider.base_url)
    if getattr(exc, "status_code", None) == 401:
        if not provider.api_key:
            raise KeyRefusedError(
                f"{where or provider.name} asks for a key and none is saved for "
                f"{provider.name}: save one with `iterate setup`, or "
                + (
                    f"export {factory.TARGET_KEY_ENV} for this run"
                    if alone
                    else "pass --providers without it"
                )
            ) from exc
        raise KeyRefusedError(
            f"{where or provider.name} refused the {provider.name} key from "
            f"{provider.key_from or 'the saved config'}. Check the key, or "
            + (factory.other_key(provider) if alone else "pass --providers without it")
        ) from exc
    if factory.wire_of(provider.name) == "ollama":
        return (
            f"no Ollama server answers at {where} ({type(exc).__name__}): start it with "
            "`ollama serve`"
        )
    return f"its model list could not be read ({type(exc).__name__})"


def _named(candidate: Candidate, names: Sequence[str]) -> list[str]:
    """Every name in --target-model this candidate answers to. An alias names its dated
    ID, and an Ollama name with no tag names its latest."""
    hits: list[str] = []
    for name in names:
        rest = candidate.model.removeprefix(f"{name}-")
        if (
            candidate.model == name
            or (candidate.provider == "ollama" and candidate.model == f"{name}:latest")
            or (rest != candidate.model and len(rest) == 8 and rest.isdigit())
        ):
            hits.append(name)
    return hits


def _classify(
    provider: factory.Provider, served: list[factory.Listed], pages: api_prices.Pages
) -> list[Candidate]:
    name = provider.name
    if factory.wire_of(name) == "ollama":
        return [_ollama(entry) for entry in served]
    if name == "anthropic":
        return _anthropic(served, pages)
    if name == "together":
        return _together(pages)
    if name in ("openai", "groq", "deepseek"):
        return _joined(name, served, pages)
    # A server you run: no price page, free only on this machine or a private network.
    free = factory.has_no_api_fees(provider)
    return [
        Candidate(
            name,
            entry.id,
            free=free,
            created=entry.created,
            unpriced_because=None if free else f"{name} has no price page iterate reads",
        )
        for entry in served
    ]


def _ollama(entry: factory.Listed) -> Candidate:
    candidate = Candidate(
        "ollama",
        entry.id,
        rules=rules_for_run("ollama", entry.id, thinks=entry.thinks),
        free=True,
        created=entry.created,
    )
    # An older server says nothing of what a model can do: the probe decides.
    if entry.capabilities is not None:
        missing = [c for c in ("completion", "tools") if c not in entry.capabilities]
        if missing:
            return candidate.leave_out(
                f"Ollama says it cannot {' or '.join(_CAN[c] for c in missing)}"
            )
    return candidate


_CAN = {"completion": "write text", "tools": "call a tool"}


def _anthropic(served: list[factory.Listed], pages: api_prices.Pages) -> list[Candidate]:
    ids = [entry.id for entry in served]
    prices = api_prices.read_all("anthropic", ids, pages=pages)
    facts = api_prices.read_model_pages("anthropic", ids, pages=pages)
    found: list[Candidate] = []
    for entry in served:
        card = entry.card or {}
        candidate = Candidate(
            "anthropic",
            entry.id,
            rules=claude_models.from_card(card),
            card=card,
            created=entry.created,
        )
        candidate = _with_price(candidate, prices[entry.id])
        if facts[entry.id].limited:
            candidate = candidate.flag("limited availability")
        found.append(candidate)
    return found


def _joined(name: str, served: list[factory.Listed], pages: api_prices.Pages) -> list[Candidate]:
    """A provider whose one price page lists every model it prices per token: a listed
    model not on it is not one iterate can price as a chat model, and with no page its
    chat models cannot be told from the rest."""
    try:
        pages.get(api_prices.PAGES[name])
    except api_prices.NoLivePrice as exc:
        raise _ProviderOutError(
            f"its price page could not be read ({exc}), so its chat models cannot be told "
            "apart or priced"
        ) from exc
    ids = [entry.id for entry in served]
    prices = api_prices.read_all(name, ids, pages=pages)
    on_page = [entry for entry in served if not isinstance(prices[entry.id], api_prices.NotListed)]
    found = [
        Candidate(
            name,
            entry.id,
            rules=ModelRules(retires_at=entry.shutdown),
            created=entry.created,
        ).leave_out(_NOT_ON_PAGE.get(name, f"not on {name}'s price page"))
        for entry in served
        if isinstance(prices[entry.id], api_prices.NotListed)
    ]
    facts = api_prices.read_model_pages(
        name,
        [e.id for e in on_page if not isinstance(prices[e.id], api_prices.NoLivePrice)],
        pages=pages,
    )
    tiers = api_prices.read_tiers(name, [e.id for e in on_page], pages=pages)
    thinking = api_prices.read_thinking(name, pages=pages)
    preview: set[str] = set()
    if name == "groq":
        try:
            preview = api_prices.groq_preview(pages.get(api_prices.PAGES["groq"]))
        except api_prices.NoLivePrice:
            preview = set()
    for entry in on_page:
        page = facts.get(entry.id)
        thinks = _thinks(name, entry, page, thinking)
        candidate = _with_price(
            Candidate(
                name,
                entry.id,
                rules=replace(
                    rules_for_run(name, entry.id, thinks=thinks), retires_at=entry.shutdown
                ),
                created=entry.created,
                tiers=tiers.get(entry.id, api_prices.Tiers()),
            ),
            prices[entry.id],
        )
        if candidate.price is None:
            # Listed on the page with no per-token price: Groq's ContactSales and its
            # rows priced by the hour or the character.
            candidate = candidate.leave_out(
                f"no price per token on {name}'s page ({prices[entry.id]})"
            )
        if page is not None and candidate.left_out_because is None:
            candidate = _page_checks(name, candidate, page)
        if entry.id.lower() in preview:
            candidate = candidate.flag("preview")
        found.append(candidate)
    return found


_NOT_ON_PAGE = {
    "openai": "not on OpenAI's standard price table, so not a chat model iterate prices",
    "groq": "not on Groq's model page",
    "deepseek": "not on DeepSeek's price page",
}


def _thinks(
    name: str,
    entry: factory.Listed,
    page: api_prices.ModelPage | None,
    thinking: Mapping[str, Thinks],
) -> Thinks | None:
    """How a listed model thinks, as its provider's own free record says: OpenAI's model
    page, Groq's reasoning page with the most its model page says it writes, DeepSeek's
    list."""
    if name == "openai":
        return page.thinks() if page is not None else None
    if name == "groq":
        found = thinking.get(entry.id)
        most = page.max_output if page is not None else None
        return replace(found, max_output=most) if found is not None and most else found
    return entry.thinks


def _page_checks(name: str, candidate: Candidate, page: api_prices.ModelPage) -> Candidate:
    """What the model's own page rules out: on OpenAI, the endpoint iterate calls it
    through, Responses for a model that reasons and Chat Completions for one that does
    not."""
    if page.moderation:
        return candidate.leave_out("a content moderation model, not one that answers a task")
    if name == "openai" and page.reasons_first:
        if page.responses is not True:
            return candidate.leave_out(
                "a reasoning model its page does not list as served on the Responses API, "
                "which iterate calls OpenAI's reasoning models through"
            )
    elif page.chat_completions is False:
        return candidate.leave_out("not served on Chat Completions, which iterate calls")
    if page.tool_use is False:
        return candidate.leave_out("cannot call a tool, and every answer comes through one")
    if page.pro:
        return candidate.flag("pro")
    return candidate


def _pro_out(candidate: Candidate) -> Candidate:
    """A Pro model is left out of a screen the run did not name it in: its page says a
    request may take several minutes, and it costs many times its line's other models."""
    if "pro" not in candidate.flags or candidate.left_out_because is not None:
        return candidate
    return candidate.leave_out(
        "a Pro model: its page says a request may take several minutes; name it in "
        "--target-model to try it"
    )


def _together(pages: api_prices.Pages) -> list[Candidate]:
    """Together's serverless chat table: its list call is not in its own spec, so the
    page is the list."""
    try:
        rows = api_prices.together_chat(pages.get(api_prices.PAGES["together"]))
    except api_prices.NoLivePrice as exc:
        raise _ProviderOutError(
            f"its model page could not be read ({exc}), and its page is its list"
        ) from exc
    prices = api_prices.read_all("together", [row.model for row in rows], pages=pages)
    thinking = api_prices.read_thinking("together", pages=pages)
    found: list[Candidate] = []
    for row in rows:
        candidate = _with_price(
            Candidate(
                "together",
                row.model,
                rules=rules_for_run("together", row.model, thinks=thinking.get(row.model)),
            ),
            prices[row.model],
        )
        if not row.function_calling:
            candidate = candidate.leave_out(
                "cannot call a tool, and every answer comes through one"
            )
        elif row.passthrough:
            candidate = candidate.leave_out(
                "a passthrough model: a third party serves it, streaming only, and Together "
                "refuses it under zero data retention"
            )
        elif "preview" in row.model.lower():
            candidate = candidate.flag("preview")
        found.append(candidate)
    return found


def _with_price(candidate: Candidate, priced: Host | api_prices.NoLivePrice) -> Candidate:
    if isinstance(priced, api_prices.NoLivePrice):
        return replace(candidate, price=None, unpriced_because=str(priced))
    return replace(candidate, price=priced, unpriced_because=None)


def _lifecycle(candidate: Candidate, day: date, *, named: bool) -> Candidate:
    """A retired model is left out, a Claude one by the rule a pinned run refuses it by.
    One retiring within 30 days is left out unless the run named it, and then flagged."""
    if candidate.left_out_because is not None:
        return candidate
    rules = candidate.rules
    when = rules.retires_at
    claude = candidate.provider == "anthropic"
    word = "retires" if claude else "shuts down"
    gone = (
        claude_models.retired(candidate.model, rules, today=day) is not None
        if claude
        else rules.lifecycle == "retired" or (when is not None and when <= day)
    )
    if gone:
        on = f" on {when.isoformat()}" if when is not None else ""
        return candidate.leave_out(f"{'retired' if claude else 'shut down'}{on}")
    if when is not None and when - day <= RETIRING_SOON:
        said = f"{word} {when.isoformat()}"
        if named:
            return candidate.flag(said)
        return candidate.leave_out(f"{said}, within 30 days; name it in --target-model to try it")
    if rules.lifecycle == "deprecated" or when is not None:
        candidate = candidate.flag(f"{word} {when.isoformat()}" if when else "deprecated")
    return candidate


def _priced(candidate: Candidate, *, budgeted: bool) -> Candidate:
    """A $0 row has no serving price to hold. A model with no live price is left out
    under any budget, and kept and flagged with none."""
    row = candidate.price
    if row is not None and not (row.usd_per_1m_in or row.usd_per_1m_out):
        return candidate.leave_out("listed at $0 a token, so no serving price can hold it")
    if row is None:
        why = candidate.unpriced_because or "no live price"
        if budgeted:
            return candidate.leave_out(f"no live price ({why}), so no budget can count it")
        return candidate.flag("not priced")
    return candidate


def settle(found: Found, settings: Callable[[Candidate], CallSettings]) -> None:
    """Each kept candidate's request settings, as the flags and its own rules resolve
    them; one whose rules refuse them is left out with the reason."""
    kept: list[Candidate] = []
    for candidate in found.kept:
        try:
            kept.append(replace(candidate, settings=settings(candidate)))
        except SettingsRefused as exc:
            found.left_out.append(candidate.leave_out(str(exc)))
    found.kept = kept


# ─── Claude, older models pruned on what a record costs ─────────────────────


@dataclass(frozen=True)
class RecordShape:
    """The probe's request: the starting system text, the probe's record as the model
    is sent it, and the answer tool; and the characters of a typical record, which the
    counts are priced at, the probe's own record when None."""

    system: str
    record: str
    tool: ToolSpec
    typical_chars: int | None = None


@dataclass(frozen=True)
class PerRecord:
    """What one record costs a model, from its free token count: its input tokens on the
    probe's record as counted, and on a typical record; the tokens a character its own
    tokenizer made of added text; a typical answer's tokens; and its price."""

    tokens_in: int
    start_tokens: float
    density: float
    out_tokens: float
    usd_per_1m_in: float
    usd_per_1m_out: float

    def usd(self, added_chars: float = 0.0) -> float:
        """A typical record's cost at the starting prompt with ``added_chars`` more."""
        tokens = self.start_tokens + self.density * added_chars
        return (tokens * self.usd_per_1m_in + self.out_tokens * self.usd_per_1m_out) / 1e6

    @property
    def start(self) -> float:
        return self.usd()

    @property
    def growth_chars(self) -> float:
        """The text tuning adds to the starting prompt, read on this model: what takes
        its call to `PROMPT_GROWTH`'s high figure times its start."""
        return (PROMPT_GROWTH[1] - 1) * self.start_tokens / self.density


def thinking_class(candidate: Candidate) -> tuple[str, str]:
    """Models asked with the same request shape: the answer tool forced or left to the
    model, and the thinking, off however it is turned off."""
    shape = candidate.settings
    if shape is None:
        return ("", "")
    thinking = "off" if shape.thinking in (None, "disabled") else str(shape.thinking)
    return (shape.tool, thinking)


def per_record(
    candidate: Candidate,
    shape: RecordShape,
    count: Callable[[Candidate, list[Message], list[ToolSpec]], int],
) -> PerRecord | None:
    """A record's cost on ``candidate`` from two counts: the starting prompt, and the
    system text grown with its own words, which gives the density its tokenizer reads
    added text at. That density takes the count to a typical record and sizes a typical
    answer. None when a count fails or the model has no price."""
    row = candidate.price
    if row is None or row.usd_per_1m_in is None or row.usd_per_1m_out is None:
        return None
    wider = _wider(shape.system, shape.record)
    try:
        start = count(candidate, _messages(shape.system, shape.record), [shape.tool])
        more = count(candidate, _messages(wider, shape.record), [shape.tool])
    except Exception:
        return None
    added = len(wider) - len(shape.system)
    density = (more - start) / added if added > 0 and more > start else 1 / _CHARS_PER_TOKEN
    typical = len(shape.record) if shape.typical_chars is None else shape.typical_chars
    auto = candidate.settings is not None and candidate.settings.tool == "auto"
    return PerRecord(
        tokens_in=start,
        start_tokens=max(start + density * (typical - len(shape.record)), 1.0),
        density=density,
        out_tokens=(ANSWER_CHARS_AUTO if auto else ANSWER_CHARS_FORCED) * density,
        usd_per_1m_in=row.usd_per_1m_in,
        usd_per_1m_out=row.usd_per_1m_out,
    )


def _messages(system: str, record: str) -> list[Message]:
    return [Message(role="system", content=system), Message(role="user", content=record)]


def _wider(system: str, record: str) -> str:
    """The system text grown until the call's text is `READ_GROWTH` times the starting
    one's, with more of its own words so the tokenizer reads it alike."""
    target = math.ceil(READ_GROWTH * (len(system) + len(record))) - len(record)
    if not system or target <= len(system):
        return system
    more = target - len(system)
    filler = ("\n\n" + system) * (more // (len(system) + 2) + 1)
    return system + filler[:more]


def prune_claude(
    found: Found,
    shape: RecordShape,
    count: Callable[[Candidate, list[Message], list[ToolSpec]], int],
    *,
    named: bool = False,
) -> dict[str, PerRecord]:
    """Counts every kept Claude model's cost a record, the counts made at the same time,
    and returns each one counted. Unless the run ``named`` its models, which keeps every
    one, leaves out each a newer model of the same line and request shape costs no more
    than a typical record, at the starting prompt and at the prompt grown until the
    newer one's call is `PROMPT_GROWTH`'s high figure times its start; a newer within 3%
    wins the tie. Only a newer model still kept leaves one out, so a tie never chains
    past 3%. A model whose count failed is kept."""
    claude = [c for c in found.kept if c.provider == "anthropic"]
    with ThreadPoolExecutor(max_workers=max(1, min(_COUNTERS, len(claude)))) as pool:
        costs = dict(
            zip(
                [c.model for c in claude],
                pool.map(lambda c: per_record(c, shape, count), claude),
                strict=True,
            )
        )
    if not named:
        _prune(found, claude, costs)
    return {model: cost for model, cost in costs.items() if cost is not None}


def _prune(found: Found, claude: list[Candidate], costs: Mapping[str, PerRecord | None]) -> None:
    dated = sorted(
        (c for c in claude if c.created is not None),
        key=lambda c: c.created or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    for older in dated:
        mine = costs.get(older.model)
        if mine is None or older.line is None or older.created is None:
            continue
        for newer in dated:
            theirs = costs.get(newer.model)
            if (
                newer is older
                or theirs is None
                or newer.line != older.line
                or thinking_class(newer) != thinking_class(older)
                or newer.created is None
                or newer.created <= older.created
                or not any(c is newer for c in found.kept)
            ):
                continue
            grown = theirs.growth_chars
            if min(mine.start, mine.usd(grown)) <= 0:
                continue
            ratio = max(theirs.start / mine.start, theirs.usd(grown) / mine.usd(grown))
            if ratio <= 1 + TIE:
                found.drop(older, _pruned_by(older, newer, theirs, mine, ratio))
                break


def _pruned_by(
    older: Candidate, newer: Candidate, theirs: PerRecord, mine: PerRecord, ratio: float
) -> str:
    if ratio > 1:
        return (
            f"an older {older.line} model: {newer.model} costs about the same a record on "
            f"your data ({(ratio - 1) * 100:.1f}% more at most), and a newer model wins a "
            "tie within 3%"
        )
    return (
        f"an older {older.line} model: {newer.model} costs no more a record on your data "
        f"(about {_usd(theirs.start)} against {_usd(mine.start)} for 1,000 records)"
    )


def _usd(per_record_usd: float) -> str:
    return small_money(per_record_usd * 1000)


# ─── how a run names what it found ───────────────────────────────────────────


def grouped(left_out: Iterable[Candidate], *, most: int = 4) -> list[str]:
    """The models left out, one line per provider and reason: up to ``most`` named and a
    count of the rest."""
    groups: dict[tuple[str, str], list[str]] = {}
    for candidate in left_out:
        groups.setdefault((candidate.provider, candidate.left_out_because or ""), []).append(
            candidate.model
        )
    lines: list[str] = []
    for (provider, why), models in groups.items():
        shown = ", ".join(models[:most])
        more = f" (+{len(models) - most} more)" if len(models) > most else ""
        lines.append(f"{provider} {shown}{more}: {why}")
    return lines


__all__ = [
    "ANSWER_CHARS_AUTO",
    "ANSWER_CHARS_FORCED",
    "READ_GROWTH",
    "RETIRING_SOON",
    "TIE",
    "Candidate",
    "Found",
    "KeyRefusedError",
    "PerRecord",
    "RecordShape",
    "grouped",
    "list_candidates",
    "per_record",
    "prune_claude",
    "settle",
    "thinking_class",
]
