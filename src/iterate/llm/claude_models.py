"""How a Claude model is called, read from the record Anthropic's Models API keeps for it.

No model is named here: the key check fetches the record for free, so a Claude model
works the day it ships. Kept apart from the client so a run is settled before the
Anthropic SDK, an optional extra, is imported.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

from iterate.core.call_settings import EFFORTS, ModelRules

if TYPE_CHECKING:
    from collections.abc import Mapping

    from iterate.core.call_settings import ThinkingOff

SOURCE = "the Models API"
RETIRING_SOON = timedelta(days=30)
# What the Models API says of a refusal when the prompt reads as asking the model to
# write out its own reasoning.
REASONING_EXTRACTION = "reasoning_extraction"

# The pricing page bills a reply served in the US only at x1.1 from the 4.6 models on,
# and leaves out Haiku 4.5 and every model before it.
_FIRST_US_ONLY_PREMIUM = (4, 6)
# claude-<line>-<major>[-<minor>][-<date>], and the older claude-<major>[-<minor>]-<line>.
_LINE_FIRST = re.compile(r"^claude-[a-z]+-(\d+)(?:-(\d{1,2}))?(?=-|$)")
_VERSION_FIRST = re.compile(r"^claude-(\d+)(?:-(\d{1,2}))?-[a-z]")


class Served(NamedTuple):
    """What the key check learned of one model: the names it is served under, and the
    Models API's record of it, None where none was read."""

    names: list[str]
    card: dict[str, Any] | None = None


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def _supported(value: object) -> bool:
    return _mapping(value).get("supported") is True


def _date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.astimezone(UTC).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        read = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return read.astimezone(UTC).date() if read.tzinfo else read.date()


def from_card(card: Mapping[str, Any]) -> ModelRules:
    """What one model takes in a request, as its Models API record says.

    Thinking is turned off with ``disabled`` where the record takes it, else with
    ``between_tools``; a model that has no adaptive thinking thinks only when asked, and
    one with neither way off ``cannot``. Effort levels are the ones it lists.
    """
    capabilities = _mapping(card.get("capabilities"))
    thinking = _mapping(capabilities.get("thinking"))
    types = _mapping(thinking.get("types"))
    off: ThinkingOff
    if not _supported(thinking) or not _supported(types.get("adaptive")):
        off = "not_needed"
    elif _supported(types.get("disabled")):
        off = "disabled"
    elif _supported(types.get("between_tools")):
        off = "between_tools"
    else:
        off = "cannot"
    effort = _mapping(capabilities.get("effort"))
    levels = tuple(
        level for level in EFFORTS if level != "none" and _supported(effort.get(level))
    )
    most = card.get("max_tokens")
    lifecycle = card.get("lifecycle")
    return ModelRules(
        efforts=levels if _supported(effort) else (),
        thinking_off=off,
        takes_temperature=False,
        max_output=most if isinstance(most, int) and not isinstance(most, bool) and most > 0 else None,
        source=SOURCE,
        levels_known=True,
        lifecycle=lifecycle if isinstance(lifecycle, str) and lifecycle else None,
        retires_at=_date(card.get("retires_at")),
    )


def retired(model: str, rules: ModelRules, *, today: date | None = None) -> str | None:
    """Why a model Anthropic has retired cannot be called, or None."""
    day = today or datetime.now(UTC).date()
    when = rules.retires_at
    if rules.lifecycle != "retired" and (when is None or when > day):
        return None
    on = f" on {when.isoformat()}" if when is not None else ""
    return (
        f"Anthropic retired {model}{on}, as its Models API record says, so it can no longer "
        "be called. Pick a model the Models API lists as active"
    )


def retiring(model: str, rules: ModelRules, *, today: date | None = None) -> str | None:
    """A line for a model Anthropic retires within 30 days, or None."""
    day = today or datetime.now(UTC).date()
    when = rules.retires_at
    if when is None or when <= day or when - day > RETIRING_SOON:
        return None
    days = (when - day).days
    return (
        f"Anthropic retires {model} on {when.isoformat()}, in {days} day"
        f"{'' if days == 1 else 's'}: a run still going then will fail, and so will a "
        "delivered notebook run after it"
    )


def us_only_premium(model: str) -> bool:
    """Whether a reply of this model served in the US only is billed at x1.1. A name
    whose version cannot be read is taken to be billed so."""
    found = _LINE_FIRST.match(model) or _VERSION_FIRST.match(model)
    if found is None:
        return True
    return (int(found[1]), int(found[2] or 0)) >= _FIRST_US_ONLY_PREMIUM


def forced_tool_refused(said: str) -> bool:
    """Whether an error is Anthropic's 400 for a forced tool_choice the model does not
    take: 'tool_choice: type "tool" and "any" are not supported for this model.'"""
    return "400" in said and "tool_choice" in said and "not supported" in said


__all__ = [
    "REASONING_EXTRACTION",
    "RETIRING_SOON",
    "SOURCE",
    "Served",
    "forced_tool_refused",
    "from_card",
    "retired",
    "retiring",
    "us_only_premium",
]
