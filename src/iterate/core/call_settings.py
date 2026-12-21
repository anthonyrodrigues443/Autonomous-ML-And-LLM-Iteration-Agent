"""The settings of one call to the model under test, and the rules that decide them.

Read on the host before the archive and in the kernel from meta.json, so it imports
no SDK.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import date

EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
# The room for a label or a number, and for free text with 512 tokens for its answer,
# where the model calls the answer tool itself and so may think or write before it calls
# it. A free-text answer cap sized under 512 takes what it saves off THINK_CAP_FREE_TEXT.
THINK_CAP = 512
THINK_CAP_FREE_TEXT = 2048
ThinkingOff = Literal["not_needed", "disabled", "between_tools", "cannot"]
# When a model takes a temperature: on every request, only with its thinking off, or
# never.
TemperatureRule = Literal["always", "off_only", "never"]

_VERSION = 1
_THINKING = ("disabled", "between_tools", "adaptive")
_TOOL = ("forced", "auto")


@dataclass(frozen=True)
class CallSettings:
    """One request's settings. None on a field means it is not sent."""

    max_tokens: int
    temperature: float | None = 0.0
    effort: str | None = None
    thinking: str | None = None
    tool: str = "forced"
    strict: bool = False

    def as_dict(self) -> dict[str, object]:
        values: dict[str, object] = {f.name: getattr(self, f.name) for f in fields(self)}
        values["v"] = _VERSION
        return dict(sorted(values.items()))

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> CallSettings:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known - {"v"})
        if unknown:
            raise ValueError(f"call settings with fields iterate does not know: {unknown}")
        if d.get("v", _VERSION) != _VERSION:
            raise ValueError(f"call settings version {d['v']!r}; this iterate reads {_VERSION}")
        if "max_tokens" not in d:
            raise ValueError("call settings with no max_tokens")
        max_tokens = d["max_tokens"]
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError(f"call settings max_tokens must be 1 or more, got {max_tokens!r}")
        temperature = d.get("temperature", 0.0)
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, int | float)
        ):
            raise ValueError(f"call settings temperature must be a number, got {temperature!r}")
        effort = d.get("effort")
        if effort is not None and not isinstance(effort, str):
            raise ValueError(f"call settings effort must be text, got {effort!r}")
        thinking = d.get("thinking")
        if thinking is not None and thinking not in _THINKING:
            raise ValueError(f"call settings thinking must be one of {_THINKING}, got {thinking!r}")
        tool = d.get("tool", "forced")
        if tool not in _TOOL:
            raise ValueError(f"call settings tool must be one of {_TOOL}, got {tool!r}")
        strict = d.get("strict", False)
        if not isinstance(strict, bool):
            raise ValueError(f"call settings strict must be true or false, got {strict!r}")
        return cls(
            max_tokens=max_tokens,
            # A float always, so one setting renders the same bytes in a cache key.
            temperature=None if temperature is None else float(temperature),
            effort=effort,
            thinking=thinking if isinstance(thinking, str) else None,
            tool=str(tool),
            strict=strict,
        )

    def key_fields(self, legacy: CallSettings) -> dict[str, object]:
        """The fields that differ from ``legacy``, for the answer-cache key."""
        mine, theirs = self.as_dict(), legacy.as_dict()
        return {name: value for name, value in mine.items() if value != theirs[name]}

    def describe(self, *, names_tool: bool = True) -> str:
        """The settings in a few words, for the start line. ``names_tool`` False leaves
        out the answer tool, for a wire that takes no tool_choice."""
        parts: list[str] = []
        if names_tool:
            parts.append(f"tool {self.tool}" + (" (strict)" if self.strict else ""))
        effort = None if self.effort == "none" else self.effort
        if self.thinking == "adaptive":
            parts.append("thinks first" + (f" at effort {effort}" if effort else ""))
        elif self.thinking == "between_tools":
            parts.append("thinks only between tool calls")
        elif self.thinking == "disabled":
            parts.append("thinking off")
        elif effort is not None:
            parts.append(f"effort {effort}")
        else:
            parts.append("thinking left to the model")
        parts.append(f"up to {self.max_tokens:,} token{'' if self.max_tokens == 1 else 's'}")
        if self.temperature is not None:
            parts.append(f"temperature {self.temperature:g}")
        return ", ".join(parts)


def legacy(
    provider: str, model: str, cap: int, *, like: CallSettings | None = None
) -> CallSettings:
    """The request Day 7 sent: what a cache key leaves out of its call field, and what a
    notebook delivered before Day 8, which has no settings, sends.

    Day 7 called four Claude models, read here off the settings ``like`` asks with:
    Haiku 4.5, which thinks only when asked, got a temperature of 0, and the three that
    think by default had thinking turned off. With no ``like``, a Claude gets the second,
    which Haiku 4.5 takes too."""
    if provider == "ollama":
        return CallSettings(max_tokens=cap, thinking="disabled")
    if provider != "anthropic":
        return CallSettings(max_tokens=cap)
    if like is not None and like.thinking is None and like.effort in (None, "none"):
        return CallSettings(max_tokens=cap, temperature=0.0)
    return CallSettings(max_tokens=cap, temperature=None, thinking="disabled")


@dataclass(frozen=True)
class ModelRules:
    """What one model takes in a request. ``efforts`` lowest first; ``levels_known``
    when they were read from the model's own record, so a level it lacks is its own.
    ``thinking_off`` disabled with no ``efforts`` and ``levels_known`` is a model that
    thinks or not, at no level. ``own_temperature`` is the one the model is served at
    when none is sent, where its provider says."""

    efforts: tuple[str, ...] = ()
    thinking_off: ThinkingOff = "not_needed"
    temperature: TemperatureRule = "always"
    max_output: int | None = None
    source: str = ""
    levels_known: bool = False
    lifecycle: str | None = None
    retires_at: date | None = None
    default_effort: str | None = None
    own_temperature: float | None = None


@dataclass(frozen=True)
class Thinks:
    """How a model thinks, as its provider's own free record says: whether it thinks at
    all, its levels lowest first (none left out), whether thinking can be turned off
    (None where the record does not say), the level it thinks at when none is asked,
    the most it writes, and whether the levels were ``listed`` by the record or are the
    API's own list. ``source`` names the record."""

    reasons: bool = False
    efforts: tuple[str, ...] = ()
    takes_none: bool | None = None
    default: str | None = None
    max_output: int | None = None
    listed: bool = False
    source: str = ""
    own_temperature: float | None = None


class SettingsRefused(ValueError):  # noqa: N818
    """Settings the model cannot be called with. The message says why."""


def rules_for_run(
    provider: str,
    model: str,
    *,
    card: Mapping[str, Any] | None = None,
    thinks: Thinks | None = None,
) -> ModelRules:
    """What the model takes, as far as iterate knows before any call. A Claude model's
    rules are read from its Models API record, ``card``, and with none it is refused.
    Every other provider's from ``thinks``, what its own free record says of how the
    model thinks: OpenAI's model page, Groq's and Together's reasoning pages, DeepSeek's
    model list, Ollama's /api/show. With none, or for a model that does not think, the
    model is called as one that does not, and Ollama with its thinking off."""
    if provider == "anthropic":
        if card is None:
            raise SettingsRefused(
                f"iterate reads how to call {model} from Anthropic's Models API, and no "
                "record of it was read"
            )
        from iterate.llm.claude_models import from_card

        return from_card(card)
    if provider == "ollama" and (thinks is None or not thinks.reasons):
        # Thinking off, as iterate's Ollama client has always sent it.
        return ModelRules(
            thinking_off="disabled",
            source="iterate's Ollama client",
            own_temperature=thinks.own_temperature if thinks is not None else None,
        )
    if thinks is None or not thinks.reasons:
        return ModelRules()
    if provider == "deepseek":
        # Its own switch turns thinking off, which its list of levels leaves out.
        thinks = replace(thinks, takes_none=True)
    return _thinking_rules(provider, thinks)


def _thinking_rules(provider: str, thinks: Thinks) -> ModelRules:
    off: ThinkingOff = "disabled" if thinks.takes_none else "cannot"
    # An OpenAI page that names no level (gpt-6.2's): the API's own list, the lowest asked
    # first, and a level the model refuses is the probe's free 400. Another provider's
    # model with none listed is sent no effort and thinks at its own.
    efforts = thinks.efforts or (
        EFFORTS[1:] if provider == "openai" and not thinks.takes_none else ()
    )
    temperature = _TEMPERATURE.get(provider, "always")
    if temperature == "off_only" and off == "cannot":
        temperature = "never"
    return ModelRules(
        efforts=tuple(level for level in EFFORTS if level != "none" and level in efforts),
        thinking_off=off,
        temperature=temperature,
        max_output=thinks.max_output,
        source=thinks.source,
        levels_known=thinks.listed,
        default_effort=thinks.default,
        own_temperature=thinks.own_temperature,
    )


# OpenAI's reasoning models take a temperature at effort none only, and DeepSeek ignores
# one while it thinks; every other provider's model takes one on every request.
_TEMPERATURE: dict[str, TemperatureRule] = {"openai": "off_only", "deepseek": "off_only"}


def temperature_for(rules: ModelRules, thinking: str | None) -> float | None:
    """The temperature a request at ``thinking`` sends: 0 where the model takes one
    then, None where it takes none."""
    if rules.temperature == "always":
        return 0.0
    if rules.temperature == "off_only" and thinking in (None, "disabled"):
        return 0.0
    return None


@dataclass(frozen=True)
class AskedSettings:
    """What the flags ask for. None: the run's default."""

    max_tokens: int | None = None
    effort: str | None = None


def resolve(
    asked: AskedSettings, rules: ModelRules, *, default_cap: int, think_cap: int
) -> CallSettings:
    """The settings a run calls the model with, or SettingsRefused.

    With no effort asked, thinking is off where the model can turn it off, and the model
    thinks at the lowest effort it takes where it cannot. Thinking off forces the answer
    tool, except with between_tools, which thinks between tool calls and so takes no
    forced tool. A model that thinks first is asked with tool_choice auto and a strict
    answer tool. Every shape with tool_choice auto is given ``think_cap`` tokens unless
    the flag gives a cap, since the model may write before it calls the tool; a forced
    tool gets ``default_cap``.
    """
    effort = asked.effort
    if effort not in (None, "none"):
        if effort not in rules.efforts:
            raise SettingsRefused(f"--target-effort {effort}: {_levels_taken(rules)}")
        if rules.thinking_off == "not_needed":
            # It has no adaptive thinking: the effort alone is sent, thinking stays off.
            return CallSettings(
                max_tokens=_cap(asked, rules, default_cap),
                temperature=temperature_for(rules, None),
                effort=effort,
            )
        return _thinks_first(asked, rules, think_cap, effort)
    if rules.thinking_off == "cannot":
        if effort == "none":
            lowest = (
                f"; the lowest effort it takes is {rules.efforts[0]}"
                if rules.efforts
                else "; no effort it takes is known"
            )
            raise SettingsRefused(
                f"--target-effort none: this model cannot turn its thinking off{lowest}"
            )
        return _thinks_first(asked, rules, think_cap, rules.efforts[0] if rules.efforts else None)
    between = rules.thinking_off == "between_tools"
    thinking = None if rules.thinking_off == "not_needed" else rules.thinking_off
    return CallSettings(
        max_tokens=_cap(asked, rules, think_cap if between else default_cap),
        temperature=temperature_for(rules, thinking),
        thinking=thinking,
        tool="auto" if between else "forced",
        strict=between,
    )


def _levels_taken(rules: ModelRules) -> str:
    if rules.efforts:
        off = " or none" if rules.thinking_off != "cannot" else ""
        return f"this model takes {', '.join(rules.efforts)}{off}"
    if rules.thinking_off == "cannot":
        return "its provider lists no effort level for this model, which thinks at its own"
    if rules.levels_known:
        return "this model takes no effort level, only none"
    return "no effort level of this model is known to iterate, so only none is taken"


def _thinks_first(
    asked: AskedSettings, rules: ModelRules, think_cap: int, effort: str | None
) -> CallSettings:
    return CallSettings(
        max_tokens=_cap(asked, rules, think_cap),
        temperature=temperature_for(rules, "adaptive"),
        effort=effort,
        thinking="adaptive",
        tool="auto",
        strict=True,
    )


def tool_left_to_model(
    settings: CallSettings, asked: AskedSettings, rules: ModelRules, *, think_cap: int
) -> CallSettings:
    """``settings`` with tool_choice auto and a strict answer tool, for a model that does
    not take the tool forced, and the room every shape with tool_choice auto gets, or
    SettingsRefused."""
    return replace(settings, tool="auto", strict=True, max_tokens=_cap(asked, rules, think_cap))


def lower_effort_taken(settings: CallSettings, rules: ModelRules | None = None) -> bool:
    """Whether a lower --target-effort is one the model takes: the settings think first,
    and a level under theirs is listed, or none where the model can turn thinking off.
    With no ``rules``, as in a kernel, only a level above low counts."""
    if settings.thinking != "adaptive" or settings.effort not in EFFORTS:
        return False
    if rules is None:
        return EFFORTS.index(settings.effort) > EFFORTS.index("low")
    if rules.thinking_off != "cannot":
        return True
    return settings.effort in rules.efforts and rules.efforts.index(settings.effort) > 0


# The room each level gets in the settings search: a level thinks longer than the one
# below it.
LEVEL_CAPS = {"low": 512, "medium": 1024, "high": 2048}
ABOVE_HIGH_CAP = 4096
# A probe the cap cut is asked once more with this many times the room.
CUT_RAISE = 4
# An answer no probe measured, at the lowest level a model thinks at; each level above
# doubles it, never past the level's cap.
LOWEST_THINKING_ANSWER = 128.0


def level_of(settings: CallSettings) -> str:
    """The level a request thinks at, in one word: off, an effort level, between (tool
    calls, at the model's own level), or on (at the model's own level)."""
    effort = None if settings.effort in (None, "none") else settings.effort
    if settings.thinking == "between_tools":
        return effort or "between"
    if settings.thinking == "adaptive":
        return effort or "on"
    if settings.thinking == "disabled" or settings.effort == "none":
        return "off"
    return effort or "off"


def label(settings: CallSettings) -> str:
    """The setting in a few words, for a leaderboard: effort high, thinking off."""
    effort = None if settings.effort in (None, "none") else settings.effort
    if settings.thinking == "between_tools":
        return "between tool calls" + (f", effort {effort}" if effort else "")
    if settings.thinking == "adaptive":
        return f"effort {effort}" if effort else "thinking on"
    if effort is not None:
        return f"effort {effort}"
    if settings.thinking == "disabled" or settings.effort == "none":
        return "thinking off"
    return "its one setting"


def thinks(settings: CallSettings) -> bool:
    """Whether a request lets the model think before it answers."""
    return settings.thinking in ("adaptive", "between_tools") or settings.effort not in (
        None,
        "none",
    )


def level_cap(level: str, *, rules: ModelRules, asked: AskedSettings, think_cap: int) -> int | None:
    """The room a level is given in the settings search, or None where the model writes
    less than the level needs. A pinned --target-max-tokens is every level's room.

    A ``think_cap`` above THINK_CAP is free text's: each level's room THINK_CAP_FREE_TEXT
    over THINK_CAP times over, less what ``think_cap`` is under THINK_CAP_FREE_TEXT, the
    tokens its answer cap, sized from the training answers, saves. Only the answer's part
    shrinks: the room to think is the same at every level."""
    if asked.max_tokens is not None:
        return asked.max_tokens
    room = LEVEL_CAPS.get(level, LEVEL_CAPS["medium"] if level == "on" else ABOVE_HIGH_CAP)
    if think_cap > THINK_CAP:
        room = room * (THINK_CAP_FREE_TEXT // THINK_CAP) - (THINK_CAP_FREE_TEXT - think_cap)
    if rules.max_output is not None:
        room = min(room, rules.max_output)
    return room if room >= 1 else None


def level_answer(settings: CallSettings, rules: ModelRules) -> float | None:
    """The tokens an answer at a thinking level is taken to be where no probe measured
    one: 128 at the model's lowest level, doubling per level above, never past the
    level's cap. A request that names no level thinks at the model's own default one.
    None for a request that does not think, sized as before."""
    if not thinks(settings):
        return None
    level = level_of(settings)
    if level in ("between", "on") and rules.efforts:
        level = rules.default_effort or "high"
    levels = rules.efforts or tuple(e for e in EFFORTS if e != "none")
    steps = levels.index(level) if level in levels else 0
    return min(LOWEST_THINKING_ANSWER * float(2**steps), float(settings.max_tokens))


def settings_list(
    starting: CallSettings,
    rules: ModelRules,
    asked: AskedSettings,
    *,
    think_cap: int,
) -> tuple[list[CallSettings], list[CallSettings]]:
    """Every setting the settings search asks of one model, the starting one first, then
    each level up to high, cheapest first; and the levels above high, in order, each
    asked only while the one below leads the model. A pinned --target-effort leaves the
    starting setting alone. Thinking off with an effort level is not asked (a forced
    answer has nothing for effort to shorten), so neither is Anthropic's documented 400
    of thinking off above high; thinking between tool calls is asked only below high,
    which leaves out its documented 400 above high, and never at the model's own default
    level, the request the starting setting sends with no effort."""
    if asked.effort is not None:
        return [starting], []
    off = rules.thinking_off
    if off == "not_needed" or (off == "cannot" and not rules.efforts):
        return [starting], []
    dropped = starting.temperature is None and temperature_for(rules, starting.thinking) is not None

    def at(thinking: str, effort: str | None) -> CallSettings | None:
        room = level_cap(effort or "on", rules=rules, asked=asked, think_cap=think_cap)
        if room is None:
            return None
        return CallSettings(
            max_tokens=room,
            temperature=None if dropped else temperature_for(rules, thinking),
            effort=effort,
            thinking=thinking,
            tool="auto",
            strict=True,
        )

    high = EFFORTS.index("high")
    below = [e for e in rules.efforts if EFFORTS.index(e) <= high]
    above = [e for e in rules.efforts if EFFORTS.index(e) > high]
    wanted: list[CallSettings | None] = []
    if off == "between_tools":
        default = rules.default_effort or "high"
        wanted += [at("between_tools", e) for e in below if e != default]
    if rules.efforts:
        wanted += [at("adaptive", e) for e in below]
    elif off == "disabled" and rules.levels_known:
        wanted.append(at("adaptive", None))
    upper = [at("adaptive", e) for e in above]
    seen = {_shape(starting)}
    kept: list[CallSettings] = [starting]
    for found in wanted:
        if found is not None and _shape(found) not in seen:
            seen.add(_shape(found))
            kept.append(found)
    return kept, [found for found in upper if found is not None and _shape(found) not in seen]


def screen_thinking(
    starting: CallSettings, rules: ModelRules, asked: AskedSettings, *, think_cap: int
) -> CallSettings | None:
    """The one thinking setting the model screen asks a model beside the one it starts
    at: the lowest level it thinks at up to high, with that level's room, an on/off
    model's at medium's, as the settings search would ask it. None where the effort is
    pinned, where the model cannot turn thinking off or does not think, or where the
    setting it starts at already thinks."""
    if asked.effort is not None or rules.thinking_off != "disabled" or thinks(starting):
        return None
    low, _ = settings_list(starting, rules, asked, think_cap=think_cap)
    return next((found for found in low[1:] if found.thinking == "adaptive"), None)


def shape(settings: CallSettings) -> tuple[str | None, str | None]:
    """How a setting thinks, whatever its room: its thinking and its effort."""
    return _shape(settings)


def _shape(settings: CallSettings) -> tuple[str | None, str | None]:
    return settings.thinking, None if settings.effort == "none" else settings.effort


def raised(settings: CallSettings, rules: ModelRules, asked: AskedSettings) -> CallSettings | None:
    """``settings`` with CUT_RAISE times the room, for a probe the cap cut: None where
    the room is pinned by --target-max-tokens or the model writes no more."""
    if asked.max_tokens is not None:
        return None
    room = settings.max_tokens * CUT_RAISE
    if rules.max_output is not None:
        room = min(room, rules.max_output)
    return replace(settings, max_tokens=room) if room > settings.max_tokens else None


def _cap(asked: AskedSettings, rules: ModelRules, default: int) -> int:
    max_tokens = asked.max_tokens if asked.max_tokens is not None else default
    if max_tokens < 1:
        raise SettingsRefused(f"--target-max-tokens is tokens of 1 or more, got {max_tokens}")
    if rules.max_output is not None and max_tokens > rules.max_output:
        if asked.max_tokens is not None:
            raise SettingsRefused(
                f"--target-max-tokens {max_tokens}: this model writes at most "
                f"{rules.max_output} tokens"
            )
        raise SettingsRefused(
            f"an answer allowed {max_tokens} tokens is more than the {rules.max_output} this "
            f"model writes; pass --target-max-tokens {rules.max_output} or less"
        )
    return max_tokens


__all__ = [
    "ABOVE_HIGH_CAP",
    "CUT_RAISE",
    "EFFORTS",
    "LEVEL_CAPS",
    "LOWEST_THINKING_ANSWER",
    "THINK_CAP",
    "THINK_CAP_FREE_TEXT",
    "AskedSettings",
    "CallSettings",
    "ModelRules",
    "SettingsRefused",
    "TemperatureRule",
    "ThinkingOff",
    "Thinks",
    "label",
    "legacy",
    "level_answer",
    "level_cap",
    "level_of",
    "lower_effort_taken",
    "raised",
    "resolve",
    "rules_for_run",
    "screen_thinking",
    "settings_list",
    "shape",
    "temperature_for",
    "thinks",
    "tool_left_to_model",
]
