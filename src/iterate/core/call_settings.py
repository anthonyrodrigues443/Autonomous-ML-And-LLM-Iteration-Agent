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
# The room for a label or a number, and for free text, where the model calls the answer
# tool itself and so may think or write before it calls it.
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
    "EFFORTS",
    "THINK_CAP",
    "THINK_CAP_FREE_TEXT",
    "AskedSettings",
    "CallSettings",
    "ModelRules",
    "SettingsRefused",
    "TemperatureRule",
    "ThinkingOff",
    "Thinks",
    "legacy",
    "lower_effort_taken",
    "resolve",
    "rules_for_run",
    "temperature_for",
    "tool_left_to_model",
]
