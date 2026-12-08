"""The settings of one call to the model under test, and the rules that decide them.

Read on the host before the archive and in the kernel from meta.json, so it imports
no SDK.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Literal

from iterate.llm.claude_models import rules_for

if TYPE_CHECKING:
    from collections.abc import Mapping

EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
THINK_CAP = 1024
THINK_CAP_FREE_TEXT = 2048
ThinkingOff = Literal["not_needed", "disabled", "between_tools", "cannot"]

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

    def describe(self) -> str:
        unit = "token" if self.max_tokens == 1 else "tokens"
        parts = [f"answers in up to {self.max_tokens} {unit}"]
        effort = None if self.effort == "none" else self.effort
        if self.thinking == "disabled":
            parts.append("thinking off")
        elif self.thinking is None and effort is None:
            parts.append("thinking left to the model")
        elif self.thinking == "between_tools":
            parts.append("thinking only between tool calls")
        elif self.thinking == "adaptive":
            parts.append("thinking on")
        if effort is not None:
            parts.append(f"effort {effort}")
        if self.tool == "auto":
            parts.append("answer tool not forced")
        if self.strict:
            parts.append("strict answer tool")
        parts.append(
            "temperature not sent"
            if self.temperature is None
            else f"temperature {self.temperature:g}"
        )
        return ", ".join(parts)


def legacy(provider: str, model: str, cap: int) -> CallSettings:
    """The request Day 7 sent this model: what a cache key leaves out of its call
    field."""
    if provider == "ollama":
        return CallSettings(max_tokens=cap, thinking="disabled")
    if provider != "anthropic":
        return CallSettings(max_tokens=cap)
    rules = rules_for(model)
    return CallSettings(
        max_tokens=cap,
        temperature=0.0 if rules.temperature else None,
        thinking="disabled" if rules.disable_thinking else None,
        tool="forced" if rules.force_tool else "auto",
    )


@dataclass(frozen=True)
class ModelRules:
    """What one model takes in a request. ``efforts`` lowest first."""

    efforts: tuple[str, ...] = ()
    thinking_off: ThinkingOff = "not_needed"
    takes_temperature: bool = True
    max_output: int | None = None
    source: str = ""


def rules_for_run(provider: str, model: str) -> ModelRules:
    """What the model takes, as far as iterate knows before any call."""
    if provider == "ollama":
        # Its own client always sends think=False.
        return ModelRules(thinking_off="disabled", source="iterate's Ollama client")
    if provider != "anthropic":
        return ModelRules()
    return ModelRules(
        thinking_off="disabled" if rules_for(model).disable_thinking else "not_needed",
        # Claude is never sent a temperature, Haiku 4.5 included.
        takes_temperature=False,
        source="iterate's list of Claude models",
    )


@dataclass(frozen=True)
class AskedSettings:
    """What the flags ask for. None: the run's default."""

    max_tokens: int | None = None
    effort: str | None = None


class SettingsRefused(ValueError):  # noqa: N818
    """Settings the model cannot be called with. The message says why."""


def resolve(
    asked: AskedSettings, rules: ModelRules, *, default_cap: int, think_cap: int
) -> CallSettings:
    """The settings a run calls the model with, or SettingsRefused.

    ``think_cap`` is the room a thinking model gets, once an effort above none is taken.
    """
    if asked.effort not in (None, "none"):
        raise SettingsRefused(f"--target-effort {asked.effort}: only none is taken for now")
    if rules.thinking_off == "cannot":
        flag = "--target-effort none: " if asked.effort == "none" else ""
        lowest = (
            f"; the lowest effort it takes is {rules.efforts[0]}"
            if rules.efforts
            else "; no effort it takes is known"
        )
        raise SettingsRefused(f"{flag}this model cannot turn its thinking off{lowest}")
    max_tokens = asked.max_tokens if asked.max_tokens is not None else default_cap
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
    return CallSettings(
        max_tokens=max_tokens,
        temperature=0.0 if rules.takes_temperature else None,
        thinking=rules.thinking_off if rules.thinking_off != "not_needed" else None,
    )


__all__ = [
    "EFFORTS",
    "THINK_CAP",
    "THINK_CAP_FREE_TEXT",
    "AskedSettings",
    "CallSettings",
    "ModelRules",
    "SettingsRefused",
    "ThinkingOff",
    "legacy",
    "resolve",
    "rules_for_run",
]
