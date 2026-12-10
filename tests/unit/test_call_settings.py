"""The settings of a call to the model under test: the object, Day 7's request, the
rules a model takes, and the resolve step the flags go through. A Claude model's rules
come from its Models API record, the ones kept in tests/fixtures."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from iterate.core.call_settings import (
    EFFORTS,
    THINK_CAP,
    THINK_CAP_FREE_TEXT,
    AskedSettings,
    CallSettings,
    ModelRules,
    SettingsRefused,
    legacy,
    resolve,
    rules_for_run,
)
from iterate.schemas.llm import Message, ToolSpec
from tests.unit.card_fixtures import card

pytestmark = pytest.mark.unit

_OPENAI_WIRE = ("openai", "groq", "together", "deepseek", "vllm", "openai-compatible")
_THINKING_OFF = ("claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5")
_TOOL = ToolSpec(
    name="answer",
    description="The answer",
    parameters={
        "type": "object",
        "properties": {"value": {"type": "string", "enum": ["ironic", "not ironic"]}},
        "required": ["value"],
    },
)
_ASK = [
    Message(role="system", content="Say whether the tweet is ironic."),
    Message(role="user", content="love waiting 3 hours at the dentist"),
]


def _resolved(
    provider: str, model: str, *, cap: int = 64, asked: AskedSettings | None = None
) -> CallSettings:
    return resolve(
        asked or AskedSettings(),
        rules_for_run(provider, model, card=card(model) if provider == "anthropic" else None),
        default_cap=cap,
        think_cap=THINK_CAP,
    )


# ─── the object ──────────────────────────────────────────────────────────────


def test_the_defaults_are_day_7s_request_on_a_provider_that_takes_temperature() -> None:
    settings = CallSettings(max_tokens=64)

    assert settings == CallSettings(
        max_tokens=64, temperature=0.0, effort=None, thinking=None, tool="forced", strict=False
    )


def test_as_dict_holds_every_field_and_the_version_in_sorted_order() -> None:
    settings = CallSettings(max_tokens=64)

    assert json.dumps(settings.as_dict()) == (
        '{"effort": null, "max_tokens": 64, "strict": false, "temperature": 0.0, '
        '"thinking": null, "tool": "forced", "v": 1}'
    )


@pytest.mark.parametrize(
    "settings",
    [
        CallSettings(max_tokens=64),
        CallSettings(max_tokens=512, temperature=None, thinking="disabled"),
        CallSettings(
            max_tokens=512,
            temperature=None,
            effort="low",
            thinking="adaptive",
            tool="auto",
            strict=True,
        ),
        CallSettings(max_tokens=2048, temperature=0.7, thinking="between_tools"),
    ],
)
def test_settings_come_back_the_same_through_a_dict_and_through_json(
    settings: CallSettings,
) -> None:
    assert CallSettings.from_dict(settings.as_dict()) == settings
    assert CallSettings.from_dict(json.loads(json.dumps(settings.as_dict()))) == settings


def test_settings_are_frozen_and_hashable() -> None:
    settings = CallSettings(max_tokens=64)

    assert {settings, CallSettings(max_tokens=64)} == {settings}
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.max_tokens = 128  # type: ignore[misc]


def test_an_unknown_key_is_refused_by_name() -> None:
    written = CallSettings(max_tokens=64).as_dict() | {"top_p": 0.9}

    with pytest.raises(ValueError, match="top_p"):
        CallSettings.from_dict(written)


def test_a_version_this_iterate_does_not_read_is_refused() -> None:
    with pytest.raises(ValueError, match="version 2"):
        CallSettings.from_dict(CallSettings(max_tokens=64).as_dict() | {"v": 2})


def test_settings_with_no_cap_are_refused() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        CallSettings.from_dict({"v": 1, "temperature": 0.0})


@pytest.mark.parametrize(
    "field",
    [
        {"max_tokens": 0},
        {"max_tokens": -1},
        {"max_tokens": True},
        {"max_tokens": "64"},
        {"max_tokens": 64.0},
        {"temperature": "0"},
        {"temperature": False},
        {"effort": 1},
        {"thinking": "enabled"},
        {"tool": "required"},
        {"strict": "yes"},
    ],
)
def test_a_value_of_the_wrong_kind_is_refused(field: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=next(iter(field))):
        CallSettings.from_dict(CallSettings(max_tokens=64).as_dict() | field)


def test_a_whole_number_temperature_is_read_as_the_same_setting_in_the_same_bytes() -> None:
    read = CallSettings.from_dict({"max_tokens": 64, "temperature": 1})

    assert repr(read.temperature) == "1.0"
    assert json.dumps(read.as_dict()) == json.dumps(
        CallSettings(max_tokens=64, temperature=1.0).as_dict()
    )


# ─── the fields a cache key gains ────────────────────────────────────────────


def test_settings_equal_to_day_7s_add_nothing_to_the_key() -> None:
    assert CallSettings(max_tokens=64).key_fields(CallSettings(max_tokens=64)) == {}


def test_a_different_cap_adds_only_the_cap() -> None:
    settings = CallSettings(max_tokens=128)

    assert settings.key_fields(CallSettings(max_tokens=64)) == {"max_tokens": 128}


def test_a_temperature_not_sent_adds_only_the_temperature() -> None:
    settings = CallSettings(max_tokens=64, temperature=None)

    assert settings.key_fields(CallSettings(max_tokens=64)) == {"temperature": None}


def test_every_field_that_differs_is_added_with_this_requests_value() -> None:
    settings = CallSettings(
        max_tokens=512,
        temperature=None,
        effort="low",
        thinking="adaptive",
        tool="auto",
        strict=True,
    )

    assert settings.key_fields(CallSettings(max_tokens=64)) == {
        "effort": "low",
        "max_tokens": 512,
        "strict": True,
        "temperature": None,
        "thinking": "adaptive",
        "tool": "auto",
    }


@pytest.mark.parametrize("cap", [64, 512])
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        *[(provider, "some-model") for provider in _OPENAI_WIRE],
        ("ollama", "gemma4:12b"),
        *[("anthropic", model) for model in _THINKING_OFF],
        ("anthropic", "claude-haiku-5-5-20261120"),
    ],
)
def test_a_run_with_no_flags_keeps_day_7s_key(provider: str, model: str, cap: int) -> None:
    settings = _resolved(provider, model, cap=cap)

    assert settings.key_fields(legacy(provider, model, cap, like=settings)) == {}


def test_haiku_4_5_leaves_day_7s_cache_since_it_is_no_longer_sent_a_temperature() -> None:
    settings = _resolved("anthropic", "claude-haiku-4-5")

    assert settings.key_fields(legacy("anthropic", "claude-haiku-4-5", 64, like=settings)) == {
        "temperature": None
    }


@pytest.mark.parametrize(
    ("model", "changed"),
    [
        (
            "claude-sonnet-5-5",
            {"max_tokens": THINK_CAP, "thinking": "between_tools", "tool": "auto", "strict": True},
        ),
        (
            "claude-opus-5-5",
            {
                "max_tokens": THINK_CAP,
                "effort": "low",
                "thinking": "adaptive",
                "tool": "auto",
                "strict": True,
            },
        ),
    ],
)
def test_a_model_day_7_never_called_is_filed_under_its_own_settings(
    model: str, changed: dict[str, object]
) -> None:
    settings = _resolved("anthropic", model)

    assert settings.key_fields(legacy("anthropic", model, 64, like=settings)) == changed


def test_a_cap_given_by_flag_changes_the_key() -> None:
    settings = _resolved("ollama", "gemma4:12b", asked=AskedSettings(max_tokens=128))

    assert settings.key_fields(legacy("ollama", "gemma4:12b", 64)) == {"max_tokens": 128}


# ─── Day 7's request ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-haiku-4-5-20251001"])
def test_day_7_sent_haiku_4_5_temperature_zero_and_forced_the_tool(model: str) -> None:
    """Read off its settings, not its name: a model that thinks only when asked."""
    like = _resolved("anthropic", model)

    assert legacy("anthropic", model, 64, like=like) == CallSettings(
        max_tokens=64, temperature=0.0, thinking=None, tool="forced"
    )


@pytest.mark.parametrize("model", _THINKING_OFF)
def test_day_7_turned_thinking_off_and_sent_no_temperature_to_the_newer_claudes(
    model: str,
) -> None:
    expected = CallSettings(max_tokens=64, temperature=None, thinking="disabled", tool="forced")

    assert legacy("anthropic", model, 64, like=_resolved("anthropic", model)) == expected
    assert legacy("anthropic", model, 64) == expected


@pytest.mark.parametrize("provider", _OPENAI_WIRE)
def test_day_7_sent_every_other_provider_temperature_zero(provider: str) -> None:
    assert legacy(provider, "any-model", 512) == CallSettings(
        max_tokens=512, temperature=0.0, thinking=None, tool="forced"
    )


def test_day_7_sent_ollama_temperature_zero_with_thinking_off() -> None:
    assert legacy("ollama", "any-model", 512) == CallSettings(
        max_tokens=512, temperature=0.0, thinking="disabled", tool="forced"
    )


def _from_messages_api(params: dict[str, Any]) -> CallSettings:
    return CallSettings(
        max_tokens=params["max_tokens"],
        temperature=params.get("extra_body", {}).get("temperature", params.get("temperature")),
        thinking=params.get("thinking", {}).get("type"),
        tool="forced" if params["tool_choice"]["type"] == "tool" else "auto",
    )


@pytest.mark.parametrize("cap", [64, 512])
@pytest.mark.parametrize(
    "model",
    [
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
        *_THINKING_OFF,
    ],
)
def test_a_notebook_with_no_settings_sends_claude_the_legacy_request(
    monkeypatch: pytest.MonkeyPatch, model: str, cap: int
) -> None:
    """A notebook delivered before Day 8 passes no settings: Claude is sent Day 7's
    request with thinking off, Haiku 4.5 too, and never a temperature."""
    pytest.importorskip("anthropic")
    from iterate.llm.anthropic_client import AnthropicClient

    client = AnthropicClient(model=model, api_key="sk-ant-test-key")
    sent: list[dict[str, Any]] = []

    def create(**params: Any) -> Any:
        sent.append(params)
        return SimpleNamespace(content=[], stop_reason="end_turn", model=model, usage=None)

    monkeypatch.setattr(client._client.messages, "create", create)
    client.chat(_ASK, tools=[_TOOL], temperature=0.0, max_tokens=cap)

    (params,) = sent
    assert _from_messages_api(params) == legacy("anthropic", model, cap)
    assert not {"temperature", "extra_body"} & set(params)


# ─── the rules a model takes ─────────────────────────────────────────────────


@pytest.mark.parametrize("model", _THINKING_OFF)
def test_a_claude_that_thinks_by_default_is_turned_off_and_takes_no_temperature(
    model: str,
) -> None:
    rules = rules_for_run("anthropic", model, card=card(model))

    assert rules.thinking_off == "disabled"
    assert rules.temperature == "never"
    assert rules.efforts == ("low", "medium", "high", "xhigh", "max")
    assert rules.max_output == 128_000


def test_haiku_4_5_needs_no_thinking_turned_off_and_takes_no_temperature_either() -> None:
    rules = rules_for_run("anthropic", "claude-haiku-4-5", card=card("claude-haiku-4-5"))

    assert rules.thinking_off == "not_needed"
    assert rules.temperature == "never"
    assert rules.efforts == ()


def test_a_claude_with_no_record_is_refused_with_the_reason() -> None:
    with pytest.raises(SettingsRefused, match="Models API, and no record of it was read"):
        rules_for_run("anthropic", "claude-haiku-5-5")


@pytest.mark.parametrize("provider", _OPENAI_WIRE)
def test_every_other_provider_takes_temperature_and_needs_nothing_turned_off(
    provider: str,
) -> None:
    assert rules_for_run(provider, "any-model") == ModelRules()
    assert ModelRules().thinking_off == "not_needed"
    assert ModelRules().temperature == "always"
    assert ModelRules().levels_known is False


def test_ollama_takes_temperature_and_its_thinking_is_turned_off() -> None:
    rules = rules_for_run("ollama", "qwen3:8b")

    assert (rules.thinking_off, rules.temperature) == ("disabled", "always")


def test_rules_for_claude_say_where_they_came_from() -> None:
    rules = rules_for_run("anthropic", "claude-haiku-5-5", card=card("claude-haiku-5-5"))

    assert rules.source == "the Models API"


# ─── resolve ─────────────────────────────────────────────────────────────────


def test_no_flags_on_a_provider_that_takes_temperature_is_day_7s_request() -> None:
    settings = resolve(AskedSettings(), ModelRules(), default_cap=64, think_cap=THINK_CAP)

    assert settings == CallSettings(
        max_tokens=64, temperature=0.0, effort=None, thinking=None, tool="forced", strict=False
    )


def test_no_flags_on_free_text_takes_the_free_text_cap() -> None:
    settings = resolve(
        AskedSettings(), ModelRules(), default_cap=512, think_cap=THINK_CAP_FREE_TEXT
    )

    assert settings.max_tokens == 512


@pytest.mark.parametrize("model", _THINKING_OFF)
def test_no_flags_on_a_claude_that_thinks_turns_thinking_off_and_sends_no_temperature(
    model: str,
) -> None:
    assert _resolved("anthropic", model) == CallSettings(
        max_tokens=64, temperature=None, thinking="disabled", tool="forced"
    )


def test_a_model_whose_lowest_setting_is_between_tools_gets_it_with_a_strict_auto_tool() -> None:
    """It thinks between tool calls, so a forced tool is not taken, and with the tool its
    own to call it gets the room a model that thinks first gets."""
    rules = ModelRules(thinking_off="between_tools", temperature="never")

    settings = resolve(AskedSettings(), rules, default_cap=64, think_cap=THINK_CAP)

    assert settings == CallSettings(
        max_tokens=THINK_CAP,
        temperature=None,
        thinking="between_tools",
        tool="auto",
        strict=True,
    )


def test_a_between_tools_model_gets_the_free_text_room_on_free_text() -> None:
    rules = ModelRules(thinking_off="between_tools", temperature="never")

    settings = resolve(AskedSettings(), rules, default_cap=512, think_cap=THINK_CAP_FREE_TEXT)

    assert (settings.max_tokens, settings.tool) == (THINK_CAP_FREE_TEXT, "auto")


def test_a_between_tools_model_takes_the_cap_the_flag_gives() -> None:
    rules = ModelRules(thinking_off="between_tools", temperature="never")

    settings = resolve(AskedSettings(max_tokens=64), rules, default_cap=64, think_cap=THINK_CAP)

    assert (settings.max_tokens, settings.tool) == (64, "auto")


def test_a_cap_given_by_flag_is_the_cap() -> None:
    settings = resolve(
        AskedSettings(max_tokens=128), ModelRules(), default_cap=64, think_cap=THINK_CAP
    )

    assert settings.max_tokens == 128


def test_a_cap_at_the_models_limit_is_taken() -> None:
    settings = resolve(
        AskedSettings(max_tokens=4096),
        ModelRules(max_output=4096),
        default_cap=64,
        think_cap=THINK_CAP,
    )

    assert settings.max_tokens == 4096


def test_a_cap_above_the_models_limit_is_refused_naming_the_limit() -> None:
    with pytest.raises(SettingsRefused) as refused:
        resolve(
            AskedSettings(max_tokens=4097),
            ModelRules(max_output=4096),
            default_cap=64,
            think_cap=THINK_CAP,
        )

    assert str(refused.value) == "--target-max-tokens 4097: this model writes at most 4096 tokens"


def test_a_default_cap_above_the_models_limit_names_the_flag_to_lower_it() -> None:
    with pytest.raises(SettingsRefused) as refused:
        resolve(AskedSettings(), ModelRules(max_output=256), default_cap=512, think_cap=THINK_CAP)

    assert "256" in str(refused.value)
    assert "--target-max-tokens 256 or less" in str(refused.value)


@pytest.mark.parametrize("cap", [0, -5])
def test_a_cap_below_one_is_refused(cap: int) -> None:
    with pytest.raises(SettingsRefused, match="1 or more"):
        resolve(AskedSettings(max_tokens=cap), ModelRules(), default_cap=64, think_cap=THINK_CAP)


def test_effort_none_is_taken_and_is_the_same_as_no_effort() -> None:
    asked_none = resolve(
        AskedSettings(effort="none"), ModelRules(), default_cap=64, think_cap=THINK_CAP
    )

    assert asked_none == resolve(AskedSettings(), ModelRules(), default_cap=64, think_cap=THINK_CAP)
    assert asked_none.effort is None


@pytest.mark.parametrize("effort", [e for e in EFFORTS if e != "none"])
def test_every_effort_above_none_is_refused_on_a_model_with_no_levels_known(effort: str) -> None:
    with pytest.raises(SettingsRefused) as refused:
        resolve(AskedSettings(effort=effort), ModelRules(), default_cap=64, think_cap=THINK_CAP)

    assert str(refused.value) == (
        f"--target-effort {effort}: no effort level of this model is known to iterate, so "
        "only none is taken"
    )


@pytest.mark.parametrize("effort", ["minimal", "None", ""])
def test_an_effort_iterate_does_not_know_is_refused_the_same_way(effort: str) -> None:
    with pytest.raises(SettingsRefused, match="so only none is taken"):
        resolve(AskedSettings(effort=effort), ModelRules(), default_cap=64, think_cap=THINK_CAP)


def test_effort_none_on_a_model_that_cannot_stop_thinking_names_its_lowest_effort() -> None:
    rules = ModelRules(efforts=("low", "medium", "high"), thinking_off="cannot")

    with pytest.raises(SettingsRefused) as refused:
        resolve(AskedSettings(effort="none"), rules, default_cap=64, think_cap=THINK_CAP)

    assert str(refused.value) == (
        "--target-effort none: this model cannot turn its thinking off; "
        "the lowest effort it takes is low"
    )


_FORCED_OFF = CallSettings(max_tokens=64, temperature=None, thinking="disabled", tool="forced")
_THINKS_LOW = CallSettings(
    max_tokens=THINK_CAP,
    temperature=None,
    effort="low",
    thinking="adaptive",
    tool="auto",
    strict=True,
)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-haiku-4-5", CallSettings(max_tokens=64, temperature=None)),
        ("claude-haiku-5-5", _FORCED_OFF),
        ("claude-sonnet-5", _FORCED_OFF),
        ("claude-opus-5", _FORCED_OFF),
        ("claude-opus-4-8", _FORCED_OFF),
        ("claude-sonnet-4-6", _FORCED_OFF),
        (
            "claude-sonnet-5-5",
            CallSettings(
                max_tokens=THINK_CAP,
                temperature=None,
                thinking="between_tools",
                tool="auto",
                strict=True,
            ),
        ),
        ("claude-opus-5-5", _THINKS_LOW),
        ("claude-fable-5-1", _THINKS_LOW),
        ("claude-fable-5-2", _THINKS_LOW),
    ],
)
def test_each_claude_with_no_flags_gets_the_shape_its_record_allows(
    model: str, expected: CallSettings
) -> None:
    """Thinking off where it can be turned off; the lowest effort and room to think
    where it cannot."""
    assert _resolved("anthropic", model) == expected
    assert _resolved("anthropic", model, asked=AskedSettings(effort=None)) == expected


def test_a_claude_that_cannot_stop_thinking_gets_more_room_on_free_text() -> None:
    settings = resolve(
        AskedSettings(),
        rules_for_run("anthropic", "claude-opus-5-5", card=card("claude-opus-5-5")),
        default_cap=512,
        think_cap=THINK_CAP_FREE_TEXT,
    )

    assert (settings.max_tokens, settings.effort) == (2048, "low")


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-haiku-5-5", "claude-sonnet-5-5"])
def test_an_effort_level_the_record_lists_thinks_first_with_a_strict_auto_tool(
    model: str, effort: str
) -> None:
    settings = _resolved("anthropic", model, asked=AskedSettings(effort=effort))

    assert settings == CallSettings(
        max_tokens=THINK_CAP,
        temperature=None,
        effort=effort,
        thinking="adaptive",
        tool="auto",
        strict=True,
    )


def test_an_effort_level_takes_the_cap_the_flag_gives() -> None:
    settings = _resolved(
        "anthropic", "claude-opus-5-5", asked=AskedSettings(max_tokens=4096, effort="high")
    )

    assert (settings.max_tokens, settings.effort) == (4096, "high")


def test_xhigh_on_a_record_that_lacks_it_is_refused_naming_the_levels_it_takes() -> None:
    with pytest.raises(SettingsRefused) as refused:
        _resolved("anthropic", "claude-sonnet-4-6", asked=AskedSettings(effort="xhigh"))

    assert str(refused.value) == (
        "--target-effort xhigh: this model takes low, medium, high, max or none"
    )


@pytest.mark.parametrize("effort", ["low", "max"])
def test_a_claude_with_no_effort_levels_takes_only_none(effort: str) -> None:
    with pytest.raises(SettingsRefused) as refused:
        _resolved("anthropic", "claude-haiku-4-5", asked=AskedSettings(effort=effort))

    assert str(refused.value) == (
        f"--target-effort {effort}: this model takes no effort level, only none"
    )


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-fable-5-2"])
def test_none_on_a_claude_that_cannot_stop_thinking_names_low(model: str) -> None:
    with pytest.raises(SettingsRefused) as refused:
        _resolved("anthropic", model, asked=AskedSettings(effort="none"))

    assert str(refused.value) == (
        "--target-effort none: this model cannot turn its thinking off; "
        "the lowest effort it takes is low"
    )


def test_none_on_sonnet_5_5_is_between_tools() -> None:
    assert _resolved(
        "anthropic", "claude-sonnet-5-5", asked=AskedSettings(effort="none")
    ) == _resolved("anthropic", "claude-sonnet-5-5")


@pytest.mark.parametrize(("flag", "cap"), [(None, THINK_CAP), (64, 64)])
def test_a_forced_tool_refused_moves_to_a_strict_auto_tool_with_the_think_cap(
    flag: int | None, cap: int
) -> None:
    from iterate.core.call_settings import tool_left_to_model

    rules = ModelRules(thinking_off="disabled", temperature="never", max_output=128_000)
    asked = AskedSettings(max_tokens=flag)
    forced = resolve(asked, rules, default_cap=64, think_cap=THINK_CAP)

    auto = tool_left_to_model(forced, asked, rules, think_cap=THINK_CAP)

    assert forced.tool == "forced"
    assert auto == dataclasses.replace(forced, tool="auto", strict=True, max_tokens=cap)


def test_a_think_cap_over_what_the_model_writes_is_refused_when_the_tool_moves_to_auto() -> None:
    from iterate.core.call_settings import tool_left_to_model

    rules = ModelRules(thinking_off="disabled", temperature="never", max_output=256)
    forced = resolve(AskedSettings(), rules, default_cap=64, think_cap=THINK_CAP)

    with pytest.raises(SettingsRefused) as refused:
        tool_left_to_model(forced, AskedSettings(), rules, think_cap=THINK_CAP)

    assert str(refused.value) == (
        "an answer allowed 512 tokens is more than the 256 this model writes; "
        "pass --target-max-tokens 256 or less"
    )


def test_sonnet_5_5_with_no_flags_is_between_tools_auto_strict_at_512() -> None:
    """It writes before it calls the tool, so it gets the think cap, not the 64 tokens a
    forced tool gets."""
    settings = _resolved("anthropic", "claude-sonnet-5-5")

    assert (settings.thinking, settings.tool, settings.strict, settings.max_tokens) == (
        "between_tools",
        "auto",
        True,
        512,
    )


def test_a_cap_above_what_the_record_says_the_model_writes_is_refused() -> None:
    with pytest.raises(SettingsRefused) as refused:
        _resolved("anthropic", "claude-haiku-4-5", asked=AskedSettings(max_tokens=64_001))

    assert str(refused.value) == (
        "--target-max-tokens 64001: this model writes at most 64000 tokens"
    )


def test_an_effort_on_a_model_with_no_adaptive_thinking_is_sent_alone() -> None:
    rules = ModelRules(efforts=("low", "medium", "high"), temperature="never", levels_known=True)

    settings = resolve(AskedSettings(effort="medium"), rules, default_cap=64, think_cap=THINK_CAP)

    assert settings == CallSettings(max_tokens=64, temperature=None, effort="medium")


def test_a_model_that_cannot_stop_thinking_and_lists_no_level_thinks_with_none_named() -> None:
    rules = ModelRules(thinking_off="cannot", temperature="never", levels_known=True)

    settings = resolve(AskedSettings(), rules, default_cap=64, think_cap=THINK_CAP)

    assert (settings.thinking, settings.effort, settings.tool) == ("adaptive", None, "auto")


def test_a_refusal_is_a_value_error_for_the_cli_to_turn_into_a_bad_parameter() -> None:
    assert issubclass(SettingsRefused, ValueError)


def test_the_effort_levels_and_the_room_to_think() -> None:
    assert EFFORTS == ("none", "low", "medium", "high", "xhigh", "max")
    assert (THINK_CAP, THINK_CAP_FREE_TEXT) == (512, 2048)


# ─── what the start line says ────────────────────────────────────────────────


def test_a_provider_that_takes_temperature_is_described_with_it() -> None:
    assert _resolved("ollama", "gemma4:12b").describe(names_tool=False) == (
        "thinking off, up to 64 tokens, temperature 0"
    )


@pytest.mark.parametrize("model", _THINKING_OFF)
def test_claude_is_described_with_its_tool_and_no_temperature(model: str) -> None:
    assert _resolved("anthropic", model).describe() == (
        "tool forced, thinking off, up to 64 tokens"
    )


def test_a_model_that_thinks_first_is_described_as_the_plan_words_it() -> None:
    assert _resolved("anthropic", "claude-opus-5-5").describe() == (
        "tool auto (strict), thinks first at effort low, up to 512 tokens"
    )


def test_between_tools_is_described() -> None:
    assert _resolved("anthropic", "claude-sonnet-5-5").describe() == (
        "tool auto (strict), thinks only between tool calls, up to 512 tokens"
    )


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        *[(provider, "qwen/qwen3.8-27b") for provider in _OPENAI_WIRE],
        ("anthropic", "claude-haiku-4-5"),
    ],
)
def test_thinking_is_called_off_only_where_a_field_turns_it_off(provider: str, model: str) -> None:
    """Nothing on the OpenAI wire, or to Haiku 4.5, says whether to think."""
    assert "thinking left to the model, up to 64 tokens" in _resolved(provider, model).describe()


def test_a_cap_given_by_flag_is_described() -> None:
    settings = _resolved("groq", "qwen/qwen3.8-27b", asked=AskedSettings(max_tokens=512))

    assert settings.describe(names_tool=False) == (
        "thinking left to the model, up to 512 tokens, temperature 0"
    )


def test_an_effort_without_thinking_and_a_sampled_temperature_are_described() -> None:
    settings = CallSettings(max_tokens=1, temperature=0.7, effort="high")

    assert settings.describe() == "tool forced, effort high, up to 1 token, temperature 0.7"


def test_an_effort_of_none_says_thinking_off_only_with_the_field_that_turns_it_off() -> None:
    assert CallSettings(max_tokens=64, effort="none", thinking="disabled").describe() == (
        "tool forced, thinking off, up to 64 tokens, temperature 0"
    )
    assert CallSettings(max_tokens=64, effort="none").describe() == (
        "tool forced, thinking left to the model, up to 64 tokens, temperature 0"
    )


def test_a_described_setting_has_no_dash_between_its_words() -> None:
    settings = CallSettings(
        max_tokens=512,
        temperature=None,
        effort="low",
        thinking="adaptive",
        tool="auto",
        strict=True,
    )

    assert "—" not in settings.describe()
    assert " - " not in settings.describe()


# ─── what it imports ─────────────────────────────────────────────────────────


def test_reading_the_settings_imports_no_provider_library() -> None:
    code = (
        "import sys\n"
        "for name in ('anthropic', 'openai', 'httpx', 'pandas'):\n"
        "    sys.modules[name] = None\n"
        "import iterate.core.call_settings\n"
        "print('ok')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.stdout.strip() == "ok", done.stderr
