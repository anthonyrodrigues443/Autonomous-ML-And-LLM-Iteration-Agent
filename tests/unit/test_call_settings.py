"""The settings of a call to the model under test: the object, Day 7's request, the
rules a model takes, and the resolve step the flags go through."""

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
        rules_for_run(provider, model),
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
            max_tokens=1024,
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
        max_tokens=1024,
        temperature=None,
        effort="low",
        thinking="adaptive",
        tool="auto",
        strict=True,
    )

    assert settings.key_fields(CallSettings(max_tokens=64)) == {
        "effort": "low",
        "max_tokens": 1024,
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
    assert _resolved(provider, model, cap=cap).key_fields(legacy(provider, model, cap)) == {}


def test_haiku_4_5_leaves_day_7s_cache_since_it_is_no_longer_sent_a_temperature() -> None:
    settings = _resolved("anthropic", "claude-haiku-4-5")

    assert settings.key_fields(legacy("anthropic", "claude-haiku-4-5", 64)) == {"temperature": None}


def test_a_cap_given_by_flag_changes_the_key() -> None:
    settings = _resolved("ollama", "gemma4:12b", asked=AskedSettings(max_tokens=128))

    assert settings.key_fields(legacy("ollama", "gemma4:12b", 64)) == {"max_tokens": 128}


# ─── Day 7's request ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-haiku-4-5-20251001"])
def test_day_7_sent_haiku_4_5_temperature_zero_and_forced_the_tool(model: str) -> None:
    assert legacy("anthropic", model, 64) == CallSettings(
        max_tokens=64, temperature=0.0, thinking=None, tool="forced"
    )


@pytest.mark.parametrize("model", _THINKING_OFF)
def test_day_7_turned_thinking_off_and_sent_no_temperature_to_the_newer_claudes(
    model: str,
) -> None:
    assert legacy("anthropic", model, 64) == CallSettings(
        max_tokens=64, temperature=None, thinking="disabled", tool="forced"
    )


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
        temperature=params.get("extra_body", {}).get("temperature"),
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
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-next-9",
    ],
)
def test_legacy_is_what_the_claude_client_sends_today(
    monkeypatch: pytest.MonkeyPatch, model: str, cap: int
) -> None:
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


@pytest.mark.parametrize("cap", [64, 512])
def test_legacy_is_what_the_openai_compatible_client_sends_today(
    monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    from iterate.llm.openai_compatible import OpenAICompatibleClient

    client = OpenAICompatibleClient(
        base_url="https://api.groq.com/openai/v1",
        model="qwen/qwen3.8-27b",
        api_key="gsk-test",
        timeout=5.0,
    )
    sent: dict[str, Any] = {}

    def create(**kwargs: Any) -> Any:
        sent.update(kwargs)
        message = SimpleNamespace(content="ironic", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")],
            usage=None,
            model="qwen/qwen3.8-27b",
        )

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    client.chat(_ASK, tools=[_TOOL], temperature=0.0, max_tokens=cap)

    # No tool_choice on this wire: the one tool offered is what legacy calls forced.
    assert not {"tool_choice", "reasoning_effort"} & set(sent)
    read = CallSettings(max_tokens=sent["max_tokens"], temperature=sent["temperature"])
    for provider in _OPENAI_WIRE:
        assert read == legacy(provider, "qwen/qwen3.8-27b", cap)


@pytest.mark.parametrize("cap", [64, 512])
def test_legacy_is_what_the_ollama_client_sends_today(
    monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    from iterate.llm.ollama_client import OllamaClient

    sent: dict[str, Any] = {}

    class _Reply:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"model": "gemma4:12b", "message": {"content": "ironic"}}

    def post(url: str, *, json: dict[str, Any], timeout: float) -> _Reply:
        sent.update(json)
        return _Reply()

    monkeypatch.setattr("iterate.llm.ollama_client.httpx.post", post)
    client = OllamaClient(host="http://localhost:11434", model="gemma4:12b", num_ctx=8192)
    client.chat(_ASK, tools=[_TOOL], temperature=0.0, max_tokens=cap)

    assert "tool_choice" not in sent
    options = sent["options"]
    read = CallSettings(
        max_tokens=options["num_predict"],
        temperature=options["temperature"],
        thinking="disabled" if sent["think"] is False else None,
    )
    assert read == legacy("ollama", "gemma4:12b", cap)


# ─── the rules a model takes ─────────────────────────────────────────────────


@pytest.mark.parametrize("model", _THINKING_OFF)
def test_a_claude_that_thinks_by_default_is_turned_off_and_takes_no_temperature(
    model: str,
) -> None:
    rules = rules_for_run("anthropic", model)

    assert rules.thinking_off == "disabled"
    assert rules.takes_temperature is False
    assert rules.efforts == ()
    assert rules.max_output is None


def test_haiku_4_5_needs_no_thinking_turned_off_and_takes_no_temperature_either() -> None:
    rules = rules_for_run("anthropic", "claude-haiku-4-5")

    assert rules.thinking_off == "not_needed"
    assert rules.takes_temperature is False


@pytest.mark.parametrize("provider", _OPENAI_WIRE)
def test_every_other_provider_takes_temperature_and_needs_nothing_turned_off(
    provider: str,
) -> None:
    assert rules_for_run(provider, "any-model") == ModelRules()
    assert ModelRules().thinking_off == "not_needed"
    assert ModelRules().takes_temperature is True


def test_ollama_takes_temperature_and_its_thinking_is_turned_off() -> None:
    rules = rules_for_run("ollama", "qwen3:8b")

    assert (rules.thinking_off, rules.takes_temperature) == ("disabled", True)


def test_rules_for_claude_say_where_they_came_from() -> None:
    assert rules_for_run("anthropic", "claude-haiku-5-5").source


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


def test_a_model_whose_lowest_setting_is_between_tools_gets_it() -> None:
    rules = ModelRules(thinking_off="between_tools", takes_temperature=False)

    settings = resolve(AskedSettings(), rules, default_cap=64, think_cap=THINK_CAP)

    assert settings.thinking == "between_tools"
    assert settings.temperature is None
    assert settings.tool == "forced"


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
def test_every_effort_above_none_is_refused_in_the_plans_words(effort: str) -> None:
    with pytest.raises(SettingsRefused) as refused:
        resolve(AskedSettings(effort=effort), ModelRules(), default_cap=64, think_cap=THINK_CAP)

    assert str(refused.value) == f"--target-effort {effort}: only none is taken for now"


@pytest.mark.parametrize("effort", ["minimal", "None", ""])
def test_an_effort_iterate_does_not_know_is_refused_the_same_way(effort: str) -> None:
    with pytest.raises(SettingsRefused, match="only none is taken for now"):
        resolve(AskedSettings(effort=effort), ModelRules(), default_cap=64, think_cap=THINK_CAP)


def test_effort_none_on_a_model_that_cannot_stop_thinking_names_its_lowest_effort() -> None:
    rules = ModelRules(efforts=("low", "medium", "high"), thinking_off="cannot")

    with pytest.raises(SettingsRefused) as refused:
        resolve(AskedSettings(effort="none"), rules, default_cap=64, think_cap=THINK_CAP)

    assert str(refused.value) == (
        "--target-effort none: this model cannot turn its thinking off; "
        "the lowest effort it takes is low"
    )


def test_a_refusal_is_a_value_error_for_the_cli_to_turn_into_a_bad_parameter() -> None:
    assert issubclass(SettingsRefused, ValueError)


def test_the_effort_levels_and_the_room_to_think() -> None:
    assert EFFORTS == ("none", "low", "medium", "high", "xhigh", "max")
    assert (THINK_CAP, THINK_CAP_FREE_TEXT) == (1024, 2048)


# ─── what the start line says ────────────────────────────────────────────────


def test_a_provider_that_takes_temperature_is_described_with_it() -> None:
    assert _resolved("ollama", "gemma4:12b").describe() == (
        "answers in up to 64 tokens, thinking off, temperature 0"
    )


@pytest.mark.parametrize("model", _THINKING_OFF)
def test_claude_is_described_with_no_temperature_sent(model: str) -> None:
    assert _resolved("anthropic", model).describe() == (
        "answers in up to 64 tokens, thinking off, temperature not sent"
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
    assert (
        _resolved(provider, model)
        .describe()
        .startswith("answers in up to 64 tokens, thinking left to the model, temperature ")
    )


def test_a_cap_given_by_flag_is_described() -> None:
    settings = _resolved("groq", "qwen/qwen3.8-27b", asked=AskedSettings(max_tokens=512))

    assert settings.describe() == (
        "answers in up to 512 tokens, thinking left to the model, temperature 0"
    )


def test_a_model_that_thinks_is_described_with_its_effort_and_its_tool() -> None:
    settings = CallSettings(
        max_tokens=1024,
        temperature=None,
        effort="low",
        thinking="adaptive",
        tool="auto",
        strict=True,
    )

    assert settings.describe() == (
        "answers in up to 1024 tokens, thinking on, effort low, answer tool not forced, "
        "strict answer tool, temperature not sent"
    )


def test_between_tools_and_a_sampled_temperature_are_described() -> None:
    settings = CallSettings(max_tokens=64, temperature=0.7, thinking="between_tools")

    assert settings.describe() == (
        "answers in up to 64 tokens, thinking only between tool calls, temperature 0.7"
    )


def test_an_effort_of_none_says_thinking_off_only_with_the_field_that_turns_it_off() -> None:
    assert CallSettings(max_tokens=64, effort="none", thinking="disabled").describe() == (
        "answers in up to 64 tokens, thinking off, temperature 0"
    )
    assert CallSettings(max_tokens=64, effort="none").describe() == (
        "answers in up to 64 tokens, thinking left to the model, temperature 0"
    )


def test_a_described_setting_has_no_dash_between_its_words() -> None:
    settings = CallSettings(
        max_tokens=1024,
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
