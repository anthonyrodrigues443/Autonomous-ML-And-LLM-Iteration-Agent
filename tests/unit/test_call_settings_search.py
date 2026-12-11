"""The settings a settings search asks each model, read from the real Models API cards
and the saved provider pages: each level up to high, the levels above held back for
the climb, the pins, the documented 400s never asked, the room per level, the raise of
a cut probe, a short label, and an answer no probe measured sized by its level."""

from __future__ import annotations

from pathlib import Path

import pytest

from iterate.core import api_prices
from iterate.core.call_settings import (
    ABOVE_HIGH_CAP,
    EFFORTS,
    LEVEL_CAPS,
    AskedSettings,
    CallSettings,
    ModelRules,
    Thinks,
    label,
    level_answer,
    level_cap,
    level_of,
    raised,
    resolve,
    rules_for_run,
    screen_thinking,
    settings_list,
    thinks,
)
from iterate.llm.claude_models import from_card
from tests.unit.card_fixtures import card

pytestmark = pytest.mark.unit

PAGES = Path(__file__).resolve().parent.parent / "fixtures" / "settings" / "openai-models"
_NONE = AskedSettings()


def _claude(model: str) -> ModelRules:
    found = card(model)
    assert found is not None, model
    return from_card(found)


def _openai(model: str) -> ModelRules:
    page = api_prices._openai_page((PAGES / f"{model}.md").read_text())
    return rules_for_run("openai", model, thinks=page.thinks())


def _start(
    rules: ModelRules, asked: AskedSettings = _NONE, *, free_text: bool = False
) -> CallSettings:
    return resolve(asked, rules, default_cap=64, think_cap=2048 if free_text else 512)


def _asked(
    rules: ModelRules, asked: AskedSettings = _NONE, *, free_text: bool = False
) -> tuple[list[CallSettings], list[CallSettings]]:
    think_cap = 2048 if free_text else 512
    return settings_list(
        _start(rules, asked, free_text=free_text), rules, asked, think_cap=think_cap
    )


def _shapes(found: list[CallSettings]) -> list[tuple[str | None, str | None, int]]:
    return [(s.thinking, s.effort, s.max_tokens) for s in found]


# ─── the settings per model, from the real cards ───────────────────────────────


def test_opus_5_5_cannot_turn_thinking_off_so_it_starts_at_low_and_adds_medium_and_high() -> None:
    low, high = _asked(_claude("claude-opus-5-5"))
    assert _shapes(low) == [
        ("adaptive", "low", 512),
        ("adaptive", "medium", 1024),
        ("adaptive", "high", 2048),
    ]
    assert _shapes(high) == [("adaptive", "xhigh", 4096), ("adaptive", "max", 4096)]


def test_sonnet_5_5_is_never_asked_between_tools_at_an_explicit_high() -> None:
    low, high = _asked(_claude("claude-sonnet-5-5"))
    assert _shapes(low) == [
        ("between_tools", None, 512),
        ("between_tools", "low", 512),
        ("between_tools", "medium", 1024),
        ("adaptive", "low", 512),
        ("adaptive", "medium", 1024),
        ("adaptive", "high", 2048),
    ]
    assert ("between_tools", "high") not in {(s.thinking, s.effort) for s in low + high}
    assert _shapes(high) == [("adaptive", "xhigh", 4096), ("adaptive", "max", 4096)]


@pytest.mark.parametrize(
    "model", ["claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5", "claude-opus-4-8"]
)
def test_a_model_that_turns_thinking_off_starts_off_and_adds_each_level_up_to_high(
    model: str,
) -> None:
    low, high = _asked(_claude(model))
    assert _shapes(low) == [
        ("disabled", None, 64),
        ("adaptive", "low", 512),
        ("adaptive", "medium", 1024),
        ("adaptive", "high", 2048),
    ]
    assert [s.effort for s in high] == ["xhigh", "max"]


def test_sonnet_4_6_has_no_xhigh_so_max_is_the_one_level_above_high() -> None:
    _, high = _asked(_claude("claude-sonnet-4-6"))
    assert [s.effort for s in high] == ["max"]


def test_haiku_4_5_takes_one_setting_so_it_is_not_searched() -> None:
    low, high = _asked(_claude("claude-haiku-4-5"))
    assert len(low) == 1
    assert high == []


@pytest.mark.parametrize(
    "model",
    ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5"],
)
def test_the_documented_400s_are_never_asked(model: str) -> None:
    """Opus 5.5 with thinking off; Sonnet 5.5 between tool calls above high; Haiku 5.5
    and Opus 5 with thinking off above high (Anthropic's effort page)."""
    low, high = _asked(_claude(model))
    for found in low + high:
        above = found.effort in ("xhigh", "max")
        assert not (found.thinking == "disabled" and above)
        assert not (found.thinking == "between_tools" and above)
        if model == "claude-opus-5-5":
            assert found.thinking != "disabled"


def test_thinking_off_with_an_effort_level_is_never_asked() -> None:
    for model in ("claude-haiku-5-5", "claude-opus-5", "claude-sonnet-4-6"):
        low, high = _asked(_claude(model))
        assert all(not (s.thinking == "disabled" and s.effort) for s in low + high)


def test_claude_is_never_sent_a_temperature_at_any_level() -> None:
    low, high = _asked(_claude("claude-haiku-5-5"))
    assert {s.temperature for s in low + high} == {None}


# ─── the settings per model, from the saved OpenAI pages ───────────────────────


def test_gpt_6_luna_starts_at_none_with_its_temperature_and_thinks_at_each_level() -> None:
    low, high = _asked(_openai("gpt-6-luna"))
    assert [(s.thinking, s.effort, s.temperature) for s in low] == [
        ("disabled", None, 0.0),
        ("adaptive", "low", None),
        ("adaptive", "medium", None),
        ("adaptive", "high", None),
    ]
    assert [s.effort for s in high] == ["xhigh", "max"]


def test_gpt_6_2_sol_lists_no_level_and_rejects_none_so_it_climbs_the_apis_own_list() -> None:
    low, high = _asked(_openai("gpt-6.2-sol"))
    assert [s.effort for s in low] == ["low", "medium", "high"]
    assert [s.effort for s in high] == ["xhigh", "max"]


def test_gpt_4x_takes_one_setting() -> None:
    low, high = _asked(_openai("gpt-4.1-mini"))
    assert len(low) == 1
    assert high == []


def test_a_temperature_the_probe_left_to_the_model_stays_left_to_it_at_every_level() -> None:
    rules = ModelRules(
        efforts=("low", "medium", "high"), thinking_off="disabled", levels_known=True
    )
    start = CallSettings(max_tokens=64, temperature=None, thinking="disabled")
    low, _ = settings_list(start, rules, _NONE, think_cap=512)
    assert {s.temperature for s in low} == {None}


# ─── other providers' rules ──────────────────────────────────────────────────


def test_an_ollama_model_that_thinks_on_or_off_is_asked_with_thinking_on_too() -> None:
    rules = rules_for_run(
        "ollama", "qwen3:14b", thinks=Thinks(reasons=True, takes_none=True, listed=True)
    )
    low, high = _asked(rules)
    assert [(s.thinking, s.effort, s.max_tokens, s.temperature) for s in low] == [
        ("disabled", None, 64, 0.0),
        ("adaptive", None, LEVEL_CAPS["medium"], 0.0),
    ]
    assert high == []


def test_the_ollama_default_with_no_record_read_takes_one_setting() -> None:
    low, high = _asked(rules_for_run("ollama", "gemma4:12b"))
    assert len(low) == 1
    assert high == []


def test_deepseek_climbs_from_high_to_max_with_no_xhigh() -> None:
    rules = rules_for_run(
        "deepseek",
        "deepseek-v4-pro",
        thinks=Thinks(reasons=True, efforts=("low", "high", "max"), listed=True),
    )
    low, high = _asked(rules)
    assert [(s.thinking, s.effort) for s in low] == [
        ("disabled", None),
        ("adaptive", "low"),
        ("adaptive", "high"),
    ]
    assert [s.effort for s in high] == ["max"]


def test_groq_gpt_oss_cannot_turn_thinking_off_and_adds_medium_and_high() -> None:
    rules = rules_for_run(
        "groq",
        "openai/gpt-oss-20b",
        thinks=Thinks(
            reasons=True, efforts=("low", "medium", "high"), takes_none=False, listed=True
        ),
    )
    low, high = _asked(rules)
    assert [s.effort for s in low] == ["low", "medium", "high"]
    assert high == []


def test_a_model_that_thinks_at_its_own_level_with_none_listed_takes_one_setting() -> None:
    rules = rules_for_run("together", "x", thinks=Thinks(reasons=True, takes_none=False))
    low, high = _asked(rules)
    assert len(low) == 1
    assert high == []


# ─── the pins ───────────────────────────────────────────────────────────────


def test_a_pinned_effort_leaves_only_the_starting_setting() -> None:
    asked = AskedSettings(effort="medium")
    low, high = _asked(_claude("claude-opus-5-5"), asked)
    assert _shapes(low) == [("adaptive", "medium", 512)]
    assert high == []


def test_a_pinned_effort_none_leaves_only_the_starting_setting() -> None:
    low, high = _asked(_claude("claude-haiku-5-5"), AskedSettings(effort="none"))
    assert len(low) == 1
    assert high == []


def test_a_pinned_cap_is_every_settings_room_and_is_never_raised() -> None:
    asked = AskedSettings(max_tokens=300)
    low, high = _asked(_claude("claude-opus-5-5"), asked)
    assert {s.max_tokens for s in low + high} == {300}
    assert all(raised(s, _claude("claude-opus-5-5"), asked) is None for s in low + high)


# ─── the room per level ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("level", "room"),
    [("low", 512), ("medium", 1024), ("high", 2048), ("xhigh", 4096), ("max", 4096), ("on", 1024)],
)
def test_each_level_has_its_room(level: str, room: int) -> None:
    assert level_cap(level, rules=ModelRules(), asked=_NONE, think_cap=512) == room


def test_free_text_gets_four_times_the_room_at_every_level() -> None:
    rules = ModelRules()
    assert [level_cap(e, rules=rules, asked=_NONE, think_cap=2048) for e in EFFORTS[1:]] == [
        2048,
        4096,
        8192,
        4 * ABOVE_HIGH_CAP,
        4 * ABOVE_HIGH_CAP,
    ]


def test_a_level_never_gets_more_room_than_the_model_writes() -> None:
    rules = ModelRules(max_output=1500)
    assert level_cap("high", rules=rules, asked=_NONE, think_cap=512) == 1500
    assert level_cap("low", rules=rules, asked=_NONE, think_cap=512) == 512


def test_a_forced_answer_keeps_its_64() -> None:
    low, _ = _asked(_claude("claude-haiku-5-5"))
    assert low[0].max_tokens == 64


# ─── the raise of a cut probe ────────────────────────────────────────────────


def test_a_cut_probe_is_raised_four_times_once() -> None:
    found = CallSettings(max_tokens=1024, thinking="adaptive", effort="medium", tool="auto")
    up = raised(found, ModelRules(), _NONE)
    assert up is not None
    assert up.max_tokens == 4096
    assert (up.thinking, up.effort) == ("adaptive", "medium")


def test_a_raise_stops_at_what_the_model_writes_and_not_past_it() -> None:
    found = CallSettings(max_tokens=2048, thinking="adaptive", effort="high", tool="auto")
    assert raised(found, ModelRules(max_output=3000), _NONE) == CallSettings(
        max_tokens=3000, thinking="adaptive", effort="high", tool="auto"
    )
    assert raised(replace_cap(found, 3000), ModelRules(max_output=3000), _NONE) is None


def replace_cap(found: CallSettings, cap: int) -> CallSettings:
    import dataclasses

    return dataclasses.replace(found, max_tokens=cap)


# ─── the label and the level ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("settings", "said", "level"),
    [
        (CallSettings(max_tokens=64, thinking="disabled"), "thinking off", "off"),
        (CallSettings(max_tokens=512, thinking="adaptive", effort="high"), "effort high", "high"),
        (CallSettings(max_tokens=512, thinking="adaptive"), "thinking on", "on"),
        (CallSettings(max_tokens=512, thinking="between_tools"), "between tool calls", "between"),
        (
            CallSettings(max_tokens=512, thinking="between_tools", effort="low"),
            "between tool calls, effort low",
            "low",
        ),
        (CallSettings(max_tokens=64), "its one setting", "off"),
        (CallSettings(max_tokens=64, effort="none"), "thinking off", "off"),
        (CallSettings(max_tokens=64, effort="medium"), "effort medium", "medium"),
    ],
)
def test_a_setting_is_labelled_in_a_few_words(
    settings: CallSettings, said: str, level: str
) -> None:
    assert label(settings) == said
    assert level_of(settings) == level


def test_a_setting_that_does_not_think_is_known_as_one() -> None:
    assert not thinks(CallSettings(max_tokens=64, thinking="disabled"))
    assert not thinks(CallSettings(max_tokens=64))
    assert thinks(CallSettings(max_tokens=512, thinking="between_tools"))
    assert thinks(CallSettings(max_tokens=512, thinking="adaptive"))


# ─── an answer no probe measured, sized by its level ─────────────────────────


@pytest.mark.parametrize(
    ("effort", "size"),
    [("low", 128.0), ("medium", 256.0), ("high", 512.0), ("xhigh", 1024.0), ("max", 2048.0)],
)
def test_an_answer_no_probe_measured_doubles_per_level_from_128(effort: str, size: float) -> None:
    rules = _claude("claude-opus-5-5")
    found = CallSettings(max_tokens=4096, thinking="adaptive", effort=effort, tool="auto")
    assert level_answer(found, rules) == size


def test_a_level_answer_is_never_past_the_levels_room() -> None:
    found = CallSettings(max_tokens=300, thinking="adaptive", effort="high", tool="auto")
    assert level_answer(found, _claude("claude-opus-5-5")) == pytest.approx(300.0)


def test_the_lowest_level_a_model_takes_is_its_128() -> None:
    rules = ModelRules(
        efforts=("medium", "high", "xhigh"), thinking_off="cannot", levels_known=True
    )
    found = CallSettings(max_tokens=1024, thinking="adaptive", effort="medium", tool="auto")
    assert level_answer(found, rules) == pytest.approx(128.0)


def test_a_setting_that_does_not_think_is_not_sized_by_level() -> None:
    assert level_answer(CallSettings(max_tokens=64, thinking="disabled"), ModelRules()) is None


def test_a_request_that_names_no_level_is_sized_at_the_models_own_default() -> None:
    """Sonnet 5.5 starts thinking between tool calls with no effort sent, which the API
    runs at its default, high: 512, its whole room, not the lowest level's 128."""
    rules = _claude("claude-sonnet-5-5")
    start = _start(rules)
    assert (start.thinking, start.effort) == ("between_tools", None)
    assert level_answer(start, rules) == pytest.approx(512.0)
    adaptive = CallSettings(max_tokens=2048, thinking="adaptive", tool="auto")
    assert level_answer(adaptive, rules) == pytest.approx(512.0)


def test_a_model_with_no_levels_thinking_on_is_sized_at_128() -> None:
    rules = ModelRules(thinking_off="disabled", levels_known=True)
    found = CallSettings(max_tokens=1024, thinking="adaptive", tool="auto")
    assert level_answer(found, rules) == pytest.approx(128.0)


# ─── the model screen's thinking entrant (call 10) ─────────────────────────────


def _thinking_entrant(
    rules: ModelRules, asked: AskedSettings = _NONE, *, free_text: bool = False
) -> CallSettings | None:
    think_cap = 2048 if free_text else 512
    start = _start(rules, asked, free_text=free_text)
    return screen_thinking(start, rules, asked, think_cap=think_cap)


def test_a_model_screened_with_thinking_off_gets_its_lowest_level_with_that_levels_room() -> None:
    found = _thinking_entrant(_claude("claude-haiku-5-5"))
    assert found is not None
    assert (found.thinking, found.effort, found.max_tokens) == ("adaptive", "low", 512)
    assert label(found) == "effort low"


def test_the_thinking_entrant_is_the_settings_searchs_own_lowest_level() -> None:
    rules = _claude("claude-haiku-5-5")
    low, _ = _asked(rules)
    assert _thinking_entrant(rules) == low[1]


def test_an_on_off_model_gets_thinking_on_at_mediums_room() -> None:
    rules = rules_for_run(
        "ollama", "qwen3:14b", thinks=Thinks(reasons=True, takes_none=True, listed=True)
    )
    found = _thinking_entrant(rules)
    assert found is not None
    assert (found.thinking, found.effort, found.max_tokens) == (
        "adaptive",
        None,
        LEVEL_CAPS["medium"],
    )


def test_an_openai_model_that_takes_none_gets_effort_low_with_no_temperature() -> None:
    found = _thinking_entrant(_openai("gpt-6-luna"))
    assert found is not None
    assert (found.effort, found.temperature, found.max_tokens) == ("low", None, 512)


def test_free_text_gets_four_times_the_room_for_its_thinking_entrant() -> None:
    found = _thinking_entrant(_claude("claude-haiku-5-5"), free_text=True)
    assert found is not None
    assert found.max_tokens == 2048


@pytest.mark.parametrize(
    "rules",
    [
        pytest.param(_claude("claude-opus-5-5"), id="cannot-turn-thinking-off"),
        pytest.param(_claude("claude-sonnet-5-5"), id="starts-thinking-between-tools"),
        pytest.param(_claude("claude-haiku-4-5"), id="does-not-think"),
        pytest.param(_openai("gpt-4.1-mini"), id="gpt-4x"),
        pytest.param(rules_for_run("ollama", "gemma4:12b"), id="ollama-with-no-record-read"),
    ],
)
def test_no_thinking_entrant_where_the_model_cannot_turn_thinking_off_or_never_thinks(
    rules: ModelRules,
) -> None:
    assert _thinking_entrant(rules) is None


def test_a_pinned_effort_has_no_thinking_entrant() -> None:
    rules = _claude("claude-haiku-5-5")
    assert _thinking_entrant(rules, AskedSettings(effort="none")) is None


def test_a_pinned_cap_is_the_thinking_entrants_room() -> None:
    found = _thinking_entrant(_claude("claude-haiku-5-5"), AskedSettings(max_tokens=300))
    assert found is not None
    assert found.max_tokens == 300


def test_a_start_that_already_thinks_has_no_thinking_entrant() -> None:
    rules = _claude("claude-haiku-5-5")
    low, _ = _asked(rules)
    assert screen_thinking(low[1], rules, _NONE, think_cap=512) is None


def test_a_model_that_cannot_turn_thinking_off_has_no_entrant_even_from_a_start_with_no_level() -> (
    None
):
    rules = ModelRules(efforts=("low", "medium", "high"), thinking_off="cannot", levels_known=True)
    start = CallSettings(max_tokens=64)
    assert not thinks(start)
    assert screen_thinking(start, rules, _NONE, think_cap=512) is None
