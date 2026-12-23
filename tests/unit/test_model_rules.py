"""Each model's rules, read free from its provider's own record, and where each starts.

The OpenAI pages are the 32 model pages and the price page saved on 2026-12-10; Groq's
and Together's reasoning pages, DeepSeek's /models example and Ollama's /api/show
replies were saved the same day. Each fact asserted is the one the page says."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from iterate.core import api_prices
from iterate.core.call_settings import (
    EFFORTS,
    THINK_CAP,
    AskedSettings,
    ModelRules,
    SettingsRefused,
    Thinks,
    resolve,
    rules_for_run,
    temperature_for,
)
from iterate.llm import factory
from tests.unit.card_fixtures import card

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "settings"
MODELS = FIXTURES / "openai-models"
PAGES = FIXTURES / "pages"
_ALL = ("low", "medium", "high", "xhigh", "max")
_TO_XHIGH = ("low", "medium", "high", "xhigh")


def _page(model: str) -> api_prices.ModelPage:
    return api_prices._openai_page((MODELS / f"{model}.md").read_text())


def _rules(model: str) -> ModelRules:
    return rules_for_run("openai", model, thinks=_page(model).thinks())


def _start(rules: ModelRules) -> object:
    return resolve(AskedSettings(), rules, default_cap=64, think_cap=THINK_CAP)


# ─── OpenAI's model pages ────────────────────────────────────────────────────

# Table A of the research, page by page: levels, none taken, default, largest answer.
_TABLE_A = {
    "gpt-6.2-astra": ((), False, None, 128_000),
    "gpt-6.2-sol": ((), False, None, 128_000),
    "gpt-6-astra": (_ALL, False, None, 128_000),
    "gpt-6.1-sol": (_ALL, False, "medium", 128_000),
    "gpt-6.1-terra": (_ALL, True, "medium", 128_000),
    "gpt-6-luna": (_ALL, True, "medium", 128_000),
    "gpt-6-sol": (_ALL, True, "medium", 128_000),
    "gpt-5.6-sol": (_ALL, True, "medium", 128_000),
    "gpt-5.6-terra": (_ALL, True, "medium", 128_000),
    "gpt-5.6-luna": (_ALL, True, "medium", 128_000),
    "gpt-5.5": (_TO_XHIGH, True, "medium", 128_000),
    "gpt-5.4": (_TO_XHIGH, True, "none", 128_000),
    "gpt-5.4-mini": (_TO_XHIGH, True, "none", 128_000),
    "gpt-5.4-nano": (_TO_XHIGH, True, "none", 128_000),
    "gpt-5.2": (_TO_XHIGH, True, "none", 128_000),
    "gpt-5.1": (("low", "medium", "high"), True, "none", 128_000),
    "gpt-5.5-pro": (("medium", "high", "xhigh"), False, "high", 128_000),
    "gpt-5.4-pro": (("medium", "high", "xhigh"), False, "medium", 128_000),
    "gpt-5.2-pro": (("medium", "high", "xhigh"), False, None, 128_000),
    "gpt-5-pro": (("high",), False, "high", 272_000),
    "gpt-5": (("low", "medium", "high"), False, None, 128_000),
}


def test_every_saved_page_is_read() -> None:
    assert len(list(MODELS.glob("*.md"))) == 32


@pytest.mark.parametrize("model", sorted(_TABLE_A))
def test_each_openai_page_gives_its_levels_none_default_and_largest_answer(model: str) -> None:
    page = _page(model)
    assert (page.efforts, page.takes_none, page.default_effort, page.max_output) == _TABLE_A[model]
    assert page.reasons_first is True


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
def test_gpt_6_2_reads_as_no_list_and_rejects_none(model: str) -> None:
    page = _page(model)
    assert (page.efforts, page.takes_none) == ((), False)
    rules = _rules(model)
    # The API's own list, the lowest asked first, and not read from the model's record.
    assert (rules.efforts, rules.thinking_off, rules.levels_known) == (_ALL, "cannot", False)


@pytest.mark.parametrize(
    ("model", "out"),
    [("gpt-4.1", 32_768), ("gpt-4.1-mini", 32_768), ("gpt-4o", 16_384), ("gpt-4o-mini", 16_384)],
)
def test_gpt_4x_reads_as_not_reasoning(model: str, out: int) -> None:
    page = _page(model)
    assert (page.reasons_first, page.efforts, page.max_output) == (False, (), out)
    assert _rules(model) == ModelRules()


@pytest.mark.parametrize(
    "model", ["gpt-5.5-pro", "gpt-5.4-pro", "gpt-5.2-pro", "gpt-5-pro", "o3-pro"]
)
def test_a_pro_page_reads_as_pro(model: str) -> None:
    assert _page(model).pro is True


def test_no_other_page_reads_as_pro() -> None:
    pro = {path.stem for path in MODELS.glob("*.md") if _page(path.stem).pro}
    assert pro == {"gpt-5.5-pro", "gpt-5.4-pro", "gpt-5.2-pro", "gpt-5-pro", "o3-pro"}


def test_every_current_reasoning_page_lists_the_responses_api() -> None:
    for model in _TABLE_A:
        assert _page(model).responses is True, model
    assert _page("gpt-5.5-pro").chat_completions is False


def test_a_page_that_could_not_be_read_says_nothing_of_how_the_model_thinks() -> None:
    assert api_prices.ModelPage(unread="no answer").thinks() is None


def test_the_effort_sentence_broken_across_lines_is_read() -> None:
    # gpt-6.1-terra's page breaks it: "...`high`,\n`xhigh`, and `max`."
    assert _page("gpt-6.1-terra").efforts == _ALL


def test_the_chat_completions_sentence_is_not_read_as_the_levels() -> None:
    """gpt-6-luna's page says Chat Completions calls a function only with
    reasoning_effort none: that is not its list."""
    assert _page("gpt-6-luna").efforts == _ALL


# ─── OpenAI's price page: Fast and the cache-write price ─────────────────────


def _price_page() -> str:
    return (PAGES / "openai-pricing.md").read_text()


def test_gpt_5_5s_fast_row_is_two_and_a_half_times_standard() -> None:
    assert api_prices.openai_tiers(_price_page(), "gpt-5.5").fast_rate == pytest.approx(2.5)


@pytest.mark.parametrize(
    "model", ["gpt-6-luna", "gpt-6.2-astra", "gpt-5.6-sol", "gpt-5.4", "gpt-5.1"]
)
def test_the_other_fast_rows_are_twice_standard(model: str) -> None:
    assert api_prices.openai_tiers(_price_page(), model).fast_rate == pytest.approx(2.0)


def test_a_model_with_no_fast_row_has_none_read() -> None:
    assert api_prices.openai_tiers(_price_page(), "gpt-5.4-nano").fast_rate is None


@pytest.mark.parametrize(
    ("model", "write"),
    [
        ("gpt-6.2-astra", 10.0),
        ("gpt-6.2-sol", 2.5),
        ("gpt-6-astra", 12.5),
        ("gpt-6.1-sol", 2.5),
        ("gpt-6.1-terra", 1.25),
        ("gpt-6-luna", 0.125),
        ("gpt-6-sol", 2.5),
        ("gpt-5.6-sol", 6.25),
        ("gpt-5.6-terra", 2.5),
        ("gpt-5.6-luna", 0.25),
        ("gpt-5.5", None),
        ("gpt-5.4", None),
        ("gpt-5.4-mini", None),
        ("gpt-5.2", None),
        ("gpt-4.1", None),
    ],
)
def test_a_cache_write_price_is_on_the_6x_and_5_6_rows_only(
    model: str, write: float | None
) -> None:
    assert api_prices.openai_tiers(_price_page(), model).usd_per_1m_cache_write == write


def test_the_standard_price_is_still_read_off_both_tables() -> None:
    page = _price_page()
    assert api_prices._openai(page, "gpt-6-luna", "u") == (0.1, 0.5)
    assert api_prices._openai(page, "gpt-5.2", "u") == (1.75, 14.0)


def test_tiers_are_read_through_the_pages_a_run_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_prices, "_read_page", lambda url, client: _price_page())
    read = api_prices.read_tiers("openai", ["gpt-5.5", "gpt-6-luna"])
    assert read["gpt-5.5"] == api_prices.Tiers(fast_rate=2.5)
    assert read["gpt-6-luna"] == api_prices.Tiers(fast_rate=2.0, usd_per_1m_cache_write=0.125)
    assert api_prices.read_tiers("groq", ["x"]) == {"x": api_prices.Tiers()}


def test_openais_alias_has_the_prices_and_the_page_of_the_model_it_is() -> None:
    page = _price_page()
    assert api_prices._openai(page, "gpt-5.6", "u") == api_prices._openai(page, "gpt-5.6-sol", "u")
    tiers = api_prices.openai_tiers(page, "gpt-5.6")
    assert tiers == api_prices.openai_tiers(page, "gpt-5.6-sol") != api_prices.Tiers()
    assert api_prices.model_page_for("openai", "gpt-5.6") == (
        "https://developers.openai.com/api/docs/models/gpt-5.6-sol.md"
    )


# ─── Groq, Together, DeepSeek, Ollama ────────────────────────────────────────


def test_groqs_reasoning_page_gives_each_models_levels() -> None:
    read = api_prices.groq_thinking((PAGES / "groq-reasoning.md").read_text())
    gpt_oss = read["openai/gpt-oss-20b"]
    assert (gpt_oss.efforts, gpt_oss.takes_none) == (("low", "medium", "high"), False)
    assert read["openai/gpt-oss-120b"] == gpt_oss
    qwen = read["qwen/qwen3.8-27b"]
    assert (qwen.efforts, qwen.takes_none) == (("low", "medium", "high"), True)
    muse = read["meta-models/muse-spark-open"]
    assert (muse.efforts, muse.default) == (("low", "medium", "high", "xhigh"), "xhigh")


def test_groqs_model_page_gives_the_most_it_writes() -> None:
    page = api_prices._groq_page((PAGES / "groq-gpt-oss-20b.md").read_text())
    assert (page.reasons_first, page.max_output) == (True, 65_536)


def test_togethers_reasoning_page_gives_its_hybrids_and_glm_5_3s_levels() -> None:
    read = api_prices.together_thinking((PAGES / "together-reasoning.md").read_text())
    for model in (
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "zai-org/GLM-5.2",
        "moonshotai/Kimi-K3",
        "Qwen/Qwen3.5-9B",
    ):
        assert (read[model].efforts, read[model].takes_none) == ((), True), model
    assert read["zai-org/GLM-5.3"].efforts == ("low", "medium", "high", "max")


def test_a_together_model_that_only_reasons_cannot_turn_thinking_off() -> None:
    """The saved page lists only hybrids; Together's docs name a reasoning-only type."""
    text = (PAGES / "together-reasoning.md").read_text()
    row = "| Qwen3.5 9B | `Qwen/Qwen3.5-9B` | Hybrid (on by default) | 262K |"
    assert row in text
    text = text.replace(
        row, row + "\n| DeepSeek R1 | `deepseek-ai/DeepSeek-R1` | Reasoning only | 164K |"
    )
    read = api_prices.together_thinking(text)
    assert read["deepseek-ai/DeepSeek-R1"].takes_none is False
    assert read["Qwen/Qwen3.5-9B"].takes_none is True


def test_deepseeks_list_gives_its_levels() -> None:
    rows = json.loads((PAGES / "deepseek-models.json").read_text())["data"]
    listed = [factory._openai_listed(SimpleNamespace(model_extra={}, **row)) for row in rows]
    flash = next(entry for entry in listed if entry.id == "deepseek-flash")
    assert flash.thinks is not None
    assert (flash.thinks.efforts, flash.thinks.default, flash.thinks.max_output) == (
        ("low", "high", "max"),
        "high",
        393_216,
    )


def test_a_list_row_that_names_no_levels_says_nothing_of_thinking() -> None:
    listed = factory._openai_listed(SimpleNamespace(id="gpt-4.1", created=0, model_extra={}))
    assert listed.thinks is None


@pytest.mark.parametrize(("name", "temperature"), [("gemma4_12b", 1.0), ("qwen3_14b", 0.6)])
def test_ollamas_show_gives_thinking_on_or_off_and_the_models_own_temperature(
    name: str, temperature: float
) -> None:
    shown = factory.thinks_of_show(json.loads((PAGES / f"ollama-show-{name}.json").read_text()))
    assert shown is not None
    assert (shown.reasons, shown.efforts, shown.takes_none, shown.own_temperature) == (
        True,
        (),
        True,
        temperature,
    )


def test_ollamas_show_with_named_levels_cannot_turn_thinking_off() -> None:
    shown = factory.thinks_of_show(
        {"thinking": {"values": ["low", "medium", "high"], "default": "medium"}}
    )
    assert shown is not None
    rules = rules_for_run("ollama", "gpt-oss:20b", thinks=shown)
    assert (rules.thinking_off, rules.efforts, rules.default_effort) == (
        "cannot",
        ("low", "medium", "high"),
        "medium",
    )


def test_ollamas_show_that_cannot_be_read_keeps_todays_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert factory.ollama_thinks("http://localhost:11434", "gemma4:12b") is None
    assert rules_for_run("ollama", "gemma4:12b") == ModelRules(
        thinking_off="disabled", source="iterate's Ollama client"
    )


# ─── where each model starts (call 4) ────────────────────────────────────────


@pytest.mark.parametrize(
    "model",
    [
        "gpt-6-luna",
        "gpt-6-sol",
        "gpt-6.1-terra",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.2",
        "gpt-5.1",
    ],
)
def test_the_twelve_openai_models_that_turn_thinking_off_start_at_none_cap_64(model: str) -> None:
    settings = _start(_rules(model))
    assert (settings.thinking, settings.effort, settings.max_tokens, settings.tool) == (  # type: ignore[attr-defined]
        "disabled",
        None,
        64,
        "forced",
    )
    assert settings.temperature == pytest.approx(0.0)  # type: ignore[attr-defined]


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra", "gpt-6.1-sol"])
def test_the_four_that_cannot_start_at_low_with_room_for_512(model: str) -> None:
    settings = _start(_rules(model))
    assert (settings.thinking, settings.effort, settings.max_tokens, settings.tool) == (  # type: ignore[attr-defined]
        "adaptive",
        "low",
        512,
        "auto",
    )
    assert settings.temperature is None  # type: ignore[attr-defined]


def test_gpt_4x_starts_as_today() -> None:
    assert _start(_rules("gpt-4.1-mini")) == _start(ModelRules())


def _groq(model: str) -> ModelRules:
    read = api_prices.groq_thinking((PAGES / "groq-reasoning.md").read_text())
    return rules_for_run("groq", model, thinks=read.get(model))


@pytest.mark.parametrize("model", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"])
def test_groqs_gpt_oss_starts_at_low_with_room_for_512(model: str) -> None:
    settings = _start(_groq(model))
    assert (settings.thinking, settings.effort, settings.max_tokens, settings.temperature) == (  # type: ignore[attr-defined]
        "adaptive",
        "low",
        512,
        0.0,
    )


def test_groqs_qwen_starts_with_thinking_off() -> None:
    settings = _start(_groq("qwen/qwen3.8-27b"))
    assert (settings.thinking, settings.max_tokens, settings.temperature) == ("disabled", 64, 0.0)  # type: ignore[attr-defined]


@pytest.mark.parametrize("model", ["deepseek-flash", "deepseek-v4-pro"])
def test_deepseek_starts_with_thinking_off(model: str) -> None:
    thinks = Thinks(reasons=True, efforts=("low", "high", "max"), default="high", listed=True)
    settings = _start(rules_for_run("deepseek", model, thinks=thinks))
    assert (settings.thinking, settings.max_tokens, settings.temperature) == ("disabled", 64, 0.0)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "model",
    [
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "zai-org/GLM-5.2",
        "moonshotai/Kimi-K3",
        "Qwen/Qwen3.5-9B",
        "zai-org/GLM-5.3",
    ],
)
def test_togethers_named_hybrids_and_glm_5_3_start_with_thinking_off(model: str) -> None:
    read = api_prices.together_thinking((PAGES / "together-reasoning.md").read_text())
    settings = _start(rules_for_run("together", model, thinks=read[model]))
    assert (settings.thinking, settings.max_tokens, settings.temperature) == ("disabled", 64, 0.0)  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["gemma4_12b", "qwen3_14b"])
def test_ollama_starts_with_thinking_off_as_today(name: str) -> None:
    shown = factory.thinks_of_show(json.loads((PAGES / f"ollama-show-{name}.json").read_text()))
    assert _start(rules_for_run("ollama", name, thinks=shown)) == _start(
        rules_for_run("ollama", name)
    )


@pytest.mark.parametrize(
    "model", ["claude-haiku-5-5", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"]
)
def test_claude_starts_as_today(model: str) -> None:
    rules = rules_for_run("anthropic", model, card=card(model))
    assert rules.temperature == "never"
    assert _start(rules).temperature is None  # type: ignore[attr-defined]


# ─── the three temperature rules ─────────────────────────────────────────────


def test_always_sends_a_temperature_whether_or_not_the_model_thinks() -> None:
    rules = _groq("openai/gpt-oss-20b")
    assert rules.temperature == "always"
    for thinking in (None, "disabled", "adaptive"):
        assert temperature_for(rules, thinking) == pytest.approx(0.0)


@pytest.mark.parametrize("rules", [_rules("gpt-5.4"), _rules("gpt-6-luna")])
def test_off_only_sends_a_temperature_at_none_and_none_above(rules: ModelRules) -> None:
    assert rules.temperature == "off_only"
    assert temperature_for(rules, "disabled") == pytest.approx(0.0)
    assert temperature_for(rules, "adaptive") is None
    for level in rules.efforts:
        asked = resolve(AskedSettings(effort=level), rules, default_cap=64, think_cap=THINK_CAP)
        assert asked.temperature is None, level


def test_deepseek_takes_a_temperature_only_with_thinking_off() -> None:
    rules = rules_for_run(
        "deepseek", "deepseek-flash", thinks=Thinks(reasons=True, efforts=("low", "high", "max"))
    )
    assert rules.temperature == "off_only"


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra", "gpt-6.1-sol"])
def test_never_on_the_openai_models_that_cannot_turn_thinking_off(model: str) -> None:
    rules = _rules(model)
    assert rules.temperature == "never"
    for level in rules.efforts:
        asked = resolve(AskedSettings(effort=level), rules, default_cap=64, think_cap=THINK_CAP)
        assert asked.temperature is None


# ─── --target-effort against each model's own levels ─────────────────────────


@pytest.mark.parametrize(
    ("rules", "effort", "said"),
    [
        (
            _rules("gpt-5.5"),
            "max",
            "--target-effort max: this model takes low, medium, high, xhigh or none",
        ),
        (
            _rules("gpt-6.1-sol"),
            "none",
            "this model cannot turn its thinking off; the lowest effort it takes is low",
        ),
        (
            _groq("openai/gpt-oss-20b"),
            "xhigh",
            "--target-effort xhigh: this model takes low, medium, high",
        ),
    ],
)
def test_an_effort_a_model_does_not_take_is_refused_naming_its_levels(
    rules: ModelRules, effort: str, said: str
) -> None:
    with pytest.raises(SettingsRefused) as refused:
        resolve(AskedSettings(effort=effort), rules, default_cap=64, think_cap=THINK_CAP)
    assert said in str(refused.value)


@pytest.mark.parametrize(
    ("provider", "rules", "effort"),
    [
        ("openai", _rules("gpt-6-luna"), "high"),
        ("groq", _groq("qwen/qwen3.8-27b"), "medium"),
        (
            "deepseek",
            rules_for_run(
                "deepseek", "d", thinks=Thinks(reasons=True, efforts=("low", "high", "max"))
            ),
            "max",
        ),
        (
            "together",
            rules_for_run(
                "together",
                "zai-org/GLM-5.3",
                thinks=Thinks(reasons=True, efforts=_ALL, takes_none=True, listed=True),
            ),
            "low",
        ),
        (
            "ollama",
            rules_for_run(
                "ollama",
                "gpt-oss:20b",
                thinks=Thinks(reasons=True, efforts=("low", "medium", "high"), listed=True),
            ),
            "high",
        ),
    ],
)
def test_a_level_a_model_takes_is_asked_on_every_provider(
    provider: str, rules: ModelRules, effort: str
) -> None:
    settings = resolve(AskedSettings(effort=effort), rules, default_cap=64, think_cap=THINK_CAP)
    assert (settings.thinking, settings.effort, settings.tool, settings.max_tokens) == (
        "adaptive",
        effort,
        "auto",
        512,
    )


def test_a_model_that_thinks_or_not_takes_no_level() -> None:
    read = api_prices.together_thinking((PAGES / "together-reasoning.md").read_text())
    rules = rules_for_run("together", "zai-org/GLM-5.2", thinks=read["zai-org/GLM-5.2"])
    with pytest.raises(SettingsRefused, match="this model takes no effort level, only none"):
        resolve(AskedSettings(effort="low"), rules, default_cap=64, think_cap=THINK_CAP)


def test_every_level_iterate_knows_is_a_level_some_page_lists() -> None:
    listed = {level for model in _TABLE_A for level in _page(model).efforts}
    assert listed == set(EFFORTS) - {"none"}


def test_an_effort_sentence_with_no_closing_stop_is_not_read_into_the_next_paragraph() -> None:
    page = "Reasoning.effort supports: none, low, medium (default)\n\n- 128,000 max output tokens\n"
    assert api_prices.effort_sentence(page) == (("low", "medium"), True, "medium")


def test_a_fast_row_dearer_on_output_is_read_at_its_dearer_ratio() -> None:
    page = (
        "### Standard pricing data\n\n| Model | Input | Output |\n| --- | --- | --- |\n"
        "| m | $1.00 | $10.00 |\n\n### Fast pricing data\n\n"
        "| Model | Input | Output |\n| --- | --- | --- |\n| m | $2.00 | $25.00 |\n"
    )
    assert api_prices.openai_tiers(page, "m").fast_rate == pytest.approx(2.5)
