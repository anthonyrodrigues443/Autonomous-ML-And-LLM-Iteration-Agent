"""Every call shape a run sent before the settings each provider takes were read files
its answers under the same key it did: the keys origin/main (6d50b81) computed for each
shape, kept in tests/fixtures/settings/cache-keys-main.json, hashed again here. A
change to a cache key would make every answer Day 9 paid for be bought again."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from iterate.core.call_settings import (
    THINK_CAP,
    AskedSettings,
    CallSettings,
    ModelRules,
    resolve,
    rules_for_run,
)
from iterate.core.prompt_runtime import _key, call_key_for
from iterate.core.prompting import Prompt
from iterate.llm import factory
from tests.unit.card_fixtures import card

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
MAIN = json.loads((FIXTURES / "settings" / "cache-keys-main.json").read_text())
PROMPT = Prompt(system="Say whether the comment is toxic.", user_template="{text}")
RENDERED = "comment 3"


def _keys(
    provider: str, model: str, settings: CallSettings | None, default_cap: int = 64
) -> list[str]:
    call = call_key_for(settings, provider=provider, model=model, default_cap=default_cap)
    return [_key("x|h", model, PROMPT, RENDERED, call), _key("", model, PROMPT, RENDERED, call)]


def _ollama_show(name: str) -> object:
    return factory.thinks_of_show(
        json.loads((FIXTURES / "settings" / "pages" / f"ollama-show-{name}.json").read_text())
    )


_SHAPES = {
    "day7-openai": ("openai", "gpt-4.1-mini", None, 64),
    "openai-gpt4": (
        "openai",
        "gpt-4.1-mini",
        resolve(AskedSettings(), ModelRules(), default_cap=64, think_cap=THINK_CAP),
        64,
    ),
    "openai-gpt4-512": ("openai", "gpt-4.1-mini", CallSettings(max_tokens=512), 64),
    "openai-gpt4-free": (
        "openai",
        "gpt-4.1-mini",
        resolve(AskedSettings(), ModelRules(), default_cap=512, think_cap=2048),
        512,
    ),
    "groq-64": ("groq", "openai/gpt-oss-20b", CallSettings(max_tokens=64), 64),
    "groq-512": ("groq", "openai/gpt-oss-20b", CallSettings(max_tokens=512), 64),
    "deepseek-64": ("deepseek", "deepseek-flash", CallSettings(max_tokens=64), 64),
    "together-64": ("together", "zai-org/GLM-5.2", CallSettings(max_tokens=64), 64),
    "ollama-day7": ("ollama", "gemma4:12b", None, 64),
}


@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_each_shape_main_sent_keeps_its_key(name: str) -> None:
    provider, model, settings, cap = _SHAPES[name]
    assert _keys(provider, model, settings, cap) == MAIN[name]


@pytest.mark.parametrize(
    "rules",
    [
        rules_for_run("ollama", "gemma4:12b"),
        rules_for_run("ollama", "gemma4:12b", thinks=_ollama_show("gemma4_12b")),  # type: ignore[arg-type]
        rules_for_run("ollama", "gemma4:12b", thinks=_ollama_show("qwen3_14b")),  # type: ignore[arg-type]
    ],
)
def test_the_ollama_default_keeps_its_key_whatever_show_says(rules: ModelRules) -> None:
    settings = resolve(AskedSettings(), rules, default_cap=64, think_cap=THINK_CAP)
    assert _keys("ollama", "gemma4:12b", settings) == MAIN["ollama-default"]


def test_gpt_4x_resolved_from_its_page_keeps_its_key() -> None:
    page = (FIXTURES / "settings" / "openai-models" / "gpt-4.1-mini.md").read_text()
    from iterate.core import api_prices

    thinks = api_prices._openai_page(page).thinks()
    rules = rules_for_run("openai", "gpt-4.1-mini", thinks=thinks)
    settings = resolve(AskedSettings(), rules, default_cap=64, think_cap=THINK_CAP)
    assert _keys("openai", "gpt-4.1-mini", settings) == MAIN["openai-gpt4"]


_CLAUDE = [name for name in MAIN if name.startswith("claude-")]


@pytest.mark.parametrize("name", _CLAUDE)
def test_every_claude_shape_keeps_its_key(name: str) -> None:
    rest = name.removeprefix("claude-")
    model = next(m for m in sorted(MAIN_MODELS, key=len, reverse=True) if rest.startswith(m))
    effort = rest.removeprefix(model).removeprefix("-") or None
    rules = rules_for_run("anthropic", model, card=card(model))
    settings = resolve(AskedSettings(effort=effort), rules, default_cap=64, think_cap=THINK_CAP)
    assert _keys("anthropic", model, settings) == MAIN[name]


MAIN_MODELS = [path.stem for path in (FIXTURES / "model_cards").glob("*.json")]


def test_every_shape_main_keyed_is_checked() -> None:
    checked = set(_SHAPES) | {"ollama-default"} | set(_CLAUDE)
    assert checked == set(MAIN)
    assert len(_CLAUDE) > 30
