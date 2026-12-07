"""The models under test a prompt run refuses until Day 8: they reason past the cap."""

from __future__ import annotations

import subprocess
import sys

import pytest

from iterate.llm.reasoning_models import refused

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("model", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"])
def test_groq_gpt_oss_is_refused_and_the_message_names_day_8(model: str) -> None:
    why = refused("groq", model)

    assert why == (
        f"groq {model} reasons before it answers, and a prompt run allows an answer 64 "
        "tokens, so every record would come back unusable. Day 8 makes these callable; "
        "pick another model for now (qwen/qwen3.8-27b answers in 26 tokens)"
    )


@pytest.mark.parametrize(
    "model",
    ["gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5-2025-08-07"],
)
def test_every_openai_name_starting_gpt_5_is_refused(model: str) -> None:
    why = refused("openai", model)

    assert why is not None
    assert why.startswith(f"openai {model} reasons before it answers")
    assert "Day 8 makes the gpt-5 models callable" in why
    assert why.endswith("(gpt-4.1-mini or gpt-4o-mini)")


def test_a_name_is_matched_whatever_its_case_and_spacing() -> None:
    assert refused("groq", " OpenAI/GPT-OSS-20B ") is not None
    assert refused("openai", "GPT-5-mini") is not None


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("groq", "qwen/qwen3.8-27b"),
        ("groq", "llama-3.3-70b"),
        ("openai", "gpt-4o-mini"),
        ("openai", "gpt-4.1"),
        # The same weights elsewhere are not measured, so they are not refused.
        ("together", "openai/gpt-oss-20b"),
        ("ollama", "gpt-oss:20b"),
        ("openai-compatible", "gpt-5"),
        ("anthropic", "claude-haiku-4-5"),
    ],
)
def test_every_other_model_is_left_alone(provider: str, model: str) -> None:
    assert refused(provider, model) is None


def test_the_refusal_needs_no_providers_library() -> None:
    """It runs before a key is looked at or a library installed."""
    probe = (
        "import sys\n"
        "from iterate.llm.reasoning_models import refused\n"
        "assert refused('groq', 'openai/gpt-oss-20b')\n"
        "print(sorted(m for m in ('openai', 'anthropic', 'httpx', 'pydantic') "
        "if m in sys.modules))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"
