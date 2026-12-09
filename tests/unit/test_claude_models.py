"""A Claude model's rules, read from the record Anthropic's Models API served for it on
2026-12-09: no model name decides anything."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from iterate.core.call_settings import ModelRules
from iterate.llm import claude_models
from iterate.llm.claude_models import from_card, retired, retiring, us_only_premium
from tests.unit.card_fixtures import CARDS, card, card_names, with_fields

pytestmark = pytest.mark.unit

_ALL_FIVE = ("low", "medium", "high", "xhigh", "max")


@pytest.mark.parametrize(
    ("name", "thinking_off", "efforts", "max_output"),
    [
        ("claude-haiku-4-5", "not_needed", (), 64_000),
        ("claude-haiku-5-5", "disabled", _ALL_FIVE, 128_000),
        ("claude-sonnet-5", "disabled", _ALL_FIVE, 128_000),
        ("claude-opus-5", "disabled", _ALL_FIVE, 128_000),
        ("claude-opus-4-8", "disabled", _ALL_FIVE, 128_000),
        ("claude-sonnet-4-6", "disabled", ("low", "medium", "high", "max"), 128_000),
        ("claude-sonnet-5-5", "between_tools", _ALL_FIVE, 128_000),
        ("claude-opus-5-5", "cannot", _ALL_FIVE, 128_000),
        ("claude-fable-5-1", "cannot", _ALL_FIVE, 128_000),
        ("claude-fable-5-2", "cannot", _ALL_FIVE, 128_000),
    ],
)
def test_every_record_kept_gives_the_rules_its_table_row_says(
    name: str, thinking_off: str, efforts: tuple[str, ...], max_output: int
) -> None:
    record = card(name)
    assert record is not None

    assert from_card(record) == ModelRules(
        efforts=efforts,
        thinking_off=thinking_off,  # type: ignore[arg-type]
        takes_temperature=False,
        max_output=max_output,
        source="the Models API",
        levels_known=True,
        lifecycle="active",
        retires_at=None,
    )


def test_every_record_in_the_folder_is_read_and_none_is_left_out() -> None:
    assert card_names() == [
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-haiku-4-5",
        "claude-haiku-5-5",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-sonnet-4-6",
        "claude-sonnet-5",
        "claude-sonnet-5-5",
    ]
    for name in card_names():
        assert from_card(json.loads((CARDS / f"{name}.json").read_text())).source


def test_the_haiku_4_5_alias_is_served_under_its_dated_id() -> None:
    record = card("claude-haiku-4-5")
    assert record is not None
    assert record["id"] == "claude-haiku-4-5-20251001"


def test_a_record_the_older_sdk_leaves_untyped_reads_the_same() -> None:
    """The 0.x SDK keeps fields it has no type for as plain dicts; the record is read as
    plain JSON values either way."""
    record = card("claude-sonnet-5-5")
    assert record is not None
    assert from_card(json.loads(json.dumps(record))).thinking_off == "between_tools"


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"capabilities": None},
        {"capabilities": {"thinking": {"supported": False}}},
        {"capabilities": {"thinking": {"supported": True, "types": "adaptive"}}},
    ],
)
def test_a_record_with_no_thinking_it_can_read_thinks_only_when_asked(
    record: dict[str, Any],
) -> None:
    rules = from_card(record)

    assert (rules.thinking_off, rules.efforts, rules.max_output) == ("not_needed", (), None)


def test_effort_levels_need_effort_itself_to_be_supported() -> None:
    record = card("claude-opus-5-5")
    assert record is not None
    effort = {**record["capabilities"]["effort"], "supported": False}

    rules = from_card({**record, "capabilities": {**record["capabilities"], "effort": effort}})

    assert rules.efforts == ()


@pytest.mark.parametrize("value", [True, 0, -5, "128000", None])
def test_a_max_tokens_that_is_not_a_count_is_no_limit(value: object) -> None:
    assert from_card(with_fields("claude-opus-5", max_tokens=value)).max_output is None


def test_a_record_names_no_model_and_the_module_names_none() -> None:
    """The rules come from the record, and the code holds no list to go stale."""
    source = Path(claude_models.__file__).read_text(encoding="utf-8")
    strings = [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert not [s for s in strings if re.search(r"claude-(haiku|sonnet|opus|fable|mythos)", s)]


# ─── retired and retiring ────────────────────────────────────────────────────


_TODAY = date(2026, 12, 9)


@pytest.mark.parametrize(
    "fields",
    [
        {"lifecycle": "retired"},
        {"retires_at": "2026-12-01T00:00:00Z"},
        {"retires_at": "2026-12-09"},
    ],
)
def test_a_retired_model_is_refused_naming_the_record(fields: dict[str, Any]) -> None:
    rules = from_card(with_fields("claude-opus-5", **fields))

    said = retired("claude-opus-5", rules, today=_TODAY)

    assert said is not None
    assert said.startswith("Anthropic retired claude-opus-5")
    assert "Pick a model the Models API lists as active" in said
    assert retiring("claude-opus-5", rules, today=_TODAY) is None


def test_a_model_retiring_within_30_days_is_named_once() -> None:
    rules = from_card(
        with_fields("claude-opus-5", lifecycle="deprecated", retires_at="2027-01-08 00:00:00+00:00")
    )

    assert retired("claude-opus-5", rules, today=_TODAY) is None
    assert retiring("claude-opus-5", rules, today=_TODAY) == (
        "Anthropic retires claude-opus-5 on 2027-01-08, in 30 days: a run still going then "
        "will fail, and so will a delivered notebook run after it"
    )
    tomorrow = from_card(with_fields("claude-opus-5", retires_at="2026-12-10"))
    assert "in 1 day:" in str(retiring("claude-opus-5", tomorrow, today=_TODAY))


@pytest.mark.parametrize("retires_at", [None, "2027-01-09", "not a date", 12])
def test_an_active_model_or_one_retiring_later_says_nothing(retires_at: object) -> None:
    rules = from_card(with_fields("claude-opus-5", retires_at=retires_at))

    assert retired("claude-opus-5", rules, today=_TODAY) is None
    assert retiring("claude-opus-5", rules, today=_TODAY) is None


# ─── the US-only premium ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("model", "premium"),
    [
        ("claude-haiku-4-5", False),
        ("claude-haiku-4-5-20251001", False),
        ("claude-opus-4-5-20251101", False),
        ("claude-3-5-haiku-20241022", False),
        ("claude-sonnet-4-6", True),
        ("claude-opus-4-8", True),
        ("claude-sonnet-5", True),
        ("claude-sonnet-5-20260101", True),
        ("claude-haiku-5-5", True),
        ("claude-fable-5-2", True),
        ("claude-next-9", True),
        ("my-gateway-name", True),
    ],
)
def test_the_us_only_premium_is_read_off_the_version_not_a_list(model: str, premium: bool) -> None:
    assert us_only_premium(model) is premium


# ─── the forced tool's 400 ───────────────────────────────────────────────────


def test_the_documented_forced_tool_400_is_known_by_its_words() -> None:
    said = (
        "BadRequestError: Error code: 400 - {'type': 'error', 'error': {'type': "
        "'invalid_request_error', 'message': 'tool_choice: type \"tool\" and \"any\" are not "
        "supported for this model.'}}"
    )

    assert claude_models.forced_tool_refused(said)
    assert not claude_models.forced_tool_refused("model did not produce a usable answer")
    assert not claude_models.forced_tool_refused(
        "BadRequestError: Error code: 400 - max_tokens: 64001 > 64000"
    )


def test_the_rules_need_no_provider_library() -> None:
    code = (
        "import sys\n"
        "for name in ('anthropic', 'openai', 'httpx', 'pandas'):\n"
        "    sys.modules[name] = None\n"
        "import iterate.llm.claude_models\n"
        "print('ok')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.stdout.strip() == "ok", done.stderr
