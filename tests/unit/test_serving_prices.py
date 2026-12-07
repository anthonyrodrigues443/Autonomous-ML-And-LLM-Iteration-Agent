"""The shipped price snapshot: dated, sourced, and consistent with the estimator."""

from __future__ import annotations

from datetime import date

import pytest

from iterate.core import prices, serving
from iterate.targets import net

pytestmark = pytest.mark.unit


def test_the_snapshot_ships_and_is_dated() -> None:
    table = prices.shipped()

    assert date.fromisoformat(table.snapshot_date) <= date.today()
    assert table.hosts
    # A model's price is read live from its provider's page, never shipped.
    assert table.api_models == []


def test_every_row_says_where_it_came_from_and_when() -> None:
    table = prices.shipped()

    for row in table.hosts:
        assert row.source.startswith("https://"), row.name
        assert date.fromisoformat(row.read_on) <= date.fromisoformat(table.snapshot_date)


def test_each_cloud_has_a_cpu_box_and_a_gpu_box() -> None:
    table = prices.shipped()

    for cloud in ("aws", "gcp", "azure"):
        assert any(h.cloud == cloud for h in table.machines("cpu")), cloud
        assert any(h.cloud == cloud for h in table.machines("gpu")), cloud


def test_a_gpu_rate_is_only_claimed_where_a_plain_torch_number_was_published() -> None:
    table = prices.shipped()
    rated = {h.name for h in table.machines("gpu") if h.resnet50_224_ms is not None}

    assert rated == {"g4dn.xlarge", "NC4as_T4_v3", "n1-standard-4 + T4"}


def test_the_reference_latencies_cover_the_backbones_and_the_estimator_families() -> None:
    ref = prices.shipped().cpu_reference

    assert set(ref.backbone_ms) == set(serving.BACKBONE_SIZES)
    assert all(set(sizes) == {"64", "128", "224"} for sizes in ref.backbone_ms.values())
    assert set(ref.tabular_ms) == set(serving.ESTIMATOR_FAMILIES)
    assert ref.tabular_margin == 2.0


def test_the_backbone_table_matches_the_vision_runner() -> None:
    assert set(serving.BACKBONE_SIZES) == set(net.BACKBONES)
    widths = {name: stages[-1][1] for name, stages in net.STAGES.items()}
    assert widths == serving.FEATURES


def test_no_model_is_priced_from_the_shipped_file() -> None:
    table = prices.shipped()

    assert table.api("openai", "gpt-4o-mini") is None
    assert table.api("anthropic", "claude-haiku-4-5") is None


def test_a_live_row_is_found_under_the_name_typed_in_any_case() -> None:
    from tests.unit.price_fixtures import live_price_row

    row = live_price_row("openai", "gpt-4o-mini")
    table = prices.shipped().model_copy(update={"api_models": [row]})

    assert table.api("OpenAI", "GPT-4o-mini") is row
    assert table.api("openai", "gpt-4.1") is None


def test_a_shipped_price_is_dated_by_the_day_its_own_rows_were_read() -> None:
    """The table is dated by its newest row; a machine read days before must not look
    as new as that."""
    table = prices.shipped()

    assert table.read_on("aws") == "2026-09-25"
    assert (
        table.provenance()
        == "aws shipped 2026-09-25, azure shipped 2026-09-25, gcp shipped 2026-09-25"
    )


def test_a_prompts_serving_price_says_it_was_read_live() -> None:
    from tests.unit.price_fixtures import live_price_row

    table = prices.shipped().model_copy(
        update={"api_models": [live_price_row("openai", "gpt-4o-mini")]}
    )
    measured = '{"system": "s", "user_template": "{t}", "tokens_in_per_record": 600.0}'
    facts = serving.facts_from_prompt(measured, provider="openai", model="gpt-4o-mini")

    assert serving.profile(facts, 1000, table).prices_as_of == "openai read live 2026-09-30"


@pytest.mark.parametrize(
    ("model", "tool_prompt"),
    [
        ("claude-haiku-4-5", 588),
        ("claude-haiku-4-5-20251001", 588),
        ("claude-haiku-5-5", 406),
        ("claude-sonnet-5", 474),
        ("claude-opus-5", 406),
    ],
)
def test_a_claude_prompt_is_estimated_with_the_tool_prompt_anthropic_adds(
    model: str, tool_prompt: int
) -> None:
    """Measured, the tokens include it; estimated from the prompt's text, a short
    prompt on Claude would be priced at a fraction of its cost."""
    facts = serving.baseline_facts("prompt", provider="anthropic", model=model, prompt_chars=400)
    assert facts.tokens_in == 100 + tool_prompt
    assert facts.basis == [
        f"about {100 + tool_prompt} tokens in and 8 out per record, estimated from the prompt "
        f"text plus the {tool_prompt}-token tool prompt Anthropic adds to every call, because "
        "nothing is measured before the run"
    ]
    other = serving.facts_from_prompt(
        None, provider="openai", model="gpt-4o-mini", prompt_chars=400
    )
    assert other.tokens_in == 100
