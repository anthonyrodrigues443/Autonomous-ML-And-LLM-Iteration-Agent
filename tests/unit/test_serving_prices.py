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


def test_each_cloud_ships_a_box_with_all_of_its_cpu() -> None:
    """With no list fetched, a busy service still has a box that can run flat out."""
    whole: dict[str, tuple[str, float]] = {}
    for host in sorted(prices.shipped().machines("cpu"), key=lambda h: h.usd_per_hour or 0.0):
        if (host.cloud, host.name) not in prices.burst_shares():
            whole.setdefault(host.cloud, (host.name, round((host.usd_per_hour or 0.0) * 730, 2)))

    assert whole == {
        "aws": ("c6g.medium", 24.82),
        "gcp": ("e2-highcpu-2", 36.11),
        "azure": ("D2pls_v6", 45.26),
    }


def test_every_shipped_row_was_read_from_the_clouds_own_list() -> None:
    own = {
        "aws": prices.AWS_CSV_URL.format(region="us-east-1"),
        "gcp": prices.GCP_SKUS_URL,
        "azure": prices.AZURE_API_URL,
    }

    assert all(host.source == own[host.cloud] for host in prices.shipped().hosts)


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

    assert table.read_on("aws") == "2026-12-22"
    assert (
        table.provenance()
        == "aws shipped 2026-12-22, azure shipped 2026-12-23, gcp shipped 2026-12-22"
    )


def test_a_prompts_serving_price_says_it_was_read_live() -> None:
    from tests.unit.price_fixtures import live_price_row

    table = prices.shipped().model_copy(
        update={"api_models": [live_price_row("openai", "gpt-4o-mini")]}
    )
    measured = '{"system": "s", "user_template": "{t}", "tokens_in_per_record": 600.0}'
    facts = serving.facts_from_prompt(measured, provider="openai", model="gpt-4o-mini")

    assert serving.profile(facts, 1000, table).prices_as_of == "openai read live 2026-09-30"


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-opus-5-5", "claude-next-9"])
def test_a_claude_prompt_is_priced_from_the_probes_call_and_no_list(model: str) -> None:
    """Measured, the probe's input holds the tool prompt Anthropic adds and the model's
    own tokenizer, so no shipped count of either is needed."""
    probe = serving.ProbeTokens(tokens_in=1012.0, tokens_out=30.0, prompt_chars=400)

    facts = serving.baseline_facts("prompt", provider="anthropic", model=model, probe=probe)

    assert (facts.tokens_in, facts.tokens_out, facts.records_measured) == (1012.0, 30.0, 0)
    assert facts.basis == [
        "about 1012 tokens in and 30 out per record, from the probe's call on one training "
        "record, because no holdout record is measured before the run"
    ]


def test_with_no_probe_a_claude_prompt_is_sized_at_its_most_as_the_tuning_spend_is() -> None:
    """Never under what Anthropic bills: its denser tokenizer, the tool prompt it adds to
    every call, and its framing of the call."""
    claude = serving.baseline_facts(
        "prompt", provider="anthropic", model="claude-opus-5-5", prompt_chars=400
    )
    other = serving.facts_from_prompt(
        None, provider="openai", model="gpt-4o-mini", prompt_chars=400
    )

    assert other.tokens_in == 100
    assert claude.tokens_in == pytest.approx(100 * 1.5 + 804 + 50)
    assert claude.basis == [
        "about 1004 tokens in and 8 out per record, estimated from the prompt text at "
        "Claude's densest tokenizer, plus up to 804 tokens of the tool prompt Anthropic adds "
        "to every call, because no holdout record is measured before the run"
    ]
