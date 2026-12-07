"""The tuning spend estimate: calls and dollars for the model under test, before a run.

Checked against the requests and tokens the recorded runs made, on a fake price row so
the arithmetic does not move with the shipped prices.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import prompting, tuning
from iterate.core.prompt_runtime import (
    _DEFAULT_WORKERS,
    AnswerCache,
    _key,
    answer_tool,
    numeric_answer_tool,
)
from iterate.schemas.serving import Host
from tests.unit.price_fixtures import live_price_row

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

LABELS = ["ironic", "not ironic"]
SYSTEM = prompting.baseline_prompt("Decide whether this tweet is ironic.", LABELS).system


def _row(usd_in: float, usd_out: float, *, cloud: str = "anthropic", name: str = "m") -> Host:
    return Host(
        cloud=cloud,
        name=name,
        kind="api",
        usd_per_1m_in=usd_in,
        usd_per_1m_out=usd_out,
        source="s",
        read_on="2026-09-30",
    )


def _records(n: int, start: int = 0) -> list[str]:
    return [("t" * (76 + (i % 3))) for i in range(start, start + n)]


def _irony(**overrides: Any) -> tuning.TuningEstimate:
    """tweet_irony at 1,200 rows: a 240-record holdout, the 100-record loop slice."""
    given: dict[str, Any] = {
        "provider": "ollama",
        "model": "gemma4:12b",
        "row": None,
        "unpriced_because": None,
        "system": SYSTEM,
        "loop_records": _records(100),
        "rest_records": _records(140, 100),
        "train_records": _records(200, 240),
        "tool": answer_tool(LABELS),
        "answer_cap": 64,
        "cached_loop": 0,
        "max_iterations": 10,
        "patience": 3,
        "workers": _DEFAULT_WORKERS,
    }
    return tuning.estimate(**{**given, **overrides})


# ─── the arithmetic ──────────────────────────────────────────────────────


def test_a_call_costs_its_tokens_at_the_price_per_million_times_the_rate() -> None:
    assert tuning.per_call_usd(1_000, 100, 1.0, 5.0) == pytest.approx(0.0015)
    assert tuning.per_call_usd(1_000, 100, 1.0, 5.0, rate=1.1) == pytest.approx(0.00165)
    assert tuning.per_call_usd(0, 0, 1.0, 5.0) == 0


@pytest.mark.parametrize(
    ("usd", "text"),
    [
        (0.0042, "$0.0042"),
        (0.042, "$0.042"),
        (0.42, "$0.42"),
        (4.2, "$4.20"),
        (1500, "$1,500"),
        (0.004237, "$0.00424"),
        (0.4, "$0.40"),
        (0.00123, "$0.00123"),
        (0.0000251, "$0.0000251"),
        (999.5, "$999.50"),
        (0.9996, "$1.00"),
        (999.996, "$1,000"),
        (12_345.6, "$12,346"),
        (0.0, "$0.00"),
        (-0.0042, "-$0.0042"),
    ],
)
def test_small_money_keeps_fractions_of_a_cent(usd: float, text: str) -> None:
    assert tuning.small_money(usd) == text


# ─── the estimate against the recorded runs ──────────────────────────────

# Target requests and tokens from the Ollama server log of each recorded tweet_irony run,
# with the experiments it ran and the loop records its baseline found in the cache.
RECORDED = {
    "b220457a": {
        "requests": 3_961,
        "tokens_in": 810_958,
        "tokens_out": 64_205,
        "experiments": (6, 6),
        "cached": 100,
    },
    "demo b2ca624a": {
        "requests": 1_812,
        "tokens_in": 353_451,
        "tokens_out": 25_606,
        "experiments": (3, 3),
        "cached": 0,
    },
    "9d10c050": {
        "requests": 2_028,
        "tokens_in": 617_785,
        "tokens_out": 16_937,
        "experiments": (3, 4),
        "cached": 100,
    },
}


def _recorded_shape(run: dict[str, Any], **overrides: Any) -> tuning.TuningEstimate:
    low, high = run["experiments"]
    return _irony(cached_loop=run["cached"], patience=low, max_iterations=high, **overrides)


@pytest.mark.parametrize("name", list(RECORDED))
def test_the_calls_bracket_the_requests_a_recorded_run_made(name: str) -> None:
    run = RECORDED[name]
    est = _recorded_shape(run)

    assert est.calls[0] <= run["requests"] <= est.calls[1]


def test_b220457a_and_the_demo_land_where_the_constants_put_them() -> None:
    b220 = _recorded_shape(RECORDED["b220457a"])
    demo = _recorded_shape(RECORDED["demo b2ca624a"])

    # 0 uncached baseline records, 6 experiments of 425 + 104 calls, or of 800 + 200
    # plus two inspect sessions and the 140-record re-score.
    assert b220.calls == (6 * 529, 6 * 1_000 + 240 + 140)
    assert demo.calls == (100 + 3 * 529, 100 + 3 * 1_000 + 240 + 140)


@pytest.mark.parametrize("name", list(RECORDED))
def test_the_tokens_bracket_what_a_recorded_run_measured(name: str) -> None:
    run = RECORDED[name]
    est = _recorded_shape(run)

    assert est.calls[0] * est.tokens_in[0] <= run["tokens_in"] <= est.calls[1] * est.tokens_in[1]
    assert run["tokens_out"] <= est.calls[1] * est.tokens_out[1]


@pytest.mark.parametrize("name", list(RECORDED))
@pytest.mark.parametrize(
    ("provider", "model", "usd_in", "usd_out", "tool_prompt"),
    [
        ("anthropic", "claude-haiku-4-5", 1.0, 5.0, 588),
        ("openai", "gpt-4o-mini", 0.15, 0.6, 0),
    ],
)
def test_the_dollars_bracket_what_a_recorded_run_would_have_cost(
    name: str, provider: str, model: str, usd_in: float, usd_out: float, tool_prompt: int
) -> None:
    run = RECORDED[name]
    est = _recorded_shape(
        run, provider=provider, model=model, row=_row(usd_in, usd_out, cloud=provider, name=model)
    )
    tokens_in = run["tokens_in"] + tool_prompt * run["requests"]
    paid = tuning.per_call_usd(tokens_in, run["tokens_out"], usd_in, usd_out)

    assert est.whole[0] <= paid <= est.whole[1]


# ─── the terms ───────────────────────────────────────────────────────────


def test_the_low_end_leaves_out_the_rescore_that_only_a_winner_triggers() -> None:
    est = _irony(row=_row(1.0, 5.0), provider="anthropic", model="claude-haiku-4-5")

    assert est.rescore_calls == 140
    assert est.calls[0] == 100 + 3 * est.experiment_calls[0]
    assert est.calls[1] == 100 + 10 * est.experiment_calls[2] + est.inspect_calls_high + 140
    assert est.whole[0] == pytest.approx(est.baseline + 3 * est.experiment_calls[0] * est.call[0])
    baseline_at_the_cap = 100 * tuning.per_call_usd(est.tokens_in[0], 64, 1.0, 5.0)
    loop_at_the_high = (10 * est.experiment_calls[2] + est.inspect_calls_high) * est.call[1]
    assert est.whole[1] == pytest.approx(baseline_at_the_cap + loop_at_the_high + 140 * est.call[1])
    assert est.rescore_reserve == pytest.approx(140 * est.call[1])


def test_the_fixed_part_is_what_pass_admission_demands_before_the_baseline() -> None:
    """The re-score's share, room for every worker at the dearest call, and the baseline's
    uncached calls at the ledger's first average: a budget the run starts on is one its
    own baseline is admitted on."""
    est = _irony(row=_row(1.0, 5.0), cached_loop=40)

    assert est.workers == _DEFAULT_WORKERS
    assert est.in_flight == pytest.approx(_DEFAULT_WORKERS * est.call[1])
    assert est.fixed == pytest.approx(est.rescore_reserve + est.in_flight + 60 * est.call_typ)
    assert est.loop_cap(5.0) == pytest.approx(5.0 - est.rescore_reserve)
    assert est.baseline_fits(est.fixed * (1 + 1e-9))
    assert not est.baseline_fits(est.fixed * (1 - 1e-9))
    # The draft's fixed part priced the baseline at the starting prompt with no room.
    assert not est.baseline_fits(est.baseline + est.rescore_reserve)


def test_the_room_for_the_calls_in_flight_follows_the_baseline_s_dearest_record() -> None:
    """ask() keeps room for the other workers at the pass's own dearest call: one record
    longer than a heavily tuned prompt sets the room, as it sets admission's."""
    tool = answer_tool(LABELS)
    est = _irony(row=_row(1.0, 5.0), loop_records=["r" * 80] * 9 + ["r" * 40_000], rest_records=[])
    dearest = tuning.per_call_usd(
        tuning.call_tokens_in(len(SYSTEM) + 40_000, tool, provider="ollama", model="gemma4:12b"),
        64,
        1.0,
        5.0,
    )

    assert dearest * (_DEFAULT_WORKERS - 1) > _DEFAULT_WORKERS * est.call[1]
    assert est.in_flight == pytest.approx((_DEFAULT_WORKERS - 1) * dearest)
    assert _irony(row=_row(1.0, 5.0), workers=3).in_flight == pytest.approx(
        3 * _irony(row=_row(1.0, 5.0)).call[1]
    )


def test_pass_admission_and_the_check_before_a_run_share_one_test() -> None:
    assert tuning.pass_fits(0.1, 0.2, 3, 0.1, 0.6 + 1e-12)
    assert not tuning.pass_fits(0.1, 0.2, 3, 0.1, 0.59)


def test_the_experiment_calls_follow_the_loop_slice() -> None:
    est = _irony(loop_records=_records(25), rest_records=_records(35))

    assert est.experiment_calls == (425 + 26, 500 + 26, 800 + 50)
    assert est.baseline_calls == 25


def test_records_already_cached_cost_nothing_on_the_baseline() -> None:
    fresh = _irony(row=_row(1.0, 5.0))
    half = _irony(row=_row(1.0, 5.0), cached_loop=40)
    every = _irony(row=_row(1.0, 5.0), cached_loop=500)

    assert (half.baseline_calls, half.baseline_cached, half.baseline_uncached) == (100, 40, 60)
    assert half.baseline == pytest.approx(fresh.baseline * 0.6)
    assert half.calls[0] == fresh.calls[0] - 40
    assert (every.baseline_cached, every.baseline) == (100, 0)
    assert _irony(cached_loop=-3).baseline_cached == 0


def test_anthropic_bills_its_tool_prompt_on_every_call() -> None:
    other = _irony(provider="openai", model="claude-haiku-4-5")
    claude = _irony(provider="anthropic", model="claude-haiku-4-5")

    assert claude.tokens_in[0] - other.tokens_in[0] == pytest.approx(588)
    assert claude.tokens_in[1] - other.tokens_in[1] == pytest.approx(588)


def test_the_newer_claude_tokenizer_makes_more_tokens_of_the_same_text() -> None:
    haiku = _irony(provider="anthropic", model="claude-haiku-4-5")
    sonnet = _irony(provider="anthropic", model="claude-sonnet-5")
    opus = _irony(provider="anthropic", model="claude-opus-5")
    haiku_5_5 = _irony(provider="anthropic", model="claude-haiku-5-5")

    text = haiku.tokens_in[0] - tuning.TEMPLATE_TOKENS - 588
    assert sonnet.tokens_in[0] == pytest.approx(text * 1.3 + tuning.TEMPLATE_TOKENS + 474)
    assert opus.tokens_in[0] == pytest.approx(text * 1.3 + tuning.TEMPLATE_TOKENS + 406)
    assert haiku_5_5.tokens_in[0] == pytest.approx(text * 1.3 + tuning.TEMPLATE_TOKENS + 406)


def test_a_haiku_5_5_call_is_priced_at_its_tokens_and_its_live_price() -> None:
    row = live_price_row("anthropic", "claude-haiku-5-5")
    est = _irony(provider="anthropic", model="claude-haiku-5-5", row=row)

    assert est.call_typ == pytest.approx((est.tokens_in_typ * 0.10 + est.tokens_out[0] * 0.50) / 1e6)


def test_the_input_counts_the_system_the_record_the_tool_and_the_template() -> None:
    tool = answer_tool(LABELS)
    est = _irony(
        system="s" * 40,
        loop_records=["r" * 80] * 10,
        rest_records=[],
        train_records=["r" * 80] * 10,
        tool=tool,
    )
    tool_chars = len(json.dumps(tool.parameters)) + len(tool.name) + len(tool.description)

    assert est.tokens_in[0] == pytest.approx((40 + 80 + tool_chars) / 4 + 10)
    added_typ, added_high = 3 * 80 + 150, 6 * 80 + 800
    assert est.tokens_in_typ == pytest.approx((40 + added_typ + 80 + tool_chars) / 4 + 10)
    assert est.tokens_in[1] == pytest.approx((40 + added_high + 80 + tool_chars) / 4 + 10)


def test_one_calls_input_is_sized_the_same_for_the_estimate_and_the_cap() -> None:
    tool = answer_tool(LABELS)
    tool_chars = len(json.dumps(tool.parameters)) + len(tool.name) + len(tool.description)
    est = _irony(
        provider="anthropic",
        model="claude-sonnet-5",
        system="s" * 40,
        loop_records=["r" * 80] * 10,
        rest_records=[],
        train_records=["r" * 80] * 10,
        tool=tool,
    )

    claude = tuning.call_tokens_in(120, tool, provider="anthropic", model="claude-sonnet-5")
    assert claude == pytest.approx((120 + tool_chars) / 4 * 1.3 + 10 + 474)
    assert tuning.call_tokens_in(120, tool, provider="groq", model="qwen3") == pytest.approx(
        (120 + tool_chars) / 4 + 10
    )
    assert est.tokens_in[0] == claude


def test_a_tuned_prompt_grows_by_training_rows_the_size_of_the_training_records() -> None:
    short = _irony(train_records=["x" * 50] * 20)
    long = _irony(train_records=["x" * 500] * 20)

    assert long.tokens_in[1] - short.tokens_in[1] > (6 * 450) / 4


def test_a_free_text_answer_is_priced_at_its_cap_at_the_high_end() -> None:
    labels = _irony(row=_row(1.0, 5.0))
    free = _irony(row=_row(1.0, 5.0), tool=answer_tool(None), answer_cap=512)

    assert labels.tokens_out == (16, 64)
    assert free.tokens_out == (16, 512)
    assert free.call[1] > labels.call[1]
    assert _irony(answer_cap=8).tokens_out == (8, 8)


def test_a_numeric_tool_is_sized_like_any_other() -> None:
    est = _irony(tool=numeric_answer_tool(0.0, 5.0))

    assert est.tokens_in[0] > len(SYSTEM) / 4


def test_the_experiments_run_from_patience_to_max_iterations() -> None:
    assert _irony(patience=3, max_iterations=10).experiments == (3, 10)
    assert _irony(patience=5, max_iterations=2).experiments == (2, 2)
    assert _irony(patience=0, max_iterations=0).experiments == (0, 0)


def test_a_model_with_no_price_row_is_counted_in_calls_only() -> None:
    est = _irony(provider="together", model="some-other-model", row=None)

    assert est.unpriced_because == "no live price for some-other-model on together"
    assert not est.priced
    assert est.read_on is None
    assert (est.call, est.baseline, est.fixed, est.whole) == ((0, 0), 0, 0, (0, 0))
    assert est.in_flight == 0
    assert est.calls[1] > est.calls[0] > 0


def test_a_caller_can_say_why_a_model_with_a_row_is_not_priced() -> None:
    est = _irony(row=_row(1.0, 5.0), unpriced_because="a server you run")

    assert est.unpriced_because == "a server you run"
    assert est.whole == (0, 0)
    assert est.read_on == "2026-09-30"


def test_a_priced_estimate_carries_the_date_its_prices_were_read() -> None:
    est = _irony(row=_row(1.0, 5.0))

    assert est.priced
    assert est.read_on == "2026-09-30"
    assert est.call[0] < est.call_typ < est.call[1]
    assert est.whole[0] < est.whole[1]


# ─── the printed lines ───────────────────────────────────────────────────


def _printed(**overrides: Any) -> tuning.TuningEstimate:
    base = tuning.TuningEstimate(
        provider="anthropic",
        model="claude-haiku-4-5",
        read_on="2026-09-30",
        unpriced_because=None,
        tokens_in=(700.0, 1_000.0),
        tokens_in_typ=800.0,
        tokens_out=(16.0, 64.0),
        baseline_calls=100,
        baseline_cached=0,
        experiment_calls=(529, 604, 1_000),
        experiments=(3, 10),
        rescore_calls=140,
        inspect_calls_high=240,
        calls=(1_687, 10_480),
        call=(0.0007, 0.00121),
        call_typ=0.0007,
        baseline=0.07,
        experiment=0.42,
        rescore=0.098,
        rescore_reserve=0.17,
        workers=8,
        in_flight=0.00968,
        fixed=0.25,
        whole=(1.43, 5.8),
    )
    return dataclasses.replace(base, **overrides)


def test_the_printed_estimate_names_each_term() -> None:
    assert tuning.render(_printed(), None) == [
        "tuning spend estimate, calls to anthropic claude-haiku-4-5 only (price read live 2026-09-30):",
        "  baseline: 100 calls, $0.07 (0 of 100 already cached)",
        "  each experiment: about 600 calls, $0.42 (the coder's sample passes over training "
        "rows, about 500 calls, and its submit over the 100-record slice)",
        "  the winner's re-score: 140 calls, $0.098, only if a prompt beats the baseline",
        "  whole run: about $1.43 to $5.80 (3 to 10 experiments, about 1,700 to 10,000 "
        "calls); only --tuning-budget bounds it",
    ]


def test_the_baseline_line_prints_only_the_records_it_pays_for() -> None:
    lines = tuning.render(_printed(baseline_cached=40, baseline=0.042), None)

    assert lines[1] == "  baseline: 60 calls, $0.042 (40 of 100 already cached)"


def test_a_budget_says_what_is_held_for_the_rescore() -> None:
    lines = tuning.render(_printed(), 5.0)

    assert lines[-1] == (
        "  --tuning-budget $5: about $0.17 of it is held for the winner's re-score; when what "
        'is left cannot pay for another experiment, a run on a terminal waits for "tuning $N" '
        "and one with no one to ask stops with its best so far"
    )
    assert len(lines) == 6


def test_a_budget_below_the_low_end_says_how_many_experiments_it_covers() -> None:
    assert tuning.render(_printed(), 1.2)[-1] == (
        "  $1.20 covers about 2 experiments at about $0.42 each"
    )
    assert tuning.render(_printed(), 0.7)[-1] == (
        "  $0.70 covers about 1 experiment at about $0.42 each"
    )


def test_a_budget_under_one_experiment_says_what_it_leaves() -> None:
    assert tuning.render(_printed(), 0.5)[-1] == (
        "  $0.50 leaves about $0.25 after the baseline, the re-score and room for the calls in "
        "flight, less than one experiment at about $0.42"
    )
    assert tuning.render(_printed(rescore_reserve=0.0, rescore_calls=0, fixed=0.08), 0.3)[-1] == (
        "  $0.30 leaves about $0.22 after the baseline and room for the calls in flight, less "
        "than one experiment at about $0.42"
    )


def test_a_budget_reads_the_same_in_the_estimate_as_in_the_summary() -> None:
    assert tuning.budget_text(5.0) == "$5"
    assert tuning.budget_text(36.8) == "$36.80"
    assert tuning.budget_text(0.5) == "$0.50"
    assert tuning.budget_text(0.1025) == "$0.102"

    lines = tuning.render(_printed(rescore_reserve=0.01, fixed=0.08), 0.1025)

    assert lines[-2].startswith("  --tuning-budget $0.102: about $0.01 of it is held")
    assert lines[-1].startswith("  $0.102 leaves about $0.0225 after the baseline")


def test_a_budget_under_the_fixed_part_adds_no_covers_line() -> None:
    lines = tuning.render(_printed(), 0.2)

    assert lines[-1].startswith("  --tuning-budget $0.20: about $0.17 of it is held")


def test_no_rescore_is_printed_when_the_loop_scores_the_full_holdout() -> None:
    est = _printed(rescore_calls=0, rescore=0.0, rescore_reserve=0.0, fixed=0.07)
    lines = tuning.render(est, 5.0)

    assert not any("re-score" in line for line in lines)
    assert lines[-1] == (
        "  --tuning-budget $5: when what is left cannot pay for another experiment, a run on a "
        'terminal waits for "tuning $N" and one with no one to ask stops with its best so far'
    )


def test_one_experiment_is_said_in_the_singular() -> None:
    lines = tuning.render(_printed(experiments=(1, 1)), None)

    assert "(1 experiment, about" in lines[-1]
    assert "(6 experiments, about" in tuning.render(_printed(experiments=(6, 6)), None)[-1]


def test_an_unpriced_estimate_prints_calls_and_no_dollars() -> None:
    est = _irony(provider="together", model="some-other-model")
    lines = tuning.render(est, 5.0)

    assert lines[0] == (
        "tuning spend estimate, calls to together some-other-model only "
        "(no dollars: no live price for some-other-model on together):"
    )
    assert lines[1] == "  baseline: 100 calls (0 of 100 already cached)"
    assert lines[-1] == "  --tuning-budget $5 has nothing to count"
    assert not any("$0" in line or "$1" in line for line in lines[:-1])
    assert lines[-2] == "  whole run: 3 to 10 experiments, about 1,700 to 10,000 calls"


def test_the_printed_lines_are_plain_text() -> None:
    est = _irony(row=_row(1.0, 5.0), provider="anthropic", model="claude-haiku-4-5")
    text = "\n".join(tuning.render(est, 1.0) + tuning.render(_irony(), 1.0))

    assert "\N{EM DASH}" not in text
    assert "[" not in text


def test_an_estimate_prints_end_to_end() -> None:
    est = _irony(row=_row(1.0, 5.0), provider="anthropic", model="claude-haiku-4-5")
    lines = tuning.render(est, 1.0)

    assert lines[0].endswith("(price read live 2026-09-30):")
    assert lines[1].startswith("  baseline: 100 calls, $0.07")
    assert lines[-1].startswith("  $1 covers about 1 experiment at about $0.5")


# ─── what the cache already holds ────────────────────────────────────────


def test_cached_count_counts_the_records_the_cache_answers(tmp_path: Path) -> None:
    path = tmp_path / "prompt-answers.db"
    prompt = prompting.baseline_prompt("Decide.", LABELS)
    keys = [_key("", "m", prompt, text) for text in ("a", "b", "c", "a")]
    cache = AnswerCache(path)
    cache.put(keys[0], "ironic")
    cache.put(keys[2], "not ironic")

    assert tuning.cached_count(path, keys) == 3
    assert tuning.cached_count(path, [keys[1]]) == 0


def test_cached_count_never_creates_the_cache(tmp_path: Path) -> None:
    path = tmp_path / "nowhere" / "prompt-answers.db"
    here = tmp_path / "prompt-answers.db"

    assert tuning.cached_count(path, ["k"]) == 0
    assert tuning.cached_count(here, ["k"]) == 0
    assert not path.parent.exists()
    assert list(tmp_path.iterdir()) == []


def test_cached_count_is_zero_on_a_file_that_is_not_a_cache(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"not a database, not at all" * 100)
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()

    assert tuning.cached_count(garbage, ["k"]) == 0
    assert tuning.cached_count(empty, ["k"]) == 0


def test_cached_count_reads_more_keys_than_one_query_holds(tmp_path: Path) -> None:
    path = tmp_path / "prompt-answers.db"
    cache = AnswerCache(path)
    keys = [f"key-{i}" for i in range(1_234)]
    for key in keys[::2]:
        cache.put(key, "x")

    assert tuning.cached_count(path, keys) == 617


def test_cached_count_with_no_keys_reads_nothing(tmp_path: Path) -> None:
    assert tuning.cached_count(tmp_path / "prompt-answers.db", []) == 0


def test_cached_count_reads_a_path_a_uri_would_misread(tmp_path: Path) -> None:
    folder = tmp_path / "my runs #1?"
    folder.mkdir()
    path = folder / "prompt-answers.db"
    AnswerCache(path).put("k", "x")

    assert tuning.cached_count(path, ["k", "other"]) == 1


def test_cached_count_leaves_the_cache_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "prompt-answers.db"
    AnswerCache(path).put("k", "x")
    before = sorted(p.name for p in tmp_path.iterdir())

    tuning.cached_count(path, ["k"])

    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ─── what it costs to import ─────────────────────────────────────────────


def test_the_estimate_imports_nothing_heavy() -> None:
    code = (
        "import sys, iterate.core.tuning\n"
        "heavy = ('pydantic', 'pandas', 'numpy', 'torch', 'sklearn', 'anthropic', 'openai')\n"
        "print(sorted(m for m in heavy if m in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert done.stdout.strip() == "[]", done.stderr
