"""The Day 8 replay: the methods, the session rebuild, and one end-to-end replay in a
real kernel that makes no model call."""

from __future__ import annotations

import dataclasses
import io
import json
import random
import sqlite3
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
from sklearn.metrics import f1_score

from evals import replay_slices as rs
from iterate.core import slices
from iterate.core.prompt_runtime import UNPARSEABLE

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _session(
    truth: list[object],
    answers: list[list[str]],
    *,
    metric: str = "f1",
    kind: str = "classification",
    n_train: int = 960,
    median: float | None = None,
) -> rs.Session:
    return rs.Session(
        source="test",
        dataset="test",
        run_id="run",
        experiment_id="exp",
        metric=metric,
        kind=kind,
        n_train=n_train,
        loop_records=25,
        positions=tuple(range(len(truth))),
        truth=tuple(truth),
        answers=tuple(tuple(a) for a in answers),
        coverage=tuple(1.0 for _ in answers),
        base_in_session=True,
        median=median,
        excluded=0,
        recorded={"sample_pairs": 0, "submit_pairs": 0},
    )


def _flip(label: str) -> str:
    return "no" if label == "yes" else "yes"


def _right_on(truth: list[object], share: float, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [str(t) if rng.random() < share else _flip(str(t)) for t in truth]


# ─── scoring ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("metric", "labels"),
    [
        ("f1", ["ironic", "not ironic"]),
        ("f1", ["a", "b", "c"]),
        ("f1_macro", [f"intent{i}" for i in range(20)]),
        ("f1_macro", ["a", "b"]),
        ("accuracy", ["x", "y", "z"]),
    ],
)
def test_the_label_scorer_is_iterates_scorer(metric: str, labels: list[str]) -> None:
    rng = random.Random(7)
    fast = rs.scorer(metric, "classification")
    for trial in range(150):
        n = rng.choice([1, 3, 25, 50, 75])
        pool = labels[: rng.choice([1, len(labels)])] if trial % 4 == 0 else labels
        truth = [rng.choice(pool) for _ in range(n)]
        answers = [rng.choice([*labels, UNPARSEABLE]) for _ in range(n)]
        assert fast(truth, answers) == rs.iterate_score(metric, "classification", truth, answers)


@pytest.mark.parametrize(
    ("label", "labels"),
    [
        ("not ironic", ["ironic", "not ironic"]),
        ("ironic", ["ironic", "not ironic"]),
        ("b", ["a", "b", "c"]),
    ],
)
def test_the_replays_read_a_run_named_by_label(
    label: str, labels: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(11)
    truth = [rng.choice(labels) for _ in range(60)]
    answers = [rng.choice([*labels, UNPARSEABLE]) for _ in range(60)]
    f1 = f1_score(truth, answers, labels=[label], average=None, zero_division=0)[0]
    metric = f"f1 of {label}"
    assert rs.iterate_score(metric, "classification", truth, answers) == pytest.approx(f1)

    # The bootstrap calls it two thousand times a close call, so never iterate's scorer.
    monkeypatch.delattr(rs, "iterate_score")
    fast = rs.scorer(metric, "classification")
    assert fast(truth, answers) == pytest.approx(f1)
    others = [name for name in labels if name != label]
    assert fast(others, others) == 0.0


def test_the_pearson_scorer_reads_an_unusable_answer_as_the_median() -> None:
    rng = random.Random(3)
    fast = rs.scorer("pearson", "regression", 2.5)
    for _ in range(100):
        truth = [round(rng.uniform(0, 5), 2) for _ in range(40)]
        answers = [
            str(round(rng.uniform(0, 5), 1)) if rng.random() > 0.1 else UNPARSEABLE
            for _ in range(40)
        ]
        slow = rs.iterate_score("pearson", "regression", truth, answers, 2.5)
        assert fast(truth, answers) == pytest.approx(slow, abs=1e-12)
    assert fast([1.0, 2.0, 3.0], ["3", "3", "3"]) == pytest.approx(0.0)


def test_a_minimized_metric_ranks_on_its_negative() -> None:
    fast = rs.scorer("rmse", "regression", 0.0)
    assert rs.sign("rmse") < 0 < rs.sign("f1")
    assert fast([1.0, 2.0], ["1", "2"]) > fast([1.0, 2.0], ["3", "4"])


# ─── sizes ──────────────────────────────────────────────────────────────


def test_sizes_at_full_scale_are_the_shipped_ones() -> None:
    sizes = rs.Sizes.at(1.0, 960)
    assert (sizes.base, sizes.step, sizes.cap, sizes.per_label, sizes.screen) == (
        slices.base_floor(960),
        slices.STEP,
        slices.check_size(slices.base_floor(960), 960),
        slices.MIN_PER_LABEL,
        rs.SCREEN_RECORDS,
    )


def test_sizes_at_half_scale_round_up() -> None:
    sizes = rs.Sizes.at(0.5, 960)
    assert (sizes.base, sizes.step, sizes.cap, sizes.per_label, sizes.screen) == (
        50,
        50,
        100,
        3,
        13,
    )


def test_base_size_at_the_shipped_floor_is_slices_base_size() -> None:
    rng = random.Random(11)
    for _ in range(200):
        labels = [f"l{i}" for i in range(rng.choice([2, 5, 20, 40]))]
        weights = [rng.random() ** 3 for _ in labels]
        target = rng.choices(labels, weights=weights, k=rng.choice([30, 150, 960]))
        order = slices.slice_order(target, kind="classification", seed=rng.randrange(99))
        assert rs.base_size(
            order,
            target,
            kind="classification",
            cap=len(target),
            floor=slices.base_floor(len(target)),
            per_label=slices.MIN_PER_LABEL,
        ) == slices.base_size(order, target, kind="classification")


# ─── the methods ────────────────────────────────────────────────────────


def test_today_picks_the_best_score_and_keeps_base_on_a_tie() -> None:
    truth: list[object] = ["yes", "no"] * 20
    good = [str(t) for t in truth]
    session = _session(truth, [_right_on(truth, 0.6, 1), good, good])
    rows = list(range(40))
    pick, calls = rs.pick_today(session, rows, rs.scorer("f1", "classification"))
    assert (pick, calls) == (1, 120)
    tied = _session(truth, [good, good, _right_on(truth, 0.5, 2)])
    assert rs.pick_today(tied, rows, rs.scorer("f1", "classification"))[0] == 0


def test_b_takes_a_clearly_better_variant_and_stops_at_the_base_sample() -> None:
    truth: list[object] = ["yes", "no"] * 100
    base = _right_on(truth, 0.55, 1)
    session = _session(truth, [base, [str(t) for t in truth]])
    order = slices.slice_order(list(truth), kind="classification")
    pick, calls, seen = rs.pick_b(
        session, order, 100, rs.Sizes.at(1.0, 960), rs.scorer("f1", "classification")
    )
    assert pick == 1
    assert calls == 200
    assert (seen.challenges, seen.close_at_base, seen.extended) == (1, 0, 0)
    assert seen.verdicts == {"better": 1}


def test_b_extends_a_close_call_to_the_cap_and_keeps_the_leader() -> None:
    truth: list[object] = ["yes", "no"] * 100
    base = _right_on(truth, 0.7, 1)
    order = slices.slice_order(list(truth), kind="classification")
    first = order[:100]
    near = list(base)
    fixed = next(i for i in first if base[i] != truth[i])
    broken = next(i for i in first if base[i] == truth[i])
    near[fixed], near[broken] = str(truth[fixed]), _flip(base[broken])
    session = _session(truth, [base, near])
    sizes = rs.Sizes.at(1.0, 960)
    pick, calls, seen = rs.pick_b(session, order, 100, sizes, rs.scorer("f1", "classification"))
    assert pick == 0
    assert (seen.close_at_base, seen.extended, seen.steps) == (1, 1, 1)
    # Both prompts are asked on the next 100 records.
    assert calls == 400
    assert seen.verdicts == {"close": 1}


def test_b_point_at_cap_hands_a_close_call_to_the_higher_score() -> None:
    truth: list[object] = ["yes", "no"] * 50
    base = _right_on(truth, 0.7, 4)
    near = list(base)
    wrong = next(i for i, (t, a) in enumerate(zip(truth, base, strict=True)) if str(t) != a)
    near[wrong] = str(truth[wrong])
    session = _session(truth, [base, near])
    order = slices.slice_order(list(truth), kind="classification")
    sizes = rs.Sizes.at(1.0, 960)
    score = rs.scorer("f1", "classification")
    assert rs.pick_b(session, order, 100, sizes, score)[0] == 0
    assert rs.pick_b(session, order, 100, sizes, score, point_at_cap=True)[0] == 1


def _one_row_apart(
    truth: list[object], base: list[str], rows: list[int], *, ahead: bool
) -> list[str]:
    """BASE's answers with one row in `rows` fixed (ahead) or broken (behind)."""
    near = list(base)
    at = next(i for i in rows if (base[i] == truth[i]) != ahead)
    near[at] = str(truth[at]) if ahead else _flip(base[at])
    return near


def test_balanced_ranks_on_the_base_sample_only_and_keeps_the_leader_on_a_tie() -> None:
    truth: list[object] = ["yes", "no"] * 50
    order = slices.slice_order(list(truth), kind="classification")
    first = set(order[:50])
    right_first = [str(t) if i in first else _flip(str(t)) for i, t in enumerate(truth)]
    session = _session(truth, [_right_on(truth, 0.7, 1), right_first, [str(t) for t in truth]])
    score = rs.scorer("f1", "classification")
    assert rs.pick_balanced(session, order, 50, score) == (1, 3 * 50)
    assert rs.pick_today(session, list(range(100)), score)[0] == 2


def test_extend_when_ahead_drops_a_close_call_the_variant_trails() -> None:
    truth: list[object] = ["yes", "no"] * 100
    base = _right_on(truth, 0.7, 1)
    order = slices.slice_order(list(truth), kind="classification")
    behind = _one_row_apart(truth, base, order[:100], ahead=False)
    session = _session(truth, [base, behind])
    sizes = rs.Sizes.at(1.0, 960)
    score = rs.scorer("f1", "classification")
    pick, calls, seen = rs.pick_b(session, order, 100, sizes, score, extend_when_ahead=True)
    assert (pick, calls) == (0, 200)
    assert (seen.close_at_base, seen.extended) == (1, 0)
    assert rs.pick_b(session, order, 100, sizes, score)[2].extended == 1


def test_extend_when_ahead_extends_a_variant_ahead_and_the_higher_score_wins_at_cap() -> None:
    truth: list[object] = ["yes", "no"] * 100
    base = _right_on(truth, 0.7, 1)
    order = slices.slice_order(list(truth), kind="classification")
    ahead = _one_row_apart(truth, base, order[:100], ahead=True)
    session = _session(truth, [base, ahead])
    sizes = rs.Sizes.at(1.0, 960)
    score = rs.scorer("f1", "classification")
    pick, calls, seen = rs.pick_b(session, order, 100, sizes, score, extend_when_ahead=True)
    assert (pick, calls) == (1, 400)
    assert (seen.close_at_base, seen.extended, seen.steps) == (1, 1, 1)
    assert seen.verdicts == {"close": 1}
    assert rs.pick_b(session, order, 100, sizes, score)[0] == 0
    assert rs.pick_b(session, order, 100, sizes, score, point_at_cap=True)[:2] == (1, 400)


def test_the_screen_promotes_the_top_two_to_the_base_sample() -> None:
    truth: list[object] = ["yes", "no"] * 50
    order = slices.slice_order(list(truth), kind="classification")
    answers = [_right_on(truth, share, seed) for seed, share in enumerate((0.5, 0.6, 0.9, 0.95))]
    session = _session(truth, answers)
    sizes = rs.Sizes.at(1.0, 960)
    pick, calls = rs.pick_screen(session, order, 100, sizes, rs.scorer("f1", "classification"))
    assert pick in (2, 3)
    assert calls == 4 * 25 + 2 * 75


def test_top2_promotes_the_top_two_on_the_base_sample_and_the_cap_decides() -> None:
    truth: list[object] = ["yes", "no"] * 100
    order = slices.slice_order(list(truth), kind="classification")
    sample = set(order[:100])
    # Right on every base-sample record, wrong past it: first on the sample, last at the cap.
    sample_only = [str(t) if i in sample else _flip(str(t)) for i, t in enumerate(truth)]
    answers = [_right_on(truth, 0.6, 1), sample_only, _right_on(truth, 0.85, 2)]
    answers.append(_right_on(truth, 0.5, 3))
    session = _session(truth, answers)
    score = rs.scorer("f1", "classification")
    pick, calls = rs.pick_top2(session, order, 100, 200, score)
    assert (pick, calls) == (2, 4 * 100 + 2 * 100)
    assert rs.pick_balanced(session, order, 100, score)[0] == 1
    assert rs.pick_today(session, list(range(200)), score)[0] == 2


def test_top2_with_one_variant_promotes_base_and_that_variant() -> None:
    truth: list[object] = ["yes", "no"] * 100
    order = slices.slice_order(list(truth), kind="classification")
    session = _session(truth, [_right_on(truth, 0.6, 1), _right_on(truth, 0.9, 2)])
    pick, calls = rs.pick_top2(session, order, 100, 200, rs.scorer("f1", "classification"))
    assert (pick, calls) == (1, 2 * 200)


def test_top2_hands_a_tie_at_the_cap_to_the_earlier_variant() -> None:
    truth: list[object] = ["yes", "no"] * 100
    base = _right_on(truth, 0.7, 1)
    order = slices.slice_order(list(truth), kind="classification")
    # One "yes" fixed on the base sample and one "yes" broken past it: ahead on the
    # sample, the same f1 on all 200.
    near = list(base)
    fixed = next(i for i in order[:100] if truth[i] == "yes" and base[i] != "yes")
    broken = next(i for i in order[100:] if truth[i] == "yes" and base[i] == "yes")
    near[fixed], near[broken] = "yes", "no"
    session = _session(truth, [base, near, _right_on(truth, 0.3, 2)])
    score = rs.scorer("f1", "classification")
    assert score(truth, near) == score(truth, base)
    assert rs.pick_balanced(session, order, 100, score)[0] == 1
    assert rs.pick_top2(session, order, 100, 200, score) == (0, 3 * 100 + 2 * 100)
    assert rs.pick_top2(session, order, 100, 200, score, tie_to_base_rank=True)[0] == 1


def test_top2_with_no_rows_past_the_base_sample_is_todays_pick() -> None:
    truth: list[object] = ["yes", "no"] * 30
    answers = [_right_on(truth, share, seed) for seed, share in enumerate((0.6, 0.6, 0.8, 0.8))]
    session = _session(truth, answers)
    order = slices.slice_order(list(truth), kind="classification")
    score = rs.scorer("f1", "classification")
    assert rs.pick_top2(session, order, 60, 60, score) == (
        rs.pick_today(session, list(range(60)), score)[0],
        4 * 60,
    )


def test_top2_buys_base_once_per_run() -> None:
    def entry(run: str, promoted: list[int]) -> dict[str, Any]:
        full = {"base_rows": 100, "cap": 200, "top2_promoted": promoted}
        return {
            "source": "s",
            "run": run,
            "full_size": full | {"calls_per_experiment": {"top2": 525}},
        }

    entries = [entry("r1", [1, 0]), entry("r1", [2, 0]), entry("r1", [2, 1]), entry("r2", [0, 3])]
    assert rs.top2_base_once(entries) == [525, 525 - 100 - 100, 525 - 100, 525]


def test_judge_reports_every_method_and_the_runs_own_draw() -> None:
    truth: list[object] = ["yes", "no"] * 50
    answers = [_right_on(truth, share, seed) for seed, share in enumerate((0.6, 0.65, 0.9))]
    result = rs.judge(_session(truth, answers), splits=12, scale=0.5)
    assert set(result["held_out"]) == {*rs.RULES, "base", "oracle"}
    for spread in result["held_out"].values():
        assert set(spread) == {"mean", "p10", "own"}
    assert result["ranking_rows"] == 50
    assert result["gate"]["pass"] == (result["gate"]["gap"] >= -rs.GATE)
    assert set(result["gaps"]) == set(rs.RULES) == set(result["ranking_calls_in_replay"])
    assert result["gaps"]["today"] == pytest.approx(0.0)
    assert result["gaps"]["b"] == result["gate"]["gap"]
    assert result["ranking_calls_in_replay"]["balanced"] == 3 * result["b_base_rows"]
    assert 0.0 <= result["b_ahead_extension"]["extended_share"] <= 1.0
    # The base sample is the whole ranking half: top 2 promoted ranks as today does.
    assert result["ranking_calls_in_replay"]["top2"] == 3 * result["b_base_rows"]
    assert result["top2"]["promoted_share"] == pytest.approx(0.0)
    assert result["gaps"]["top2"] == pytest.approx(0.0)
    again = rs.judge(_session(truth, answers), splits=12, scale=0.5)
    assert again == result


def test_judge_promotes_the_top_two_to_the_scaled_cap() -> None:
    truth: list[object] = ["yes", "no"] * 100
    answers = [_right_on(truth, share, seed) for seed, share in enumerate((0.6, 0.65, 0.9))]
    result = rs.judge(_session(truth, answers), splits=8, scale=0.5)
    assert result["ranking_rows"] == 100
    assert result["b_base_rows"] == 50
    assert result["top2"]["cap_rows"] == 100
    assert result["top2"]["promoted_share"] == pytest.approx(1.0)
    assert result["ranking_calls_in_replay"]["top2"] == 3 * 50 + 2 * 50
    assert 0.0 <= result["top2"]["tie_rule_differs_share"] <= 1.0


def test_full_size_counts_calls_at_the_shipped_sizes() -> None:
    truth: list[object] = ["yes", "no"] * 75
    answers = [_right_on(truth, 0.6, 1), [str(t) for t in truth], _right_on(truth, 0.6, 1)]
    full = rs.full_size(_session(truth, answers))
    assert (full["base_rows"], full["cap"], full["steps_to_cap"]) == (100, 200, 1)
    calls = full["calls_per_experiment"]
    assert calls["today"] == 3 * 150 + 25
    assert calls["screen"] == 3 * 25 + 2 * 75 + 25
    # The second variant leads; the third answers as BASE does, clearly worse than it.
    assert full["verdicts_at_base"] == {"better": 1, "worse": 1}
    assert calls["b"] == calls["b_point"] == calls["b_ahead"] == 3 * 100 + 25
    assert calls["balanced"] == 3 * 100 + 25
    assert full["b_ahead_extended_share"] == pytest.approx(0.0)
    # BASE and the third tie on the sample; BASE is the earlier, so it goes up.
    assert full["top2_promoted"] == [1, 0]
    assert calls["top2"] == 3 * 100 + 2 * (200 - 100) + 25


def test_full_size_holds_the_base_to_the_sessions_rows_and_checks_twice_it() -> None:
    """3,672 training rows give a floor of 368, past the 150 rows the session measured:
    the base is those 150 and the check twice that, as today's count is on those rows."""
    truth: list[object] = ["yes", "no"] * 75
    answers = [_right_on(truth, share, seed) for seed, share in enumerate((0.5, 0.75, 0.95))]
    full = rs.full_size(_session(truth, answers, n_train=3672))
    assert (full["base_rows"], full["cap"]) == (150, 300)
    assert full["top2_promoted"] == [2, 1]
    calls = full["calls_per_experiment"]
    assert calls["top2"] == 3 * 150 + 2 * 150 + 25


def test_full_size_extends_only_a_leading_variant_when_ahead() -> None:
    truth: list[object] = ["yes", "no"] * 75
    base = _right_on(truth, 0.7, 1)
    order = slices.slice_order(list(truth), kind="classification")
    ahead = _one_row_apart(truth, base, order[:100], ahead=True)
    behind = _one_row_apart(truth, base, order[:100], ahead=False)
    full = rs.full_size(_session(truth, [base, ahead, behind]))
    calls = full["calls_per_experiment"]
    assert full["verdicts_at_base"] == {"close": 2}
    # B and B-fixed extend both challenges; the leader once, so ahead pays nothing more
    # when it takes the lead under B-fixed.
    assert calls["b"] == calls["b_point"] == 3 * 200 + 25
    # The trailing challenger is dropped at the base sample.
    assert calls["b_ahead"] == 100 + 2 * 200 + 25
    assert full["b_ahead_extended_share"] == pytest.approx(0.5)
    assert calls["balanced"] == 3 * 100 + 25


# ─── reading a session ──────────────────────────────────────────────────


def _asked(
    prompt: tuple[str, str],
    positions: list[int],
    *,
    missed: tuple[int, ...] = (),
    purpose: str = "session",
    where: str = "train",
) -> rs.Asked:
    return rs.Asked(
        system=prompt[0],
        user_template=prompt[1],
        where=where,
        positions=tuple(positions),
        answers=tuple("yes" for _ in positions),
        missed=missed,
        purpose=purpose,
    )


def _inputs(base: tuple[str, str]) -> rs.Inputs:
    return rs.Inputs(
        files={},
        truth=tuple("yes" for _ in range(200)),
        kind="classification",
        median=None,
        baseline=base,
    )


def _recorded(source: rs.Source) -> rs.Recorded:
    return rs.Recorded(
        source=source,
        run_id="run",
        experiment_id="exp",
        cells=(),
        train_rows=200,
        holdout_rows=25,
        labels=("no", "yes"),
        task="t",
    )


def _source(tmp_path: Path) -> rs.Source:
    return rs.Source(
        "t", tmp_path / "m.db", tmp_path / "c.db", tmp_path / "data.csv", "label", "f1", "m"
    )


def test_a_prompt_the_cache_never_answered_is_not_a_variant(tmp_path: Path) -> None:
    base, v1, v2, dead = (
        ("base", "{input}"),
        ("v1", "{input}"),
        ("v2", "{input}"),
        ("dead", "{input}"),
    )
    hundred, fifty = list(range(100)), list(range(50))
    replayed = rs.Replayed(
        asked=(
            _asked(base, hundred),
            _asked(v1, hundred),
            _asked(v2, hundred, missed=(3,)),
            _asked(dead, fifty, missed=tuple(range(50))),
        ),
        refused=(),
        cell_errors=0,
        confined=True,
    )
    session = rs.session_of(_recorded(_source(tmp_path)), _inputs(base), replayed)
    assert isinstance(session, rs.Session)
    assert session.positions == tuple(hundred)
    assert len(session.answers) == 3
    assert session.coverage == (1.0, 1.0, 0.99)
    assert session.base_in_session


def test_base_comes_from_the_replays_own_ask_when_the_session_never_asked_it(
    tmp_path: Path,
) -> None:
    base, v1, v2 = ("base", "{input}"), ("v1", "{input}"), ("v2", "{input}")
    rows = list(range(40))
    replayed = rs.Replayed(
        asked=(_asked(v1, rows), _asked(v2, rows), _asked(base, list(range(60)), purpose="replay")),
        refused=(),
        cell_errors=0,
        confined=True,
    )
    session = rs.session_of(_recorded(_source(tmp_path)), _inputs(base), replayed)
    assert isinstance(session, rs.Session)
    assert not session.base_in_session
    assert len(session.answers) == 3


def test_fewer_than_three_variants_is_a_reason_not_a_session(tmp_path: Path) -> None:
    base, v1 = ("base", "{input}"), ("v1", "{input}")
    rows = list(range(40))
    replayed = rs.Replayed(
        asked=(_asked(base, rows), _asked(v1, rows)), refused=(), cell_errors=0, confined=True
    )
    why = rs.session_of(_recorded(_source(tmp_path)), _inputs(base), replayed)
    assert why == "2 variants with BASE, fewer than 3"


# ─── end to end: a fixture run replayed in a real kernel ────────────────

_SCHEMA = """
CREATE TABLE runs (
    id TEXT PRIMARY KEY, target_name TEXT NOT NULL, baseline_json TEXT NOT NULL,
    started_at TEXT NOT NULL, finished_at TEXT, stopped_because TEXT
);
CREATE TABLE experiments (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, target_name TEXT NOT NULL,
    experiment_json TEXT NOT NULL, created_at TEXT NOT NULL
);
"""
_TASK = "say whether the note is upbeat"
_MODEL = "fixture-model"
_CELLS = [
    "sample = X_train.head(40)\ntruth = y_train.head(40)\nprint(evaluate(ask(BASE, sample), truth))\n",
    "v1 = Prompt(system=BASE.system + chr(10) + 'read it twice', user_template=BASE.user_template)\n"
    "print(evaluate(ask(v1, sample), truth))\n",
    "v2 = Prompt(system=BASE.system + chr(10) + 'mind the tone', user_template=BASE.user_template)\n"
    "print(evaluate(ask(v2, sample), truth))\nsubmit(v2)\n",
    "for attempt in (lambda: make_ask(columns=['note'], labels=None, backend='ollama', model='m'),\n"
    "                lambda: __import__('iterate.llm.factory', fromlist=['x']).build_target_client('ollama', model='m'),\n"
    "                lambda: __import__('socket').create_connection(('127.0.0.1', 9), timeout=1)):\n"
    "    try:\n"
    "        attempt()\n"
    "    except RuntimeError as refused:\n"
    "        print(refused)\n",
]


def _fixture(tmp_path: Path) -> rs.Source:
    from iterate.adapters.data.tabular import load_csv
    from iterate.core import codegen
    from iterate.core.prompt_runtime import _key
    from iterate.core.prompting import baseline_prompt, render

    rows = 80
    data = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "note": [
                f"note {i}: {'great day' if i % 2 else 'rough day'} #{i * 7 % 13}"
                for i in range(rows)
            ],
            "label": ["yes" if i % 2 else "no" for i in range(rows)],
        }
    ).to_csv(data, index=False)
    dataset = load_csv(data, "label", task="classification")
    built = codegen.build_inputs(dataset)
    train = pd.read_csv(io.BytesIO(built[codegen.TRAIN_CSV]))
    holdout = dataset.test_features
    base = baseline_prompt(_TASK, ["no", "yes"])
    prompts = {
        "base": (base.system, 0.6),
        "v1": (base.system + "\nread it twice", 0.75),
        "v2": (base.system + "\nmind the tone", 0.9),
    }
    from iterate.core.prompting import Prompt

    cache = tmp_path / "answers.db"
    conn = sqlite3.connect(cache)
    conn.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, value TEXT)")
    records = train.drop(columns=["label"]).head(40).to_dict(orient="records")
    for name, (system, share) in prompts.items():
        prompt = Prompt(system=system, user_template="{input}")
        answers = _right_on(train["label"].head(40).tolist(), share, seed=len(name))
        for at, (record, answer) in enumerate(zip(records, answers, strict=True)):
            if name == "v1" and at == 7:
                continue
            key = _key("", _MODEL, prompt, render("{input}", record, ["note"]))
            conn.execute("INSERT INTO answers VALUES (?, ?)", (key, answer))
    v2 = Prompt(system=prompts["v2"][0], user_template="{input}")
    for record in holdout.to_dict(orient="records"):
        key = _key("", _MODEL, v2, render("{input}", record, ["note"]))
        conn.execute("INSERT INTO answers VALUES (?, ?)", (key, "yes"))
    conn.commit()
    conn.close()

    loaded = (
        f"loaded: ({len(train)}, 1) train / ({len(holdout)}, 1) holdout; answers: ['no', 'yes']"
    )
    cells: list[dict[str, Any]] = [
        {
            "source": "preamble",
            "code": "the run's preamble",
            "outputs": [{"type": "stream", "name": "stdout", "text": f"{loaded}\ntask: {_TASK}\n"}],
        },
        *({"source": "agent", "code": code, "outputs": [], "error": None} for code in _CELLS),
    ]
    memory = tmp_path / "memory.db"
    conn = sqlite3.connect(memory)
    conn.executescript(_SCHEMA)
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
        ("run-fixture", "prompt", "{}", "2026-12-08T00:00:00+00:00", None, None),
    )
    conn.execute(
        "INSERT INTO experiments VALUES (?, ?, ?, ?, ?)",
        (
            "exp-fixture",
            "run-fixture",
            "prompt",
            json.dumps({"candidate": {"changes": {"cells": cells}}}),
            "2026-12-08T00:01:00+00:00",
        ),
    )
    conn.commit()
    conn.close()
    return rs.Source("fixture", memory, cache, data, "label", "f1", _MODEL)


def test_recorded_sessions_reads_the_preamble_lines(tmp_path: Path) -> None:
    source = _fixture(tmp_path)
    found, unread = rs.recorded_sessions(source)
    assert unread == []
    assert len(found) == 1
    assert found[0].labels == ("no", "yes")
    assert found[0].task == _TASK
    assert found[0].train_rows == 64
    assert rs.recorded_sessions(dataclasses.replace(source, runs=("other",)))[0] == []


def test_the_replay_rebuilds_three_variants_with_no_client_and_no_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.adapters.compute import confine
    from iterate.core import prompt_runtime
    from iterate.llm import factory

    def no_client(*args: object, **kwargs: object) -> None:
        raise AssertionError("the replay built a model client")

    monkeypatch.setattr(factory, "build_target_client", no_client)
    monkeypatch.setattr(factory, "build_client", no_client)
    monkeypatch.setattr(prompt_runtime, "ask", no_client)

    results = rs.run([_fixture(tmp_path)], splits=12, workers=1, say=lambda _line: None)

    entry = results["sessions"][0]
    assert entry["variants"] == 3
    assert entry["rows"] == 40
    assert entry["base_in_session"]
    assert entry["coverage"] == [1.0, round(1 - 1 / 40, 4), 1.0]
    assert entry["cell_errors"] == {"replayed": 0, "recorded": 0}
    assert sorted(entry["refused"]) == ["a network connection", "build_target_client", "make_ask"]
    assert results["refused_calls"] == 3
    assert results["kernel_confined"] == [confine.sandbox_available()]
    assert entry["recorded_calls"]["sample_pairs"] == 120
    assert entry["recorded_calls"]["submit_pairs"] == 16
    full_calls = entry["full_size"]["calls_per_experiment"]
    assert full_calls["today"] == 3 * 40 + 16
    # 40 rows: the base sample is all of them.
    assert full_calls["balanced"] == 3 * 40 + 16
    assert {"b_point", "b_ahead"} <= set(full_calls)
    # 64 training rows: the cap is all of them, 24 past the base sample for the top 2.
    assert entry["full_size"]["cap"] == 64
    assert full_calls["top2"] == 3 * 40 + 2 * 24 + 16
    assert len(entry["full_size"]["top2_promoted"]) == 2
    for scale in ("0.5", "1.0"):
        judged = entry["by_scale"][scale]
        assert judged["ranking_rows"] == 20
        assert set(judged["held_out"]) == {*rs.RULES, "base", "oracle"}
        assert set(judged["gaps"]) == set(rs.RULES)
        assert "extended_share" in judged["b_ahead_extension"]
        assert results["gate"][scale]["sessions"] == 1
        gates = results["gate"][scale]["rules"]
        assert set(gates) == set(rs.RULES)
        assert gates["b"]["failed"] == results["gate"][scale]["failed"]
        assert gates["today"] == {
            "pass": True,
            "failed": [],
            "within": 1,
            "worst_gap": 0.0,
            "mean_gap": 0.0,
        }
        for rule in ("balanced", "b_ahead", "top2"):
            assert gates[rule]["within"] + len(gates[rule]["failed"]) == 1
            assert gates[rule]["worst_gap"] == judged["gaps"][rule]
        assert 0.0 <= gates["b_ahead"]["extended_share"] <= 1.0
        # 20 ranking rows and a base sample of all of them: nothing to promote past it.
        assert judged["ranking_calls_in_replay"]["top2"] == 3 * 20
        assert judged["top2"]["promoted_share"] == pytest.approx(0.0)
        assert gates["top2"]["pass"]
        assert gates["top2"]["worst_gap"] == pytest.approx(0.0)
    assert results["imbalanced"] == {"found": False, "datasets": []}
    assert results["overall"]["sessions"] == 1
    assert results["overall"]["calls_per_experiment"]["today_recorded"] == 120 + 16
    # One experiment in the run: BASE is bought in it.
    assert results["overall"]["top2_base_once_per_run"] == full_calls["top2"]
    assert set(results["gate"]["0.5"]["point_at_cap"]) == {"within", "worst_gap"}
    json.dumps(results)
    text = rs.summary(results)
    assert "Gate:" in text
    assert "exp-fi" in text
    table = rs.rules(results)
    assert [row["rule"] for row in table["rules"]] == list(rs.RULES)
    # 20 ranking rows and a base sample of all of them, at both scales.
    assert {scale: room["sessions"] for scale, room in table["room"].items()} == {
        "0.5": 0,
        "1.0": 0,
    }
    top2_row = next(row for row in table["rules"] if row["rule"] == "top2")
    assert top2_row["calls_per_experiment"] == full_calls["top2"]
    assert top2_row["calls_base_once_per_run"] == full_calls["top2"]
    assert set(table["top2_tie_to_base_rank"]) == {"0.5", "1.0"}
    json.dumps(table)
    page = rs.rules_md(table)
    for label in rs.RULES.values():
        assert label in page
    assert "Challenges extended:" in page
    assert "With BASE bought once per run" in page
    assert "top 2 checked mean" in text


def test_main_writes_the_results_and_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    monkeypatch.setattr(rs, "corpus", lambda *_args: [fixture])
    out = tmp_path / "out"
    assert rs.main(["--out", str(out), "--splits", "4"]) == 0
    results = json.loads((out / rs.RESULTS_JSON).read_text())
    assert results["splits"] == 4
    assert (out / rs.SUMMARY_MD).read_text().startswith("# Day 8a replay")
    assert json.loads((out / rs.RULES_JSON).read_text())["splits"] == 4
    assert (out / rs.RULES_MD).read_text().startswith("# Day 8a replay: the selection rules")
