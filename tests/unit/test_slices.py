"""The fixed training sample prompt variants are ranked on, and the close-call rule."""

from __future__ import annotations

import collections
import json
import os
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from iterate.core.prompt_runtime import NO_REPLY
from iterate.core.scoring import REGISTRY, Inputs
from iterate.core.slices import (
    BOOTSTRAP_DRAWS,
    MIN_PER_LABEL,
    SAMPLE_RECORDS,
    base_floor,
    base_size,
    check_sample,
    check_size,
    close_call,
    short_labels,
    slice_order,
)


def _labels(sizes: dict[str, int], seed: int = 0) -> list[str]:
    rows = [label for label, n in sizes.items() for _ in range(n)]
    random.Random(seed).shuffle(rows)
    return rows


def _worst_drift(strata: list[str], order: list[int]) -> float:
    """The largest gap, over every prefix and stratum, between the stratum's count and
    its share of the prefix. It peaks just before or just after one of its own rows."""
    total = len(strata)
    sizes = collections.Counter(strata)
    seen: dict[str, list[int]] = collections.defaultdict(list)
    for position, pos in enumerate(order, start=1):
        seen[strata[pos]].append(position)
    worst = 0.0
    for name, positions in seen.items():
        share = sizes[name] / total
        for k, position in enumerate(positions, start=1):
            worst = max(worst, abs(k - position * share), abs(k - 1 - (position - 1) * share))
    return worst


def _held(order: list[int], target: list[Any], size: int) -> collections.Counter[str]:
    return collections.Counter(str(target[pos]) for pos in order[:size])


def _accuracy(truth: list[Any], answers: list[Any]) -> float:
    return sum(t == a for t, a in zip(truth, answers, strict=True)) / len(truth)


# ── the order ────────────────────────────────────────────────────────────────


def test_the_order_is_pinned_for_a_fixed_seed() -> None:
    labels = ["a", "b", "b", "a", "c", "b", "b", "a", "b", "b", "c", "b"]

    assert slice_order(labels, kind="classification") == [6, 3, 8, 4, 9, 5, 7, 2, 1, 0, 10, 11]
    seven = [5, 9, 0, 2, 4, 8, 7, 1, 6, 3, 11, 10]
    assert slice_order(labels, kind="classification", seed=7) == seven
    numbers = [3.5, 1.0, "n/a", 7.25, 2.0, None, 9.0, 4.0, 0.5, 6.0]
    assert slice_order(numbers, kind="regression") == [2, 9, 4, 8, 7, 0, 3, 5, 1, 6]
    assert slice_order(["x"] * 8, kind="free_text") == [3, 2, 1, 7, 0, 6, 4, 5]


def test_the_order_is_the_same_in_another_process() -> None:
    labels = _labels({"irony": 288, "not": 672})
    rng = random.Random(1)
    numbers = [rng.expovariate(1.0) for _ in range(300)]
    code = (
        "import json, sys\n"
        "from iterate.core.slices import slice_order\n"
        "labels, numbers = json.loads(sys.stdin.read())\n"
        "print(json.dumps([slice_order(labels, kind='classification'),\n"
        "                  slice_order(numbers, kind='regression', seed=3),\n"
        "                  slice_order(labels, kind='free_text')]))"
    )
    here = [
        slice_order(labels, kind="classification"),
        slice_order(numbers, kind="regression", seed=3),
        slice_order(labels, kind="free_text"),
    ]

    for hash_seed in ("0", "4242"):
        done = subprocess.run(
            [sys.executable, "-c", code],
            input=json.dumps([labels, numbers]),
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
        )
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == here


def test_the_order_is_a_permutation_that_moves_with_the_seed() -> None:
    labels = _labels({"a": 50, "b": 30, "c": 20})

    order = slice_order(labels, kind="classification")

    assert sorted(order) == list(range(100))
    assert slice_order(labels, kind="classification") == order
    assert slice_order(labels, kind="classification", seed=1) != order


@pytest.mark.parametrize(
    "sizes",
    [
        {"irony": 288, "not": 672},
        {"rare": 40, "b": 480, "c": 480},
        {"big": 900, **{f"tiny{i}": 5 for i in range(20)}},
        {str(i): 1000 // (i + 1) for i in range(10)},
        {f"intent{i}": 10 + (i * 7) % 90 for i in range(150)},
    ],
    ids=["binary", "a 4% label", "one big and 20 tiny", "ten zipf", "150 labels"],
)
def test_every_prefix_holds_each_label_within_one_record_of_its_share(
    sizes: dict[str, int],
) -> None:
    labels = _labels(sizes)

    assert _worst_drift(labels, slice_order(labels, kind="classification")) < 1


def test_every_prefix_holds_each_label_within_one_record_on_random_label_mixes() -> None:
    rng = random.Random(8)
    for _ in range(60):
        count = rng.choice([2, 3, 5, 12, 40])
        sizes = {
            f"L{i}": max(1, int(rng.paretovariate(1.0) * rng.randint(1, 30))) for i in range(count)
        }
        labels = _labels(sizes, seed=rng.randint(0, 999))
        order = slice_order(labels, kind="classification", seed=rng.randint(0, 999))

        assert _worst_drift(labels, order) < 1, sizes


def test_regression_rows_are_spread_over_five_bands() -> None:
    rng = random.Random(2)
    numbers = [rng.expovariate(0.1) for _ in range(1000)]
    ranked = sorted(range(1000), key=lambda pos: numbers[pos])
    band = {pos: rank * 5 // 1000 for rank, pos in enumerate(ranked)}

    order = slice_order(numbers, kind="regression")

    assert collections.Counter(band[pos] for pos in order[:100]) == dict.fromkeys(range(5), 20)
    assert _worst_drift([str(band[pos]) for pos in range(1000)], order) < 1


def test_a_missing_or_unreadable_number_is_its_own_stratum() -> None:
    numbers: list[object] = [float(i) for i in range(800)]
    numbers += [float("nan")] * 100 + ["n/a"] * 50 + [None] * 50
    random.Random(3).shuffle(numbers)

    order = slice_order(numbers, kind="regression")

    unreadable = sum(
        1
        for pos in order[:100]
        if not isinstance(numbers[pos], float) or numbers[pos] != numbers[pos]
    )
    assert unreadable == 20


def test_free_text_is_one_seeded_shuffle() -> None:
    answers = [f"answer {i}" for i in range(50)]

    order = slice_order(answers, kind="free_text")

    assert sorted(order) == list(range(50))
    assert order != list(range(50))
    assert slice_order(answers, kind="free_text", seed=9) != order


def test_no_rows_give_an_empty_order() -> None:
    assert slice_order([], kind="classification") == []
    assert base_size([], [], kind="classification") == 0
    assert check_size(0, 0) == 0


# ── the sizes ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("n_train", "base", "check"),
    [
        (30, 30, 30),
        (150, 100, 150),
        (960, 100, 200),
        (1_000, 100, 200),
        (1_200, 120, 240),
        (3_000, 300, 600),
        (10_000, 1_000, 2_000),
        (100_000, 10_000, 20_000),
    ],
)
def test_the_base_is_100_or_10_percent_and_the_check_twice_that(
    n_train: int, base: int, check: int
) -> None:
    """No ceiling past the training rows: the estimate shows what a big set costs."""
    labels = _labels({"yes": n_train // 2, "no": n_train - n_train // 2})
    order = slice_order(labels, kind="classification")

    assert base_floor(n_train) == base
    assert base_size(order, labels, kind="classification") == base
    assert check_size(base, n_train) == check


def test_base_size_grows_until_every_label_holds_five() -> None:
    labels = _labels({"rare": 30, "b": 485, "c": 485})
    order = slice_order(labels, kind="classification")

    size = base_size(order, labels, kind="classification")

    assert _held(order, labels, SAMPLE_RECORDS)["rare"] < MIN_PER_LABEL
    assert SAMPLE_RECORDS < size < len(labels)
    assert _held(order, labels, size)["rare"] == MIN_PER_LABEL
    assert _held(order, labels, size - 1)["rare"] == MIN_PER_LABEL - 1
    assert short_labels(order, labels, size, kind="classification") == []


def test_base_size_is_100_when_100_already_hold_five_of_every_label() -> None:
    labels = _labels({"irony": 288, "not": 672})
    order = slice_order(labels, kind="classification")

    assert base_size(order, labels, kind="classification") == SAMPLE_RECORDS


def test_base_size_has_no_ceiling_but_the_rows() -> None:
    """A label of 3 in 1,000 has its last row deep in the order: the sample grows to it."""
    labels = _labels({"rare": 10, "tiny": 3, "b": 490, "c": 497})
    order = slice_order(labels, kind="classification")

    size = base_size(order, labels, kind="classification")

    assert size > 900
    assert _held(order, labels, size)["tiny"] == 3
    assert _held(order, labels, size - 1)["tiny"] == 2
    assert short_labels(order, labels, size, kind="classification") == []


def test_short_labels_name_the_labels_a_smaller_cut_holds_too_few_of() -> None:
    labels = _labels({"rare": 10, "tiny": 3, "b": 490, "c": 497})
    order = slice_order(labels, kind="classification")

    assert short_labels(order, labels, 100, kind="classification") == ["rare", "tiny"]


def test_a_label_with_fewer_than_five_rows_needs_all_of_them() -> None:
    labels = _labels({"tiny": 3, "b": 70, "c": 77})
    order = slice_order(labels, kind="classification")

    size = base_size(order, labels, kind="classification")

    assert _held(order, labels, size)["tiny"] == 3
    assert short_labels(order, labels, size, kind="classification") == []


def test_150_labels_grow_the_sample_until_each_holds_five() -> None:
    labels = _labels({f"intent{i:03d}": 10 + (i * 37) % 120 for i in range(150)})
    order = slice_order(labels, kind="classification")

    size = base_size(order, labels, kind="classification")

    held = _held(order, labels, size)
    assert base_floor(len(labels)) < size < len(labels)
    assert min(held.values()) == MIN_PER_LABEL
    assert short_labels(order, labels, size, kind="classification") == []


def test_fewer_rows_than_the_sample_use_them_all() -> None:
    labels = _labels({"yes": 12, "no": 18})
    order = slice_order(labels, kind="classification")
    numbers = [float(i) for i in range(40)]

    assert base_floor(30) == 30
    assert base_size(order, labels, kind="classification") == 30
    assert sorted(order) == list(range(30))
    regression = slice_order(numbers, kind="regression")
    assert base_size(regression, numbers, kind="regression") == 40


def test_regression_and_free_text_take_100_and_name_no_labels() -> None:
    numbers = [float(i) for i in range(1000)]
    order = slice_order(numbers, kind="regression")

    assert base_size(order, numbers, kind="regression") == SAMPLE_RECORDS
    assert base_size(order, numbers, kind="regression", floor=40) == 40
    assert base_size(order, numbers, kind="free_text") == SAMPLE_RECORDS
    assert short_labels(order, numbers, 100, kind="regression") == []


# ── the sample check ─────────────────────────────────────────────────────────


def _train(rows: int = 960) -> pd.DataFrame:
    rng = random.Random(4)
    return pd.DataFrame(
        {
            "text": ["w" * rng.randint(60, 140) for _ in range(rows)],
            "score": [rng.randint(0, 9) for _ in range(rows)],
            "label": _labels({"irony": rows * 3 // 10, "not": rows - rows * 3 // 10}),
        }
    )


def test_the_whole_training_set_as_its_own_sample_gives_no_warning() -> None:
    train = _train()

    check = check_sample(train, train, target="label", kind="classification")

    assert check.warnings == ()
    assert check.line.startswith(
        "sample check: 960 of 960 training rows; label shares within 0 points"
    )
    assert "missing values 0% vs 0%" in check.line


def test_the_drawn_sample_keeps_the_label_shares() -> None:
    train = _train()
    labels = train["label"].tolist()
    order = slice_order(labels, kind="classification")
    size = base_size(order, labels, kind="classification")

    check = check_sample(train.iloc[order[:size]], train, target="label", kind="classification")

    assert check.line.startswith(
        "sample check: 100 of 960 training rows; label shares within 0 points"
    )
    assert not any("label" in warning for warning in check.warnings)


def test_a_drifted_label_share_warns() -> None:
    train = _train()

    check = check_sample(
        train[train["label"] == "not"].head(100), train, target="label", kind="classification"
    )

    assert "label shares within 30 points" in check.line
    assert check.warnings == ("label 'irony' is 0% of the sample and 30% of the training rows",)


def test_a_drifted_median_length_warns() -> None:
    train = _train()
    longest = train.loc[train["text"].str.len().sort_values().index[-100:]]

    check = check_sample(longest, train, target="label", kind="regression")

    assert "label shares" not in check.line
    [warning] = check.warnings
    assert warning.startswith("sample rows run")
    assert "longer than the training rows" in warning
    assert "middle half" in warning


def test_a_drifted_missing_share_warns() -> None:
    train = _train()
    train.loc[train.index[:96], "score"] = np.nan

    check = check_sample(train.head(100), train, target="label", kind="classification")

    assert "missing values 96% vs 10%" in check.line
    assert (
        check.warnings[-1]
        == "96% of sample rows have a missing value, against 10% of the training rows"
    )


def test_an_empty_sample_says_so() -> None:
    train = _train()

    check = check_sample(train.head(0), train, target="label", kind="classification")

    assert check.line == "sample check: 0 of 960 training rows"
    assert check.warnings


# ── the close call ───────────────────────────────────────────────────────────


def _answers(truth: list[str], wrong: set[int]) -> list[str]:
    flip = {"yes": "no", "no": "yes"}
    return [flip[t] if i in wrong else t for i, t in enumerate(truth)]


TRUTH = _labels({"yes": 80, "no": 120}, seed=5)


def test_a_clearly_worse_variant() -> None:
    leader = _answers(TRUTH, set(range(0, 200, 10)))
    variant = _answers(TRUTH, set(range(0, 200, 2)))

    verdict, gap, low, high = close_call(leader, variant, TRUTH, _accuracy)

    assert verdict == "worse"
    assert gap == pytest.approx(-0.4)
    assert low <= gap <= high < 0


def test_a_clearly_better_variant() -> None:
    leader = _answers(TRUTH, set(range(0, 200, 2)))
    variant = _answers(TRUTH, set(range(0, 200, 10)))

    verdict, gap, low, high = close_call(leader, variant, TRUTH, _accuracy)

    assert verdict == "better"
    assert gap == pytest.approx(0.4)
    assert 0 < low <= gap <= high


def test_a_tie_is_too_close_to_call() -> None:
    leader = _answers(TRUTH, set(range(0, 100, 10)))
    variant = _answers(TRUTH, set(range(100, 200, 10)))

    verdict, gap, low, high = close_call(leader, variant, TRUTH, _accuracy)

    assert verdict == "close"
    assert gap == pytest.approx(0.0)
    assert low < 0 < high


def test_identical_answers_are_the_same_without_scoring() -> None:
    calls: list[int] = []

    def scorer(truth: list[Any], answers: list[Any]) -> float:
        calls.append(1)
        return _accuracy(truth, answers)

    leader = _answers(TRUTH, {3, 7})

    assert close_call(leader, list(leader), TRUTH, scorer) == ("same", 0.0, 0.0, 0.0)
    assert calls == []


def test_skip_leaves_out_the_records_either_prompt_never_got() -> None:
    leader = _answers(TRUTH, {3, 7})
    variant = list(leader)
    for i in range(0, 200, 4):
        variant[i] = NO_REPLY
    seen: list[Any] = []

    def scorer(truth: list[Any], answers: list[Any]) -> float:
        seen.extend(answers)
        return _accuracy(truth, answers)

    assert close_call(leader, variant, TRUTH, scorer, skip=(NO_REPLY,)) == ("same", 0.0, 0.0, 0.0)
    assert close_call(leader, variant, TRUTH, scorer)[0] == "worse"
    leader[1] = NO_REPLY
    seen.clear()
    verdict, *_ = close_call(
        leader, _answers(TRUTH, set(range(0, 200, 3))), TRUTH, scorer, skip=(NO_REPLY,)
    )
    assert verdict == "worse"
    assert seen
    assert NO_REPLY not in seen


def test_the_same_input_and_seed_give_the_same_call() -> None:
    leader = _answers(TRUTH, set(range(0, 200, 9)))
    variant = _answers(TRUTH, set(range(1, 200, 8)))

    first = close_call(leader, variant, TRUTH, _accuracy)

    assert close_call(leader, variant, TRUTH, _accuracy) == first
    assert close_call(leader, variant, TRUTH, _accuracy, seed=1) != first


def test_answers_that_do_not_line_up_are_refused() -> None:
    with pytest.raises(ValueError, match="one answer per record"):
        close_call(["yes"], ["yes", "no"], ["yes", "no"], _accuracy)


def test_close_call_on_500_records_adds_under_a_second_to_the_f1_scorer() -> None:
    rng = random.Random(6)
    truth = [rng.choice(["yes", "no"]) for _ in range(500)]
    leader = [
        t if rng.random() < 0.8 else rng.choice(["yes", "no", "__unparseable__"]) for t in truth
    ]
    variant = [
        t if rng.random() < 0.8 else rng.choice(["yes", "no", "__unparseable__"]) for t in truth
    ]
    classes = np.unique(np.asarray(truth))
    f1 = REGISTRY["f1"].compute
    inside: list[float] = []

    def scorer(truth_s: list[Any], answers: list[Any]) -> float:
        started = time.perf_counter()
        value = f1(Inputs(truth_s, answers, None, classes, "binary", open_vocabulary=True))
        inside.append(time.perf_counter() - started)
        return value

    started = time.perf_counter()
    verdict, *_ = close_call(leader, variant, truth, scorer)
    elapsed = time.perf_counter() - started

    assert verdict in ("worse", "better", "close")
    assert len(inside) <= 2 * BOOTSTRAP_DRAWS + 2
    assert elapsed - sum(inside) < 1.0


def test_the_module_imports_nothing_heavy() -> None:
    code = (
        "import sys\n"
        "import iterate.core.slices\n"
        "heavy = ('pandas', 'numpy', 'sklearn', 'pydantic')\n"
        "print(sorted(m for m in heavy if m in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert done.stdout.strip() == "[]", done.stderr
