"""Tests for the tabular data adapter — deterministic, stratified, leakage-safe split."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from iterate.adapters.data.tabular import (
    OwnAnswersError,
    TabularDataset,
    dataset_from_frames,
    load_csv,
    no_numbers,
    split_frame,
    why_not_labels,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def _make_csv(tmp_path: Path, *, n: int = 100, positives: int = 20) -> Path:
    """An imbalanced binary-classification CSV: `positives` ones out of `n` rows."""
    labels = [1] * positives + [0] * (n - positives)
    frame = pd.DataFrame(
        {
            "f1": range(n),
            "f2": [i * 0.5 for i in range(n)],
            "churn": labels,
        }
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return path


def test_split_sizes_and_metadata(tmp_path: Path) -> None:
    ds = load_csv(_make_csv(tmp_path), target="churn", test_size=0.2, seed=42)
    assert isinstance(ds, TabularDataset)
    assert ds.n_train == 80
    assert ds.n_test == 20
    assert ds.target == "churn"
    assert ds.features == ["f1", "f2"]
    assert "churn" not in ds.train_features.columns  # target excluded from features


def test_split_is_deterministic_for_same_seed(tmp_path: Path) -> None:
    path = _make_csv(tmp_path)
    a = load_csv(path, target="churn", seed=42)
    b = load_csv(path, target="churn", seed=42)
    assert list(a.train_features.index) == list(b.train_features.index)
    assert list(a.test_features.index) == list(b.test_features.index)


def test_different_seed_gives_a_different_split(tmp_path: Path) -> None:
    path = _make_csv(tmp_path)
    a = load_csv(path, target="churn", seed=42)
    b = load_csv(path, target="churn", seed=7)
    assert list(a.test_features.index) != list(b.test_features.index)


def test_train_and_holdout_are_disjoint(tmp_path: Path) -> None:
    ds = load_csv(_make_csv(tmp_path), target="churn")
    assert set(ds.train_features.index).isdisjoint(set(ds.test_features.index))


def test_stratification_preserves_class_balance(tmp_path: Path) -> None:
    # 20% positives overall → 20% in both train and holdout when stratified.
    ds = load_csv(_make_csv(tmp_path, n=100, positives=20), target="churn", test_size=0.2)
    assert ds.test_target.mean() == pytest.approx(0.20)
    assert ds.train_target.mean() == pytest.approx(0.20)


def test_missing_target_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="target column 'nope' not in"):
        load_csv(_make_csv(tmp_path), target="nope")


def test_data_hash_is_stable_and_content_sensitive(tmp_path: Path) -> None:
    path = _make_csv(tmp_path)
    h1 = load_csv(path, target="churn").data_hash
    h2 = load_csv(path, target="churn").data_hash
    assert h1 == h2  # same data → same hash

    other = _make_csv(tmp_path / "sub", n=100, positives=30)  # different contents
    h3 = load_csv(other, target="churn").data_hash
    assert h3 != h1


def test_continuous_target_does_not_crash(tmp_path: Path) -> None:
    # A regression-style target (many unique floats) → stratify ignored, no error.
    frame = pd.DataFrame({"f1": range(50), "price": [i * 1.37 for i in range(50)]})
    path = tmp_path / "reg.csv"
    frame.to_csv(path, index=False)
    ds = load_csv(path, target="price", test_size=0.2)
    assert ds.n_train == 40
    assert ds.n_test == 10


def test_a_non_utf8_csv_loads_instead_of_raising(tmp_path: Path) -> None:
    """Found by a real dataset: `pd.read_csv` assumes UTF-8 and raises
    UnicodeDecodeError on anything else. Any European export with a euro sign or an
    accented name is latin-1, so the user's first contact with the tool would be a
    decoding traceback on a file that opens fine in every spreadsheet."""
    path = tmp_path / "latin1.csv"
    path.write_bytes(
        ("a,b,label\n" + "".join(f"{i},caf\xe9{i},{i % 2}\n" for i in range(40))).encode("latin-1")
    )
    with pytest.raises(UnicodeDecodeError):
        path.read_text(encoding="utf-8")  # the file really is not UTF-8
    ds = load_csv(path, target="label")
    assert ds.n_train + ds.n_test == 40
    assert "b" in ds.features


def test_an_integer_regression_target_loads_instead_of_stratifying(tmp_path: Path) -> None:
    """Found by the diamonds dataset: an integer target was always read as a class
    label, so 11,602 distinct prices became 11,602 "classes" and the stratified
    split raised before the run could start. Prices, counts and years are all
    integers, so this is the common case, not an edge one."""
    path = tmp_path / "prices.csv"
    frame = pd.DataFrame(
        {"carat": range(200), "depth": range(200), "price": [300 + i * 7 for i in range(200)]}
    )
    frame.to_csv(path, index=False)
    ds = load_csv(path, target="price")  # would raise before the fix
    assert ds.n_train + ds.n_test == 200


def test_a_few_valued_integer_target_is_still_classification(tmp_path: Path) -> None:
    """The fix must not reclassify anything that already worked: 0/1 labels and
    small multiclass targets stay classification and stay stratified."""
    from iterate.adapters.data.tabular import looks_like_classification

    for values in ([0, 1] * 50, [0, 1, 2, 3] * 25, [True, False] * 50):
        assert looks_like_classification(pd.Series(values))
    assert not looks_like_classification(pd.Series(range(500)))


def test_a_smaller_holdout_keeps_the_same_records_every_time(tmp_path: Path) -> None:
    """Every candidate must be scored on IDENTICAL records or the comparison stops
    being paired, which is the only reason a 100-record slice is trustworthy for
    ranking at all."""
    from iterate.adapters.data.tabular import with_smaller_holdout

    frame = pd.DataFrame({"text": [f"row {i}" for i in range(200)], "y": ["a", "b"] * 100})
    path = tmp_path / "d.csv"
    frame.to_csv(path, index=False)
    dataset = load_csv(path, target="y")

    first = with_smaller_holdout(dataset, 20)
    second = with_smaller_holdout(dataset, 20)

    assert first.n_test == 20
    assert first.n_train == dataset.n_train  # training data is untouched
    assert list(first.test_features["text"]) == list(second.test_features["text"])
    assert list(first.test_target) == list(dataset.test_target[:20])


def test_asking_for_more_holdout_than_exists_is_a_no_op(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import with_smaller_holdout

    frame = pd.DataFrame({"x": list(range(100)), "y": ["a", "b"] * 50})
    path = tmp_path / "d.csv"
    frame.to_csv(path, index=False)
    dataset = load_csv(path, target="y")

    assert with_smaller_holdout(dataset, 10_000).n_test == dataset.n_test
    assert with_smaller_holdout(dataset, 0).n_test == dataset.n_test


# ─── the user's own split ────────────────────────────────────────────────


def _make_split(tmp_path: Path, *, n_train: int = 80, n_test: int = 20) -> tuple[Path, Path]:
    """Two CSVs the user split themselves, same columns, target in the middle."""
    tmp_path.mkdir(parents=True, exist_ok=True)

    def frame(n: int, offset: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "f1": range(offset, offset + n),
                "churn": [i % 2 for i in range(n)],
                "f2": [i * 0.5 for i in range(n)],
            }
        )

    train, holdout = tmp_path / "train.csv", tmp_path / "holdout.csv"
    frame(n_train, 0).to_csv(train, index=False)
    frame(n_test, 1000).to_csv(holdout, index=False)
    return train, holdout


def test_load_split_keeps_the_users_rows_exactly(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    ds = load_split(train, holdout, target="churn")
    assert ds.user_split is True
    assert (ds.n_train, ds.n_test) == (80, 20)
    assert ds.features == ["f1", "f2"]
    # Membership is exactly the user's; only the row order moves (fixed seed).
    assert sorted(ds.train_features["f1"]) == list(range(80))
    assert sorted(ds.test_features["f1"]) == list(range(1000, 1020))
    assert list(ds.test_features["f1"]) != list(range(1000, 1020))
    # Pairing survives the shuffle: the label was built as (f1 - offset) % 2.
    for f, y in zip(ds.test_features["f1"], ds.test_target, strict=True):
        assert int(y) == (int(f) - 1000) % 2
    for f, y in zip(ds.train_features["f1"], ds.train_target, strict=True):
        assert int(y) == int(f) % 2
    assert ds.test_size == pytest.approx(0.2)


def test_load_split_holdout_index_is_disjoint_from_train(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    ds = load_split(*_make_split(tmp_path), target="churn")
    assert set(ds.train_features.index).isdisjoint(set(ds.test_features.index))


def test_load_split_reorders_holdout_columns_to_the_training_layout(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    shuffled = pd.read_csv(holdout)[["f2", "churn", "f1"]]
    shuffled.to_csv(holdout, index=False)
    ds = load_split(train, holdout, target="churn")
    assert list(ds.test_features.columns) == ["f1", "f2"]


def test_load_split_rejects_a_column_mismatch(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    frame = pd.read_csv(holdout).drop(columns=["f2"])
    frame["f3"] = 1
    frame.to_csv(holdout, index=False)
    with pytest.raises(ValueError, match=r"missing \['f2'\] and has extra \['f3'\]"):
        load_split(train, holdout, target="churn")


def test_load_split_rejects_a_missing_target_in_either_file(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    pd.read_csv(holdout).drop(columns=["churn"]).to_csv(holdout, index=False)
    with pytest.raises(ValueError, match="not in the holdout columns"):
        load_split(train, holdout, target="churn")
    train, holdout = _make_split(tmp_path / "again")
    pd.read_csv(train).drop(columns=["churn"]).to_csv(train, index=False)
    with pytest.raises(ValueError, match="not in the train columns"):
        load_split(train, holdout, target="churn")


def test_load_split_rejects_an_empty_label(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    frame = pd.read_csv(holdout)
    frame.loc[2, "churn"] = None
    frame.to_csv(holdout, index=False)
    with pytest.raises(ValueError, match="1 empty 'churn' value"):
        load_split(train, holdout, target="churn")


@pytest.mark.parametrize(
    ("given", "says"),
    [
        (
            ["a", None, "b"],
            "; a label written None, NA, N/A or null reads as empty too, so write it as another"
            " word",
        ),
        ([1.5, None, 2.5], ""),
    ],
    ids=["labels", "numbers"],
)
@pytest.mark.parametrize("side", ["train", "holdout"])
def test_two_files_with_an_answer_missing_are_told_what_to_do(
    side: str, given: list[object], says: str
) -> None:
    whole = pd.DataFrame({"x": range(3), "y": [given[0], given[0], given[2]]})
    frames = {"train": whole, "holdout": whole, side: whole.assign(y=given)}
    with pytest.raises(ValueError, match="empty") as refused:
        dataset_from_frames(frames["train"], frames["holdout"], target="y")
    assert str(refused.value) == (
        f"the {side} file has 1 empty 'y' value(s); take them out and start again{says}"
    )


@pytest.mark.parametrize("labels_as", [None, "numbers"])
def test_a_held_out_number_is_the_number_it_is_however_it_is_written(labels_as: str | None) -> None:
    train = pd.DataFrame({"x": range(60), "y": range(900, 960)})
    held = pd.DataFrame({"x": range(3), "y": ["1_000", "850\u00a0", "7.5"]})
    dataset = dataset_from_frames(train, held, target="y", labels_as=labels_as)
    assert dataset.test_target.sort_index().tolist() == [1000.0, 850.0, 7.5]


@pytest.mark.parametrize(
    ("train", "held"),
    [
        (range(900, 960), ["1_000", "ask"]),
        (range(900, 960), [1000, 7]),
        (["1_000", "1000"] * 30, ["1000", "1_000"]),
    ],
    ids=["a word among them", "whole numbers", "labels"],
)
def test_any_other_held_out_answer_stays_as_it_is_written(
    train: Iterable[object], held: list[object]
) -> None:
    given = pd.DataFrame({"x": range(60), "y": list(train)})
    dataset = dataset_from_frames(given, pd.DataFrame({"x": range(2), "y": held}), target="y")
    assert [str(v) for v in dataset.test_target.sort_index()] == [str(v) for v in held]


def test_load_split_takes_a_regression_target_without_a_class_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    for path in (train, holdout):
        frame = pd.read_csv(path)
        frame["churn"] = frame["f1"] * 1.37 + 0.5
        frame.to_csv(path, index=False)
    with caplog.at_level("WARNING"):
        ds = load_split(train, holdout, target="churn")
    assert ds.user_split is True
    assert "absent from train" not in caplog.text


def test_a_label_sorted_user_holdout_still_gives_a_mixed_loop_slice(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split, with_smaller_holdout

    train, holdout = _make_split(tmp_path)
    frame = pd.read_csv(holdout)
    frame["churn"] = [0] * 10 + [1] * 10
    frame.to_csv(holdout, index=False)
    ds = load_split(train, holdout, target="churn")
    sliced = with_smaller_holdout(ds, 8)
    assert set(sliced.test_target) == {0, 1}
    assert list(sliced.test_features.index) == list(ds.test_features.index[:8])


def test_load_split_warns_when_the_holdout_has_an_unseen_class(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    frame = pd.read_csv(holdout)
    frame.loc[0, "churn"] = 7
    frame.to_csv(holdout, index=False)
    with caplog.at_level("WARNING"):
        ds = load_split(train, holdout, target="churn")
    assert ds.n_test == 20
    assert "holdout has 1 class(es) absent from train: ['7']" in caplog.text


def test_the_unseen_class_warning_names_none_where_every_row_has_its_own_answer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """There a class is one sealed row's answer, and the log reaches a file."""
    from iterate.adapters.data.tabular import load_split

    for name, rows in (("train", 60), ("sealed", 5)):
        lines = ["text,answer", *(f"question {i},{name} answer {i}" for i in range(rows))]
        (tmp_path / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with caplog.at_level("DEBUG"):
        load_split(tmp_path / "train.csv", tmp_path / "sealed.csv", target="answer")
    assert "holdout has 5 class(es) absent from train" in caplog.text
    assert "sealed answer" not in caplog.text


def test_load_split_hash_covers_both_files(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    train, holdout = _make_split(tmp_path)
    before = load_split(train, holdout, target="churn").data_hash
    frame = pd.read_csv(holdout)
    frame.loc[3, "f2"] = 99.0
    frame.to_csv(holdout, index=False)
    after_holdout = load_split(train, holdout, target="churn").data_hash
    assert after_holdout != before
    frame = pd.read_csv(train)
    frame.loc[3, "f2"] = 99.0
    frame.to_csv(train, index=False)
    assert load_split(train, holdout, target="churn").data_hash not in (before, after_holdout)


@pytest.mark.parametrize(
    ("train_writes", "holdout_writes", "train_holds", "holdout_holds"),
    [
        (["0", "1"], ["0", "1", "unknown"], ["0", "1"], ["0", "1", "unknown"]),
        (["0", "1", "unknown"], ["0", "1"], ["0", "1", "unknown"], ["0", "1"]),
        (["0", "1"], ["0.0", "1.0"], [0, 1], [0, 1]),
        (["0.0", "1.0"], ["0", "1"], [0.0, 1.0], [0.0, 1.0]),
        (["0", "1"], ["False", "True"], [0, 1], [0, 1]),
        (["False", "True"], ["0.0", "1.0"], [False, True], [False, True]),
        # A word on one side only turns that side's numbers into text.
        (["0.0", "1.0"], ["0", "1", "unknown"], ["0.0", "1.0"], ["0.0", "1.0", "unknown"]),
        (["0", "1", "unknown"], ["0.0", "1.0"], ["0", "1", "unknown"], ["0", "1"]),
        (["False", "True"], ["0", "1", "?"], ["False", "True"], ["False", "True", "?"]),
        (["0", "1"], ["false", "true", "?"], ["0", "1"], ["0", "1", "?"]),
        (["0", "1", "?"], ["2", "1"], ["0", "1", "?"], ["2", "1"]),
        # Whole numbers here would turn 1.5 into the label 1, and true or false 2 into true.
        (["0", "1"], ["0.0", "1.0", "1.5"], [0.0, 1.0], [0.0, 1.0, 1.5]),
        (["False", "True"], ["0", "1", "2"], [0, 1], [0, 1, 2]),
        # Neither side can be written as the other: one is below zero, one past int64.
        ([str(2**63 + 1), "3"], ["-1", "3"], [2**63 + 1, 3], [-1, 3]),
    ],
)
def test_two_files_that_write_a_label_two_ways_hold_it_one_way(
    tmp_path: Path,
    train_writes: list[str],
    holdout_writes: list[str],
    train_holds: list[object],
    holdout_holds: list[object],
) -> None:
    from iterate.adapters.data.tabular import load_split

    def write(name: str, labels: list[str]) -> Path:
        rows = [f"{i},{labels[i % len(labels)]}" for i in range(30)]
        (tmp_path / name).write_text("\n".join(["x,y", *rows]) + "\n", encoding="utf-8")
        return tmp_path / name

    ds = load_split(
        write("train.csv", train_writes), write("holdout.csv", holdout_writes), target="y"
    )
    for features, target, holds in (
        (ds.train_features, ds.train_target, train_holds),
        (ds.test_features, ds.test_target, holdout_holds),
    ):
        # repr, because 1 == 1.0 == True.
        for row, label in zip(features["x"], target.tolist(), strict=True):
            assert repr(label) == repr(holds[row % len(holds)])


@pytest.mark.filterwarnings("ignore::pandas.errors.DtypeWarning")
@pytest.mark.parametrize(
    ("files", "stray_row"),
    [
        (["stray"], 2060),
        (["stray"], 2048),
        (["stray", "clean"], 2060),
        (["clean", "stray"], 2060),
    ],
    ids=["one file", "ahead of the other labels", "the training file", "the holdout file"],
)
def test_labels_that_mix_numbers_and_words_are_refused_by_name(
    tmp_path: Path, files: list[str], stray_row: int
) -> None:
    """pandas reads a big file in pieces, so a stray word leaves numbers in one piece and
    text in the next."""
    from iterate.adapters.data.tabular import load_split

    # Over half of the 2**20 cells pandas reads at a time, so row 2,048 starts a new piece.
    zeros, header = "0," * 255, ",".join([*(f"f{i}" for i in range(255)), "y"])
    clean = [str(i % 2) for i in range(2061)]
    stray = ["yes" if i == stray_row else label for i, label in enumerate(clean)]
    for name, labels in (("stray", stray), ("clean", clean)):
        rows = (zeros + label for label in labels)
        (tmp_path / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    assert {type(label) for label in pd.read_csv(tmp_path / "stray")["y"]} == {int, str}

    paths = [tmp_path / name for name in files]
    with pytest.raises(ValueError, match="numbers") as refused:
        load_csv(paths[0], target="y") if len(paths) == 1 else load_split(*paths, target="y")
    assert re.fullmatch(
        "some labels of 'y' are numbers and some are text, such as [01] and 'yes'; "
        "write them all one way",
        str(refused.value),
    )


def test_a_refusal_of_mixed_answers_names_none_of_them() -> None:
    questions = [f"question {i}" for i in range(10)]
    train = pd.DataFrame({"q": questions, "a": [f"reply {i}" for i in range(10)]})
    held = pd.DataFrame({"q": questions, "a": [*range(700, 709), "what it says"]})

    with pytest.raises(ValueError, match="numbers") as refused:
        dataset_from_frames(train, held, target="a", task="classification")
    assert str(refused.value) == (
        "some labels of 'a' are numbers and some are text; write them all one way"
    )


# ─── how the task is decided ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["a", "b", "a"], True),
        ([True, False, True], True),
        ([1.0, 2.0, 1.0, 2.0], True),  # integers stored as floats are still classes
        ([1.5, 2.0, 3.25], False),  # a fractional value is a measurement
        ([round(0.2 * i, 1) for i in range(26)] * 30, False),  # a score on a 0.2 grid
        (list(range(18, 90)) * 100, False),  # ages: 72 distinct integers
        (list(range(5)) * 200, True),  # a 1 to 5 style integer scale reads as classes
    ],
)
def test_the_task_rule_reads_kind_before_count(values: list[object], expected: bool) -> None:
    from iterate.adapters.data.tabular import looks_like_classification

    assert looks_like_classification(pd.Series(values)) is expected


_NONE_SHARED = "no training row has a 'y' the holdout has"


@pytest.mark.parametrize(
    ("train", "held", "why"),
    [
        ([1.0, 2.0, 3.0] * 20, [1, 2] * 5, ""),
        (
            [1.0, 1.5, 2.0] * 20,
            [1.0, 2.0] * 5,
            "'y' has 3 distinct numbers with fractional values",
        ),
        (
            [1, 2, 3] * 20,
            [1.0, 2.0, 3.0, 2.5] * 5,
            "the holdout's 'y' has 4 distinct numbers with fractional values",
        ),
        (range(100, 160), range(160, 180), _NONE_SHARED),
        (range(100, 160), range(159, 180), ""),
        ([*range(20)] * 3, range(40, 60), _NONE_SHARED),
        ([f"home {i}" for i in range(60)], ["another"] * 20, ""),
        ([1, 2, 3] * 20, ["1.5", "another"], _NONE_SHARED),
        (["ask"] * 30 + [str(x) for x in range(30)], ["31"] * 2, _NONE_SHARED),
        (["ask"] * 31 + [str(x) for x in range(29)], ["31"] * 2, ""),
        ([str(x) for x in range(30)], ["ask"] * 30, ""),
        (["ask"] + [str(x) for x in range(59)], ["58"], ""),
        ([True, False] * 30, [1, 0] * 5, ""),
        ([1.0, None, 2.0] * 20, [2.0, None] * 5, ""),
    ],
    ids=[
        *("whole numbers", "half steps", "a half held out", "prices", "one price on both sides"),
        *("years to come", "words", "a word held out", "just under half words", "half words"),
        *("only words held out", "a word, and one price on both sides", "true and false"),
        "empty cells",
    ],
)
def test_a_number_is_no_label_only_where_no_try_can_be_scored(
    train: Iterable[object], held: Iterable[object], why: str
) -> None:
    assert why_not_labels(pd.Series(train, name="y"), pd.Series(held, name="y")) == why


@pytest.mark.parametrize(
    ("answers", "words"),
    [
        ([1.5, None], 0),
        ([True, False], 0),
        (["1", " 2.5 ", None, "call us", "call us", "1,200", ""], 4),
        ([900.0, math.inf, -math.inf], 2),
        (["900", "True", "-inf"], 2),
        ([10**23, 10**400], 1),
        (["900", "1_000"], 0),
    ],
    ids=[
        *("numbers", "true and false", "text", "infinity", "true among numbers", "too long"),
        "text to pandas, a number to a score",
    ],
)
def test_the_answers_that_are_no_number_are_counted(answers: list[object], words: int) -> None:
    assert no_numbers(pd.Series(answers)) == words
    assert no_numbers(pd.Series(answers, dtype=object)) == words


@pytest.mark.parametrize(
    ("answers", "words"),
    [
        ([1.5, None, 1.5, math.inf], 1),
        (["900", " 7 ", None, "ask", "ask", "1_000", "12\u00a0", "inf"], 5),
        ([10**23, 10**400], 1),
    ],
    ids=["numbers", "text", "too long"],
)
def test_a_row_to_learn_from_holds_a_number_pandas_reads(answers: list[object], words: int) -> None:
    assert no_numbers(pd.Series(answers), learned=True) == words


@pytest.mark.parametrize(
    ("answers", "numbers", "repeats", "without"),
    [
        ([0] * 10 + [*range(1, 31)], True, True, 0),
        ([0] * 9 + [*range(1, 31)], True, False, 0),
        ([0.0] * 10 + [x + 0.5 for x in range(30)], True, False, 0),
        ([math.inf, None, None, *range(30)], True, False, 3),
        (["none"] * 10 + [f"home {x}" for x in range(30)], False, True, 0),
        ([f"home {x}" for x in range(30)], False, False, 0),
        ([f"home {x // 2}" for x in range(4, 27)] + [None] * 9, False, False, 0),
        ([f"home {x}" for x in range(14)] + [str(x) for x in range(15)], False, False, 14),
        ([f"home {x}" for x in range(9)] + [str(x) for x in range(9)] + [None], False, False, 0),
    ],
    ids=[
        *("an amount or 0", "too few zeros", "with cents", "with gaps", "a name or none", "names"),
        *("and empty", "words among numbers", "as many words as numbers"),
    ],
)
def test_a_column_no_split_can_have_on_both_sides(
    answers: list[object], numbers: bool, repeats: bool, without: int
) -> None:
    """``repeats``: one answer stands on enough rows to be learned from a split by hand.
    ``without``: the rows to correct in a column that is one of numbers otherwise."""
    table = pd.DataFrame({"a": range(len(answers)), "y": answers})
    with pytest.raises(OwnAnswersError) as refused:
        split_frame(table, "y", task="classification")
    given = [answer for answer in answers if answer is not None]
    rows = f"{len(answers)} rows"
    if len(given) < len(answers):
        rows = f"the {len(given)} of its {rows} that have one"
    assert str(refused.value) == (
        f"'y' has {len(set(given))} different answers in {rows}, too many for a split to have each"
        " on both sides"
    )
    said = refused.value
    assert (said.numbers, said.repeats, said.without) == (numbers, repeats, without)


def test_a_tiny_float_target_is_regression(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import describe_target

    frame = pd.DataFrame({"f1": range(15), "y": [0.1 * i + 0.05 for i in range(15)]})
    path = tmp_path / "tiny.csv"
    frame.to_csv(path, index=False)
    ds = load_csv(path, target="y")
    assert ds.task == "regression"
    assert "fractional" in describe_target(ds.train_target)


def test_an_explicit_task_overrides_the_guess_and_the_stratify(tmp_path: Path) -> None:
    from iterate.adapters.data.tabular import load_split

    frame = pd.DataFrame({"f1": range(60), "rating": [1 + i % 5 for i in range(60)]})
    path = tmp_path / "ratings.csv"
    frame.to_csv(path, index=False)
    assert load_csv(path, target="rating").task == "classification"
    ds = load_csv(path, target="rating", task="regression")
    assert ds.task == "regression"
    holdout = tmp_path / "h.csv"
    frame.head(10).to_csv(holdout, index=False)
    assert load_split(path, holdout, target="rating", task="regression").task == "regression"
    with pytest.raises(ValueError, match="task must be"):
        load_csv(path, target="rating", task="ordinal")


def test_labels_as_settles_whole_number_labels_either_way_and_the_dataset_keeps_it(
    tmp_path: Path,
) -> None:
    from iterate.adapters.data.tabular import load_split

    ids = tmp_path / "ids.csv"
    pd.DataFrame({"f1": range(125), "y": [i % 25 for i in range(125)]}).to_csv(ids, index=False)
    assert load_csv(ids, target="y").task == "regression"
    classes = load_csv(ids, target="y", labels_as="classes")
    assert (classes.task, classes.labels_as) == ("classification", "classes")
    assert sorted(classes.test_target) == list(range(25))  # stratified: one of each held out
    speeds = tmp_path / "speeds.csv"
    frame = pd.DataFrame({"f1": range(75), "y": [5 * (i % 15) for i in range(75)]})
    frame.to_csv(speeds, index=False)
    frame.head(12).to_csv(tmp_path / "held.csv", index=False)
    assert load_csv(speeds, target="y").task == "classification"
    assert load_csv(speeds, target="y", labels_as="numbers").task == "regression"
    pair = load_split(speeds, tmp_path / "held.csv", target="y", labels_as="numbers")
    assert (pair.task, pair.labels_as) == ("regression", "numbers")
    assert load_csv(speeds, target="y").labels_as is None
    with pytest.raises(ValueError, match="labels_as must be classes or numbers"):
        load_csv(speeds, target="y", labels_as="ordinal")


def test_labels_as_refuses_labels_it_cannot_honestly_read_on_either_side_of_a_split(
    tmp_path: Path,
) -> None:
    from iterate.adapters.data.tabular import LabelsAsError, load_split

    for column, values, labels_as, says in (
        ("species", ["cat", "dog", "emu"] * 20, "numbers", "'species' (3 text labels) as numbers"),
        ("spam", [True, False] * 30, "numbers", "'spam' (a boolean column) as numbers"),
        (
            "price",
            [0.25 + 0.5 * i for i in range(60)],
            "classes",
            "'price' (60 distinct numbers with fractional values) as classes: a number with a "
            "fractional part is a measurement, never a class",
        ),
    ):
        path = tmp_path / f"{column}.csv"
        pd.DataFrame({"f1": range(60), column: values}).to_csv(path, index=False)
        with pytest.raises(LabelsAsError) as refused:
            load_csv(path, target=column, labels_as=labels_as)
        assert f"--labels-as {labels_as} cannot read {says}" in str(refused.value)
    train = tmp_path / "train.csv"
    pd.DataFrame({"f1": range(40), "y": [i % 30 for i in range(40)]}).to_csv(train, index=False)
    held = tmp_path / "held.csv"
    pd.DataFrame({"f1": range(4), "y": ["7", "8", "unknown", "9"]}).to_csv(held, index=False)
    with pytest.raises(LabelsAsError, match="as numbers: text and true/false labels are classes"):
        load_split(train, held, target="y", labels_as="numbers")
    pd.DataFrame({"f1": range(40), "y": ["low", "high"] * 20}).to_csv(train, index=False)
    pd.DataFrame({"f1": range(6), "y": [0.5, 1.5, 2.5] * 2}).to_csv(held, index=False)
    with pytest.raises(LabelsAsError) as refused:
        load_split(train, held, target="y", labels_as="classes")
    assert "'y' (3 distinct numbers with fractional values) as classes" in str(refused.value)


def test_labels_as_that_agrees_with_text_or_fractional_labels_reads_them_as_they_are(
    tmp_path: Path,
) -> None:
    text = tmp_path / "text.csv"
    pd.DataFrame({"f1": range(60), "y": ["cat", "dog", "emu"] * 20}).to_csv(text, index=False)
    assert load_csv(text, target="y", labels_as="classes").task == "classification"
    floats = tmp_path / "floats.csv"
    pd.DataFrame({"f1": range(60), "y": [0.25 + 0.5 * i for i in range(60)]}).to_csv(
        floats, index=False
    )
    assert load_csv(floats, target="y", labels_as="numbers").task == "regression"
