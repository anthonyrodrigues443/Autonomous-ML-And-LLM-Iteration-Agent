"""Tests for the tabular data adapter — deterministic, stratified, leakage-safe split."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from iterate.adapters.data import tabular
from iterate.adapters.data.tabular import (
    ExcelFileError,
    OwnAnswersError,
    SplitByError,
    TabularDataset,
    dataset_from_frames,
    load_csv,
    load_split,
    no_numbers,
    read_table,
    split_frame,
    train_fingerprint,
    why_not_labels,
    with_smaller_holdout,
    words_for_numbers,
)
from iterate.targets.model import ModelTarget

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator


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


def test_the_other_encoding_of_a_file_is_said_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    for name in ("one.csv", "two.csv"):
        path = tmp_path / name
        path.write_bytes("a,g\xe9nre\n1,2\n".encode("latin-1"))
        assert all([*read_table(path)] == ["a", "g\xe9nre"] for _ in range(3))
        assert sum(name in line and "latin-1" in line for line in caplog.messages) == 1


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


def _written(tmp_path: Path, train: list[str], holdout: list[str]) -> tuple[Path, Path]:
    """A split of the user's own, with these cells of a column ``size`` over and over."""
    both = tmp_path / "train.csv", tmp_path / "holdout.csv"
    for file, cells in zip(both, (train, holdout), strict=True):
        rows = (f'"{cells[n % len(cells)]}",{n},{n % 2}\n' for n in range(30))
        file.write_text("size,age,left\n" + "".join(rows), encoding="utf-8")
    return both


def _words_for_numbers(dataset: TabularDataset) -> dict[str, str]:
    return words_for_numbers(dataset.train_features, dataset.test_features)


@pytest.mark.parametrize("word", [" ", "T1", "1,234"])
def test_a_word_in_the_holdout_where_the_train_file_has_numbers_is_found(
    tmp_path: Path, word: str
) -> None:
    dataset = load_split(*_written(tmp_path, ["1", "2.5", ""], ["3", "", word]), "left")
    assert _words_for_numbers(dataset) == {"size": word}
    with pytest.raises(ValueError, match="non-numeric"):
        ModelTarget(dataset, metric="accuracy").baseline()


def test_only_columns_of_both_files_are_looked_at_for_words() -> None:
    train = pd.DataFrame({"size": [1, 2], "age": [3, 4]})
    assert words_for_numbers(train, pd.DataFrame({"size": ["S", "M"]})) == {"size": "S"}


@pytest.mark.parametrize(
    ("train", "holdout"),
    [
        (["1", "2.5"], ["1_000", "\xa05", ""]),
        (["1", "0"], ["True", ""]),
        (["True", "False"], ["True", "no"]),
        (["S", "2"], ["3", "4"]),
    ],
)
def test_a_holdout_that_the_base_model_can_read_has_no_such_word(
    tmp_path: Path, train: list[str], holdout: list[str]
) -> None:
    dataset = load_split(*_written(tmp_path, train, holdout), "left")
    assert not _words_for_numbers(dataset)
    assert ModelTarget(dataset, metric="accuracy").baseline().error is None


def test_a_column_to_predict_alone_is_no_table_to_learn_from(tmp_path: Path) -> None:
    (tmp_path / "answers.csv").write_text("left\n" + "0\n1\n" * 20)
    answers = tmp_path / "answers.csv"
    for load in (lambda: load_csv(answers, "left"), lambda: load_split(answers, answers, "left")):
        with pytest.raises(ValueError, match=r"^beside 'left' no column is left to learn from$"):
            load()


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


# ─── files split by another sign, and Excel files ────────────────────────


@pytest.mark.parametrize(
    "file",
    [
        "weight;tweet;y\n1.5;hi, you, there;yes\n12;bye;no\n",
        '"weight";"tweet";"y"\n1.5;"hi, you, there";"yes"\n12;"bye";"no"\n',
        "weight;tweet;y\n1,5;hi, you, there;yes\n12;bye;no\n",
        "weight\ttweet\ty\n1.5\thi, you, there\tyes\n12\tbye\tno\n",
        "weight\ttweet\ty\n1,5\thi, you, there\tyes\n12\tbye\tno\n",
        "\ufeffweight;tweet;y\n1,5;hi, you, there;yes\n12;bye;no\n",
    ],
    ids=["semicolons", "quoted", "decimal commas", "tabs", "tabs and decimal commas", "a mark"],
)
def test_a_file_split_by_another_sign_reads_as_one_split_by_commas(
    tmp_path: Path, file: str
) -> None:
    path, commas = tmp_path / "other.csv", tmp_path / "commas.csv"
    path.write_text(file, encoding="utf-8")
    commas.write_text('weight,tweet,y\n1.5,"hi, you, there",yes\n12,bye,no\n', encoding="utf-8")
    pd.testing.assert_frame_equal(read_table(path), read_table(commas))


def test_a_file_from_europe_need_not_be_utf_8(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_bytes("what;price;y\ncaf\xe9;1,25;1\nth\xe9;0,998;0\n".encode("latin-1"))
    frame = read_table(path)
    assert list(frame["what"]) == ["caf\xe9", "th\xe9"]
    assert list(frame["price"]) == [1.25, 0.998]


def test_one_broken_sign_does_not_change_the_other_words(tmp_path: Path) -> None:
    path = tmp_path / "names.csv"
    rows = "".join(f"caf\xe9 {n},{n % 2}\n" for n in range(20))
    path.write_bytes(f"what,y\n{rows}".encode().replace(b"19,1", b"\xff,1"))
    assert list(read_table(path)["what"]) == [*(f"caf\xe9 {n}" for n in range(19)), "caf\xe9 \ufffd"]


def test_a_decimal_point_and_a_decimal_comma_can_stand_in_one_file(tmp_path: Path) -> None:
    path = tmp_path / "both.csv"
    path.write_text("a;b;note;y\n1.5;2,5;1,5 or 2;1\n2.25;1,234;none;0\n", encoding="utf-8")
    frame = read_table(path)
    assert (list(frame["a"]), list(frame["b"])) == ([1.5, 2.25], [2.5, 1.234])
    assert list(frame["note"]) == ["1,5 or 2", "none"]


@pytest.mark.parametrize("sign", [";", "\t"])
def test_a_comma_between_thousands_never_turns_1234_into_less_than_999(
    tmp_path: Path, sign: str
) -> None:
    path = tmp_path / "sales.csv"
    rows = [("sold", "price", "y"), ("999", "1.5", "1"), ("1,234", "2.5", "0")]
    path.write_text("\n".join(sign.join(row) for row in rows), encoding="utf-8")
    frame = read_table(path)
    assert list(frame["sold"]) == ["999", "1,234"]
    assert list(frame["price"]) == [1.5, 2.5]


def test_a_file_with_more_than_one_column_or_no_such_sign_is_read_as_before(
    tmp_path: Path,
) -> None:
    two, one = tmp_path / "two.csv", tmp_path / "one.csv"
    two.write_text('a;b,y\n"1,5;2",1\n', encoding="utf-8")
    one.write_text("note\nhello; you\n1;5\n", encoding="utf-8")
    assert read_table(two).to_dict("list") == {"a;b": ["1,5;2"], "y": [1]}
    assert read_table(one).to_dict("list") == {"note": ["hello; you", "1;5"]}


def test_a_header_is_split_by_the_sign_that_gives_the_most_columns(tmp_path: Path) -> None:
    tabs, quoted = tmp_path / "tabs.tsv", tmp_path / "quoted.csv"
    tabs.write_text("image\tlabel\twhere, when\n1.png\tcat\tRome, 2020\n", encoding="utf-8")
    quoted.write_text('"one; two; or three",y\n1,0\n', encoding="utf-8")
    assert list(read_table(tabs)) == ["image", "label", "where, when"]
    assert list(read_table(quoted)) == ["one; two; or three", "y"]


def test_a_run_on_semicolons_is_the_run_on_commas(tmp_path: Path) -> None:
    commas = _make_csv(tmp_path)
    semicolons = tmp_path / "semicolons.csv"
    pd.read_csv(commas).to_csv(semicolons, index=False, sep=";", decimal=",")
    ds, plain = load_csv(semicolons, target="churn"), load_csv(commas, target="churn")
    assert ds.data_hash == plain.data_hash
    assert ds.features == plain.features == ["f1", "f2"]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("churn.xlsx", b"PK\x03\x04\x14\x00\x06\x00"),
        ("churn.csv", b"PK\x03\x04\x14\x00\x06\x00"),
        ("churn.xls", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1\x00\x00"),
        ("CHURN.XLSX", b"a,y\n1,2\n"),
    ],
)
def test_an_excel_file_is_refused_with_what_to_do(
    tmp_path: Path, name: str, content: bytes
) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(ExcelFileError) as refused:
        load_csv(path, target="y")
    said = str(refused.value)
    assert said.startswith(f"{name} is an Excel file")
    assert "save the sheet as CSV (File, Save As) and start again with that file" in said
    assert "PK" not in said


def test_a_csv_in_a_zip_file_or_under_an_old_excel_name_still_opens(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    zipped, named = tmp_path / "churn.csv.zip", tmp_path / "churn.xls"
    frame.to_csv(zipped, index=False)
    frame.to_csv(named, index=False, sep="\t")
    for path in (zipped, named):
        pd.testing.assert_frame_equal(read_table(path), frame)


@pytest.fixture
def piped() -> Iterator[Callable[[bytes], Path]]:
    """Rows as `iterate run --data <(cat churn.csv)` hands them over."""
    ends: list[int] = []

    def made(rows: bytes) -> Path:
        out, into = os.pipe()
        ends.append(out)
        with os.fdopen(into, "wb") as writer:
            writer.write(rows)
        return Path(f"/dev/fd/{out}")

    tabular._from_a_pipe.cache_clear()
    yield made
    tabular._from_a_pipe.cache_clear()
    for end in ends:
        os.close(end)


_NO_PIPES = pytest.mark.skipif(os.name == "nt", reason="Windows has no /dev/fd")


@_NO_PIPES
@pytest.mark.parametrize("sign", [",", ";"])
def test_rows_from_a_pipe_can_be_read_only_once(piped: Callable[[bytes], Path], sign: str) -> None:
    rows = "f1,caf\xe9,churn\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n".replace(",", sign)
    path = piped(rows.encode("latin-1"))
    first = read_table(path)
    assert first.to_dict("list") == {
        "f1": [1, 3, 5, 7],
        "caf\xe9": [2, 4, 6, 8],
        "churn": [0, 1, 0, 1],
    }
    # A run looks at the columns first and loads the rows after that.
    dataset = load_csv(path, target="churn", test_size=0.5, drop=["f1"])
    assert (dataset.features, dataset.n_train) == (["caf\xe9"], 2)


@_NO_PIPES
def test_an_excel_file_from_a_pipe_is_refused_too(piped: Callable[[bytes], Path]) -> None:
    with pytest.raises(ExcelFileError):
        read_table(piped(b"PK\x03\x04\x14\x00\x06\x00"))


# ─── columns that are left out ───────────────────────────────────────────


def test_a_left_out_column_is_as_if_the_file_never_had_it(tmp_path: Path) -> None:
    path = _make_csv(tmp_path)
    without = tmp_path / "without.csv"
    pd.read_csv(path).drop(columns=["f1"]).to_csv(without, index=False)
    ds, plain, whole = (
        load_csv(path, target="churn", drop=["f1"]),
        load_csv(without, target="churn"),
        load_csv(path, target="churn"),
    )
    assert ds.features == [*ds.train_features] == [*ds.test_features] == ["f2"]
    assert ds.data_hash == plain.data_hash != whole.data_hash
    pd.testing.assert_frame_equal(ds.test_features, plain.test_features)
    assert list(ds.test_features.index) == list(whole.test_features.index)


def test_a_left_out_column_goes_from_both_files_of_a_split(tmp_path: Path) -> None:
    train, holdout = _make_split(tmp_path)
    ds = load_split(train, holdout, target="churn", drop=["f1"])
    assert ds.features == [*ds.train_features] == [*ds.test_features] == ["f2"]


@pytest.mark.parametrize("lacks", ["train", "holdout"])
def test_a_left_out_column_that_one_file_lacks_is_no_error(tmp_path: Path, lacks: str) -> None:
    files = dict(zip(("train", "holdout"), _make_split(tmp_path), strict=True))
    pd.read_csv(files[lacks]).drop(columns=["f1"]).to_csv(files[lacks], index=False)
    with pytest.raises(ValueError, match="columns differ"):
        load_split(files["train"], files["holdout"], target="churn")
    ds = load_split(files["train"], files["holdout"], target="churn", drop=["f1"])
    assert ds.features == ["f2"]


@pytest.mark.parametrize(
    ("drop", "said"),
    [
        (["f3"], "there is no column 'f3' to leave out; the columns are ['f1', "),
        (["churn"], "'churn' is the column to predict, so it cannot be left out"),
        (["f1", "f2"], "no column is left to learn from; leave out fewer of them"),
    ],
)
def test_what_cannot_be_left_out_is_refused(tmp_path: Path, drop: list[str], said: str) -> None:
    with pytest.raises(ValueError, match=re.escape(said)):
        load_csv(_make_csv(tmp_path), target="churn", drop=drop)
    with pytest.raises(ValueError, match=re.escape(said)):
        load_split(*_make_split(tmp_path), target="churn", drop=drop)


# ─── whole patients held back ────────────────────────────────────────────


def _visits(people: int = 60, each: int = 6, *, seed: int = 0) -> pd.DataFrame:
    """Visits in the order of the patients, some of whom came more often than others."""
    rng = np.random.default_rng(seed)
    who = np.repeat(np.arange(people), 1 + rng.poisson(each - 1, people))
    return pd.DataFrame(
        {
            "patient_id": who + 7000,
            "pulse": rng.normal(size=len(who)).round(3),
            "back": np.where(rng.random(len(who)) < 0.3, "yes", "no"),
            "cost": rng.gamma(2, 50, len(who)).round(2),
        }
    )


def _patients(ds: TabularDataset, frame: pd.DataFrame, column: str = "patient_id") -> list[set]:
    """Whose the training rows are and whose the holdout's, by the user's own table."""
    return [{*frame.loc[x.index, column]} for x in (ds.train_features, ds.test_features)]


@pytest.mark.parametrize("target", ["back", "cost"])
def test_no_patient_is_on_both_sides_of_a_split_by_patients(target: str) -> None:
    frame = _visits(300)
    before = frame.copy()
    ds = split_frame(frame, target, split_by="patient_id")
    pd.testing.assert_frame_equal(frame, before)
    learned, held = _patients(ds, frame)
    assert not learned & held
    assert len(learned | held) == 300
    both = pd.concat([ds.train_target, ds.test_target])
    pd.testing.assert_series_equal(both.sort_index(), frame[target])
    assert ds.n_test == pytest.approx(len(frame) / 5, rel=0.03)
    # As common on both sides, and a number as high.
    high = frame[target] == "yes" if target == "back" else frame[target] > frame[target].median()
    assert high[ds.test_target.index].mean() == pytest.approx(high.mean(), abs=0.02)
    # In no order, or the rows would tell whose they are.
    assert not ds.train_features.index.is_monotonic_increasing
    assert ds.test_features.index.to_series().diff().abs().median() > 10


def test_the_column_that_says_whose_a_row_is_is_no_feature_and_its_values_go_nowhere() -> None:
    frame = _visits()
    ds = split_frame(frame, "back", split_by="patient_id")
    assert ds.features == [*ds.train_features] == [*ds.test_features] == ["pulse", "cost"]
    assert ds.owner == "patient_id"
    assert ds.owners is not None
    assert not {*ds.owners} & {*frame["patient_id"]}
    assert frame.groupby(ds.owners)["patient_id"].nunique().eq(1).all()
    assert ds.owners.nunique() == 60
    whose = ds.owners_of(ds.test_features)
    assert whose is not None
    assert {*(whose + 7000)} == _patients(ds, frame)[1]


def test_a_split_by_patients_is_the_same_each_time_and_another_with_another_seed() -> None:
    frame = _visits()
    one, same, other = (
        split_frame(frame, "back", split_by="patient_id", seed=seed) for seed in (42, 42, 7)
    )
    pd.testing.assert_frame_equal(one.train_features, same.train_features)
    pd.testing.assert_series_equal(one.test_target, same.test_target)
    assert _patients(one, frame)[1] != _patients(other, frame)[1]


@pytest.mark.parametrize("target", ["back", "cost"])
def test_a_split_by_rows_stays_the_one_it_was(target: str) -> None:
    frame = _visits()
    ds, whole = split_frame(frame, target), split_frame(frame, target, split_by="patient_id")
    y = frame[target]
    x, held, y_x, y_held = train_test_split(
        frame.drop(columns=target),
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if target == "back" else None,
    )
    pd.testing.assert_frame_equal(ds.train_features, x)
    pd.testing.assert_frame_equal(ds.test_features, held)
    pd.testing.assert_series_equal(ds.train_target, y_x)
    pd.testing.assert_series_equal(ds.test_target, y_held)
    assert (ds.owner, ds.owners, ds.owners_of(held)) == ("", None, None)
    assert ds.data_hash == whole.data_hash
    assert train_fingerprint(ds) != train_fingerprint(whole)


def test_an_id_that_is_left_out_can_say_whose_a_row_is(tmp_path: Path) -> None:
    storms = [a + b + c for a in "abc" for b in "def" for c in "ghi"]
    frame = pd.DataFrame(
        {
            "Image ID": [f"{storm}_{n:03d}" for storm in storms for n in range(20)],
            "month": np.resize(range(12), 540),
            "wind": np.random.default_rng(0).normal(size=540),
        }
    )
    path = tmp_path / "storms.csv"
    frame.to_csv(path, index=False)
    ds = load_csv(path, target="wind", drop=["Image ID"], split_by="Image ID")
    assert (ds.features, ds.owner) == (["month"], "the start of Image ID")
    learned, held = _patients(ds, frame.assign(storm=frame["Image ID"].str[:3]), "storm")
    assert not learned & held
    assert learned | held == {*storms}


def test_other_columns_can_be_left_out_of_a_split_by_patients(tmp_path: Path) -> None:
    path = tmp_path / "visits.csv"
    _visits().to_csv(path, index=False)
    ds, whole = (
        load_csv(path, target="back", drop=drop, split_by="patient_id") for drop in (["cost"], [])
    )
    assert ds.features == ["pulse"]
    assert [*ds.test_features.index] == [*whole.test_features.index]
    with pytest.raises(SplitByError, match="beside 'patient_id' no column is left to learn from"):
        load_csv(path, target="back", drop=["cost", "pulse"], split_by="patient_id")


def test_a_file_can_name_its_rows_and_give_two_of_them_one_name(tmp_path: Path) -> None:
    frame = _visits().assign(pulse=lambda x: x.index)
    # A header with a cell less than the rows: pandas takes the first cells as names.
    names = [f"row {n}" for n in range(len(frame))]
    for each in (names, [*names[:-1], names[0]]):
        path = tmp_path / "named.csv"
        rows = frame.set_axis(each).to_csv(header=False)
        path.write_text(",".join(frame.columns) + "\n" + rows, encoding="utf-8")
        ds = load_csv(path, target="back", split_by="patient_id")
        assert ds.owners is not None
        assert ds.n_train + ds.n_test == len(ds.owners) == len(frame)
        whose = [ds.owners_of(x) for x in (ds.train_features, ds.test_features)]
        assert not {*whose[0]} & {*whose[1]}
        pulse = pd.concat([ds.train_features, ds.test_features])["pulse"].to_numpy()
        of = dict(zip(frame["pulse"], frame["patient_id"], strict=True))
        told = pd.Series([of[one] for one in pulse])
        assert told.groupby(np.concatenate(whose)).nunique().eq(1).all()


def test_a_label_that_two_patients_have_is_on_both_sides() -> None:
    """Each patient has one label for good, and most labels only a few patients."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        kinds = np.r_[np.repeat(np.arange(8), 2), rng.integers(0, 3, 34)]
        who = np.repeat(np.arange(50), 4)
        frame = pd.DataFrame({"patient_id": who, "x": range(200), "kind": kinds[who].astype(str)})
        ds = split_frame(frame, "kind", split_by="patient_id")
        assert ds.same_labels
        learned, held = _patients(ds, frame)
        assert not learned & held
        assert 0.15 < ds.n_test / 200 < 0.3


FEW = "stand on more than one row, and to hold whole ones back takes 10"


@pytest.mark.parametrize(
    ("change", "split_by", "said"),
    [
        ({}, "patient", "there is no column 'patient' to split by; the columns are ['patient_id'"),
        ({}, "back", "'back' is the column to predict, so no split can go by it"),
        ({"few": lambda x: x.index % 9}, "few", f"only 9 values of 'few' {FEW}"),
        (
            {"one": lambda x: x.index.where(x.index > 1, 0)},
            "one",
            f"only 1 value of 'one' {FEW.replace('stand', 'stands')}",
        ),
        ({"own": lambda x: x.index}, "own", f"no value of 'own' {FEW.replace('stand', 'stands')}"),
        (
            {"back": lambda x: x["back"].mask(x["patient_id"] == 7003, "a\nvery rare thing " * 3)},
            "patient_id",
            "only 1 of patient_id has back = a very rare thing a very rare , so a split that holds "
            "whole ones back would lack it on one side",
        ),
    ],
)
def test_what_no_split_can_go_by_is_refused(
    change: dict[str, Callable[[pd.DataFrame], object]], split_by: str, said: str
) -> None:
    frame = _visits().assign(**change)
    with pytest.raises(SplitByError, match=re.escape(said)):
        split_frame(frame, "back", split_by=split_by)


def test_ten_values_that_repeat_are_enough() -> None:
    frame = _visits().assign(ten=lambda x: x.index % 10)
    learned, held = _patients(split_frame(frame, "back", split_by="ten"), frame, "ten")
    assert (len(learned), len(held)) == (8, 2)


@pytest.mark.parametrize("n", [1, 40, 60])
def test_the_part_of_the_holdout_a_loop_scores_on_has_whole_patients(n: int) -> None:
    frame = _visits(100)
    ds = split_frame(frame, "back", split_by="patient_id")
    part = with_smaller_holdout(ds, n)
    whose, kept = ds.owners_of(ds.test_features), part.owners_of(part.test_features)
    assert np.array_equal(whose[np.isin(whose, kept)], kept)
    assert [*part.test_target.index] == [*part.test_features.index]
    assert len({*kept}) == 1 if n == 1 else n - 10 <= part.n_test <= n
    assert with_smaller_holdout(ds, n).test_features.equals(part.test_features)
    # Not the ones that came first in the file.
    assert n == 1 or max(kept) > np.median(whose)
    assert with_smaller_holdout(ds, ds.n_test) is ds
