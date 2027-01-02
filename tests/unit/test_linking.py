"""Tests for the rules ladder: every shape it links, and every refusal it names."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from itertools import product
from pathlib import Path

import pandas as pd
import pytest

from iterate.adapters.data import linking
from iterate.adapters.data.inside import copy_command
from iterate.adapters.data.linking import LinkError, apply, inventory, plan, render
from tests.unit.image_fixtures import CLASSES, class_tree, png

pytestmark = pytest.mark.unit


_png = png


def _class_tree(root: Path, *, per_class: int = 4, seed: int = 0) -> Path:
    return class_tree(root, per_class=per_class, seed=seed)


def _table_and_images(
    root: Path,
    *,
    key: str,
    values: list[str],
    labels: list[str],
    files: list[str],
    sub: str = "images",
) -> Path:
    for i, f in enumerate(files):
        _png(root / sub / f, i)
    pd.DataFrame({key: values, "label": labels}).to_csv(root / "labels.csv", index=False)
    return root


# ─── inventory ─────────────────────────────────────────────────────────────


def test_wrapper_folders_collapse_and_hidden_entries_are_skipped(tmp_path: Path) -> None:
    root = tmp_path / "archive" / "archive"
    _class_tree(root)
    (root / "__MACOSX").mkdir()
    _png(root / "__MACOSX" / "._cat_0.png")
    (root / ".DS_Store").write_bytes(b"x")
    inv = inventory(tmp_path)
    assert inv.root == root
    assert inv.collapsed == ["archive", "archive"]
    assert len(inv.images) == 12


def test_a_train_and_test_pair_is_recognised(tmp_path: Path) -> None:
    _class_tree(tmp_path / "train")
    _class_tree(tmp_path / "Test", per_class=2, seed=100)
    inv = inventory(tmp_path)
    assert inv.split_pair is not None
    assert [p.name for p in inv.split_pair] == ["train", "Test"]


def test_a_file_path_is_not_a_folder(tmp_path: Path) -> None:
    (tmp_path / "x.csv").write_text("a,b\n")
    with pytest.raises(LinkError, match="not a folder"):
        inventory(tmp_path / "x.csv")


# ─── refusals ──────────────────────────────────────────────────────────────


def test_a_folder_of_containers_is_refused_by_name(tmp_path: Path) -> None:
    (tmp_path / "data.parquet").write_bytes(b"PAR1")
    (tmp_path / "more.h5").write_bytes(b"\x89HDF")
    with pytest.raises(LinkError, match=r"inside \.h5, \.parquet files"):
        plan(inventory(tmp_path))


def test_a_folder_without_images_is_refused(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("nothing here")
    with pytest.raises(LinkError, match="no image files"):
        plan(inventory(tmp_path))


def test_images_with_no_rule_are_refused_with_the_flags(tmp_path: Path) -> None:
    for i in range(6):
        _png(tmp_path / f"img{i}.png", i)
    with pytest.raises(LinkError, match="--labels <csv> with --key"):
        plan(inventory(tmp_path))


def test_a_single_class_folder_is_not_a_classification_dataset(tmp_path: Path) -> None:
    for i in range(6):
        _png(tmp_path / "only" / f"{i}.png", i)
    with pytest.raises(LinkError, match="no rule links them"):
        plan(inventory(tmp_path))


# ─── class folders ─────────────────────────────────────────────────────────


def test_class_folders_are_split_here(tmp_path: Path) -> None:
    inv = inventory(_class_tree(tmp_path))
    p = plan(inv)
    assert p.shape == "class_folders"
    assert p.split == "ours"
    assert p.coverage == 1.0
    frames = apply(p, inv)
    assert frames.holdout is None
    assert len(frames.train) == 12
    assert set(frames.train["label"]) == set(CLASSES)
    assert "labels: the folder names (3 classes)" in render(p, inv, frames)


def test_class_folders_under_train_and_test_keep_the_users_split(tmp_path: Path) -> None:
    _class_tree(tmp_path / "train", per_class=5)
    _class_tree(tmp_path / "test", per_class=2, seed=100)
    inv = inventory(tmp_path)
    p = plan(inv)
    assert p.split == "folders"
    frames = apply(p, inv)
    assert frames.holdout is not None
    assert (len(frames.train), len(frames.holdout)) == (15, 6)
    assert all("/test/" in v for v in frames.holdout["image"])


# ─── tables ────────────────────────────────────────────────────────────────


def test_bare_ids_join_on_the_stem(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(1000 + i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{1000 + i}.jpg" for i in range(20)],
    )
    inv = inventory(root)
    p = plan(inv)
    assert p.shape == "table_join"
    assert p.key_column == "id"
    assert p.key_to_file in ("stem", "stem_int")
    assert p.target_column == "label"
    assert p.task == "classification"
    frames = apply(p, inv)
    assert len(frames.train) == 20
    assert frames.train["image"].str.endswith(".jpg").all()


def test_a_path_column_relative_to_the_table_is_a_csv_of_paths(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="image",
        values=[f"images/{i}.png" for i in range(12)],
        labels=[str(1.5 + i * 0.37) for i in range(12)],
        files=[f"{i}.png" for i in range(12)],
    )
    inv = inventory(root)
    p = plan(inv)
    assert p.shape == "csv_of_paths"
    assert p.key_to_file == "path"
    assert p.task == "regression"
    assert "task: regression" in render(p, inv, apply(p, inv))


def test_onehot_columns_collapse_to_one_label(tmp_path: Path) -> None:
    for i in range(9):
        _png(tmp_path / "img" / f"leaf_{i:03d}.jpg", i)
    frame = pd.DataFrame(
        {
            "image_id": [f"leaf_{i:03d}" for i in range(9)],
            "healthy": [int(i % 3 == 0) for i in range(9)],
            "rust": [int(i % 3 == 1) for i in range(9)],
            "scab": [int(i % 3 == 2) for i in range(9)],
        }
    )
    frame.to_csv(tmp_path / "train.csv", index=False)
    inv = inventory(tmp_path)
    p = plan(inv)
    assert p.onehot_columns == ["healthy", "rust", "scab"]
    assert p.target_column is None
    frames = apply(p, inv)
    assert list(frames.train["label"][:3]) == ["healthy", "rust", "scab"]
    assert "(one-hot)" in render(p, inv, frames)


def test_a_split_column_is_the_users_split(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="file",
        values=[f"f{i}.png" for i in range(15)],
        labels=["x", "y", "z"] * 5,
        files=[f"f{i}.png" for i in range(15)],
        sub="all",
    )
    frame = pd.read_csv(root / "labels.csv")
    frame["split"] = ["test" if i % 5 == 0 else "train" for i in range(15)]
    frame.to_csv(root / "labels.csv", index=False)
    inv = inventory(root)
    p = plan(inv)
    assert p.split == "column"
    assert p.split_column == "split"
    frames = apply(p, inv)
    assert frames.holdout is not None
    assert (len(frames.train), len(frames.holdout)) == (12, 3)


def test_coverage_between_the_thresholds_is_a_plan_with_a_note(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{i}.jpg" for i in range(19)],  # one row has no file: 95%
    )
    inv = inventory(root)
    p = plan(inv)
    assert linking.PAUSE <= p.coverage < linking.ACCEPT
    assert p.notes
    assert "dropped" in p.notes[0]
    assert len(apply(p, inv).train) == 19


def test_coverage_under_the_floor_is_no_plan(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{i}.jpg" for i in range(10)],  # 50%
    )
    with pytest.raises(LinkError, match="looks like the label table"):
        plan(inventory(root))


def test_a_key_that_matches_two_files_does_not_resolve(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="name",
        values=[f"pic{i}" for i in range(10)],
        labels=["a", "b"] * 5,
        files=[f"pic{i}.png" for i in range(10)],
    )
    for i in range(10):
        _png(root / "copies" / f"pic{i}.png", i)  # same stems again
    with pytest.raises(LinkError, match="looks like the label table"):
        plan(inventory(root))


# ─── flags ─────────────────────────────────────────────────────────────────


def test_flags_choose_the_table_and_its_columns(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="photo",
        values=[f"{i}.png" for i in range(10)],
        labels=["a", "b"] * 5,
        files=[f"{i}.png" for i in range(10)],
    )
    frame = pd.read_csv(root / "labels.csv")
    frame["notes"] = "free text"
    frame = frame.rename(columns={"label": "verdict"})
    frame.to_csv(root / "labels.csv", index=False)
    inv = inventory(root)
    with pytest.raises(LinkError):
        plan(inv)  # two candidate targets, no name the rules know
    p = plan(inv, labels=root / "labels.csv", key="photo", target="verdict")
    assert p.source == "flags"
    assert p.target_column == "verdict"
    assert "linked by: flags" in render(p, inv, apply(p, inv))


def test_a_flag_naming_a_missing_column_is_refused(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path, key="id", values=["1", "2"], labels=["a", "b"], files=["1.png", "2.png"]
    )
    with pytest.raises(LinkError, match="no column 'nope'"):
        plan(inventory(root), labels=root / "labels.csv", key="nope")


# ─── what the review found ─────────────────────────────────────────────────


def test_a_blank_cell_in_any_column_does_not_crash_the_ladder(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{i}.jpg" for i in range(20)],
    )
    frame = pd.read_csv(root / "labels.csv")
    frame["notes"] = ["free text"] * 19 + [None]
    frame.to_csv(root / "labels.csv", index=False)
    p = plan(inventory(root))
    assert p.key_column == "id"
    assert p.coverage == 1.0


def test_a_blank_id_turns_the_column_float_and_still_links(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{i}.jpg" for i in range(20)],
    )
    frame = pd.read_csv(root / "labels.csv")
    frame.loc[3, "id"] = None
    frame.to_csv(root / "labels.csv", index=False)
    p = plan(inventory(root))
    assert p.key_column == "id"
    assert p.coverage == pytest.approx(0.95)


def test_two_tables_that_fit_equally_well_are_a_tie(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{i}.jpg" for i in range(20)],
    )
    pd.DataFrame({"id": [str(i) for i in range(20)], "label": ["cat"] * 20}).to_csv(
        root / "sample_submission.csv", index=False
    )
    with pytest.raises(LinkError, match="both link the images equally well"):
        plan(inventory(root))


def test_two_key_columns_that_disagree_are_refused(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(10)],
        labels=["a", "b"] * 5,
        files=[f"{i}.jpg" for i in range(10)],
    )
    frame = pd.read_csv(root / "labels.csv")
    frame["image"] = [f"images/{9 - i}.jpg" for i in range(10)]  # the same files, reversed
    frame.to_csv(root / "labels.csv", index=False)
    inv = inventory(root)
    with pytest.raises(LinkError, match="point at different files; pass --key"):
        plan(inv)
    assert plan(inv, labels=root / "labels.csv", key="id").key_column == "id"


def test_duplicate_keys_do_not_count_and_do_not_double_an_image(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(60)] + ["0", "1"],
        labels=["a", "b"] * 31,
        files=[f"{i}.jpg" for i in range(60)],
    )
    p = plan(inventory(root))
    assert p.coverage == pytest.approx(58 / 62)
    frames = apply(p, inventory(root))
    assert frames.train["image"].is_unique
    assert len(frames.train) == 58


def test_a_split_column_with_a_third_value_is_refused(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="file",
        values=[f"f{i}.png" for i in range(12)],
        labels=["x", "y", "z"] * 4,
        files=[f"f{i}.png" for i in range(12)],
        sub="all",
    )
    frame = pd.read_csv(root / "labels.csv")
    frame["split"] = ["train", "val", "test"] * 4
    frame.to_csv(root / "labels.csv", index=False)
    with pytest.raises(LinkError, match="more than one holdout name"):
        plan(inventory(root))
    frame["split"] = ["train", "maybe", "test"] * 4
    frame.to_csv(root / "labels.csv", index=False)
    with pytest.raises(LinkError, match=r"also holds \['maybe'\]"):
        plan(inventory(root))


def test_rows_without_a_label_are_dropped_and_noted(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{i}.jpg" for i in range(20)],
    )
    frame = pd.read_csv(root / "labels.csv")
    frame.loc[[2, 5], "label"] = None
    frame.to_csv(root / "labels.csv", index=False)
    inv = inventory(root)
    p = plan(inv)
    assert p.coverage == pytest.approx(0.9)
    assert any("no label" in n for n in p.notes)
    assert len(apply(p, inv).train) == 18


def test_a_table_that_never_reaches_the_holdout_folder_is_refused(tmp_path: Path) -> None:
    for i in range(20):
        _png(tmp_path / "train" / f"{i}.jpg", i)
    for i in range(100, 110):
        _png(tmp_path / "test" / f"{i}.jpg", i)
    pd.DataFrame({"id": [str(i) for i in range(20)], "label": ["a", "b"] * 10}).to_csv(
        tmp_path / "train.csv", index=False
    )
    inv = inventory(tmp_path)
    p = plan(inv)
    assert p.split == "folders"
    with pytest.raises(LinkError, match="leaves no holdout rows"):
        apply(p, inv)


def test_a_third_split_folder_is_noted_not_dropped_silently(tmp_path: Path) -> None:
    _class_tree(tmp_path / "train", per_class=3)
    _class_tree(tmp_path / "valid", per_class=2, seed=50)
    _class_tree(tmp_path / "test", per_class=2, seed=100)
    inv = inventory(tmp_path)
    assert inv.ignored == ["valid"]
    p = plan(inv)
    assert any("ignoring folder(s) ['valid']" in n for n in p.notes)


def test_a_class_folder_with_folders_inside_is_refused(tmp_path: Path) -> None:
    _class_tree(tmp_path)
    _png(tmp_path / "cat" / "closeups" / "extra.png", 7)
    with pytest.raises(LinkError, match="a class folder with folders inside"):
        plan(inventory(tmp_path))


def test_hidden_files_inside_a_class_folder_never_become_rows(tmp_path: Path) -> None:
    _class_tree(tmp_path)
    _png(tmp_path / "cat" / "._ghost.png", 9)
    inv = inventory(tmp_path)
    frames = apply(plan(inv), inv)
    assert not frames.train["image"].str.contains("._ghost").any()
    assert len(frames.train) == 12


def test_a_sibling_folder_whose_name_extends_train_is_not_train(tmp_path: Path) -> None:
    _class_tree(tmp_path / "train", per_class=3)
    _class_tree(tmp_path / "test", per_class=2, seed=100)
    _class_tree(tmp_path / "train_extra", per_class=1, seed=200)
    inv = inventory(tmp_path)
    frames = apply(plan(inv), inv)
    assert not frames.train["image"].str.contains("train_extra").any()
    assert len(frames.train) == 9


def test_the_schema_refuses_a_plan_whose_parts_disagree() -> None:
    from pydantic import ValidationError

    from iterate.schemas.link import LinkPlan

    with pytest.raises(ValidationError, match="needs split_column"):
        LinkPlan(
            shape="table_join",
            labels_file="x.csv",
            key_column="id",
            key_to_file="stem",
            target_column="label",
            task="classification",
            split="column",
            coverage=1.0,
        )
    with pytest.raises(ValidationError, match="not both"):
        LinkPlan(
            shape="table_join",
            labels_file="x.csv",
            key_column="id",
            key_to_file="stem",
            target_column="label",
            onehot_columns=["a", "b"],
            task="classification",
            coverage=1.0,
        )


# ─── refusal kinds, and a plan from named picks ────────────────────────────


def _unnamed_target(root: Path) -> Path:
    for i in range(12):
        _png(root / "img" / f"{i}.jpg", i)
    pd.DataFrame(
        {
            "file": [f"{i}.jpg" for i in range(12)],
            "region": ["n", "s"] * 6,
            "code": ["x", "y", "z"] * 4,
        }
    ).to_csv(root / "meta.csv", index=False)
    return root


def test_a_refusal_says_whether_a_choice_would_settle_it(tmp_path: Path) -> None:
    with pytest.raises(LinkError) as no_rule_with_table:
        plan(inventory(_unnamed_target(tmp_path / "a")))
    assert no_rule_with_table.value.ambiguous is True

    for i in range(6):
        _png(tmp_path / "b" / f"img{i}.png", i)
    with pytest.raises(LinkError) as no_rule_no_table:
        plan(inventory(tmp_path / "b"))
    assert no_rule_no_table.value.ambiguous is False

    (tmp_path / "c" / "data.parquet").parent.mkdir()
    (tmp_path / "c" / "data.parquet").write_bytes(b"PAR1")
    with pytest.raises(LinkError) as containers:
        plan(inventory(tmp_path / "c"))
    assert containers.value.ambiguous is False

    _class_tree(tmp_path / "d")
    _png(tmp_path / "d" / "cat" / "closeups" / "extra.png", 7)
    with pytest.raises(LinkError) as nested_no_table:
        plan(inventory(tmp_path / "d"))
    assert nested_no_table.value.ambiguous is False
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(tmp_path / "d" / "notes.csv", index=False)
    with pytest.raises(LinkError) as nested_with_table:
        plan(inventory(tmp_path / "d"))
    assert nested_with_table.value.ambiguous is True


def test_a_stray_split_value_is_a_fault_in_the_data_not_a_choice(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(10)],
        labels=["a", "b"] * 5,
        files=[f"{i}.jpg" for i in range(10)],
    )
    frame = pd.read_csv(root / "labels.csv")
    frame["split"] = ["train"] * 6 + ["test"] * 3 + ["maybe"]
    frame.to_csv(root / "labels.csv", index=False)
    with pytest.raises(LinkError, match="also holds") as caught:
        plan(inventory(root))
    assert caught.value.ambiguous is False


def test_a_plan_from_named_picks_is_measured_like_a_rules_plan(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)],
        labels=["a", "b"] * 10,
        files=[f"{i}.jpg" for i in range(20)],
    )
    inv = inventory(root)
    by_rules = plan(inv)
    by_choice = linking.plan_from_choice(
        inv,
        table=root / "labels.csv",
        key_column="id",
        key_to_file="stem",
        target_column="label",
        source="agent",
    )
    assert by_choice.model_dump(exclude={"source"}) == by_rules.model_dump(exclude={"source"})
    assert by_choice.source == "agent"
    assert apply(by_choice, inv).train.equals(apply(by_rules, inv).train)


def test_named_picks_are_checked_against_the_folder(tmp_path: Path) -> None:
    inv = inventory(_unnamed_target(tmp_path))
    table = tmp_path / "meta.csv"
    with pytest.raises(LinkError, match="is not a table under"):
        linking.plan_from_choice(
            inv,
            table=tmp_path / "other.csv",
            key_column="file",
            key_to_file="basename",
            target_column="code",
        )
    with pytest.raises(LinkError, match="has no column 'label'"):
        linking.plan_from_choice(
            inv, table=table, key_column="file", key_to_file="basename", target_column="label"
        )
    with pytest.raises(LinkError, match="not a way to read a key"):
        linking.plan_from_choice(
            inv, table=table, key_column="file", key_to_file="magic", target_column="code"
        )
    with pytest.raises(LinkError, match="cannot be the split and the key"):
        linking.plan_from_choice(
            inv,
            table=table,
            key_column="file",
            key_to_file="basename",
            target_column="code",
            split_column="file",
        )
    with pytest.raises(LinkError, match=r"resolves 0.0% of rows.*under the 90% floor"):
        linking.plan_from_choice(
            inv, table=table, key_column="file", key_to_file="stem_int", target_column="code"
        )


def test_join_rates_name_the_best_reading_per_column(tmp_path: Path) -> None:
    inv = inventory(_unnamed_target(tmp_path))
    rates = linking.join_rates(inv, tmp_path / "meta.csv")
    assert rates == {"file": ("basename", 1.0)}


def test_the_split_column_found_by_name_may_not_be_the_target(tmp_path: Path) -> None:
    root = tmp_path / "d"
    for i in range(24):
        _png(root / "img" / f"{i:03d}.jpg", i)
    pd.DataFrame(
        {
            "file": [f"{i:03d}.jpg" for i in range(24)],
            "split": ["train"] * 18 + ["test"] * 6,
            "region": ["n", "s"] * 12,
        }
    ).to_csv(root / "meta.csv", index=False)
    inv = inventory(root)
    with pytest.raises(LinkError, match="'split' cannot be the split and the key or target"):
        linking.plan_from_choice(
            inv,
            table=root / "meta.csv",
            key_column="file",
            key_to_file="basename",
            target_column="split",
        )
    ok = linking.plan_from_choice(
        inv,
        table=root / "meta.csv",
        key_column="file",
        key_to_file="basename",
        target_column="region",
    )
    assert (ok.target_column, ok.split_column) == ("region", "split")


def test_the_floor_is_measured_not_assumed(tmp_path: Path) -> None:
    root = _unnamed_target(tmp_path)
    inv = inventory(root)
    for i in range(4):
        (root / "img" / f"{i}.jpg").unlink()
    inv = inventory(root)
    with pytest.raises(LinkError, match=r"66\.7% of rows.*under the 90% floor"):
        linking.plan_from_choice(
            inv,
            table=root / "meta.csv",
            key_column="file",
            key_to_file="basename",
            target_column="code",
        )
    for i in range(3):
        _png(root / "img" / f"{i}.jpg", i)
    inv = inventory(root)
    p = linking.plan_from_choice(
        inv,
        table=root / "meta.csv",
        key_column="file",
        key_to_file="basename",
        target_column="code",
    )
    assert p.coverage == pytest.approx(11 / 12)
    assert p.notes == ["91.7% of rows resolved to an image; the rest are dropped"]


def test_named_picks_refuse_a_one_row_table_and_a_decimal_key(tmp_path: Path) -> None:
    root = _unnamed_target(tmp_path)
    inv = inventory(root)
    frame = pd.read_csv(root / "meta.csv")
    frame["weight"] = [0.5 + i * 0.25 for i in range(12)]
    frame.to_csv(root / "meta.csv", index=False)
    with pytest.raises(LinkError, match="holds decimals"):
        linking.plan_from_choice(
            inv,
            table=root / "meta.csv",
            key_column="weight",
            key_to_file="stem",
            target_column="code",
        )
    frame.head(1).to_csv(root / "meta.csv", index=False)
    with pytest.raises(LinkError, match="fewer than two rows"):
        linking.plan_from_choice(
            inv,
            table=root / "meta.csv",
            key_column="file",
            key_to_file="basename",
            target_column="code",
        )


def test_table_rows_keeps_what_apply_keeps_and_names_what_it_sets_aside(tmp_path: Path) -> None:
    root = _table_and_images(
        tmp_path,
        key="id",
        values=[str(i) for i in range(20)] + ["3"],
        labels=["a", "b"] * 10 + ["z"],
        files=[f"{i}.jpg" for i in range(20)],
    )
    inv = inventory(root)
    rows = linking.table_rows(inv, root / "labels.csv", "id", "stem", target_column="label")
    assert rows.keys == [str(i) for i in range(20)] + ["3"]
    assert rows.claimed[3] == rows.claimed[20] == root / "images" / "3.jpg"
    assert rows.resolved[3] is None
    assert rows.resolved[20] is None
    assert rows.resolved[4] == root / "images" / "4.jpg"
    assert rows.label is not None
    assert list(rows.label) == ["a", "b"] * 10 + ["z"]
    p = plan(inv)
    assert len(apply(p, inv).train) == 19  # the shared image is set aside, as before
    frame = pd.DataFrame(
        {"id": [str(i) for i in range(20)], "cat": [1, 0] * 10, "dog": [0, 1] * 10}
    )
    frame.to_csv(root / "labels.csv", index=False)
    inv = inventory(root)
    rows = linking.table_rows(inv, root / "labels.csv", "id", "stem", onehot_columns=["cat", "dog"])
    assert rows.label is not None
    assert list(rows.label) == ["cat", "dog"] * 10


def test_render_names_both_sides_when_the_frames_carry_them(tmp_path: Path) -> None:
    inv = inventory(_class_tree(tmp_path))
    p = plan(inv)
    frames = apply(p, inv)
    assert "split: none given, 12 images split here 80/20\n" in render(p, inv, frames) + "\n"
    both = linking.LinkedFrames(frames.train.iloc[:9], frames.train.iloc[9:])
    assert "split: none given, 12 images split here 80/20, 9 train / 3 holdout" in render(
        p, inv, both
    )
    assert (
        "split: none given, 14 images split here 80/20, 9 train / 3 holdout "
        "(2 left out as byte copies of a training image)"
    ) in render(p, inv, both, dropped=2)


def test_render_names_the_classes_with_their_counts_the_biggest_first(tmp_path: Path) -> None:
    for n in range(14):
        for m in range(n + 1):
            put = tmp_path / f"kind {n:02}" / f"{m}.png"
            put.parent.mkdir(exist_ok=True)
            put.write_bytes(b"x")
    inv = inventory(tmp_path)
    p = plan(inv)
    shown = render(p, inv, apply(p, inv)).splitlines()
    biggest = ", ".join(f"kind {n:02} ({n + 1})" for n in range(13, 1, -1))
    assert shown[2] == f"classes: {biggest} and 2 more"
    numbers = p.model_copy(update={"task": "regression"})
    assert not any(
        line.startswith("classes:") for line in render(numbers, inv, apply(p, inv)).splitlines()
    )


@pytest.mark.parametrize(
    ("cell", "labelled"),
    [
        *(("Img/cat_{}.png", 4), ("data/Img/cat_{}.png", 4), ("Img/CAT_{}.PNG", 4)),
        *(("test/cat_{}.png", 0), ("../cat_{}.png", 0)),
    ],
)
def test_a_path_from_further_up_names_the_image_but_for_one_of_the_test_side(
    tmp_path: Path, cell: str, labelled: int
) -> None:
    """A table of a dataset can name a folder that its images came without."""
    for n in range(4):
        (tmp_path / f"cat_{n}.png").write_bytes(b"x")
    inv = inventory(tmp_path)
    rows = pd.Series([cell.format(n) for n in range(4)])
    found = linking._claimed(rows, linking._index(inv.images, inv.root, tmp_path)["path"], "path")
    assert sum(one is not None for one in found) == labelled


@pytest.mark.parametrize("side", ["test", "Test", "test_images", "Test_Set", "my_val"])
def test_a_cell_about_a_test_photo_that_is_gone_finds_no_other(tmp_path: Path, side: str) -> None:
    for n in range(40):
        _png(tmp_path / f"{n}.png")
    cells = [*(f"train_images/{n}.png" for n in range(38)), f"{side}/39.png"]
    frame = pd.DataFrame({"path": cells, "label": ["a", "b"] * 19 + ["wrong"]})
    frame.to_csv(tmp_path / "labels.csv", index=False)
    inv = inventory(tmp_path)
    assert {*apply(plan(inv), inv).train["label"]} == {"a", "b"}


def test_the_photos_are_looked_through_once_for_all_tables_of_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dataset can have a table for each photo, and a refusal does not name a thousand."""
    for n in range(7):
        _png(tmp_path / f"{n}.png")
        pd.DataFrame({"name": ["x", "y"], "class": ["a", "b"]}).to_csv(
            tmp_path / f"{n}.csv", index=False
        )
    made: list[Path] = []
    index = linking._index
    monkeypatch.setattr(
        linking,
        "_index",
        lambda images, root, folder: made.append(folder) or index(images, root, folder),
    )
    inv = inventory(tmp_path)
    with pytest.raises(LinkError, match=r": 0\.csv, 1\.csv, 2\.csv, 3\.csv and 3 more looks like"):
        plan(inv)
    assert made == [tmp_path.resolve()]
    (tmp_path / "more").mkdir()
    assert inv.index(tmp_path / "more") != inv.index(tmp_path)


def test_an_empty_folder_among_them_says_that_folders_are_no_classes(tmp_path: Path) -> None:
    class_tree(tmp_path, per_class=3)
    assert plan(inventory(tmp_path)).shape == "class_folders"
    (tmp_path / "notes").mkdir()
    with pytest.raises(LinkError, match="no rule links them"):
        plan(inventory(tmp_path))


def test_of_many_tables_that_fit_alike_four_are_named(tmp_path: Path) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    for n, name in enumerate("abcdef"):
        rows = pd.DataFrame({"name": range(4), "label": ["xy"[k > n % 3] for k in range(4)]})
        rows.to_csv(tmp_path / f"{name}.csv", index=False)
    named = r"a\.csv and b\.csv and c\.csv and d\.csv and 2 more link the images equally well"
    with pytest.raises(LinkError, match=named):
        plan(inventory(tmp_path))


def test_three_tables_that_fit_alike_are_not_called_both(tmp_path: Path) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    for name, labels in (("a", "xyxy"), ("b", "xyxy"), ("c", "xxyy")):
        pd.DataFrame({"name": range(4), "label": list(labels)}).to_csv(
            tmp_path / f"{name}.csv", index=False
        )
    with pytest.raises(
        LinkError, match=r"a\.csv and b\.csv and c\.csv link the images equally well"
    ):
        plan(inventory(tmp_path))


def test_of_two_tables_that_say_the_same_the_first_is_taken(tmp_path: Path) -> None:
    """As where somebody saved the table a second time out of Excel, with semicolons."""
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    rows = pd.DataFrame({"name": [f"{n}.png" for n in range(4)], "label": [1, 0, 1, 0]})
    rows.to_csv(tmp_path / "labels.csv", index=False)
    rows.to_csv(tmp_path / "labels_excel.csv", index=False, sep=";")
    assert Path(plan(inventory(tmp_path)).labels_file or "").name == "labels.csv"


def test_the_table_that_finds_more_images_counts(tmp_path: Path) -> None:
    for n in range(20):
        _png(tmp_path / f"{n}.png")
    names = [f"{n}.png" for n in range(20)]
    some = pd.DataFrame(
        {"name": [*names, "gone.png"], "label": ["ab"[n % 3 > 0] for n in range(21)]}
    )
    some.to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"name": names, "label": list("ab") * 10}).to_csv(tmp_path / "b.csv", index=False)
    assert Path(plan(inventory(tmp_path)).labels_file or "").name == "b.csv"


def test_a_column_called_like_a_class_goes_before_a_list_of_something_else(tmp_path: Path) -> None:
    for n in range(20):
        _png(tmp_path / f"{n}.png")
    names = [f"{n}.png" for n in range(20)]
    pd.DataFrame({"name": names, "ward": list("nnss") * 5}).to_csv(tmp_path / "a.csv", index=False)
    # Also where a photo of it did not come.
    for its in (names, [*names[:19], "20.png"]):
        pets = pd.DataFrame({"name": its, "Label": list("abab") * 5})
        pets.to_csv(tmp_path / "pets.csv", index=False)
        assert plan(inventory(tmp_path)).target_column == "Label"


@pytest.mark.parametrize("gone", [False, True])
@pytest.mark.parametrize("target", ["score", "one-hot"])
def test_a_table_of_something_else_does_not_go_before_a_score_or_a_one_hot_label(
    tmp_path: Path, target: str, gone: bool
) -> None:
    for n in range(20):
        _png(tmp_path / f"{n}.png")
    names = [f"{n}.png" for n in range(20)]
    cats = [n % 2 for n in range(20)]
    columns = {"score": cats} if target == "score" else {"cat": cats, "dog": [1 - n for n in cats]}
    pd.DataFrame({"image": names, **columns}).to_csv(tmp_path / "labels.csv", index=False)
    web = ["web", "phone", "web", "web"] * 5
    its = ["x.png", *names[1:]] if gone else names
    pd.DataFrame({"image": its, "category": web}).to_csv(tmp_path / "info.csv", index=False)
    if gone:
        assert Path(plan(inventory(tmp_path)).labels_file or "").name == "labels.csv"
    else:
        with pytest.raises(LinkError, match="both link the images equally well"):
            plan(inventory(tmp_path))


def test_an_excel_file_beside_class_folders_does_not_stop_them(tmp_path: Path) -> None:
    class_tree(tmp_path, per_class=4)
    (tmp_path / "notes.csv").write_bytes(b"PK\x03\x04" + b"0" * 60)
    assert plan(inventory(tmp_path)).shape == "class_folders"
    with pytest.raises(LinkError, match="is an Excel file"):
        plan(inventory(tmp_path), labels=tmp_path / "notes.csv")


def test_a_table_that_may_not_be_opened_is_told_in_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def closed(path: Path) -> pd.DataFrame:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(linking.tabular, "read_table", closed)
    with pytest.raises(LinkError, match=r"^notes\.csv cannot be read: Permission denied$"):
        linking.read_table(tmp_path / "notes.csv")


def test_a_folder_of_another_computer_is_looked_for_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a Mac each look at a path under /home takes long."""
    for n in range(8):
        _png(tmp_path / "images" / f"{n}.png")
    table = tmp_path / "labels.csv"
    cells = [f"/home/ana/pets/images/{n}.png" for n in range(8)]
    pd.DataFrame({"path": cells, "label": list("ab") * 4}).to_csv(table, index=False)
    inv, looked = inventory(tmp_path), list[str]()
    for name in ("isdir", "exists"):
        real = getattr(linking.os.path, name)
        monkeypatch.setattr(
            linking.os.path, name, lambda one, real=real: looked.append(str(one)) or real(one)
        )
    assert len([one for one in linking.table_rows(inv, table, "path", "path").claimed if one]) == 8
    assert [one for one in looked if one.startswith("/home")] == ["/home/ana/pets/images"]


@pytest.mark.parametrize("cell", ["Training_Set/{}", "old/train_images/{}", "training/photos/{}"])
def test_a_cell_finds_its_side_by_any_name_for_it(tmp_path: Path, cell: str) -> None:
    for side in ("train", "test", "."):
        for n in range(20):
            _png(tmp_path / side / f"{n}.png")
    cells = [cell.format(f"{n}.png") for n in range(20)] + [f"Test_Set/{n}.png" for n in range(20)]
    frame = pd.DataFrame({"path": cells, "label": ["a", "b"] * 10 + ["c", "d"] * 10})
    frame.to_csv(tmp_path / "labels.csv", index=False)
    inv = inventory(tmp_path)
    frames = apply(plan(inv), inv)
    assert frames.holdout is not None
    assert ({*frames.train["label"]}, {*frames.holdout["label"]}) == ({"a", "b"}, {"c", "d"})


@pytest.mark.parametrize("sides", [("train", "test", "val"), ("train", "val", "valid")])
def test_a_photo_of_one_folder_is_not_looked_for_in_another(
    tmp_path: Path, sides: tuple[str, ...]
) -> None:
    """All have the same file names, and the table has a folder between that did not come."""
    for side in sides:
        for n in range(6):
            _png(tmp_path / side / f"{n}.png")
    table, cells = (
        tmp_path / "labels.csv",
        [f"{side}/images/{n}.png" for side in sides for n in range(6)],
    )
    gone = "dev/images/5.png"
    pd.DataFrame({"path": [*cells, gone], "label": ["a", "b"] * 9 + ["a"]}).to_csv(
        table, index=False
    )
    found = linking.table_rows(inventory(tmp_path), table, "path", "path").claimed
    came = [None if one is None else one.relative_to(tmp_path).as_posix() for one in found]
    assert came == [*(cell.replace("images/", "") for cell in cells), None]


def test_an_image_that_a_row_names_by_its_whole_path_stays_with_that_row(tmp_path: Path) -> None:
    """Else the row of an image that is gone would take it away, by the same file name."""
    for side, many in (("train", 60), ("test", 20)):
        for n in range(many):
            _png(tmp_path / side / f"{n}.png")
    rows = [("train_extra", n) for n in range(6)]
    rows += [(side, n) for side, many in (("train", 60), ("test", 20)) for n in range(many)]
    cells = [f"{side}/{n}.png" for side, n in rows]
    table = pd.DataFrame({"path": cells, "label": ["a", "b"] * 43})
    table.to_csv(tmp_path / "labels.csv", index=False)
    inv = inventory(tmp_path)
    frames = apply(plan(inv), inv)
    assert (len(frames.train), len(frames.holdout)) == (60, 20)


@pytest.mark.parametrize(
    "above",
    [
        "/kaggle/input/pets",
        "/kaggle/input/pets-test",  # the name of a dataset says nothing about a side
        "../input/pets",
        "../../input/pets-test",
        "/content/drive/MyDrive/pets",
        "https://example.com/pets",
    ],
)
def test_a_path_of_another_computer_names_the_image(tmp_path: Path, above: str) -> None:
    for n in range(8):
        _png(tmp_path / "images" / f"{n}.png")
    table = pd.DataFrame(
        {"path": [f"{above}/images/{n}.png" for n in range(8)], "label": ["a", "b"] * 4}
    )
    table.to_csv(tmp_path / "labels.csv", index=False)
    inv = inventory(tmp_path)
    found = plan(inv)
    assert (found.key_column, found.coverage) == ("path", 1.0)


def test_a_shortened_path_that_two_images_have_names_none_of_them() -> None:
    """On a disk that tells Cat from cat."""
    two = [Path("Cat/1.png"), Path("cat/1.png")]
    assert linking._from_further_up("old/CAT/1.png", {"cat/1.png": two[:1]}) == two[0]
    assert linking._from_further_up("old/CAT/1.png", {"cat/1.png": two}) is None


def test_an_image_of_this_computer_in_another_folder_is_no_image_of_this_one(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    here = tmp_path_factory.mktemp("home")  # the name of a test would say test
    for folder in ("pets", "old/pets"):
        _png(here / folder / "images" / "1.png")
    _png(here / "pets" / "images" / "2.png")  # it was moved out of the other folder
    table = here / "pets" / "labels.csv"
    other = f"{here}/old/pets/images"
    cells = [f"{other}/1.png", "/home/ana/pets/images/1.png", f"{other}/2.png"]
    for cell, many in zip(cells, (0, 1, 1), strict=True):
        pd.DataFrame({"path": [cell], "label": ["a"]}).to_csv(table, index=False)
        found = linking.table_rows(inventory(here / "pets"), table, "path", "path").claimed
        assert sum(one is not None for one in found) == many


def test_a_test_image_that_is_gone_is_not_looked_for_among_the_others(tmp_path: Path) -> None:
    """Whatever the folder between is called."""
    for n in range(4):
        _png(tmp_path / "train" / f"{n}.png")
    table = tmp_path / "labels.csv"
    cells = ["test/training samples/1.png", "data/test/1.png", "train/samples/1.png"]
    pd.DataFrame({"path": cells, "label": ["a", "b", "a"]}).to_csv(table, index=False)
    found = linking.table_rows(inventory(tmp_path), table, "path", "path").claimed
    assert [one is not None for one in found] == [False, False, True]


@pytest.mark.parametrize(
    ("between", "ending", "how"),
    [
        (";", "csv", "utf-8"),
        ("\t", "csv", "utf-8"),
        ("\t", "tsv", "utf-8"),
        (",", "csv", "latin-1"),
    ],
)
def test_a_label_table_is_read_as_a_run_on_a_table_reads_it(
    tmp_path: Path, between: str, ending: str, how: str
) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    rows = [("file", "label"), *((f"{n}.png", ("café", "thé")[n % 2]) for n in range(4))]
    text = "\n".join(between.join(row) for row in rows)
    (tmp_path / f"labels.{ending}").write_bytes(text.encode(how))
    inv = inventory(tmp_path)
    assert {*apply(plan(inv), inv).train["label"]} == {"café", "thé"}


@pytest.mark.parametrize(
    ("held", "why"),
    [
        (
            "a,b\n1,2\n1,2,3\n",
            "cannot be read as a table: line 3 has 3 cells, and there are 2 columns",
        ),
        ("", "is empty"),
    ],
)
def test_a_table_that_cannot_be_read_is_named(tmp_path: Path, held: str, why: str) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    (tmp_path / "notes.csv").write_text(held)
    with pytest.raises(LinkError, match=f"^notes\\.csv {why}$"):
        plan(inventory(tmp_path))


def test_a_table_without_a_column_called_like_a_label_asks_for_the_column(tmp_path: Path) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    table = tmp_path / "attr.csv"
    pd.DataFrame({"id": range(4), "smiling": [0, 1, 0, 1], "hat": [1, 1, 1, 2]}).to_csv(
        table, index=False
    )
    said = (
        r"no column is called like a label\. Name the one that holds it with --target; columns are"
    )
    with pytest.raises(LinkError, match=rf"^attr\.csv: {said} \['id', 'smiling', 'hat'\]$"):
        plan(inventory(tmp_path), labels=table)
    assert plan(inventory(tmp_path), labels=table, target="smiling").coverage == 1.0
    # With the target named it is the other column that is wrong.
    with pytest.raises(LinkError, match="no column resolves at least 90% of its rows"):
        plan(inventory(tmp_path), labels=table, key="hat", target="smiling")


@pytest.mark.parametrize(
    "columns",
    [
        {"healthy": [1, 0, 1, 0], "rust": [0, 1, 0, 1]},  # a column for each class
        {"smiling": [0, 1, 0, 1]},
    ],
)
def test_a_table_whose_label_is_seen_is_told_what_is_wrong_with_its_names(
    tmp_path: Path, columns: dict[str, list[int]]
) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    table = tmp_path / "attr.csv"
    pd.DataFrame({"id": [f"gone{n}" for n in range(4)], **columns}).to_csv(table, index=False)
    with pytest.raises(LinkError, match="no column resolves at least 90% of its rows"):
        plan(inventory(tmp_path), labels=table)


def test_a_split_that_the_table_does_not_reach_is_refused_with_its_name(tmp_path: Path) -> None:
    for side in ("train", "test"):
        for n in range(4):
            _png(tmp_path / side / f"{side}{n}.png")
    table = pd.DataFrame({"file": [f"train{n}.png" for n in range(4)], "label": ["a", "b"] * 2})
    table.to_csv(tmp_path / "sizes.csv", index=False)
    inv = inventory(tmp_path)
    with pytest.raises(LinkError, match=r"nothing in sizes\.csv reaches 'test'$"):
        apply(plan(inv), inv)


def test_the_split_of_a_dataset_is_not_called_yours(tmp_path: Path) -> None:
    class_tree(tmp_path / "train", per_class=4)
    class_tree(tmp_path / "test", per_class=2, seed=50)
    inv = inventory(tmp_path)
    frames = apply(plan(inv), inv)
    assert "split: yours, from the folders, 12 train / 6 holdout" in render(plan(inv), inv, frames)
    its = render(plan(inv), inv, frames, own=False)
    assert "split: its own, from the folders, 12 train / 6 holdout" in its


def test_a_text_that_is_another_one_in_each_row_is_no_label(tmp_path: Path) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    table = tmp_path / "sums.csv"
    pd.DataFrame({"file": range(4), "md5": ["a1", "b2", "c3", "d4"]}).to_csv(table, index=False)
    with pytest.raises(LinkError, match="no rule links them"):
        plan(inventory(tmp_path))
    # Of two rows nobody can say so.
    pd.DataFrame({"file": range(2), "pet": ["cat", "dog"]}).to_csv(table, index=False)
    assert plan(inventory(tmp_path)).target_column == "pet"
    # A number can be one all the same: it is learned as a number.
    pd.DataFrame({"file": range(4), "weight": [1.5, 2.5, 3.5, 4.5]}).to_csv(table, index=False)
    assert plan(inventory(tmp_path)).task == "regression"


def test_images_with_another_ending_than_the_table_says_are_found(tmp_path: Path) -> None:
    for n in range(8):
        _png(tmp_path / f"a{n}.png")
    table = tmp_path / "labels.csv"
    rows = pd.DataFrame({"image": [f"A{n}.JPG" for n in range(8)], "label": list("ab") * 4})
    rows.to_csv(table, index=False)
    found = plan(inventory(tmp_path))
    assert (found.key_column, found.key_to_file, found.coverage) == ("image", "stem", 1.0)
    # Where two images are called so nobody knows which one is meant.
    for n in range(8):
        (tmp_path / f"a{n}.bmp").write_bytes(b"x")
    with pytest.raises(LinkError, match="looks like the label table"):
        plan(inventory(tmp_path))


def test_the_numbers_of_the_rows_name_no_image_where_another_column_does(tmp_path: Path) -> None:
    """pandas writes them without a name, and the images are called by numbers too."""
    for n in range(8):
        _png(tmp_path / f"{n}.png")
    table = tmp_path / "labels.csv"
    names = [f"{n}.png" for n in range(7, -1, -1)]
    # They come in any order where the rows do.
    for column, order in product(("image", "shot"), (range(8), [5, 2, 7, 0, 1, 6, 3, 4])):
        pd.DataFrame({column: names, "label": list("ab") * 4}).set_axis(order).to_csv(table)
        found = plan(inventory(tmp_path))
        assert (found.key_column, found.coverage) == (column, 1.0)
        # Also where no rule can join the other one: here two rows name each image.
        twice = pd.DataFrame({column: [f"{n // 2}.png" for n in range(8)], "label": list("ab") * 4})
        twice.set_axis(order).to_csv(table)
        with pytest.raises(LinkError, match="'Unnamed: 0' finds them by chance; pass --key to say"):
            plan(inventory(tmp_path))
    # A column called name or id can hold something else, and then the numbers are all there is.
    pd.DataFrame({"name": ["3", *["Ana"] * 7], "label": list("ab") * 4}).to_csv(table)
    assert plan(inventory(tmp_path)).key_column == "Unnamed: 0"
    pd.DataFrame({"id": [0, 1] * 4}).to_csv(table)
    assert plan(inventory(tmp_path), labels=table, target="id").key_column == "Unnamed: 0"
    # And the column without a name can be the one with the images, beside one that counts.
    rows = pd.DataFrame({"id": range(8), "label": list("aabbabab")})
    for shuffled in (names[3:] + names[:3], [5, 2, 7, 0, 1, 6, 3, 4]):
        rows.set_axis(shuffled).to_csv(table)
        with pytest.raises(LinkError, match="both name the images but point at different files"):
            plan(inventory(tmp_path))


@pytest.mark.parametrize(
    ("column", "cells", "key"),
    [
        # Numbers without the zeros of the names, and in another order than the rows.
        ("image", [5, 2, 7, 0, 1, 6, 3, 4], "image"),
        ("File Path", [5, 2, 7, 0, 1, 6, 3, 4], "File Path"),
        ("id", [5, 2, 7, 0, 1, 6, 3, 4], "id"),
        # Two rows for each image, and files of which three in four did not come.
        ("id", [0, 0, 1, 1, 2, 2, 3, 3], ""),
        ("shot", ["005.png", "002.png", *(f"x{n}.png" for n in range(6))], ""),
        ("image_id", [0, 1, *range(20, 26)], ""),
        # Nothing here names an image.
        ("shot", [f"x{n}.png" for n in range(8)], "Unnamed: 0"),
    ],
)
def test_which_column_names_the_images_beside_the_numbers_of_the_rows(
    tmp_path: Path, column: str, cells: list[int | str], key: str
) -> None:
    for n in range(8):
        _png(tmp_path / f"00{n}.png")
    table = tmp_path / "labels.csv"
    pd.DataFrame({column: cells, "label": list("ab") * 4}).to_csv(table)
    # No other table takes its place where nobody can tell.
    pd.DataFrame({"image": [f"00{n}.png" for n in range(8)], "width": range(8)}).to_csv(
        tmp_path / "sizes.csv", index=False
    )
    if key:
        found = plan(inventory(tmp_path))
        assert (found.key_column, found.target_column) == (key, "label")
    else:
        with pytest.raises(LinkError, match="finds them by chance"):
            plan(inventory(tmp_path))
    # The user can know better.
    assert plan(inventory(tmp_path), labels=table, key="Unnamed: 0").coverage == 1.0


def test_the_numbers_of_the_rows_can_be_the_names_of_the_images(tmp_path: Path) -> None:
    """They say the same as the column with the names, where two rows are on no image."""
    for n in range(20):
        _png(tmp_path / f"{n}.png")
    names = [f"{n}.png" if n < 18 else f"x{n}.png" for n in range(20)]
    table = pd.DataFrame({"image": names, "label": ["a", "b"] * 10})
    table.iloc[[*range(18), 18, 19, 18]].reset_index(drop=True).to_csv(tmp_path / "labels.csv")
    found = plan(inventory(tmp_path))
    assert (found.key_column, found.coverage) == ("Unnamed: 0", 20 / 21)


@pytest.mark.parametrize("column", ["lesion", "id"])
def test_a_column_that_counts_something_else_names_no_image(tmp_path: Path, column: str) -> None:
    """Two rows for some images, and a number for each lesion."""
    for n in range(20):
        _png(tmp_path / f"{n}.png")
    rows = {
        "image": [f"{n // 2}.png" for n in range(18)],
        column: range(1, 19),
        "label": ["a", "b"] * 9,
    }
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv")
    with pytest.raises(LinkError, match="finds them by chance"):
        plan(inventory(tmp_path))
    # Alone beside the numbers of the rows it is believed only where it is called like a name.
    del rows["image"]
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv")
    if column == "id":
        assert plan(inventory(tmp_path)).key_column == "id"
    else:
        with pytest.raises(LinkError, match="both name the images but point at different files"):
            plan(inventory(tmp_path))


def test_images_beside_a_folder_that_rows_name_keep_their_rows(tmp_path: Path) -> None:
    """No path of another computer can name the folder at the top."""
    names = [*(f"a{n}.png" for n in range(6)), *(f"night/b{n}.png" for n in range(4))]
    for name in names:
        _png(tmp_path / name)
    table = tmp_path / "labels.csv"
    cells = [f"C:/Users/ann/pics/{name}" for name in names]
    pd.DataFrame({"path": cells, "label": list("ab") * 5}).to_csv(table, index=False)
    assert plan(inventory(tmp_path)).coverage == 1.0


@pytest.mark.parametrize(
    ("folder", "named"),
    [("images", "images"), ("TrainingSet", "train"), ("Images", "my/images/first")],
)
def test_a_row_of_another_folder_names_no_image_of_its_number(
    tmp_path: Path, folder: str, named: str
) -> None:
    """Some rows name the folder that the images lie in, so the others are about other images."""
    for n in range(8):
        _png(tmp_path / folder / f"{n}.png")
    table = tmp_path / folder / "labels.csv"
    cells = [f"{named if n < 5 else 'old'}/{n}.png" for n in range(8)]
    pd.DataFrame({"path": cells, "label": list("ab") * 4}).to_csv(table, index=False)
    found = linking.table_rows(inventory(tmp_path), table, "path", "path").claimed
    assert [one is not None for one in found] == [True] * 5 + [False] * 3
    # Also where the table lies beside that folder, or in it.
    cells = [f"{'images' if n < 5 else 'old'}/{n}.png" for n in range(8)]
    for at in ("", "images"):
        assert linking.found_by_path(cells, [f"images/{n}.png" for n in range(8)], at) == 5


def test_a_folder_of_one_side_can_have_another_name_in_the_table(tmp_path: Path) -> None:
    for side in ("train", "ValidationSet"):
        for n in range(4):
            _png(tmp_path / side / f"{side}{n}.png")
    table = tmp_path / "labels.csv"
    cells = [f"old/{'TrainingSet' if n < 4 else 'ValidationSet'}/" for n in range(8)]
    names = [f"{side}{n}.png" for side in ("train", "ValidationSet") for n in range(4)]
    rows = {"path": [a + b for a, b in zip(cells, names, strict=True)], "label": list("ab") * 4}
    pd.DataFrame(rows).to_csv(table, index=False)
    found = linking.table_rows(inventory(tmp_path), table, "path", "path").claimed
    assert all(one is not None for one in found)


def test_a_path_that_two_rows_shorten_to_one_image_counts_for_neither() -> None:
    assert linking.found_by_path(["north/1.png", "x/2.png"], ["1.png", "2.png"]) == 2
    assert linking.found_by_path(["north/1.png", "south/1.png"], ["1.png", "2.png"]) == 0


def test_beside_an_x_a_y_is_a_place_and_no_label(tmp_path: Path) -> None:
    for n in range(4):
        _png(tmp_path / f"{n}.png")
    table = tmp_path / "boxes.csv"
    pd.DataFrame({"file": range(4), "x": [70] * 4, "y": [80] * 4, "w": [90] * 4}).to_csv(
        table, index=False
    )
    with pytest.raises(LinkError, match="no rule links them"):
        plan(inventory(tmp_path))
    # Where x names the photos, y is the label.
    pd.DataFrame({"x": range(4), "y": list("abab"), "w": [9] * 4}).to_csv(table, index=False)
    assert plan(inventory(tmp_path)).target_column == "y"


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("in/KDDTest.csv", ["kdd", "test"]),
        ("traindata.tsv", ["train"]),
        ("test_data", ["test", "data"]),
        ("1. Train", ["train"]),
    ],
)
def test_the_words_of_a_name_come_without_its_ending(name: str, words: list[str]) -> None:
    assert linking.words_of(name) == words


def test_the_side_of_a_split_is_never_taken_for_the_label(tmp_path: Path) -> None:
    for n in range(8):
        (tmp_path / f"{n}.png").write_bytes(b"x")
    rows = "".join(f"{n}.png,{n % 3}\n" for n in range(8))
    for column in ("partition", "Partition"):
        (tmp_path / "parts.csv").write_text(f"image,{column}\n{rows}")
        with pytest.raises(LinkError, match="no rule links them"):
            plan(inventory(tmp_path))


# ─── only the folder given ────────────────────────────────────────────────


@pytest.mark.parametrize("where", ["file", "class_folder", "readme", "wrapper", "docs"])
def test_a_folder_with_a_link_leading_out_is_refused(tmp_path: Path, where: str) -> None:
    outside = class_tree(tmp_path / "elsewhere")
    root = tmp_path / "pets"
    if where == "wrapper":
        root.mkdir()
        (root / "data").symlink_to(outside)
    else:
        class_tree(root)
        link, to = {
            "file": (root / "cat" / "x.png", outside / "dog" / "dog_0.png"),
            "class_folder": (root / "fox", outside / "dog"),
            "readme": (root / "README.md", outside / "dog" / "dog_0.png"),
            "docs": (root / "meta" / "docs", outside),
        }[where]
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(to)
    with pytest.raises(LinkError, match=r"1 link.* lead outside the folder you gave"):
        inventory(root)


@pytest.mark.parametrize("kind", ["self", "mutual", "root"])
def test_links_that_go_round_in_a_loop_are_refused(tmp_path: Path, kind: str) -> None:
    root = class_tree(tmp_path / "pets")
    if kind == "self":
        (root / "cat" / "again").symlink_to(root / "cat")
    elif kind == "mutual":
        (root / "cat" / "also").symlink_to("../dog")
        (root / "dog" / "also").symlink_to("../cat")
    else:
        (root / "emu" / "top").symlink_to(root)
    with pytest.raises(LinkError, match="links go round in a loop"):
        inventory(root)


@pytest.mark.parametrize("kind", ["loops_on_itself", "dangling_inside", "dangling_out"])
def test_a_link_that_leads_nowhere_is_named_with_no_copy_command(tmp_path: Path, kind: str) -> None:
    outside = class_tree(tmp_path / "elsewhere")
    root = class_tree(tmp_path / "pets")
    link = root / "cat" / "x.png"
    link.symlink_to(
        {
            "loops_on_itself": link,
            "dangling_inside": root / "cat" / "gone.png",
            "dangling_out": outside / "nowhere.png",
        }[kind]
    )
    with pytest.raises(LinkError, match=r"cat/x\.png is a link that leads nowhere") as no:
        inventory(root)
    assert no.value.command is None
    assert "cp " not in str(no.value)


def test_links_that_stay_inside_are_kept(tmp_path: Path) -> None:
    root = class_tree(tmp_path / "pets")
    (root / "cat" / "same.png").symlink_to(root / "dog" / "dog_0.png")
    assert len(inventory(root).images) == 13
    versions = tmp_path / "versions"
    class_tree(versions / "v2")
    (versions / "latest").symlink_to("v2")
    linking.confine(versions)


def test_the_copy_advice_pastes_for_a_folder_with_a_space(tmp_path: Path) -> None:
    outside = class_tree(tmp_path / "elsewhere")
    root = class_tree(tmp_path / "My Drive" / "pets")
    (root / "fox").symlink_to(outside / "dog")
    with pytest.raises(LinkError) as no:
        inventory(root)
    command = no.value.command
    assert command is not None
    assert str(no.value).endswith(f"and pass the copy: {command}")
    copy = f"{root.resolve()}-copy"
    assert shlex.split(command)[-2:] == [str(root.resolve()), copy]
    subprocess.run(command, shell=True, check=True)
    assert len(inventory(copy).images) == 16


@pytest.mark.parametrize(
    ("platform", "flags"), [("darwin", "-RLc"), ("linux", "-RL --reflink=auto")]
)
def test_the_copy_command_clones_where_the_platform_can(
    monkeypatch: pytest.MonkeyPatch, platform: str, flags: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    assert copy_command("/data/My Drive/pets") == (
        f"cp {flags} '/data/My Drive/pets' '/data/My Drive/pets-copy'"
    )


def test_a_hugging_face_snapshot_gets_its_own_advice(tmp_path: Path) -> None:
    repo = tmp_path / "hub" / "datasets--someone--flowers"
    snapshot = repo / "snapshots" / "abc123"
    for k, name in enumerate(("daisy", "rose")):
        for i in range(3):
            blob = repo / "blobs" / f"{k}{i:039d}"
            _png(blob.with_suffix(".png"), i, klass=k)
            blob.with_suffix(".png").rename(blob)
            link = snapshot / "train" / name / f"{i}.png"
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(blob, link.parent))
    with pytest.raises(LinkError, match=r"Hugging Face cache snapshot.*snapshot_download.*cp -RL"):
        inventory(snapshot)


def test_a_table_key_leading_out_names_no_image_and_a_nested_one_still_links(
    tmp_path: Path,
) -> None:
    root = tmp_path / "flat"
    for i in range(4):
        _png(root / "images" / f"{i}.png", i)
    _png(root / "outside" / "secret.png", 9)
    _png(tmp_path / "elsewhere" / "images" / "0.png", 9)
    (root / "meta").mkdir()
    keys = [
        "../images/0.png",
        str((root / "images" / "1.png").resolve()),
        "../../outside/secret.png",
        "../outside/secret.png",
        "/images/2.png",
        "\\images\\3.png",
        str(tmp_path / "elsewhere" / "images" / "0.png"),
    ]
    pd.DataFrame({"image": keys, "label": list("abababa")}).to_csv(
        root / "meta" / "labels.csv", index=False
    )
    inv = inventory(root)
    rows = linking.table_rows(inv, inv.tables[0], "image", "path", target_column="label")
    named = [None if p is None else p.relative_to(inv.root).as_posix() for p in rows.claimed]
    assert named == [
        "images/0.png",
        "images/1.png",
        None,
        "outside/secret.png",
        "images/2.png",
        "images/3.png",
        None,
    ]


def test_a_table_key_written_from_the_root_with_a_slash_links(tmp_path: Path) -> None:
    root = tmp_path / "scans"
    rows = []
    for s in range(3):
        for i in range(10):
            _png(root / f"shard{s}" / f"{i}.png", i * 3 + s, klass=s)
            rows.append({"image": f"/shard{s}/{i}.png", "label": "ab"[(i + s) % 2]})
    pd.DataFrame(rows).to_csv(root / "labels.csv", index=False)
    inv = inventory(root)
    table_rows = linking.table_rows(inv, inv.tables[0], "image", "path", target_column="label")
    assert sum(p is not None for p in table_rows.resolved) == 30
    p = plan(inv)
    assert (p.shape, p.key_to_file, p.coverage) == ("csv_of_paths", "path", 1.0)


def test_absolute_table_keys_spelled_through_a_link_to_the_folder_still_link(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    for i in range(10):
        _png(real / "imgs" / f"{i}.png", i, klass=i % 2)
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    spellings = [tmp_path / "alias"]
    if str(tmp_path).startswith("/private/"):
        spellings.append(Path(str(tmp_path).removeprefix("/private")) / "real")
    for spelled in spellings:
        keys = [str(spelled / "imgs" / f"{i}.png") for i in range(10)]
        pd.DataFrame({"image": keys, "label": ["a", "b"] * 5}).to_csv(
            real / "labels.csv", index=False
        )
        inv = inventory(tmp_path / "alias")
        rows = linking.table_rows(inv, inv.tables[0], "image", "path", target_column="label")
        assert sum(p is not None for p in rows.resolved) == 10, spelled
