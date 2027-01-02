"""Photos as people upload them, laid out so that the folder rules can prove their labels. Each
layout in here is one of a popular dataset or a competition on Kaggle."""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest

from iterate.adapters.data import kaggle, laid_out, linking
from iterate.adapters.data.laid_out import LaidOut, lay_out
from iterate.adapters.data.unpacked import NoTable

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit


def put(tmp_path: Path, *names: str, **tables: str) -> Path:
    """A dataset called pets, with the times that a download gives. Each photo holds its own name,
    and ``tables`` are written as said, with __ for a / in the name."""
    home = tmp_path / "v1" / "pets"
    home.mkdir(parents=True)
    for name in names:
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(name.rpartition("/")[2])
    for name, rows in tables.items():
        to = home / f"{name.replace('__', '/')}.csv"
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(rows)
    for one in home.rglob("*.*"):
        os.utime(one, ns=(0, 0))
    return home


def held(laid: LaidOut) -> set[str]:
    return {one.relative_to(laid.folder).as_posix() for one in laid.folder.rglob("*.*")}


def labels(laid: LaidOut) -> dict[str, int]:
    """What the rules make of the folder: each label with how many photos of both sides have it."""
    inv = linking.inventory(laid.folder)
    frames = linking.apply(linking.plan(inv), inv)
    counts = frames.train["label"].astype(str).value_counts().to_dict()
    if frames.holdout is not None:
        for name, many in frames.holdout["label"].astype(str).value_counts().items():
            counts[f"{name} held back"] = many
    return counts


CATS = [f"cat/{n}.jpg" for n in range(3)]
DOGS = [f"dog/{n}.jpg" for n in range(3, 6)]
PETS = [*CATS, *DOGS]


def under(folder: str, names: list[str] = PETS) -> list[str]:
    return [f"{folder}/{name}" for name in names]


def test_the_table_of_the_user_is_no_form_for_answers(tmp_path: Path) -> None:
    photos = [f"images/{n}.jpg" for n in range(6)]
    home = put(tmp_path, *photos, sample_submission=_rows(photos, "{name}"))
    laid = lay_out(home, labels=home / "sample_submission.csv", key="image", target="label")
    assert (laid.told, laid.labels) == ("6 photos", laid.folder / "sample_submission.csv")


def test_test_photos_without_labels_are_put_aside(tmp_path: Path) -> None:
    form = "file,species\n9.jpg,cat\n"
    home = put(tmp_path, *under("train"), "test/8.jpg", "test/9.jpg", sample_submission=form)
    laid = lay_out(home)
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == (
        "6 photos. Left out: test (2 photos, without labels); sample_submission.csv (a form "
        "for answers)"
    )
    # The dataset stays as it came: the test photos are for the submission.
    assert (home / "test/9.jpg").exists()
    assert laid.folder == home.parent / "photos.1/pets"


def test_a_table_beside_the_train_folder_gives_the_labels(tmp_path: Path) -> None:
    rows = "id,breed\n" + "".join(f"a{n},{'pug' if n % 2 else 'collie'}\n" for n in range(6))
    photos = [f"train/a{n}.jpg" for n in range(6)]
    home = put(tmp_path, *photos, "test/b1.jpg", labels=rows, sample_submission="id,pug\nb1,0\n")
    assert labels(lay_out(home)) == {"collie": 3, "pug": 3}


@pytest.mark.parametrize(
    ("names", "left"),
    [
        ([*under("training_set/training_set"), *under("test_set/test_set")], ""),
        ([*under("a. Training Set"), *under("b. Testing Set")], ""),
        ([*under("1.Train"), *under("2.Test")], ""),
        ([*under("pets/train"), *under("pets/valid")], ""),
        (
            [*under("seg_train/seg_train"), *under("seg_test/seg_test"), "seg_pred/seg_pred/1.jpg"],
            "seg_pred (1 photo, neither train nor test)",
        ),
        (
            [*under("train"), *under("test"), *under("val")],
            "val (6 photos, one test folder is enough)",
        ),
        (
            [*under("train"), *under("test"), *under("holdout")],
            "holdout (6 photos, one test folder is enough)",
        ),
        (
            [*under("train"), *under("val"), "test/7.jpg"],
            "test (1 photo, without labels)",
        ),
        (
            [*under("train"), *under("val"), "test/cat/7.jpg", "test/wild_dog/8.jpg"],
            "test (2 photos, with classes that train does not have)",
        ),
        (
            [
                *under("train_1"),
                *under("test"),
                "train_2/cat/8.jpg",
                "train_2/dog/9.jpg",
                "x/7.jpg",
            ],
            "x (1 photo, neither train nor test); train_2 (2 photos, one train folder is enough)",
        ),
    ],
)
def test_a_train_and_a_test_folder_with_labels_are_the_split(
    tmp_path: Path, names: list[str], left: str
) -> None:
    laid = lay_out(put(tmp_path, *names))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 3, "dog held back": 3}
    assert laid.told == "12 photos" + (f". Left out: {left}" if left else "")
    assert len(held(laid)) == 12


def test_what_lies_beside_the_folder_with_both_sides_is_left_out(tmp_path: Path) -> None:
    more = ["figures/a.png", "figures/b.png"]
    laid = lay_out(put(tmp_path, *under("pets/train"), *under("pets/test"), *more))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 3, "dog held back": 3}
    assert laid.told == "12 photos. Left out: figures (2 photos, neither train nor test)"
    # And where a table has the labels of the train photos.
    photos = [f"pets/{side}/{side}{n}.jpg" for side in ("train", "test") for n in range(6)]
    laid = lay_out(put(tmp_path / "2", *photos, *more, info=_rows(photos[:6], "{name}")))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == (
        "6 photos. Left out: figures (2 photos, neither train nor test); test (6 photos, without "
        "a label in info.csv)"
    )


@pytest.mark.parametrize(
    "more",
    [
        [f"wild/{side}/{kind}/{kind}.jpg" for side in ("train", "test") for kind in ("owl", "tit")],
        ["a.jpg", "b.jpg", "c.jpg"],
    ],
    ids=["two datasets in one", "photos without a folder"],
)
def test_beside_the_folder_with_both_sides_nothing_that_can_be_one_goes(
    tmp_path: Path, more: list[str]
) -> None:
    laid = lay_out(put(tmp_path, *under("pets/train"), *under("pets/test"), *more))
    assert "neither train nor test" not in laid.told
    with pytest.raises(linking.LinkError, match=r"folders inside|no rule links them"):
        labels(laid)


def test_a_bigger_folder_beside_the_split_does_not_hide_it(tmp_path: Path) -> None:
    """The originals in class folders of their own, or many photos without labels."""
    originals = [f"originals/all/{'cd'[n % 2]}/o{n}.jpg" for n in range(30)]
    laid = lay_out(put(tmp_path, *under("pets/train"), *under("pets/test"), *originals))
    assert laid.told == "12 photos. Left out: originals (30 photos, neither train nor test)"
    # However many there are where a table names the photos of the split.
    photos = [f"pets/train/{n}.jpg" for n in range(12)]
    others = ["pets/test/12.jpg", *(f"unlabelled/u{n}.jpg" for n in range(200))]
    laid = lay_out(put(tmp_path / "2", *photos, *others, train=_rows(photos, "{name}")))
    assert labels(laid) == {"cat": 6, "dog": 6}
    assert "unlabelled (200 photos, neither train nor test)" in laid.told


@pytest.mark.parametrize("side", ["train", "test"])
def test_a_folder_with_one_side_alone_does_not_put_the_others_aside(
    tmp_path: Path, side: str
) -> None:
    photos = [*under(f"pets/{side}"), *under("pets/raw", ["owl/7.jpg", "tit/8.jpg"])]
    assert lay_out(put(tmp_path, *photos, "figures/a.png")).told == "9 photos"


def test_a_small_folder_with_both_sides_does_not_push_the_dataset_out(tmp_path: Path) -> None:
    """As a detector leaves the pictures of its runs there."""
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(9)]
    more = [f"runs/{side}/{one}/{side}{one}.jpg" for side in ("train", "val") for one in ("a", "b")]
    assert lay_out(put(tmp_path, *photos, *more)).told == "22 photos"


def test_a_test_folder_beside_the_folder_with_both_sides_is_called_one(tmp_path: Path) -> None:
    photos = [*under("pets/train"), *under("pets/test"), "test/9.jpg"]
    laid = lay_out(put(tmp_path, *photos))
    assert laid.told == "12 photos. Left out: test (1 photo, without labels)"


def test_photos_with_labels_beside_the_folder_with_both_sides_stay(tmp_path: Path) -> None:
    photos = [
        f"{top}/{n}.jpg"
        for top, a in (("pets/train", 0), ("pets/test", 6), ("more", 12))
        for n in range(a, a + 6)
    ]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos, "{name}")))
    assert sum(labels(laid).values()) == 18


def test_class_folders_beside_a_split_without_labels_are_not_left_out(tmp_path: Path) -> None:
    """Brain scans with and without a tumor, and a third folder with a split for drawing masks."""
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("no", "yes") for n in range(4)]
    more = [f"for masks/{side}/{side}{n}.jpg" for side in ("TRAIN", "VAL") for n in range(4)]
    laid = lay_out(put(tmp_path, *photos, *more))
    assert laid.told == "16 photos"
    with pytest.raises(linking.LinkError, match=r"for masks: a class folder with folders inside"):
        labels(laid)


@pytest.mark.parametrize(
    "names",
    [
        PETS,
        under("Pet_Images/Pet_Images"),
        [f"{name.partition('/')[0]}/images/{name.partition('/')[2]}" for name in PETS],
        under("pets_train/pets_train"),
    ],
)
def test_folders_that_hold_one_folder_are_stepped_through(tmp_path: Path, names: list[str]) -> None:
    laid = lay_out(put(tmp_path, *names))
    assert held(laid) == {*PETS}
    assert labels(laid) == {"cat": 3, "dog": 3}


def test_no_photo_takes_the_place_of_another(tmp_path: Path) -> None:
    names = [*under("a/train"), *under("more/b/train")]
    home = put(tmp_path, *names)
    for name in under("more/b/train"):
        (home / name).write_text("another")
    laid = lay_out(home)
    assert laid.told == "12 photos"
    assert held(laid) == {*under("a"), *under("more")}


def test_a_dataset_that_is_packed_twice_counts_once(tmp_path: Path) -> None:
    home = put(tmp_path, *under("train"), *(name.upper() for name in under("pets/train")))
    for name in under("pets/train"):
        (home / name.upper()).write_text(name.rpartition("/")[2])
    laid = lay_out(home)
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: 6 photos in it a second time"


def test_only_the_same_bytes_in_a_folder_of_the_same_name_are_a_copy(tmp_path: Path) -> None:
    home = put(tmp_path, *under("site_a"), *under("site_b"), "site_a/fox/0.jpg")
    for name in PETS:
        (home / "site_b" / name).write_text("?????"[: len(name.rpartition("/")[2])])
    for one in home.rglob("*.jpg"):
        os.utime(one, ns=(0, 0))  # as all that came by a link
    assert "a second time" not in lay_out(home).told
    # On the two sides of a split it is for the checks at the question to tell.
    home = put(tmp_path / "2", *under("train"), *under("test"))
    assert "a second time" not in lay_out(home).told


def test_masks_of_the_photos_beside_them_are_no_photos(tmp_path: Path) -> None:
    masks = ["cat/0_mask.png", "cat/0_mask_1.png", "dog/3_MASK.png"]
    laid = lay_out(put(tmp_path, *PETS, *masks, "dog/gas_mask.jpg"))
    assert labels(laid) == {"cat": 3, "dog": 4}
    assert laid.told == "7 photos. Left out: 3 masks of other photos"


@pytest.mark.parametrize(
    ("train", "test", "many"),
    [
        ("train__labels", "test__labels", 4),
        ("train__labels", "test__labels", 6),
        ("train_labels", "test_labels", 4),
        ("train_labels", "test_labels", 6),
        ("z_labels", "a_test", 4),
        ("z_labels", "a_test", 6),
        # With six of each no name tells them apart, and the rules refuse that.
        ("z_labels", "a_labels", 4),
    ],
)
def test_no_photo_gets_the_label_of_a_test_photo_with_its_number(
    tmp_path: Path, train: str, test: str, many: int
) -> None:
    names = [*(f"train/{n}.png" for n in range(6)), *(f"test/{n}.png" for n in range(many))]
    home = put(
        tmp_path,
        *names,
        **{
            train: "id,label\n" + "".join(f"{n},{'cat' if n % 2 else 'dog'}\n" for n in range(6)),
            test: "id,label\n" + "".join(f"{n},wrong\n" for n in range(many)),
        },
    )
    laid = lay_out(home)
    assert labels(laid) == {"cat": 3, "dog": 3}
    its, right = (f"{one.replace('__', '/')}.csv" for one in (test, train))
    assert laid.told == (
        f"6 photos. Left out: test ({many} photos, listed in a table of their own); "
        f"{its} ({right} has the labels)"
    )


@pytest.mark.parametrize(
    ("names", "table", "why"),
    [
        # Its sizes are no labels.
        (
            ["train/a.jpg", "train/b.jpg", "test/c.jpg"],
            "file,w,h\na,1,2\nb,1,2\n",
            "without labels",
        ),
        ([*under("train"), "test/c.jpg"], "file,label\nc,cat\n", "listed in a table of their own"),
        # The rules see no label in it, but there can be one.
        (
            [*under("train"), "test/c.jpg"],
            "file,w,ClassNo\nc,9,4\n",
            "listed in a table of their own",
        ),
        ([*under("train"), "test/c.jpg"], "file,label\nc,cat\nd,cat\n", "without labels"),
        (
            [*(f"train/a{n}.jpg" for n in range(20)), *(f"test/c{n}.jpg" for n in range(9))],
            "file,label\n" + "".join(f"a{n},{'cd'[n % 2]}\n" for n in range(20)) + "c1,c\nc2,d\n",
            "only 2 with a label",
        ),
        (
            [*PETS, "test/cat/7.jpg", "test/dog/8.jpg"],
            "a,b\nx,y\n",
            "it lies beside the folders that are the classes",
        ),
    ],
)
def test_why_a_test_folder_is_left_out_is_true(
    tmp_path: Path, names: list[str], table: str, why: str
) -> None:
    many = sum(name.startswith("test/") for name in names)
    told = lay_out(put(tmp_path, *names, info=table)).told
    assert f"test ({many} photo{'s' * (many > 1)}, {why})" in told


@pytest.mark.parametrize(
    "tops", [("training_real", "training_fake"), ("bus", "car", "train")], ids=["both", "one"]
)
def test_a_folder_that_says_train_can_be_a_class(tmp_path: Path, tops: tuple[str, ...]) -> None:
    laid = lay_out(put(tmp_path, *(f"{top}/{n}.jpg" for top in tops for n in range(3))))
    assert labels(laid) == dict.fromkeys(tops, 3)
    assert "Left out" not in laid.told


def test_a_table_for_each_side_leaves_the_train_side(tmp_path: Path) -> None:
    train = "id_code,diagnosis\n" + "".join(f"a{n},{n % 2}\n" for n in range(6))
    test = "id_code,diagnosis\n" + "".join(f"b{n},{n % 2}\n" for n in range(4))
    photos = [
        *(f"train_images/a{n}.png" for n in range(6)),
        *(f"test_images/b{n}.png" for n in range(4)),
    ]
    laid = lay_out(put(tmp_path, *photos, train=train, test=test))
    assert labels(laid) == {"0": 3, "1": 3}
    assert laid.told.endswith(
        "Left out: test_images (4 photos, listed in a table of their own); test.csv (train.csv has "
        "the labels)"
    )


def test_two_folders_with_the_same_names_are_no_labels_for_both(tmp_path: Path) -> None:
    rows = "filename,label\n" + "".join(f"Image_{n}.jpg,{n % 2}\n" for n in range(6))
    photos = [
        *(f"train/Image_{n}.jpg" for n in range(6)),
        *(f"test/Image_{n}.jpg" for n in range(3)),
    ]
    laid = lay_out(put(tmp_path, *photos, Training_set=rows, Testing_set="filename\nImage_0.jpg\n"))
    assert labels(laid) == {"0": 3, "1": 3}
    assert "test (3 photos, without a label in Training_set.csv)" in laid.told


@pytest.mark.parametrize(
    ("photo", "named"),
    [
        ("a{}.jpg", "a{}"),
        ("a{}.jpg", "a{}.jpg"),
        ("000{}.jpg", "{}"),
        ("A{}.JPG", "a{}"),
        ("a.{}.jpg", "a.{}"),
    ],
)
def test_a_table_that_names_both_sides_keeps_both(tmp_path: Path, photo: str, named: str) -> None:
    rows = "id,label\n" + "".join(f"{named.format(n)},{n % 2}\n" for n in range(10))
    photos = [f"{'train' if n < 6 else 'test'}/{photo.format(n)}" for n in range(10)]
    laid = lay_out(put(tmp_path, *photos, all_labels=rows))
    assert labels(laid) == {"0": 3, "1": 3, "0 held back": 2, "1 held back": 2}


def test_a_table_for_both_sides_goes_before_one_with_a_train_photo_more(tmp_path: Path) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(50)), "test/b.jpg"]
    train, both = _rows(photos[:50], "{name}"), _rows([*photos[:49], photos[50]], "{name}")
    laid = lay_out(put(tmp_path, *photos, a_labels=train, labels=both))
    assert laid.told == "51 photos. Left out: a_labels.csv (labels.csv has the labels)"


def test_rows_with_the_whole_path_keep_a_split_that_lies_in_a_folder(tmp_path: Path) -> None:
    photos = [f"pets/{one}" for one in _sides()]
    laid = lay_out(put(tmp_path, *photos, labels=_rows(photos)))
    assert laid.told == "10 photos. Left out: val (4 photos, one test folder is enough)"
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}


def test_beside_the_folders_that_are_the_labels_a_test_folder_goes(tmp_path: Path) -> None:
    laid = lay_out(put(tmp_path, *PETS, "test/7.jpg"))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: test (1 photo, without labels)"


def test_a_test_folder_that_is_all_there_is_stays(tmp_path: Path) -> None:
    assert labels(lay_out(put(tmp_path, *under("test")))) == {"cat": 3, "dog": 3}
    assert lay_out(put(tmp_path / "2", *under("test"), *under("val"))).told == "12 photos"


@pytest.mark.parametrize("sorted_", [True, False], ids=["by folders", "by a table"])
def test_beside_a_train_folder_with_labels_another_folder_goes(
    tmp_path: Path, sorted_: bool
) -> None:
    photos = under("train") if sorted_ else [f"train/{n}.jpg" for n in range(6)]
    rows = "id,label\n" + "".join(f"{n},{'cat' if n < 3 else 'dog'}\n" for n in range(6))
    laid = lay_out(put(tmp_path, *photos, "more/x.jpg", **({} if sorted_ else {"rows": rows})))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: more (1 photo, neither train nor test)"


def test_a_table_that_cannot_be_read_is_left_out(tmp_path: Path) -> None:
    sizes = "file,w,h\n" + "".join(f"{n}.jpg,9,9\n" for n in range(6))
    home = put(tmp_path, *PETS, none="", blank="\n\n", ragged="a,b\n1,2\n1,2,3\n", sizes=sizes)
    (home / "sheet.csv").write_bytes(b"PK\x03\x04 an Excel file")
    laid = lay_out(home)
    assert held(laid) == {*PETS, "sizes.csv"}
    ragged = "it cannot be read as a table: line 3 has 3 cells, and there are 2 columns"
    assert laid.told == (
        f"6 photos. Left out: blank.csv (it is empty); none.csv (it is empty); ragged.csv ({ragged}); "
        "sheet.csv (it is an Excel file, and iterate reads CSV files)"
    )


def test_a_table_called_like_the_test_side_goes_with_it_whatever_it_names(tmp_path: Path) -> None:
    """Its numbers can be those of train photos, with the photos of its own called otherwise."""
    photos = [*(f"train/{n}.png" for n in range(6)), "test/t0.png", "test/t1.png"]
    tables = {
        "train": "id,label\n" + "".join(f"{n},{'cat' if n % 2 else 'dog'}\n" for n in range(6)),
        "test": "id,label\n" + "".join(f"{n},wrong\n" for n in range(4)),
    }
    assert labels(lay_out(put(tmp_path, *photos, **tables))) == {"cat": 3, "dog": 3}
    # Where there is no such folder it can be the table of all there is.
    photos = [f"images/{n}.png" for n in range(6)]
    laid = lay_out(put(tmp_path / "2", *photos, test=tables["train"]))
    assert labels(laid) == {"cat": 3, "dog": 3}


def test_a_table_of_the_test_side_goes_though_no_rule_sees_a_label_in_it(tmp_path: Path) -> None:
    """Else the Linker is shown two tables, and only one of them has the label."""
    photos = [*(f"train/a{n}.jpg" for n in range(6)), *(f"test/b{n}.jpg" for n in range(4))]
    score = "image,eyes,face,score\n" + "".join(f"a{n}.jpg,{n},1,{n * 7}\n" for n in range(6))
    laid = lay_out(put(tmp_path, *photos, train=score, test=_others("eyes,face", photos[6:])))
    assert laid.told == (
        "6 photos. Left out: test (4 photos, listed in a table of their own); test.csv (about "
        "photos that are left out)"
    )


@pytest.mark.parametrize("name", ["all", "whole"])
@pytest.mark.parametrize(
    ("train", "test", "named"), [("a", "b", "{name}"), ("", "", "{path}")], ids=["own", "the same"]
)
def test_a_table_for_both_sides_takes_the_place_of_one_for_each(
    tmp_path: Path, name: str, train: str, test: str, named: str
) -> None:
    """Also where both sides count from 0, so that only the paths tell two photos apart."""
    photos = [f"train/{train}{n}.jpg" for n in range(6)]
    photos += [f"test/{test}{n}.jpg" for n in range(3, 7)]
    tables = {
        name: _rows(photos, named),
        "first": _rows(photos[:6], named),
        "train_labels": _rows(photos[:6], named),
        "second": _rows(photos[6:], named),
    }
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    why = f"{name}.csv has the labels"
    left = "; ".join(f"{one}.csv ({why})" for one in ("first", "second", "train_labels"))
    assert laid.told == f"10 photos. Left out: {left}"


def test_what_is_said_of_a_table_on_the_test_photos_is_true(tmp_path: Path) -> None:
    photos = [
        f"{side}/{kind}/{side}{kind}.jpg" for side in ("train", "test") for kind in ("a", "b")
    ]
    sizes = {f"sizes_{side}": _others("w,h", [x for x in photos if side in x]) for side in _SIDES}
    laid = lay_out(put(tmp_path, *photos, sizes_test=sizes["sizes_test"]))
    assert laid.told == "4 photos. Left out: sizes_test.csv (about the test photos)"
    # Both sides count from 0, and both tables are about the train photos.
    photos = [
        f"{side}/{n}.jpg" for side, many in (("train", 30), ("test", 26)) for n in range(many)
    ]
    tables = {"train": _rows(photos[:30], "{name}"), "sizes": _others("width", photos[:30])}
    laid = lay_out(put(tmp_path / "2", *photos, **tables))
    assert "test (26 photos, without a label in train.csv)" in laid.told


def test_a_folder_called_like_a_side_says_nothing_of_a_table_that_says_its_own(
    tmp_path: Path,
) -> None:
    photos = [f"Test Project/{side}/{n}.jpg" for side in ("train", "test") for n in range(6)]
    rows = _rows(photos[:6], "{name}")
    laid = lay_out(put(tmp_path, *photos, **{"Test Project/train_labels": rows}))
    assert labels(laid) == {"cat": 3, "dog": 3}


def test_the_name_of_a_dataset_in_the_paths_of_a_notebook_says_no_side(tmp_path: Path) -> None:
    photos = _sides(val=0)
    rows = _rows([f"/kaggle/input/pets-test/{one}" for one in photos])
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}


def test_a_table_about_photos_that_are_left_out_goes_with_them(tmp_path: Path) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(6)), *(f"test/b{n}.jpg" for n in range(4))]
    laid = lay_out(put(tmp_path, *photos, more=_rows(photos[6:], "{name}")))
    assert laid.told == (
        "6 photos. Left out: test (4 photos, listed in a table of their own); more.csv (about "
        "photos that are left out)"
    )


def test_a_table_that_names_both_sides_keeps_both_whatever_its_columns_are_called(
    tmp_path: Path,
) -> None:
    """Which of them is the label is then for the user to say, or for the Linker."""
    photos = [*(f"train/a{n}.jpg" for n in range(6)), *(f"test/b{n}.jpg" for n in range(4))]
    rows = "image,kind,weight\n" + "".join(
        f"{one.split('/')[1]},{n % 2},{n}\n" for n, one in enumerate(photos)
    )
    assert lay_out(put(tmp_path, *photos, info=rows)).told == "10 photos"


def test_three_folders_without_any_label_are_no_classes(tmp_path: Path) -> None:
    photos = [f"{top}/{top}{n}.jpg" for top in ("train", "test", "extra") for n in range(4)]
    with pytest.raises(linking.LinkError, match="no rule links them"):
        labels(lay_out(put(tmp_path, *photos)))


def test_where_the_folders_say_the_classes_a_table_for_one_side_is_left_out(tmp_path: Path) -> None:
    """As in 140k real and fake faces, where the rules would find three label tables."""
    held_out = {"test": ["cat/7.jpg", "dog/8.jpg"], "val": ["cat/a.jpg", "dog/b.jpg"]}
    sides = {
        side: "path,label\n" + "".join(f"{side}/{name},{name[:3]}\n" for name in names)
        for side, names in ({"train": PETS} | held_out).items()
    }
    photos = [name for side, names in held_out.items() for name in under(side, names)]
    laid = lay_out(put(tmp_path, *under("train"), *photos, **sides))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 1, "dog held back": 1}
    one = "the folder names are the labels"
    assert laid.told == (
        f"8 photos. Left out: val (2 photos, one test folder is enough); test.csv ({one}); "
        f"train.csv ({one}); val.csv ({one})"
    )


def test_a_table_for_both_sides_can_have_gaps(tmp_path: Path) -> None:
    names = [f"{'train' if n < 100 else 'test'}/p{n}.jpg" for n in range(120)]
    rows = "".join(f"p{n},{n % 2}\n" for n in range(20, 120))
    laid = lay_out(put(tmp_path, *names, info=f"id,sick\n{rows}"))
    assert laid.told == "120 photos"
    assert "info.csv" in held(laid)


def test_a_table_about_few_of_the_photos_or_none_is_no_label_table(tmp_path: Path) -> None:
    photos = [f"x{n}.jpg" for n in range(30)]
    checked, kinds = "file,class\nx1.jpg,a\nx2.jpg,b\n", "label,name\nbad,x\ngood,y\n"
    full = "file,finding\n" + "".join(f"x{n}.jpg,{n % 2}\n" for n in range(30))
    laid = lay_out(put(tmp_path, *photos, checked=checked, full=full, kinds=kinds))
    assert labels(laid) == {"0": 15, "1": 15}
    one = "full.csv has the labels"
    assert laid.told == f"30 photos. Left out: checked.csv ({one}); kinds.csv ({one})"
    # Where none has them, folders included, it is a sign that the folders are no classes.
    assert "kinds.csv" in held(lay_out(put(tmp_path / "2", *PETS, kinds=kinds)))


def test_a_table_can_label_less_than_half_of_the_photos(tmp_path: Path) -> None:
    photos = [f"x{n}.jpg" for n in range(20)]
    some = "file,label\n" + "".join(f"x{n}.jpg,{n % 2}\n" for n in range(8))
    laid = lay_out(put(tmp_path, *photos, patients=_others("patient", photos), some=some))
    assert labels(laid) == {"0": 4, "1": 4}
    assert laid.told == "20 photos. Left out: patients.csv (some.csv has the labels)"


def test_a_table_can_begin_with_photos_that_did_not_come(tmp_path: Path) -> None:
    rows = "".join(f"gone{n},x\n" for n in range(80)) + "".join(
        f"p{n},{n % 2}\n" for n in range(900)
    )
    photos = [f"{'train' if n < 800 else 'test'}/p{n}.jpg" for n in range(900)]
    laid = lay_out(put(tmp_path, *photos, labels=f"id,sick\n{rows}"))
    assert laid.told == "900 photos"


def test_a_table_of_one_column_labels_nothing(tmp_path: Path) -> None:
    home = put(tmp_path, *under("train"), "test/a.jpg", "test/b.jpg", files="file\na.jpg\nb.jpg\n")
    assert "test (2 photos, without labels)" in lay_out(home).told


def test_nearly_all_photos_in_a_table_are_enough(tmp_path: Path) -> None:
    names = [f"{'train' if n < 300 else 'test'}/p{n}.jpg" for n in range(400)]
    rows = [f"p{n},{n % 2}\n" for n in range(400)]
    laid = lay_out(put(tmp_path, *names, labels="id,sick\n" + "".join(rows[:150] + rows[154:])))
    assert laid.told == "400 photos"


def test_a_line_is_cut_where_it_is_longer_than_eight_things(tmp_path: Path) -> None:
    others = [f"place {n}/{m}.jpg" for n in range(8) for m in range(2)]
    told = lay_out(put(tmp_path, *under("train"), *under("test"), *others)).told
    assert (told.count(";"), "more" in told) == (7, False)


def test_thousands_of_photos_are_written_with_a_comma(tmp_path: Path) -> None:
    photos = [f"{kind}/{n}.jpg" for kind in ("cat", "dog") for n in range(600)]
    assert lay_out(put(tmp_path, *photos)).told == "1,200 photos"


def test_a_photo_called_zero_is_found(tmp_path: Path) -> None:
    photos = [f"train/{n:03}.jpg" for n in range(6)]
    rows = "id,label\n" + "".join(f"{n},{n % 2}\n" for n in range(6))
    laid = lay_out(put(tmp_path, *photos, "test/a.jpg", info=rows))
    assert labels(laid) == {"0": 3, "1": 3}
    assert "test (1 photo, without a label in info.csv)" in laid.told


def test_a_mask_that_lies_there_twice_is_counted_once(tmp_path: Path) -> None:
    both = ["cat/0.jpg", "cat/0_mask.png"]
    laid = lay_out(put(tmp_path, *PETS, "cat/0_mask.png", *(f"again/{one}" for one in both)))
    assert laid.told == "6 photos. Left out: 2 masks of other photos; 1 photo in it a second time"


def test_a_very_long_list_of_what_is_left_out_has_an_end(tmp_path: Path) -> None:
    others = [f"place {n:02}/{m}.jpg" for n in range(30) for m in range(2)]
    told = lay_out(put(tmp_path, *under("train"), *under("test"), *others)).told
    assert told.count(";") == 7
    assert told.endswith("; place 06 (2 photos, neither train nor test); 23 more")


@pytest.mark.parametrize("links", [True, False], ids=["with links", "with copies"])
def test_of_two_tables_with_one_name_the_upper_one_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: bool
) -> None:
    if not links:
        _no_links(monkeypatch)
    rows = "image,label\n" + "".join(f"{n}.jpg,{n % 2}\n" for n in range(6))
    old = "image,bird,place\n" + "".join(f"{n}.jpg,{n % 3},{n % 2}\n" for n in range(6))
    photos = [f"images/{n}.jpg" for n in range(6)]
    # A disk that takes a and A for one letter would write the second over the first.
    home = put(tmp_path, *photos, Labels=rows, old__labels=old)
    laid = lay_out(home)
    assert labels(laid) == {"0": 3, "1": 3}
    assert laid.told == "6 photos. Left out: old/labels.csv (Labels.csv has the same name)"
    assert (home / "old/labels.csv").read_text() == old
    assert (home / "Labels.csv").read_text() == rows
    # A second copy of it is not worth a word.
    laid = lay_out(put(tmp_path / "2", *photos, labels=rows, old__labels=rows))
    assert laid.told == "6 photos"


def test_no_file_is_written_through_a_link_into_the_dataset(tmp_path: Path) -> None:
    home = put(tmp_path, "a/1.jpg", "b/1.jpg")
    (home / "b/1.jpg").write_text("another")
    (tmp_path / "v1/photos.1").mkdir()
    laid: dict[tuple[str, ...], str] = {("1.jpg",): "a/1.jpg", (".", "1.jpg"): "b/1.jpg"}
    with pytest.raises(FileExistsError):
        laid_out._link(home, tmp_path / "v1/photos.1/pets", laid)
    assert (home / "a/1.jpg").read_text() == "1.jpg"


def test_a_few_pictures_beside_the_folders_are_left_out(tmp_path: Path) -> None:
    photos = [f"pets/{one}/{one}{n}.jpg" for one in ("cat", "dog") for n in range(12)]
    laid = lay_out(put(tmp_path, *photos, "logo.png"))
    assert labels(laid) == {"cat": 12, "dog": 12}
    assert laid.told == "24 photos. Left out: 1 photo beside the folders"
    # Not where a table names it, and not where they are more than a few.
    rows = _rows([*photos, "logo.png"], "{name}", "bird")
    laid = lay_out(put(tmp_path / "2", *photos, "logo.png", labels=rows))
    assert laid.told == "25 photos"
    more = [f"{n}.png" for n in range(9)]
    assert "beside the folders" not in lay_out(put(tmp_path / "3", *photos, *more)).told


def test_a_list_of_the_classes_can_write_them_in_another_way(tmp_path: Path) -> None:
    photos = [f"{one}/{one}{n}.jpg" for one in ("apple_scab", "black_rot") for n in range(3)]
    laid = lay_out(put(tmp_path, *photos, names="id,class\n0,Apple scab\n1,Black Rot\n2,Healthy\n"))
    assert labels(laid) == {"apple_scab": 3, "black_rot": 3}
    assert laid.told == "6 photos. Left out: names.csv (a list of the classes)"


def test_a_list_of_the_classes_does_not_stop_the_folders(tmp_path: Path) -> None:
    """As in a set of cat breeds, where a table of the animals has the breed and no photo."""
    rows = "id,age,breed\n" + "".join(
        f"{n},{n},{'cat' if n % 2 else 'Dog'}\n" for n in range(50, 60)
    )
    laid = lay_out(put(tmp_path, *under("images"), cats=rows))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: cats.csv (a list of the classes)"
    # Of three persons a table with their ages says nothing on what the folders are.
    persons = [f"{person}/{look}.jpg" for person in range(3) for look in ("glad", "sad")]
    people = "set_id,age\n0,1\n1,30\n2,31\n"
    with pytest.raises(linking.LinkError, match="looks like the label table"):
        labels(lay_out(put(tmp_path / "2", *persons, people=people)))
    # One that names photos is no list.
    some = "image,label\n0.jpg,cat\n3.jpg,dog\n"
    told = lay_out(put(tmp_path / "3", *PETS, some=some)).told
    assert told == "6 photos. Left out: some.csv (the folder names are the labels)"


# ─── a table with the labels ──────────────────────────────────────────────


def _rows(photos: list[str], named: str = "{path}", column: str = "label") -> str:
    """A table with a label for each photo, by its number."""
    said = (
        (named.format(path=one, name=one.rpartition("/")[2]), "cat" if n % 2 else "dog")
        for n, one in enumerate(photos)
    )
    return f"image,{column}\n" + "".join(f"{name},{label}\n" for name, label in said)


def _sides(train: int = 6, test: int = 4, val: int = 4) -> list[str]:
    sides = {"train": train, "test": test, "val": val}
    return [f"{side}/{side}{n}.jpg" for side, k in sides.items() for n in range(k)]


def _others(columns: str, photos: list[str]) -> str:
    """A table on the photos that holds no label: another number for each in every column."""
    wide = range(len(columns.split(",")))
    return f"image,{columns}\n" + "".join(
        f"{one.rpartition('/')[2]},{','.join(str(n + 50 + x) for x in wide)}\n"
        for n, one in enumerate(photos)
    )


@pytest.mark.parametrize("named", ["{path}", "{name}", "old/{path}"])
@pytest.mark.parametrize("val", [1, 4])
def test_the_photos_of_a_third_side_stay_for_the_table_that_names_them(
    tmp_path: Path, named: str, val: int
) -> None:
    """Else the run would say of its rows that they name no photo, or refuse the table."""
    sides = _sides(val=val)
    home = put(
        tmp_path, *sides, all_labels=_rows(sides, named), sample_submission="image,label\na,cat\n"
    )
    laid = lay_out(home)
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    inv = linking.inventory(laid.folder)
    assert linking.plan(inv).coverage == 1.0
    assert laid.told == (
        f"10 photos. Left out: val ({val} photo{'s' * (val > 1)}, one test folder is enough); "
        "sample_submission.csv (a form for answers)"
    )


@pytest.mark.parametrize(
    ("sides", "named"),
    [
        (("pets/Training_Set", "pets/Test_Set"), "{name}"),
        (("pets/Training_Set", "pets/Test_Set"), "{path}"),
        (("pets/Training_Set/photos", "pets/Test_Set/photos"), "{path}"),
        (("pets/train", "pets/val"), "{path}"),
        (("images", "test"), "{name}"),
        (("images", "test_images"), "{name}"),
    ],
)
def test_the_split_of_the_dataset_stays_its_own_where_the_rules_do_not_see_it(
    tmp_path: Path, sides: tuple[str, str], named: str
) -> None:
    train, test = sides
    photos = [
        *(f"{train}/p{n}/a{n}.jpg" for n in range(6)),
        *(f"{test}/q{n}/b{n}.jpg" for n in range(4)),
    ]
    rows = _rows([one.removeprefix("pets/") for one in photos], named)
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    assert laid.told == "10 photos"
    its = {one.name for one in laid.folder.iterdir() if one.is_dir()}
    called = {
        "pets/train": "train",
        "images": "train",
        "pets/val": "val",
        "pets/Training_Set": "training",
    }
    assert its == {called.get(train.removesuffix("/photos"), ""), called.get(test, "test")}


def test_a_folder_that_the_table_names_by_path_keeps_its_name(tmp_path: Path) -> None:
    """Then no split is seen, and every photo with a label is used."""
    photos = [f"{top}/{top}{n}.jpg" for top in ("images", "test", "val") for n in range(4)]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos)))
    assert labels(laid) == {"cat": 6, "dog": 6}
    assert laid.told == "12 photos"


@pytest.mark.parametrize("column", ["label", "bird"])
def test_photos_beside_the_folders_are_learned_from_too(tmp_path: Path, column: str) -> None:
    photos = [
        *(f"a{n}.jpg" for n in range(6)),
        *(f"more/b{n}.jpg" for n in range(4)),
        *(f"test/c{n}.jpg" for n in range(4)),
    ]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos, "{name}", column)))
    assert labels(laid) == {"cat": 7, "dog": 7}
    assert laid.told == "14 photos"


def test_a_third_side_stays_for_a_table_in_which_no_rule_sees_the_label(tmp_path: Path) -> None:
    """The Linker or the user can still say which column it is."""
    rows = "image,bird,place\n" + "".join(
        f"{one},{n % 2},{n % 3}\n" for n, one in enumerate(_sides())
    )
    laid = lay_out(put(tmp_path, *_sides(), info=rows))
    assert laid.told == "10 photos. Left out: val (4 photos, one test folder is enough)"
    inv = linking.inventory(laid.folder)
    its = linking.plan(inv, labels=laid.folder / "info.csv", key="image", target="bird")
    assert its.coverage == 1.0


def test_without_a_test_folder_every_folder_with_labels_is_used(tmp_path: Path) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(6)), *(f"phone/b{n}.jpg" for n in range(4))]
    home = put(tmp_path, *photos, "drawn/c.jpg", info=_rows(photos, "{name}"))
    assert labels(lay_out(home)) == {"cat": 5, "dog": 5}
    assert lay_out(home).told == "10 photos. Left out: drawn (1 photo, neither train nor test)"
    # Beside a split they are no part of it.
    photos += [f"test/d{n}.jpg" for n in range(4)]
    laid = lay_out(put(tmp_path / "2", *photos, info=_rows(photos, "{name}")))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    assert laid.told == "10 photos. Left out: phone (4 photos, neither train nor test)"


def test_folders_of_which_a_table_labels_one_alone_are_no_classes(tmp_path: Path) -> None:
    photos = [*(f"images/a{n}.jpg" for n in range(6)), *(f"extra/b{n}.jpg" for n in range(20))]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos[:6], "{name}")))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: extra (20 photos, without a label in info.csv)"


def test_folders_that_a_table_contradicts_are_no_classes_however_few_photos_it_labels(
    tmp_path: Path,
) -> None:
    photos = [*(f"first/a{n}.jpg" for n in range(10)), *(f"more/b{n}.jpg" for n in range(90))]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos[:30], "{name}")))
    assert (labels(laid), laid.told) == ({"cat": 15, "dog": 15}, "100 photos")


def test_parts_of_the_train_photos_are_no_classes_for_a_table_without_a_label(
    tmp_path: Path,
) -> None:
    photos = [f"train_{part}/{part}{n}.jpg" for part in (1, 2, 3) for n in range(4)]
    rows = "image,painter,style\n" + "".join(
        f"{one.partition('/')[2]},{n % 2},{n % 5}\n" for n, one in enumerate(photos)
    )
    laid = lay_out(put(tmp_path, *photos, "test/a.jpg", info=rows))
    parts = "; ".join(f"train_{n} (4 photos, one train folder is enough)" for n in (2, 3))
    assert laid.told == f"4 photos. Left out: test (1 photo, without labels); {parts}"
    with pytest.raises(linking.LinkError, match="no rule links them"):
        labels(laid)


@pytest.mark.parametrize("column", ["label", "kind"])
@pytest.mark.parametrize(
    ("above", "many"), [("", 30), ("", 28), ("", 20), ("train/", 30), ("train/", 28)]
)
def test_a_folder_that_the_label_table_does_not_name_is_no_class(
    tmp_path: Path, column: str, many: int, above: str
) -> None:
    photos = [f"{above}{'cdf'[n % 3]}at/{n}.jpg" for n in range(30)]
    extra = [f"{above}extra/x{n}.jpg" for n in range(12)]
    rows = f"image,{column}\n" + "".join(
        f"{one.rpartition('/')[2]},{one.split('/')[-2]}\n" for one in photos[:many]
    )
    laid = lay_out(put(tmp_path, *photos, *extra, "test/a.jpg", "test/b.jpg", labels=rows))
    assert {*labels(laid)} == {"cat", "dat", "fat"}


def test_a_folder_whose_photos_the_table_calls_something_else_is_no_class(tmp_path: Path) -> None:
    """Masks that are called like the photos."""
    photos = [f"{'cdf'[n % 3]}at/{n}.jpg" for n in range(30)]
    rows = "image,label\n" + "".join(
        f"{one.partition('/')[2]},{one.partition('/')[0]}\n" for one in photos
    )
    laid = lay_out(put(tmp_path, *photos, *(f"extra/{n}.jpg" for n in range(9)), info=rows))
    assert labels(laid) == {"cat": 10, "dat": 10, "fat": 10}
    assert laid.told == (
        "30 photos. Left out: extra (9 photos, without a label in info.csv); info.csv (the folder "
        "names are the labels)"
    )


def test_masks_in_a_folder_of_their_own_are_no_class(tmp_path: Path) -> None:
    """One for each photo, with its name."""
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(6)]
    masks = [f"masks/{one.partition('/')[2][:-4]}.png" for one in photos]
    rows = "image,label\n" + "".join(f"{one.partition('/')[2]},{one[:3]}\n" for one in photos)
    laid = lay_out(put(tmp_path, *photos, *masks, labels=rows))
    assert laid.told == (
        "12 photos. Left out: masks (12 photos, without a label in labels.csv); labels.csv (the "
        "folder names are the labels)"
    )


def test_class_folders_win_against_a_table_that_says_the_same_of_every_photo(
    tmp_path: Path,
) -> None:
    """The rules can always read folders, and a table only where they can join it."""
    rows = "image,label\n" + "".join(
        f"{one.rpartition('/')[2]},{one.split('/')[1]}\n" for one in under("train")
    )
    laid = lay_out(put(tmp_path, *under("train"), "test/a.jpg", info=rows))
    assert labels(laid) == {"cat": 3, "dog": 3}
    its = "info.csv (the folder names are the labels)"
    assert laid.told == f"6 photos. Left out: test (1 photo, without labels); {its}"


def test_a_table_about_one_class_alone_does_not_hide_the_others(tmp_path: Path) -> None:
    rows = "image,label\n" + "".join(f"{one.partition('/')[2]},cat\n" for one in CATS)
    laid = lay_out(put(tmp_path, *PETS, cats=rows))
    assert labels(laid) == {"cat": 3, "dog": 3}


def test_a_table_on_something_else_about_one_class_alone_does_not_hide_the_others(
    tmp_path: Path,
) -> None:
    laid = lay_out(put(tmp_path, *PETS, cats=_others("patient", CATS)))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: cats.csv (the folder names are the labels)"


@pytest.mark.parametrize("at", ["annotations", "data__csv"])
@pytest.mark.parametrize("more", [(), ("masks/a.png", "masks/b.png")])
def test_a_table_in_a_folder_of_its_own_can_lead_out_of_it(
    tmp_path: Path, at: str, more: tuple[str, ...]
) -> None:
    above = "data/" if "data" in at else ""
    photos = [f"{above}images/{n}.jpg" for n in range(6)]
    rows = "file,label\n" + "".join(f"../images/{n}.jpg,{'cd'[n % 2]}\n" for n in range(6))
    laid = lay_out(
        put(tmp_path, *photos, *(above + one for one in more), **{f"{at}__labels": rows})
    )
    assert labels(laid) == {"c": 3, "d": 3}


def test_a_table_written_on_windows_names_its_photos(tmp_path: Path) -> None:
    """By their paths, as both sides have the same file names."""
    photos = [f"{side}/{n}.jpg" for side, many in (("train", 6), ("test", 4)) for n in range(many)]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos).replace("/", "\\")))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}


def test_a_row_without_a_label_labels_no_photo(tmp_path: Path) -> None:
    photos = _sides(train=40, val=0)
    blank = "".join(f"{one},\n" for one in photos[40:])
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos[:40]) + blank))
    assert labels(laid) == {"cat": 20, "dog": 20}
    assert laid.told == "40 photos. Left out: test (4 photos, without a label in info.csv)"


def test_paths_of_the_dataset_find_their_photos_whatever_folder_is_alone_in_another(
    tmp_path: Path,
) -> None:
    """Each patient has a folder scan, and each of them counts from 0."""
    photos = [f"images/p{p}/scan/{n}.jpg" for p in range(4) for n in range(6)]
    rows = ",path,label\n" + "".join(
        f"{n},{one},{'cat' if n % 5 < 3 else 'dog'}\n" for n, one in enumerate(photos)
    )
    home = put(tmp_path, *photos, labels=rows)
    for one in photos:
        (home / one).write_text(one)
    laid = lay_out(home)
    frames = linking.apply(linking.plan(inv := linking.inventory(laid.folder)), inv)
    said = {
        Path(one).read_text(): label
        for one, label in zip(frames.train["image"], frames.train["label"], strict=True)
    }
    assert said == {one: "cat" if n % 5 < 3 else "dog" for n, one in enumerate(photos)}


def test_paths_that_lead_out_of_a_folder_find_both_sides(tmp_path: Path) -> None:
    photos = _sides(val=0)
    rows = _rows([f"../data/{one}" for one in photos])
    laid = lay_out(put(tmp_path, *(f"data/{one}" for one in photos), csv__labels=rows))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}


@pytest.mark.parametrize("above", ["", "data/"])
def test_a_table_that_names_its_photos_from_its_own_folder_stays_there(
    tmp_path: Path, above: str
) -> None:
    """As in EuroSAT, where a second folder has the same classes in another kind of picture."""
    photos = [
        f"{top}/{kind}/{kind}{n}.jpg" for top in ("rgb", "bands") for kind in "ab" for n in range(4)
    ]
    ours = "file,label\n" + "".join(
        f"{one.partition('/')[2]},{one.split('/')[1]}x\n" for one in photos[:8]
    )
    places = [above + one for one in photos]
    table = f"{above}rgb/train".replace("/", "__")
    home = put(tmp_path, *places, **{table: ours})
    for one in places:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert labels(laid) == {"ax": 4, "bx": 4}
    # And the same where the user names it, as the refusal of another dataset says.
    laid = lay_out(home, labels=home / f"{above}rgb/train.csv", key="file", target="label")
    assert laid.labels == laid.folder / "rgb/train.csv"
    inv = linking.inventory(laid.folder)
    its = linking.plan(inv, labels=laid.labels, key="file", target="label")
    assert its.coverage == 1.0


@pytest.mark.parametrize("right", [0, 1])
def test_paths_without_a_folder_that_is_alone_in_each_side_find_their_photos(
    tmp_path: Path, right: int
) -> None:
    """Though a path or two can be those of the dataset."""
    photos = [f"{side}/images/{n}.jpg" for side in ("train", "test") for n in range(12)]
    named = [*photos[:right], *(one.replace("images/", "") for one in photos[right:])]
    laid = lay_out(put(tmp_path, *photos, info=_rows(named)))
    its = labels(laid)
    assert sum(its.values()) >= 24 - right
    assert its["cat held back"] == its["dog held back"] == 6


def test_of_two_tables_of_one_name_the_one_with_the_labels_is_laid_out(tmp_path: Path) -> None:
    photos = [f"images/x{n}.jpg" for n in range(6)]
    laid = lay_out(
        put(tmp_path, *photos, a__info=_others("w,h", photos), b__info=_rows(photos, "{name}"))
    )
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: a/info.csv (b/info.csv has the same name)"


def test_the_table_of_the_user_is_never_called_left_out(tmp_path: Path) -> None:
    """Not even where it can not be the one with the labels: the rules say what is wrong with it."""
    rows = "image,label\n" + "".join(f"{one},same\n" for one in under("train"))
    home = put(tmp_path, *under("train"), *under("test"), mine=rows)
    laid = lay_out(home, labels=home / "mine.csv", key="image", target="label")
    assert laid.told == "12 photos"
    assert laid.labels == laid.folder / "mine.csv"


def test_labels_that_are_numbers_are_not_taken_for_photos(tmp_path: Path) -> None:
    """Ten digits to read, and ten test photos called 0 to 9."""
    photos = [*(f"train/img_{n}.png" for n in range(60)), *(f"test/{n}.png" for n in range(10))]
    rows = "image,label\n" + "".join(f"img_{n}.png,{n % 10}\n" for n in range(60) if n % 20)
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert sum(labels(laid).values()) == 57
    assert laid.told == "60 photos. Left out: test (10 photos, without a label in info.csv)"


@pytest.mark.parametrize("column", ["label", "kind"])
def test_folders_of_patients_are_no_classes_where_a_table_has_the_labels(
    tmp_path: Path, column: str
) -> None:
    photos = [
        f"{side}/p{n}/{n}.jpg"
        for side, some in (("train", range(8)), ("test", range(8, 12)))
        for n in some
    ]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos, "{name}", column)))
    assert labels(laid) == {"cat": 4, "dog": 4, "cat held back": 2, "dog held back": 2}
    assert laid.told == "12 photos"
    # The same patients on both sides, and the photos of a third one that the table names too.
    sides = (("train", 0, 12), ("test", 12, 18), ("test_2", 18, 24))
    photos = [
        f"{side}/p{n // 2 % 3 + (side == 'test_2')}/{n}.jpg"
        for side, a, b in sides
        for n in range(a, b)
    ]
    laid = lay_out(put(tmp_path / "2", *photos, info=_rows(photos, "{name}", column)))
    assert labels(laid) == {"cat": 6, "dog": 6, "cat held back": 3, "dog held back": 3}


def test_class_folders_beside_a_test_folder_with_the_same_ones_need_the_table(
    tmp_path: Path,
) -> None:
    photos = [
        *(f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(6)),
        *(f"seg_test/{kind}/x{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(3)),
    ]
    rows = "image,label\n" + "".join(f"{one},{one.split('/')[-2]}\n" for one in photos)
    laid = lay_out(put(tmp_path, *(f"pets/{one}" for one in photos), info=rows))
    assert labels(laid) == {"cat": 9, "dog": 9}


def test_of_two_test_folders_with_the_same_patients_the_one_with_labels_counts(
    tmp_path: Path,
) -> None:
    photos = [
        f"{one.partition('/')[0]}/p{n % 2}/{one.partition('/')[2]}"
        for n, one in enumerate(_sides())
    ]
    some = [one for one in photos if not one.startswith("test/")]
    rows = "image,label\n" + "".join(
        f"{one},{'cat' if n % 3 else 'dog'}\n" for n, one in enumerate(some)
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert sum(labels(laid).values()) == 10
    assert laid.told == "10 photos. Left out: test (4 photos, without a label in info.csv)"


def test_folders_that_a_table_for_both_sides_confirms_keep_the_split(tmp_path: Path) -> None:
    """The rules would take the table and not see that the dataset has a split."""
    photos = [
        *under("seg_train"),
        *(f"seg_test/{kind}/x{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(2)),
    ]
    rows = "image,label\n" + "".join(f"{one.split('/')[2]},{one.split('/')[1]}\n" for one in photos)
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    assert laid.told == "10 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("called", ["test", "Testing_Set", "old/test"])
def test_a_table_of_paths_tells_two_photos_with_one_name_apart(tmp_path: Path, called: str) -> None:
    photos = [*(f"train/{n}.png" for n in range(6)), *(f"test/{n}.png" for n in range(4))]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos).replace("test/", f"{called}/")))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    assert laid.told == "10 photos"


def test_many_test_photos_without_labels_do_not_count_against_a_table(tmp_path: Path) -> None:
    more = [f"test_2/x{n}.jpg" for n in range(30)]
    laid = lay_out(put(tmp_path, *_sides(), *more, info=_rows(_sides(), "{name}")))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    assert laid.told == (
        "10 photos. Left out: test_2 (30 photos, without a label in info.csv); val (4 photos, one test "
        "folder is enough)"
    )


def test_a_broken_table_does_not_take_a_good_one_of_its_name_with_it(tmp_path: Path) -> None:
    photos = [f"train/a{n}.jpg" for n in range(6)]
    laid = lay_out(
        put(tmp_path, *photos, "test/b.jpg", labels="", data__labels=_rows(photos, "{name}"))
    )
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert "labels.csv (it is empty)" in laid.told


def test_a_table_about_the_test_photos_alone_does_not_bring_them_back(tmp_path: Path) -> None:
    """As in a set of X-rays of hands: a run would learn from the test photos alone."""
    photos = [
        *(f"bones-train/a{n}.jpg" for n in range(6)),
        *(f"bones-test/b{n}.jpg" for n in range(4)),
    ]
    home = put(tmp_path, *photos, test=_rows(photos[6:], "{name}"))
    with pytest.raises(linking.LinkError, match="no rule links them"):
        labels(lay_out(home))


def test_masks_copies_and_tables_of_another_kind_change_nothing(tmp_path: Path) -> None:
    photos = _sides()
    extra = ["train/train0_mask.png", *(f"Again/{one}" for one in photos)]
    info = _rows(photos, "{name}")
    home = put(
        tmp_path, *photos, *extra, info=info, Again__info=info, none="", old__info="a,b\nc,d\n"
    )
    laid = lay_out(home)
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 2, "dog held back": 2}
    assert laid.told == (
        "10 photos. Left out: val (4 photos, one test folder is enough); 1 mask of other "
        "photos; 14 photos in it a second time; none.csv (it is empty); "
        "old/info.csv (info.csv has the same name)"
    )


def test_the_table_that_the_user_names_counts_alone(tmp_path: Path) -> None:
    photos = [
        *(f"train_images/a{n}.jpg" for n in range(6)),
        *(f"test_images/b{n}.jpg" for n in range(4)),
    ]
    home = put(
        tmp_path, *photos, info=_rows(photos[:6], "{name}"), old=_rows(photos, "{name}", "class")
    )
    mine = tmp_path / "mine.csv"

    def says(rows: str, **names: str) -> tuple[dict[str, int], str]:
        mine.write_text(rows)
        laid = lay_out(home, labels=mine, **names)
        inv = linking.inventory(laid.folder)
        frames = linking.apply(linking.plan(inv, labels=mine, **names), inv)
        both = {
            "learned": len(frames.train),
            "held": 0 if frames.holdout is None else len(frames.holdout),
        }
        return both, laid.told

    for named in ("{name}", "{path}"):
        its, told = says(_rows(photos, named, "what"), key="image", target="what")
        assert (its, told) == ({"learned": 6, "held": 4}, "10 photos")
    two = "image,a,b\n" + "".join(f"{one},{n % 2},{n}\n" for n, one in enumerate(photos))
    assert says(two, key="image", target="a") == ({"learned": 6, "held": 4}, "10 photos")
    its, told = says(_rows(photos[:6], "{name}"))
    assert (its["learned"], told) == (
        6,
        "6 photos. Left out: test_images (4 photos, without a label in mine.csv)",
    )


@pytest.mark.parametrize("ending", ["", ".jpg"])
def test_of_two_columns_with_names_of_photos_the_one_that_the_user_names_counts(
    tmp_path: Path, ending: str
) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(6)), *(f"test/{n}.jpg" for n in range(6))]
    mine = tmp_path / "mine.csv"
    mine.write_text("id,image,kind\n" + "".join(f"{n}{ending},a{n},{n % 2}\n" for n in range(6)))
    laid = lay_out(put(tmp_path, *photos), labels=mine, key="image", target="kind")
    assert laid.told == "6 photos. Left out: test (6 photos, without a label in mine.csv)"


def test_the_column_that_the_user_names_counts_though_many_others_name_more_photos(
    tmp_path: Path,
) -> None:
    """Photos that are called by numbers, and a table full of numbers."""
    photos = [*(f"train/{n}.jpg" for n in range(20)), *(f"test/{n}.jpg" for n in range(100, 104))]
    home, mine = put(tmp_path, *photos), tmp_path / "mine.csv"
    names = [*range(100, 104), *range(14), *range(200, 206)]
    mine.write_text(
        "a,b,c,d,e,f,g,h,i,photo,kind\n"
        + "".join(f"{f'{n},' * 9}{name},{'cd'[n % 2]}\n" for n, name in enumerate(names))
    )
    assert lay_out(home, labels=mine, key="photo", target="kind").told == "24 photos"


@pytest.mark.parametrize("names", [{}, {"key": "image", "target": "bird"}])
def test_beside_the_table_of_the_user_no_other_one_has_a_say(
    tmp_path: Path, names: dict[str, str]
) -> None:
    ours, others = ([f"{top}/{top}{n}.jpg" for n in range(6)] for top in ("images", "extra"))
    home = put(tmp_path, *ours, *others, extra=_rows(others, "{name}"))
    mine = tmp_path / "mine.csv"
    mine.write_text(_rows(ours, "{name}", "bird"))
    laid = lay_out(home, labels=mine, **names)
    assert laid.told == "6 photos. Left out: extra (6 photos, without a label in mine.csv)"


def test_the_table_of_the_user_counts_against_the_class_folders(tmp_path: Path) -> None:
    home = put(tmp_path, *under("train"), *under("test"))
    mine = tmp_path / "mine.csv"
    mine.write_text(_rows([*under("train"), *under("test")]))
    laid = lay_out(home, labels=mine, key="image", target="label")
    assert laid.told == "12 photos"
    mine.write_text(_rows(under("train")))
    laid = lay_out(home, labels=mine)  # of the train photos alone
    assert laid.told == "6 photos. Left out: test (6 photos, without a label in mine.csv)"
    same = "".join(f"{one},{one.split('/')[1]}\n" for one in under("train"))
    mine.write_text(f"image,label\n{same}")  # though it says the same as the folders
    laid = lay_out(home, labels=mine)
    assert laid.told == "6 photos. Left out: test (6 photos, without a label in mine.csv)"
    mine.write_text("image,label\n1,2\n1,2,3,4\n")  # the rules say what is wrong with it
    assert lay_out(home, labels=mine).told == "12 photos"


def test_the_column_that_the_user_names_labels_a_test_folder_beside_class_folders(
    tmp_path: Path,
) -> None:
    photos = [*under("train"), *(f"test/x{n}.jpg" for n in range(4))]
    mine = tmp_path / "mine.csv"
    mine.write_text("image,a,b\n" + "".join(f"{one},{n % 2},{n}\n" for n, one in enumerate(photos)))
    laid = lay_out(put(tmp_path, *photos), labels=mine, key="image", target="a")
    assert laid.told == "10 photos"


# ─── tables that hold no labels ───────────────────────────────────────────


@pytest.mark.parametrize("columns", ["patient", "md5", "x,y,w,h", "age,sex"])
@pytest.mark.parametrize("about", ["all", "train"])
@pytest.mark.parametrize("sorted_", [True, False], ids=["by folders", "by a table"])
def test_a_table_on_something_else_does_not_take_the_place_of_the_labels(
    tmp_path: Path, columns: str, about: str, sorted_: bool
) -> None:
    kinds = ("cat", "dog")
    photos = [
        f"{side}/{kind + '/' if sorted_ else ''}{side}{kind}{n}.jpg"
        for side, many in (("train", 9), ("test", 3), ("valid", 3))
        for kind in kinds
        for n in range(many)
    ]
    some = photos if about == "all" else photos[:18]
    tables = {"more": _others(columns, some)}
    if not sorted_:
        tables["info"] = "image,label\n" + "".join(
            f"{one},{'cat' if 'cat' in one else 'dog'}\n" for one in photos
        )
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert labels(laid) == {"cat": 9, "dog": 9, "cat held back": 3, "dog held back": 3}
    assert "24 photos. Left out: valid (6 photos, one test folder is enough)" in laid.told


def test_a_test_folder_without_labels_is_not_kept_for_a_table_on_something_else(
    tmp_path: Path,
) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(6)), *(f"test/b{n}.jpg" for n in range(4))]
    home = put(
        tmp_path, *photos, train=_rows(photos[:6], "{name}"), patients=_others("patient", photos)
    )
    laid = lay_out(home)
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == (
        "6 photos. Left out: test (4 photos, without a label in train.csv); patients.csv (train.csv has the "
        "labels)"
    )
    flat = [*under("train"), *photos[6:]]
    laid = lay_out(put(tmp_path / "2", *flat, patients=_others("patient", flat)))
    assert labels(laid) == {"cat": 3, "dog": 3}


@pytest.mark.parametrize("sorted_", [False, True], ids=["by a table", "by folders"])
def test_a_table_of_boxes_holds_no_labels_for_the_photos(tmp_path: Path, sorted_: bool) -> None:
    """It names a photo for each box in it."""
    photos = [f"train/{'cd'[n % 2] + '/' if sorted_ else ''}a{n}.jpg" for n in range(20)]
    photos += [f"test/{'cd'[n % 2] + '/' if sorted_ else ''}b{n}.jpg" for n in range(6)]
    boxes = "image,class,x\n" + "".join(
        f"{one.rpartition('/')[2]},{'car' if k % 2 else 'bus'},{n}\n"
        for n, one in enumerate(photos)
        for k in range(1 + n % 4)
    )
    tables = {"boxes": boxes}
    if not sorted_:
        tables["info"] = "image,bird\n" + "".join(
            f"{one.rpartition('/')[2]},{'cd'[n % 2]}\n" for n, one in enumerate(photos)
        )
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert labels(laid) == {"c": 10, "d": 10, "c held back": 3, "d held back": 3}
    why = "the folder names are the labels" if sorted_ else "info.csv has the labels"
    assert laid.told == f"26 photos. Left out: boxes.csv ({why})"


@pytest.mark.parametrize(
    ("twice", "its"), [(1, {"cat": 10, "dog": 9}), (2, {"place0": 10, "place1": 10})]
)
def test_a_table_in_which_hardly_a_photo_stands_twice_is_no_table_of_boxes(
    tmp_path: Path, twice: int, its: dict[str, int]
) -> None:
    """The rules take a table in which 9 of 10 rows find a photo of their own, and no other one."""
    photos = [f"place{n // 10}/{n}.jpg" for n in range(20)]
    rows = _rows(photos, "{name}")
    again = "".join(f"{one}\n" for one in rows.splitlines()[1 : twice + 1])
    assert labels(lay_out(put(tmp_path, *photos, info=rows + again))) == its


def test_the_paths_of_a_side_that_did_not_come_make_no_table_of_boxes(tmp_path: Path) -> None:
    """Each side counts from 0, so its rows have the names of other photos."""
    sides = (("train", 90), ("val", 8), ("test", 8))
    photos = [f"{side}/{n}.jpg" for side, many in sides for n in range(many)]
    tables = {"info": _rows(photos), "sizes": _others("width", photos[:98])}
    laid = lay_out(put(tmp_path, *photos[:98], **tables))
    assert laid.told == "98 photos. Left out: sizes.csv (info.csv has the labels)"


def test_rows_on_photos_that_did_not_come_make_no_table_of_boxes(tmp_path: Path) -> None:
    photos = [f"place{n // 3}/{n}.jpg" for n in range(6)]
    rows = _rows(photos, "{name}") + "".join(f"gone{n % 9}.jpg,cat\n" for n in range(20))
    assert lay_out(put(tmp_path, *photos, info=rows)).told == "6 photos"


def test_photos_of_one_name_in_many_folders_make_no_table_of_boxes(tmp_path: Path) -> None:
    """Each patient counts from 0, and one row stands there twice."""
    photos = [f"patient{p}/{n}.jpg" for p in range(5) for n in range(5)]
    home = put(tmp_path, *photos, info=_rows([*photos, photos[0]]))
    for one in photos:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert laid.told == "25 photos"
    assert sum(labels(laid).values()) == 24


def test_a_table_about_no_photo_is_not_called_one_about_the_test_photos(tmp_path: Path) -> None:
    scores = "model,score\nsmall,0.91\nbig,0.94\n"
    laid = lay_out(put(tmp_path, *under("train"), "test/9.jpg", test_scores=scores))
    assert laid.told == "6 photos. Left out: test (1 photo, without labels)"


@pytest.mark.parametrize("name", ["train", "labels"])
@pytest.mark.parametrize("many", [9, 10])
def test_a_table_of_the_test_side_labels_no_train_photo(
    tmp_path: Path, name: str, many: int
) -> None:
    """Both sides count from 0, and no rule sees the label of the train photos. One photo of the
    test side can be missing."""
    photos = [*(f"train/{n}.jpg" for n in range(12)), *(f"test/{n}.jpg" for n in range(9))]
    its = "id,label\n" + "".join(f"{n},{'cd'[n % 2]}\n" for n in range(many))
    ours = "id,bird,place\n" + "".join(f"{n},{n % 3},{n % 4}\n" for n in range(12))
    laid = lay_out(put(tmp_path, *photos, test__labels=its, **{name: ours}))
    left = "test (9 photos, listed in a table of their own)"
    assert (
        laid.told
        == f"12 photos. Left out: {left}; test/labels.csv (about photos that are left out)"
    )
    with pytest.raises(linking.LinkError, match="no rule links them"):
        labels(laid)


@pytest.mark.parametrize("table", ["image,w,h\n", "file_name,label\n"])
def test_the_table_with_the_labels_keeps_its_place_before_one_of_its_name(
    tmp_path: Path, table: str
) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(6)), *(f"test/b{n}.jpg" for n in range(4))]
    wide = table.count(",")
    its = table + "".join(f"b{n}.jpg{',9' * wide}\n" for n in range(4))
    laid = lay_out(
        put(tmp_path, *photos, train__labels=_rows(photos[:6], "{name}"), test__labels=its)
    )
    assert labels(laid) == {"cat": 3, "dog": 3}


@pytest.mark.parametrize(
    ("name", "other"),
    [
        ("train", "depths"),
        ("train_labels", "patients"),
        ("labels", "test_sizes"),
        ("data__labels", "a"),
    ],
)
def test_of_two_tables_that_could_hold_labels_the_name_tells(
    tmp_path: Path, name: str, other: str
) -> None:
    photos = [f"images/a{n}.jpg" for n in range(6)]
    tables = {name: _rows(photos, "{name}", "has_cactus"), other: _others("size", photos)}
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert labels(laid) == {"cat": 3, "dog": 3}
    right = f"{name.replace('__', '/')}.csv"
    assert laid.told == f"6 photos. Left out: {other}.csv ({right} has the labels)"


@pytest.mark.parametrize("name", ["labels", "Labels", "images_labels", "train", "train_data"])
def test_folders_of_parts_do_not_win_against_a_table_that_is_called_like_the_labels(
    tmp_path: Path, name: str
) -> None:
    """It has three kinds, and there are two folders."""
    photos = [f"{part}/{part}{n}.jpg" for part in ("part_1", "part_2") for n in range(6)]
    rows = "image,bird\n" + "".join(
        f"{one.partition('/')[2]},{('owl', 'tit', 'jay')[n % 3]}\n" for n, one in enumerate(photos)
    )
    laid = lay_out(put(tmp_path, *photos, **{name: rows}))
    assert (labels(laid), laid.told) == ({"owl": 4, "tit": 4, "jay": 4}, "12 photos")


def test_folders_of_parts_do_not_win_against_a_column_that_is_called_like_a_class(
    tmp_path: Path,
) -> None:
    photos = [f"train/{part}/{part}{n}.jpg" for part in ("part_1", "part_2") for n in range(6)]
    rows = "image,label\n" + "".join(
        f"{one.rpartition('/')[2]},{('owl', 'tit', 'jay')[n % 3]}\n" for n, one in enumerate(photos)
    )
    laid = lay_out(put(tmp_path, *photos, "test/a.jpg", info=rows))
    assert labels(laid) == {"owl": 4, "tit": 4, "jay": 4}
    assert laid.told == "12 photos. Left out: test (1 photo, without a label in info.csv)"


@pytest.mark.parametrize(
    ("name", "rows"),
    [
        ("labels", _others("box", PETS)),  # another one for each photo
        ("train__visits", "image,visit\n" + "".join(f"{n}.jpg,{n % 3}\n" for n in range(6))),
    ],
)
def test_class_folders_win_against_a_table_that_is_no_label_table(
    tmp_path: Path, name: str, rows: str
) -> None:
    laid = lay_out(put(tmp_path, *under("train"), **{name: rows}))
    assert labels(laid) == {"cat": 3, "dog": 3}
    table = f"{name.replace('__', '/')}.csv"
    assert laid.told == f"6 photos. Left out: {table} (the folder names are the labels)"


@pytest.mark.parametrize(
    ("tables", "source"),
    [
        ({"labels": 4, "sizes": 10}, "labels"),  # the name counts more than how many it has
        ({"expert_labels": 4, "train": 10}, "train"),
        ({"some": 4, "most": 10}, "most"),
        ({"test_labels": 10, "train_labels": 10}, "train_labels"),
        ({"test_sizes": 10, "info": 9}, "info"),
    ],
)
def test_of_several_tables_the_one_that_can_hold_the_labels_counts(
    tmp_path: Path, tables: dict[str, int], source: str
) -> None:
    photos = [f"images/a{n}.jpg" for n in range(10)]
    its = {one: _rows(photos[:many], "{name}", "bird") for one, many in tables.items()}
    laid = lay_out(put(tmp_path, *photos, **its))
    (other,) = tables.keys() - {source}
    assert laid.told == f"10 photos. Left out: {other}.csv ({source}.csv has the labels)"


@pytest.mark.parametrize("column", ["label", "Label", "CLASS"])
def test_of_two_tables_the_one_with_a_column_called_like_a_class_counts(
    tmp_path: Path, column: str
) -> None:
    photos = [f"images/a{n}.jpg" for n in range(6)]
    tables = {"a": _others("size", photos), "b": _rows(photos, "{name}", column)}
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: a.csv (b.csv has the labels)"


@pytest.mark.parametrize("many", [6, 5])
def test_where_no_name_tells_which_table_has_the_labels_the_user_is_asked(
    tmp_path: Path, many: int
) -> None:
    photos = [f"images/a{n}.jpg" for n in range(6)]
    tables = {"one": _rows(photos[:many], "{name}", "has_cactus"), "two": _others("size", photos)}
    said = (
        "one.csv and two.csv name its photos, and no rule sees which one holds the labels. Name that "
        "table with --labels, --key and --target"
    )
    with pytest.raises(NoTable, match=f"^{said}$"):
        lay_out(put(tmp_path, *photos, **tables))


@pytest.mark.parametrize("test", [0, 9])
def test_of_two_label_tables_that_say_different_things_the_name_tells(
    tmp_path: Path, test: int
) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(36)), *(f"test/b{n}.jpg" for n in range(test))]
    sources = "image,category\n" + "".join(
        f"{one.partition('/')[2]},{'web' if n % 3 else 'phone'}\n" for n, one in enumerate(photos)
    )
    tables = {"sources": sources, "train": _rows(photos[:36], "{name}")}
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert labels(laid) == {"cat": 18, "dog": 18}
    assert "sources.csv (train.csv has the labels)" in laid.told
    # Where the names do not tell either, a person has to.
    tables["info"] = tables.pop("train")
    said = r"^info\.csv and sources\.csv label its photos in different ways, and no rule sees"
    with pytest.raises(NoTable, match=said):
        lay_out(put(tmp_path / "2", *photos, **tables))


@pytest.mark.parametrize("other", [0, 1])
def test_a_second_table_that_says_the_same_is_left_out(tmp_path: Path, other: int) -> None:
    """Nearly the same: one label in a hundred can be another one."""
    photos = [f"images/a{n}.jpg" for n in range(100)]
    rows = _rows(photos, "{name}")
    old = rows.replace("a7.jpg,cat", "a7.jpg,dog") if other else rows + "gone.jpg,cat\n"
    laid = lay_out(put(tmp_path, *photos, all=rows, old=old))
    assert labels(laid) == {"cat": 50, "dog": 50}
    assert laid.told == "100 photos. Left out: old.csv (all.csv has the labels)"


def test_of_two_tables_that_say_the_same_the_one_with_more_rows_counts(tmp_path: Path) -> None:
    """Each class counts from 0, so the smaller one has every name too."""
    photos = [f"{kind}/{n}.jpg" for kind in ("cat", "dog", "fox") for n in range(6)]
    rows = "image,label\n" + "".join(f"{one},{one[:3]}\n" for one in photos)
    some = "".join(rows.splitlines(keepends=True)[:13])
    home = put(tmp_path, *photos, checked=some, info=rows)
    for one in photos:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert labels(laid) == {"cat": 6, "dog": 6, "fox": 6}


def test_a_few_photos_that_an_expert_labelled_again_do_not_hide_the_others(tmp_path: Path) -> None:
    """One of them in another way, so a person has to say which table counts."""
    photos = [f"images/a{n}.jpg" for n in range(60)]
    again = _rows(photos[:12], "{name}").replace("a3.jpg,cat", "a3.jpg,dog")
    with pytest.raises(NoTable, match=r"^data\.csv and expert_labels\.csv label its photos"):
        lay_out(put(tmp_path, *photos, data=_rows(photos, "{name}"), expert_labels=again))


def test_a_table_called_train_can_name_a_few_of_the_photos(tmp_path: Path) -> None:
    """The others in its folder are the test photos."""
    photos = [f"images/a{n}.jpg" for n in range(60)]
    web = "image,width,category\n" + "".join(
        f"a{n}.jpg,9,{'web' if n % 3 else 'phone'}\n" for n in range(60)
    )
    laid = lay_out(put(tmp_path, *photos, train=_rows(photos[:20], "{name}"), info=web))
    assert laid.told == "60 photos. Left out: info.csv (train.csv has the labels)"


@pytest.mark.parametrize(
    ("places", "kinds"),
    [
        # Not one label is called like a folder.
        (("day1", "day2"), ("sick", "well")),
        # No rule can read a class folder with folders in it.
        (("sick/ann", "sick/ben", "well/cy", "well/di"), ("sick", "well")),
    ],
)
def test_a_table_on_a_part_of_the_photos_counts_where_the_folders_are_no_classes(
    tmp_path: Path, places: tuple[str, ...], kinds: tuple[str, str]
) -> None:
    photos = [f"{places[n % len(places)]}/a{n}.jpg" for n in range(40)]
    rows = "".join(f"a{n}.jpg,{kinds[n % 4 // 2]}\n" for n in range(12))
    laid = lay_out(put(tmp_path, *photos, info=f"image,label\n{rows}"))
    assert labels(laid) == dict.fromkeys(kinds, 6)
    # But not where no rule could join it, because some of its photos did not come.
    rows += "b1.jpg,sick\nb2.jpg,well\n"
    laid = lay_out(put(tmp_path / "2", *photos, info=f"image,label\n{rows}"))
    assert laid.told == "40 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("own", [True, False])
def test_a_table_with_codes_for_a_part_of_the_classes_does_not_take_their_place(
    tmp_path: Path, own: bool
) -> None:
    kinds = {"cat": "a" * own, "dog": "b" * own, "fox": "c" * own}
    photos = [f"{kind}/{name}{n}.jpg" for kind, name in kinds.items() for n in range(20)]
    rows = "".join(f"{'ab'[code] * own}{n}.jpg,{code}\n" for code in (0, 1) for n in range(8))
    home = put(tmp_path, *photos, train=f"image,label\n{rows}")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    laid = lay_out(home)
    assert labels(laid) == {"cat": 20, "dog": 20, "fox": 20}


@pytest.mark.parametrize("folder", ["images", "Data_Set", "photos/wild"])
def test_a_folder_called_images_is_no_class(tmp_path: Path, folder: str) -> None:
    """Also where neither the table nor its column is called like the labels."""
    photos = [f"{folder}/a{n}.jpg" for n in range(12)]
    rows = "image,tribe\n" + "".join(f"a{n}.jpg,{'xyz'[n % 3]}\n" for n in range(12))
    laid = lay_out(put(tmp_path, *photos, "extra/b1.jpg", "extra/b2.jpg", info=rows))
    assert labels(laid) == {"x": 4, "y": 4, "z": 4}
    assert laid.told == "12 photos. Left out: extra (2 photos, without a label in info.csv)"
    # A number for each photo is no kind.
    sizes = _others("width", photos)
    told = lay_out(put(tmp_path / "2", *photos, "extra/b1.jpg", "extra/b2.jpg", info=sizes)).told
    assert told == "14 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("above", ["", "train/"])
def test_a_table_can_tell_the_kinds_in_a_folder_of_the_rest(tmp_path: Path, above: str) -> None:
    kinds = {"cat": "cat", "dog": "dog", "fox": "rest", "owl": "rest"}
    photos = {f"{above}{top}/{kind}{n}.jpg": kind for kind, top in kinds.items() for n in range(4)}
    rows = "".join(f"{one.rpartition('/')[2]},{kind}\n" for one, kind in photos.items())
    laid = lay_out(put(tmp_path, *photos, "test/1.jpg", info=f"image,label\n{rows}"))
    assert labels(laid) == dict.fromkeys(kinds, 4)


def test_where_no_rule_can_read_the_folders_a_table_on_a_part_of_the_photos_counts(
    tmp_path: Path,
) -> None:
    photos = [f"data/{'x/' if n % 4 else ''}a{n}.jpg" for n in range(12)]
    others = [f"data/raw/b{n}.jpg" for n in range(20)]
    some = {"info": _rows(photos, "{name}"), "sizes": _others("width", photos)}
    laid = lay_out(put(tmp_path, *photos, *others, "figures/a/b.png", "figures/a/c.png", **some))
    assert labels(laid) == {"cat": 6, "dog": 6}
    with pytest.raises(linking.LinkError):  # a width is no label
        labels(lay_out(put(tmp_path / "2", *photos, *others, "b/a/b.png", sizes=some["sizes"])))


def test_a_width_is_not_the_label_where_another_table_has_some(tmp_path: Path) -> None:
    """Too few for the photos in class folders, and most of its own did not come."""
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(20)]
    some = [f"{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(14, 24)]
    rows = "".join(f"{one},{one[:3]}\n" for one in some)
    sizes = "image,width\n" + "".join(
        f"{one.split('/')[1]},{(64, 128)[n % 3 % 2]}\n" for n, one in enumerate(photos)
    )
    laid = lay_out(put(tmp_path, *photos, info=f"image,label\n{rows}", sizes=sizes))
    assert labels(laid) == {"cat": 20, "dog": 20}


def test_a_table_called_labels_with_a_score_goes_before_a_category_of_something_else(
    tmp_path: Path,
) -> None:
    photos = [f"images/a{n}.jpg" for n in range(20)]
    web = "image,category\n" + "".join(
        f"a{n}.jpg,{'web' if n % 3 else 'phone'}\n" for n in range(20)
    )
    scores = "image,score\n" + "".join(f"a{n}.jpg,{n % 5}\n" for n in range(20))
    laid = lay_out(put(tmp_path, *photos, info=web, labels=scores))
    assert laid.told == "20 photos. Left out: info.csv (labels.csv has the labels)"
    people = scores.replace("score", "age")
    laid = lay_out(put(tmp_path / "2", *photos, info=web, train_people=people))
    assert laid.told == "20 photos. Left out: train_people.csv (info.csv has the labels)"


@pytest.mark.parametrize("first", ["image_path", "mask_path"])
def test_a_column_with_the_masks_does_not_name_the_photos(tmp_path: Path, first: str) -> None:
    """Each mask is called like its photo, so the run asks. It does not learn from the masks."""
    photos = [f"images/x{n}.jpg" for n in range(40)]
    masks = [one.replace("images", "masks") for one in photos]
    # Two photos of the table did not come.
    both = list(zip(photos, masks, strict=True))
    both += [(f"images/y{n}.jpg", f"masks/y{n}.jpg") for n in range(2)]
    order = (0, 1) if first == "image_path" else (1, 0)
    rows = "".join(f"{its[order[0]]},{its[order[1]]},{'cd'[n % 2]}\n" for n, its in enumerate(both))
    head = ",".join(("image_path", "mask_path")[x] for x in order)
    home = put(tmp_path, *photos, *masks, info=f"{head},label\n{rows}")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    inv = linking.inventory(lay_out(home).folder)
    with pytest.raises(
        linking.LinkError, match="both name the images but point at different files"
    ):
        linking.plan(inv)


def test_a_few_checked_photos_do_not_go_before_the_table_of_all(tmp_path: Path) -> None:
    photos = [f"train/a{n}.jpg" for n in range(50)]
    tables = {
        "train": _rows(photos, "{name}", "level"),
        "experts": _rows(photos[:8], "{name}", "diagnosis"),
    }
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert labels(laid) == {"cat": 25, "dog": 25}
    assert laid.told == "50 photos. Left out: experts.csv (train.csv has the labels)"


def test_a_list_of_the_classes_is_no_second_opinion_on_photos_called_by_numbers(
    tmp_path: Path,
) -> None:
    photos = [
        f"{side}/{n}.jpg" for side, a in (("train", 0), ("test", 12)) for n in range(a, a + 12)
    ]
    kinds = "class_id,class_name\n0,cat\n1,dog\n2,fox\n"
    laid = lay_out(put(tmp_path, *photos, classes=kinds, info=_rows(photos, "{name}")))
    assert labels(laid) == {"cat": 6, "dog": 6, "cat held back": 6, "dog held back": 6}
    assert laid.told == "24 photos. Left out: classes.csv (info.csv has the labels)"


def test_a_list_of_the_classes_alone_labels_no_photo(tmp_path: Path) -> None:
    """Beside a table of boxes, and the photos are called by the numbers of the classes."""
    photos = [f"images/{n}.jpg" for n in range(20)]
    boxes = "image,class_id,x\n" + "".join(f"{n // 3}.jpg,{n % 3},{n}\n" for n in range(60))
    kinds = "class_id,class_name\n0,cat\n1,dog\n2,fox\n"
    laid = lay_out(put(tmp_path, *photos, boxes=boxes, classes=kinds))
    assert laid.told == "20 photos. Left out: classes.csv (another text in each row)"


def test_a_table_that_no_rule_can_join_goes_before_none_that_says_something_else(
    tmp_path: Path,
) -> None:
    """Both sides count from 0 and it has no paths. So no rule can join it, and the run says so. Of
    two that say the same the one that can be joined is used."""
    photos = [f"{side}/{n}.jpg" for side in ("train", "test") for n in range(12)]
    whole = _rows(photos, "{name}")
    patients = "image,patient\n" + "".join(f"{n}.jpg,p{n // 2}\n" for n in range(12))
    laid = lay_out(put(tmp_path, *photos, labels=whole, patients=patients))
    assert "patients.csv (labels.csv has the labels)" in laid.told
    with pytest.raises(linking.LinkError, match=r"labels\.csv looks like the label table"):
        labels(laid)
    laid = lay_out(put(tmp_path / "2", *photos, info=whole, more=_rows(photos[:12], "{name}")))
    assert labels(laid) == {"cat": 6, "dog": 6}
    assert "info.csv (more.csv has the labels)" in laid.told


@pytest.mark.parametrize("name", ["labels", "info"])
def test_a_small_table_beside_the_whole_one_is_left_out(tmp_path: Path, name: str) -> None:
    """The whole one has a row for a photo that did not come, so the small one fits better."""
    photos = [f"images/a{n}.jpg" for n in range(50)]
    whole = _rows([*photos, "images/gone.jpg"], "{name}")
    tables = {name: whole, "expert": _rows(photos[:10], "{name}")}
    laid = lay_out(put(tmp_path, *photos, **tables))
    assert sum(labels(laid).values()) == 50
    assert laid.told == f"50 photos. Left out: expert.csv ({name}.csv has the labels)"


# ─── tables and class folders ─────────────────────────────────────────────


def test_beside_class_folders_of_one_side_a_table_of_two_columns_has_the_labels(
    tmp_path: Path,
) -> None:
    """The folder rules take it so too. The screen names the table and shows its classes."""
    rows = "image,view\n" + "".join(f"{n}.jpg,{'front' if n % 2 else 'side'}\n" for n in range(6))
    laid = lay_out(put(tmp_path, *under("train"), "test/9.jpg", info=rows))
    assert labels(laid) == {"front": 3, "side": 3}


def test_photos_called_alike_on_both_sides_do_not_speak_against_the_class_folders(
    tmp_path: Path,
) -> None:
    """The table is about two of three classes, and a test photo of the third has a name in it."""
    photos = [f"train/{'cdf'[n // 8]}at/{n}.jpg" for n in range(24)]
    photos += [f"test/{'cdf'[n // 2]}at/{n}.jpg" for n in range(6)]
    rows = "image,label\n" + "".join(
        f"{one.rpartition('/')[2]},{one.split('/')[1]}\n" for one in photos if "fat" not in one
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert laid.told == "30 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize(
    ("places", "sick"),
    [
        (2, lambda n: n % 5 < 3 if n % 2 else n % 5 > 2),
        (2, lambda n: n == 0),
        (3, lambda n: n % 3),
    ],
    ids=["more in one place", "one of them all", "all in two places of three"],
)
def test_folders_that_a_table_contradicts_are_not_taken_for_the_classes(
    tmp_path: Path, places: int, sick: Callable[[int], bool]
) -> None:
    """Photos from some places on both sides, and a table with who is sick for the train side."""
    photos = [
        f"{side}/place{n % places}/{side}{n}.jpg"
        for side, many in (("train", 120), ("test", 9))
        for n in range(many)
    ]
    rows = "image,label\n" + "".join(
        f"train{n}.jpg,{'sick' if sick(n) else 'well'}\n" for n in range(120)
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert {*labels(laid)} == {"sick", "well"}
    assert laid.told == "120 photos. Left out: test (9 photos, without a label in info.csv)"
    # Where neither the table nor its column is called like a label, it can be about something else.
    said = r"^info\.csv says something else than the names of the folders, and no rule sees which"
    with pytest.raises(NoTable, match=said):
        lay_out(put(tmp_path / "2", *photos, info=rows.replace("label", "view")))
    laid = lay_out(put(tmp_path / "3", *photos, labels=rows.replace("label", "view")))
    assert {*labels(laid)} == {"sick", "well"}
    # An amount is not called like a label, whatever the table is called.
    ages = "image,Age,sex\n" + "".join(f"train{n}.jpg,{20 + n % 9},{n % 2}\n" for n in range(120))
    with pytest.raises(NoTable, match=said.replace("info", "train")):
        lay_out(put(tmp_path / "4", *photos, train=ages))


_THREE = [
    f"{side}/place{n % 3}/{side}{n}.jpg"
    for side, many in (("train", 24), ("test", 9))
    for n in range(many)
]


@pytest.mark.parametrize(
    "rows",
    [
        "image,label\n" + "".join(f"train{n}.jpg,{n % 3}\n" for n in range(23)),
        "image,label\n" + "".join(f"test{n}.jpg,{n % 3}\n" for n in range(9)),
        "image,a,b,c\n"
        + "".join(
            f"train{n}.jpg,{int(n % 3 == 0)},{int(n % 3 == 1)},{int(n % 3 == 2)}\n"
            for n in range(24)
        ),
        # A photo of two places has this name, and nobody knows which one is meant.
        "image,label\n"
        + "".join(f"train{n}.jpg,{n % 3}\n" for n in range(24))
        + "same.jpg,2\n" * 9,
    ],
    ids=["with a gap", "of the test side", "a column for each class", "a name in two places"],
)
def test_a_table_that_says_what_the_folders_say_is_left_out(tmp_path: Path, rows: str) -> None:
    home = put(tmp_path, *_THREE, "train/place0/same.jpg", "train/place1/same.jpg", info=rows)
    laid = lay_out(home)
    assert labels(laid) == {
        **{"place0": 9, "place1": 9, "place2": 8},
        **{f"place{n} held back": 3 for n in range(3)},
    }
    assert laid.told == "35 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize(
    ("other", "its"), [(1, {"cat": 49, "dog": 51}), (4, {"cat": 46, "dog": 54})]
)
def test_a_table_that_moves_some_photos_to_another_class_has_the_labels(
    tmp_path: Path, other: int, its: dict[str, int]
) -> None:
    """Somebody can have set them right."""
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(50)]
    rows = "image,label\n" + "".join(
        f"{one.partition('/')[2]},{'dog' if n < other else one[:3]}\n"
        for n, one in enumerate(photos)
    )
    assert labels(lay_out(put(tmp_path, *photos, info=rows))) == its
    # On both sides the names of the folders are the labels, and a few rows do not change that.
    both = [
        *(f"train/{one}" for one in photos),
        *(f"test/{kind}/t{kind}.jpg" for kind in ("cat", "dog")),
    ]
    told = lay_out(put(tmp_path / "2", *both, info=rows)).told
    assert told.startswith("102 photos" if other == 1 else "100 photos")


def test_a_few_names_that_stand_in_two_class_folders_do_not_count(tmp_path: Path) -> None:
    photos = [f"{kind}/{n}.jpg" for kind, a in (("cat", 0), ("dog", 4)) for n in range(a, a + 6)]
    rows = "image,label\n" + "".join(
        f"{one.partition('/')[2]},{int('dog' in one)}\n" for one in photos
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"cat": 6, "dog": 6}
    assert laid.told == "12 photos. Left out: info.csv (the folder names are the labels)"


def test_numbered_photos_on_both_sides_are_no_contradiction(tmp_path: Path) -> None:
    """Each name stands in the table twice, and some photos of a name are of two kinds."""
    both = [(f"train/{'cd'[n % 2]}/{n}.jpg", "cd"[n % 2]) for n in range(40)]
    both += [
        (f"test/{'cd'[(n + (n < 5)) % 2]}/{n}.jpg", "cd"[(n + (n < 5)) % 2]) for n in range(20)
    ]
    rows = "image,label\n" + "".join(f"{one.rpartition('/')[2]},{kind}\n" for one, kind in both)
    laid = lay_out(put(tmp_path, *(one for one, _ in both), info=rows))
    assert laid.told == "60 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("column", ["label", "grade"])
def test_a_table_about_less_than_half_of_them_does_not_count_against_class_folders(
    tmp_path: Path, column: str
) -> None:
    photos = [f"train/{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(10)]
    laid = lay_out(put(tmp_path, *photos, checked=_rows(photos[::3], "{name}", column)))
    assert labels(laid) == {"cat": 10, "dog": 10}
    assert laid.told == "20 photos. Left out: checked.csv (the folder names are the labels)"


def test_class_folders_label_more_photos_than_a_table_that_says_the_same_of_some(
    tmp_path: Path,
) -> None:
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(10)]
    rows = "image,label\n" + "".join(
        f"{one.partition('/')[2]},{one[:3].upper()}\n" for one in photos[3:17]
    )
    laid = lay_out(put(tmp_path, *photos, labels=rows))
    assert labels(laid) == {"cat": 10, "dog": 10}
    assert laid.told == "20 photos. Left out: labels.csv (the folder names are the labels)"


def test_a_table_about_a_few_photos_of_one_folder_does_not_hide_the_others(tmp_path: Path) -> None:
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(10)]
    laid = lay_out(put(tmp_path, *photos, checked=_rows(photos[:4], "{name}")))
    assert labels(laid) == {"cat": 10, "dog": 10}
    assert laid.told == "20 photos. Left out: checked.csv (the folder names are the labels)"


def test_a_table_that_labels_the_test_photos_too_stays_though_a_few_rows_are_missing(
    tmp_path: Path,
) -> None:
    photos = [f"train/{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(10)]
    more = [f"test/{'cd'[n % 2]}{n}.jpg" for n in range(4)]
    rows = "image,label\n" + "".join(
        f"{one.split('/')[2]},{one.split('/')[1]}\n" for one in photos[:18]
    )
    rows += "".join(f"{one.split('/')[1]},{'cat' if '/c' in one else 'dog'}\n" for one in more)
    laid = lay_out(put(tmp_path, *photos, *more, info=rows))
    assert labels(laid) == {"cat": 10, "dog": 8, "cat held back": 2, "dog held back": 2}


def test_of_a_table_for_each_side_the_one_of_the_train_photos_has_the_labels(
    tmp_path: Path,
) -> None:
    """Both sides have the same file names."""
    photos = {side: [f"{side}/{n}.jpg" for n in range(6)] for side in ("train", "test")}
    tables = {f"{side}_labels": _rows(its, "{name}") for side, its in photos.items()}
    laid = lay_out(put(tmp_path, *photos["train"], *photos["test"], **tables))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == (
        "6 photos. Left out: test (6 photos, listed in a table of their own); "
        "test_labels.csv (train_labels.csv has the labels)"
    )


def test_a_table_on_test_photos_is_no_second_opinion_on_train_photos_of_their_names(
    tmp_path: Path,
) -> None:
    photos = [*(f"train/{n}.jpg" for n in range(12)), *(f"test/{n}.jpg" for n in range(6))]
    other = "image,label\n" + "".join(f"{n}.jpg,{'dog' if n % 2 else 'cat'}\n" for n in range(6))
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos[:12], "{name}"), more=other))
    assert labels(laid) == {"cat": 6, "dog": 6}
    assert "more.csv (info.csv has the labels)" in laid.told


def test_a_row_of_a_train_photo_labels_no_test_photo_of_that_name(tmp_path: Path) -> None:
    rows = _rows([f"train/{n}.jpg" for n in range(42)])
    photos = [f"{'train' if n < 40 else 'test'}/{n}.jpg" for n in range(42)]
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"cat": 20, "dog": 20}
    assert laid.told == "40 photos. Left out: test (2 photos, without a label in info.csv)"


def test_a_test_folder_stays_only_if_each_table_that_could_hold_the_labels_names_it(
    tmp_path: Path,
) -> None:
    """Else the one with the labels, which no rule sees, can be the one that does not."""
    photos = _sides(val=0)
    rows = "image,bird,place\n" + "".join(
        f"{one},{n % 2},{n % 3}\n" for n, one in enumerate(photos[:6])
    )
    laid = lay_out(put(tmp_path, *photos, info=rows, sizes=_others("w,h", photos)))
    assert laid.told == "6 photos. Left out: test (4 photos, without labels)"


_SIDES = {"train": 9, "test": 4, "val": 4}


def test_rows_of_one_test_folder_label_no_photo_of_another(tmp_path: Path) -> None:
    """All three have the same file names, and the table has the paths."""
    train, test, val = ([f"{side}/{n}.jpg" for n in range(many)] for side, many in _SIDES.items())
    laid = lay_out(put(tmp_path, *train, *test, *val, info=_rows([*train, *val])))
    assert labels(laid) == {"cat": 4, "dog": 5, "cat held back": 2, "dog held back": 2}
    assert laid.told == "13 photos. Left out: test (4 photos, without a label in info.csv)"


@pytest.mark.parametrize(("name", "test"), [("more", 9), ("val__labels", 9), ("val__labels", 6)])
def test_a_table_lists_the_photos_of_one_folder_where_two_call_them_alike(
    tmp_path: Path, name: str, test: int
) -> None:
    """The one of which it names more, and its own name tells where they have as many."""
    photos = [f"{side}/{n}.jpg" for side, many in (("test", test), ("val", 6)) for n in range(many)]
    photos += [f"train/{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(3)]
    its = "id,label\n" + "".join(f"{n},{n % 2}\n" for n in range(6))
    told = lay_out(put(tmp_path, *photos, **{name: its})).told
    assert f"test ({test} photos, without labels)" in told
    assert "val (6 photos, listed in a table of their own)" in told


@pytest.mark.parametrize(
    ("many", "why"), [(6, "listed in a table of their own"), (4, "without labels")]
)
def test_a_table_lists_the_photos_of_a_folder_if_it_names_the_most_of_them(
    tmp_path: Path, many: int, why: str
) -> None:
    photos = [f"test/b{n}.jpg" for n in range(10)]
    home = put(tmp_path, *under("train"), *photos, more=_rows(photos[:many], "{name}"))
    assert f"test (10 photos, {why})" in lay_out(home).told


def test_a_table_about_train_photos_does_not_list_test_photos_of_the_same_names(
    tmp_path: Path,
) -> None:
    photos = [f"train/{n}.jpg" for n in range(6)]
    laid = lay_out(
        put(tmp_path, *photos, *(f"test/{n}.jpg" for n in range(6)), info=_rows(photos, "{name}"))
    )
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert laid.told == "6 photos. Left out: test (6 photos, without a label in info.csv)"


def test_of_two_columns_with_names_of_photos_the_one_with_more_of_them_counts(
    tmp_path: Path,
) -> None:
    photos = [f"{'train' if n < 12 else 'test'}/{n}.jpg" for n in range(18)]
    rows = "no,image,label\n" + "".join(f"{n % 2},{n}.jpg,{'cd'[n % 2]}\n" for n in range(18))
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"c": 6, "d": 6, "c held back": 3, "d held back": 3}


def test_a_column_with_file_names_of_a_few_photos_does_not_hide_the_one_with_all(
    tmp_path: Path,
) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(8)), *(f"test/b{n}.jpg" for n in range(4))]
    rows = "like,image,label\n" + "".join(
        f"a{n % 2}.jpg,{one.split('/')[1].removesuffix('.jpg')},{'cd'[n % 2]}\n"
        for n, one in enumerate(photos)
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"c": 4, "d": 4, "c held back": 2, "d held back": 2}


def test_a_column_for_each_class_goes_before_a_table_of_sizes(tmp_path: Path) -> None:
    photos = [f"a{n}.jpg" for n in range(6)]
    rows = "image,owl,tit\n" + "".join(
        f"{one},{n % 2},{1 - n % 2}\n" for n, one in enumerate(photos)
    )
    laid = lay_out(put(tmp_path, *photos, birds=rows, sizes=_others("size", photos)))
    assert labels(laid) == {"owl": 3, "tit": 3}
    assert laid.told == "6 photos. Left out: sizes.csv (birds.csv has the labels)"


def test_a_table_of_pixels_does_not_hide_the_column_with_the_photos(tmp_path: Path) -> None:
    """Each pixel is a number, and so is the name of each photo."""
    photos = [f"{'train' if n < 20 else 'test'}/{n}.png" for n in range(30)]
    names = [f"pixel{n}" for n in range(200)]
    rows = [[*(str((n * k) % 7) for k in range(200)), f"{n}.png", "cd"[n % 2]] for n in range(30)]
    table = "\n".join(map(",".join, [[*names, "file", "label"], *rows]))
    laid = lay_out(put(tmp_path, *photos, pixels=table))
    assert labels(laid) == {"c": 10, "d": 10, "c held back": 5, "d held back": 5}


def test_a_column_of_masks_does_not_hide_the_one_with_the_photos(tmp_path: Path) -> None:
    """Most of the scans have a mask, and only the masks are written with their ending."""
    photos = [f"{'cd'[n % 2]}/scan{n}.jpg" for n in range(20)]
    masks = [f"masks/drawn{n}.png" for n in range(14)]
    rows = "scan,mask,label\n" + "".join(
        f"scan{n},{f'drawn{n}.png' if n < 14 else ''},{'cd'[n % 2]}\n" for n in range(20)
    )
    laid = lay_out(put(tmp_path, *photos, *masks, info=rows))
    assert labels(laid) == {"c": 10, "d": 10}


def test_a_table_of_the_train_side_confirms_the_folders_of_both(tmp_path: Path) -> None:
    """Both sides count from 0, the same number is of another class there, and its labels are
    numbers too."""
    kinds = {"train": ("cat", "dog"), "test": ("dog", "cat")}
    photos = [f"{side}/{kinds[side][n % 2]}/{n}.jpg" for side in kinds for n in range(12)]
    rows = "image,label\n" + "".join(f"{n}.jpg,{n % 2}\n" for n in range(12))
    home = put(tmp_path, *photos, info=rows)
    for one in photos:
        (home / one).write_text(one)
    assert lay_out(home).told == ("24 photos. Left out: info.csv (the folder names are the labels)")


def test_the_numbers_of_the_rows_do_not_speak_against_the_class_folders(tmp_path: Path) -> None:
    photos = [f"{'cd'[n % 2]}/{n}.jpg" for n in range(40)]
    names = [n if n % 10 else n + 100 for n in sorted(range(40), key=lambda n: (n % 3, n))]
    rows = ",id,label\n" + "".join(f"{n},{one},{'cd'[one % 2]}\n" for n, one in enumerate(names))
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert laid.told == "40 photos. Left out: info.csv (the folder names are the labels)"


def test_a_column_without_a_name_is_not_taken_for_the_photos_beside_another_one(
    tmp_path: Path,
) -> None:
    """pandas writes the numbers of the rows so, and a few photos of the table did not come."""
    photos = [f"images/{n}.jpg" for n in range(40)]
    names = [n if n % 10 else n + 100 for n in reversed(range(40))]
    rows = ",image,label\n" + "".join(
        f"{n},{one}.jpg,{'cd'[one % 2]}\n" for n, one in enumerate(names)
    )
    laid = lay_out(put(tmp_path, *photos, "test/a.jpg", info=rows))
    assert labels(laid) == {"c": 16, "d": 20}
    # As numbers too. But those of a column called id can be about something else.
    rows = rows.replace(".jpg", "")
    assert labels(lay_out(put(tmp_path / "3", *photos, info=rows))) == {"c": 16, "d": 20}
    laid = lay_out(put(tmp_path / "4", *photos, info=rows.replace("image", "id")))
    with pytest.raises(
        linking.LinkError, match="both name the images but point at different files"
    ):
        labels(laid)
    # It can be the only one that names them.
    rows = ",label\n" + "".join(f"{n},{n % 2}\n" for n in range(40))
    assert labels(lay_out(put(tmp_path / "2", *photos, info=rows))) == {"0": 20, "1": 20}


def test_a_column_that_counts_the_rows_is_not_taken_for_the_photos(tmp_path: Path) -> None:
    """Each of its numbers is the name of a photo too, but of another one."""
    photos = [f"{'train' if n < 12 else 'test'}/{'cd'[n % 2]}/{n}.jpg" for n in range(18)]
    rows = "id,image,label\n" + "".join(
        f"{n},{one.rpartition('/')[2]},{one.split('/')[1]}\n"
        for n, one in enumerate(sorted(photos))
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == {"c": 6, "d": 6, "c held back": 3, "d held back": 3}
    assert laid.told == "18 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("other", ["http://a.b/{}", "{}"])
def test_a_column_that_names_photos_by_chance_goes_behind_one_of_file_names(
    tmp_path: Path, other: str
) -> None:
    """Some photos of the table did not come, so the other one finds more."""
    photos = [f"{'cd'[n % 2]}/{n}.jpg" for n in range(60)]
    rows = "".join(
        f"{other.format(n)},{one}.jpg,{'cd'[one % 2]}\n"
        for n, one in enumerate(sorted(range(30, 70), key=lambda n: (n % 3, n)))
    )
    laid = lay_out(put(tmp_path, *photos, info=f"place,image,label\n{rows}"))
    assert laid.told == "60 photos. Left out: info.csv (the folder names are the labels)"


def test_the_numbers_of_the_rows_name_the_photos_where_no_other_column_does(tmp_path: Path) -> None:
    """The legs name five photos by chance."""
    photos = [f"images/{n}.jpg" for n in range(40)]
    info = ",legs,label\n" + "".join(f"{n},{n % 5},{'cd'[n % 2]}\n" for n in range(40))
    sizes = "image,width\n" + "".join(f"{n}.jpg,{100 + n % 3}\n" for n in range(40))
    laid = lay_out(put(tmp_path, *photos, info=info, sizes=sizes))
    assert laid.told == "40 photos. Left out: sizes.csv (info.csv has the labels)"
    assert labels(laid) == {"c": 20, "d": 20}


@pytest.mark.parametrize("ending", [".jpg", ""])
def test_the_numbers_of_the_rows_do_not_stand_for_paths_that_end_alike(
    tmp_path: Path, ending: str
) -> None:
    """Each class counts its photos from 0, and the test photos have the numbers of all rows."""
    photos = [f"train/{kind}/{n}.jpg" for kind in "abcde" for n in range(20)]
    rows = "".join(
        f"{n},{one.removesuffix('.jpg')}{ending},{one.split('/')[1]}\n"
        for n, one in enumerate(photos)
    )
    home = put(tmp_path, *photos, *(f"test/{n}.jpg" for n in range(100)))
    (home / "info.csv").write_text(f",path,label\n{rows}")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    assert lay_out(home).told == (
        "100 photos. Left out: test (100 photos, without labels); info.csv (the folder names are "
        "the labels)"
    )


def test_a_test_folder_beside_the_classes_is_no_class_for_a_table_of_sizes(tmp_path: Path) -> None:
    photos = [*PETS, "test/8.jpg", "test/9.jpg"]
    sizes = "image,width,height\n" + "".join(f"{one},{n},9\n" for n, one in enumerate(photos))
    laid = lay_out(put(tmp_path, *photos, sizes=sizes))
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert "test (2 photos, without labels)" in laid.told


def test_a_table_of_the_train_photos_can_say_dev_in_its_name(tmp_path: Path) -> None:
    photos = [f"images/a{n}.jpg" for n in range(6)]
    laid = lay_out(
        put(tmp_path, *photos, "test_images/b1.jpg", dev__labels=_rows(photos, "{name}"))
    )
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert (
        laid.told == "6 photos. Left out: test_images (1 photo, without a label in dev/labels.csv)"
    )
    # With a second one that has some of them nobody can say that they are left out.
    home = put(
        tmp_path / "2",
        *photos,
        "test_images/b1.jpg",
        train=_rows(photos, "{name}"),
        valid=_rows(photos[:2], "{name}"),
    )
    laid = lay_out(home)
    assert labels(laid) == {"cat": 3, "dog": 3}
    assert "valid.csv (train.csv has the labels)" in laid.told


def test_of_two_train_folders_that_are_called_alike_the_bigger_one_counts(tmp_path: Path) -> None:
    photos = [f"trainingSample/{k}/s{k}{n}.jpg" for k in "ab" for n in range(2)]
    photos += [f"trainingSet/{k}/{k}{n}.jpg" for k in "ab" for n in range(9)]
    laid = lay_out(put(tmp_path, *photos, "testSet/1.jpg"))
    assert labels(laid) == {"a": 9, "b": 9}
    assert "trainingSample (4 photos, one train folder is enough)" in laid.told


def test_more_masks_than_photos_are_not_the_photos_to_learn_from(tmp_path: Path) -> None:
    masks = [f"train_masks/{kind}/m{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(9)]
    laid = lay_out(put(tmp_path, *under("train_images"), *masks, *under("test_images")))
    assert laid.told == "12 photos. Left out: train_masks (18 photos, one train folder is enough)"


def test_of_two_test_folders_that_are_called_alike_the_bigger_one_counts(tmp_path: Path) -> None:
    photos = [*under("train"), "test_1/cat/8.jpg", "test_1/dog/9.jpg", *under("test_2")]
    laid = lay_out(put(tmp_path, *photos))
    assert laid.told == "12 photos. Left out: test_1 (2 photos, one test folder is enough)"


@pytest.mark.parametrize(
    ("train", "many", "told"),
    [
        (6, 6, "16 photos"),
        # No rule could join the table without its rows on these.
        (6, 4, "16 photos"),
        (40, 4, "40 photos. Left out: test (10 photos, only 4 with a label)"),
    ],
)
def test_a_test_folder_of_which_a_table_labels_the_most_photos_is_the_split(
    tmp_path: Path, train: int, many: int, told: str
) -> None:
    photos = [*(f"train/a{n}.jpg" for n in range(train)), *(f"test/b{n}.jpg" for n in range(10))]
    laid = lay_out(put(tmp_path, *photos, info=_rows(photos[: train + many], "{name}")))
    assert laid.told == told
    found = labels(laid)
    assert sum(found.values()) == train + many * (told == "16 photos")


@pytest.mark.parametrize("named", ["{path}", "{name}"])
def test_where_both_sides_count_from_zero_only_a_path_tells_a_test_photo(
    tmp_path: Path, named: str
) -> None:
    """By its number such a row can be about a train photo that did not come."""
    photos = [
        f"{side}/{n}.jpg" for side, many in (("train", 12), ("test", 16)) for n in range(many)
    ]
    labelled = [*photos[:12], *photos[-4:]]
    laid = lay_out(put(tmp_path, *photos, info=_rows(labelled, named)))
    if named == "{path}":
        assert labels(laid) == {"cat": 6, "dog": 6, "cat held back": 2, "dog held back": 2}
    else:
        assert "test (16 photos, only 4 with a label)" in laid.told


def test_a_test_folder_can_lack_a_class(tmp_path: Path) -> None:
    laid = lay_out(put(tmp_path, *under("train"), "train/owl/7.jpg", *under("test")))
    assert laid.told == "13 photos"
    assert labels(laid)["owl"] == 1


def test_two_tables_on_other_photos_are_not_one_for_the_other(tmp_path: Path) -> None:
    """No rule joins them, so the run says so, and does not learn from one half in silence."""
    photos = [f"images/a{n}.jpg" for n in range(12)]
    halves = {"one": _rows(photos[:6], "{name}"), "two": _rows(photos[6:], "{name}")}
    laid = lay_out(put(tmp_path, *photos, **halves))
    assert laid.told == "12 photos"
    with pytest.raises(linking.LinkError, match=r"one\.csv and two\.csv both link the images"):
        labels(laid)


def test_of_two_train_folders_the_one_that_is_called_just_so_counts(tmp_path: Path) -> None:
    names = [f"new_train/{name.replace('.', '_new.')}" for name in PETS]
    laid = lay_out(put(tmp_path, *names, *under("train")))
    assert laid.told == "6 photos. Left out: new_train (6 photos, one train folder is enough)"


def test_of_two_train_folders_the_one_with_labels_counts(tmp_path: Path) -> None:
    more = [f"train_extra/x{n}.jpg" for n in range(9)]
    laid = lay_out(put(tmp_path, *more, *under("train_sorted"), *under("test")))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 3, "dog held back": 3}


def test_without_photos_there_is_nothing_to_lay_out(tmp_path: Path) -> None:
    with pytest.raises(NoTable, match=r"^there are no photos in it$"):
        lay_out(put(tmp_path, labels="a,b\n1,2\n"))


def _counted(folders: str, labels: str, column: str) -> dict[str, str]:
    """Photos that are called 0.jpg, 1.jpg and so on in each folder, and a table by those names."""
    its = zip(folders.split(), labels.split(), (8, 12, 10), strict=True)
    rows = [(f"{folder}/{n}.jpg", label) for folder, label, many in its for n in range(many)]
    table = f"image,{column}\n" + "".join(
        f"{one.rpartition('/')[2]},{label}\n" for one, label in rows
    )
    return {**{one: one for one, _ in rows}, "info.csv": table}


@pytest.mark.parametrize("column", ["label", "kind"])
@pytest.mark.parametrize("above", ["", "train/"])
@pytest.mark.parametrize("folders", ["cat dog fox", "Red_cat Dog Fox"])
def test_where_each_class_counts_its_photos_from_zero_the_names_of_the_labels_tell(
    tmp_path: Path, above: str, column: str, folders: str
) -> None:
    """Also where a row or two stand there twice."""
    files = _counted(folders, "Redcat dog fox" if "_" in folders else "Cat Dog Fox", column)
    files["info.csv"] += files["info.csv"].splitlines(keepends=True)[-1]
    home = put(
        tmp_path, *(f"{above}{one}" for one in files if one != "info.csv"), info=files["info.csv"]
    )
    for one in files.keys() - {"info.csv"}:
        (home / f"{above}{one}").write_text(one)
    laid = lay_out(home)
    assert labels(laid) == dict(zip(folders.split(), (8, 12, 10), strict=True))
    assert laid.told == "30 photos. Left out: info.csv (the folder names are the labels)"


def test_the_numbers_of_the_rows_in_any_order_say_nothing_against_the_folders(
    tmp_path: Path,
) -> None:
    """As df.sample(frac=1).to_csv() writes them. A few rows stand there twice."""
    photos = [f"{'cd'[n % 2]}/{n}.jpg" for n in range(40)]
    names = [*range(3, 40), 37, 38, 39]
    rows = [f"{n * 7 % 40},{one}.jpg,{'cd'[one % 2]}\n" for n, one in enumerate(names)]
    laid = lay_out(put(tmp_path, *photos, info=",image,label\n" + "".join(rows)))
    assert laid.told == "40 photos. Left out: info.csv (the folder names are the labels)"


def test_one_odd_row_does_not_make_a_table_the_source_that_no_rule_can_join(
    tmp_path: Path,
) -> None:
    told = "40 photos. Left out: info.csv (the folder names are the labels)"
    photos = [f"{kind}/{n}.jpg" for kind in ("cat", "dog") for n in range(20)]
    rows = [f"{one.rpartition('/')[2]},{one[:3]}\n" for one in photos]
    # Each class counts from 0, and there is no dog/20.jpg.
    home = put(
        tmp_path, *photos, "cat/20.jpg", info="image,label\n" + "".join([*rows, "20.jpg,dog"])
    )
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    assert lay_out(home).told == told.replace("40", "41")
    # One photo with another label counts only where the table names them all, and each of them once.
    photos = [f"{'cd'[n % 2]}/a{n}.jpg" for n in range(100)]
    rows = [f"a{n}.jpg,{'cd'[n % 2] if n != 5 else 'c'}\n" for n in range(100)]
    gone = [f"b{n}.jpg,c\n" for n in range(3)]
    for at, some in enumerate([rows, rows[:80], [*rows, *rows[:3]], [*rows, *gone]]):
        laid = lay_out(put(tmp_path / str(at), *photos, info="image,label\n" + "".join(some)))
        assert laid.told == (told.replace("40", "100") if at else "100 photos")


def test_a_table_with_rows_to_spare_needs_nine_in_ten_labels_like_the_folders(
    tmp_path: Path,
) -> None:
    photos = [f"{'cd'[n % 2]}/a{n}.jpg" for n in range(100)]
    rows = [f"a{n}.jpg,{'cd'[n % 2] if n % 20 != 5 else 'c'}\n" for n in range(100)]
    for some, told in (
        (rows, "100 photos"),
        # No rule gives a label to each photo by this one.
        ([*rows, *(f"b{n}.jpg,c\n" for n in range(3))], "100 photos. Left out: info.csv"),
    ):
        home = put(tmp_path / str(len(some)), *photos, info="image,label\n" + "".join(some))
        assert lay_out(home).told.partition(" (")[0] == told


def test_a_few_names_of_photos_go_before_the_numbers_of_all_rows(tmp_path: Path) -> None:
    """Most photos of the table did not come, and by the numbers its labels would be wrong."""
    photos = [f"{'cd'[n % 2]}/{n}.jpg" for n in range(40)]
    names = sorted(range(31, 71), key=lambda n: (n % 3, n))
    rows = "".join(f"{n},{one}.jpg,{'cd'[one % 2]}\n" for n, one in enumerate(names))
    laid = lay_out(put(tmp_path, *photos, info=f",image,label\n{rows}"))
    assert laid.told == "40 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_a_typing_mistake_in_a_label_or_an_accent_of_a_mac_does_not_hide_the_folders(
    tmp_path: Path, form: Literal["NFC", "NFD"]
) -> None:
    """Each class counts from 0, so the names of the labels have to say it."""
    photos = [f"{kind}/{n}.jpg" for kind in ("\u00c9t\u00e9", "Hiver") for n in range(20)]
    rows = [f"{one.split('/')[1]},{one.split('/')[0]}\n" for one in photos]
    rows[3] = "3.jpg,unknown\n"
    home = put(tmp_path, *(unicodedata.normalize(form, one) for one in photos))
    (home / "info.csv").write_text("image,label\n" + "".join(rows), encoding="utf-8")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    laid = lay_out(home)
    assert laid.told == "40 photos. Left out: info.csv (the folder names are the labels)"


def test_a_small_folder_called_otherwise_than_its_label_is_not_without_one(tmp_path: Path) -> None:
    """Each class counts from 0, so no rule can join the table, and it is refused."""
    many = {"cat": 40, "dog": 40, "others": 4}
    photos = [f"{kind}/{n}.jpg" for kind, k in many.items() for n in range(k)]
    rows = "".join(f"{one.split('/')[1]},{one.split('/')[0]}\n" for one in photos)
    home = put(tmp_path, *photos, info=f"image,label\n{rows}".replace("others", "other"))
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    assert lay_out(home).told == "84 photos"


def test_a_label_in_capitals_is_no_other_label(tmp_path: Path) -> None:
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(20)]
    rows = _rows([]) + "".join(f"{one.rpartition('/')[2]},{one[:3]}\n" for one in photos)
    laid = lay_out(put(tmp_path, *photos, info=rows.replace("cat3.jpg,cat", "cat3.jpg,Cat")))
    assert laid.told == "40 photos. Left out: info.csv (the folder names are the labels)"


def test_folders_called_by_signs_can_be_something_else_than_the_labels(tmp_path: Path) -> None:
    """Each folder has one photo in three with the sign of the other."""
    photos = [f"{'+-'[n % 2]}/a{n}.jpg" for n in range(18)]
    rows = "".join(f"a{n}.jpg,{'+-'[(n + (n % 6 < 2)) % 2]}\n" for n in range(18))
    assert lay_out(put(tmp_path, *photos, info=f"image,label\n{rows}")).told == "18 photos"


@pytest.mark.parametrize("kinds", ["+ - = 7", "Red-cat red_cat dog fox"])
def test_classes_can_be_called_by_signs_or_nearly_alike(tmp_path: Path, kinds: str) -> None:
    photos = [f"{kind}/{n}.jpg" for kind in kinds.split() for n in range(6)]
    rows = "".join(f"{one.split('/')[1]},{one.split('/')[0]}\n" for one in photos)
    home = put(tmp_path, *photos, info=f"image,label\n{rows}")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    assert lay_out(home).told == "24 photos. Left out: info.csv (the folder names are the labels)"


def test_rows_on_photos_that_did_not_come_say_nothing_against_the_folders(tmp_path: Path) -> None:
    photos = [f"{kind}/{n}.jpg" for kind in ("cat", "dog") for n in range(20)]
    rows = "".join(f"{n}.jpg,{kind}\n" for kind in ("cat", "dog") for n in range(25))
    rows += "".join(f"{n}.jpg,owl\n" for n in range(30, 50))
    home = put(tmp_path, *photos, info=f"image,label\n{rows}")
    for one in photos:
        (home / one).write_text(one)
    told = lay_out(home).told
    assert told == "40 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize(("odd", "same"), [(5, True), (7, False)])
def test_where_each_class_counts_from_zero_one_row_in_ten_can_say_something_else(
    tmp_path: Path, odd: int, same: bool
) -> None:
    """There is no dog/37.jpg, and no rule can join the table by these names."""
    photos = [*(f"cat/{n}.jpg" for n in range(40)), *(f"dog/{n}.jpg" for n in range(20))]
    rows = [(n, "cat") for n in range(40 - odd)]
    rows += [(n, "dog") for n in (*range(20), *range(40 - odd, 40))]
    info = "image,label\n" + "".join(f"{n}.jpg,{kind}\n" for n, kind in rows)
    home = put(tmp_path, *photos, info=info)
    for one in photos:
        (home / one).write_text(one)
    left = ". Left out: info.csv (the folder names are the labels)"
    assert lay_out(home).told == f"60 photos{left * same}"


@pytest.mark.parametrize("more", ["extra/", "val/"])
def test_a_table_can_say_the_same_of_photos_that_are_left_out(tmp_path: Path, more: str) -> None:
    """Each class of each folder counts from 0, and the table has a row for every photo."""
    sides = {"train/": 10, "test/": 4, more: 4}
    photos = [
        f"{x}{kind}/{n}.jpg" for x, k in sides.items() for kind in ("cat", "dog") for n in range(k)
    ]
    rows = "".join(f"{one.split('/')[2]},{one.split('/')[1]}\n" for one in photos)
    home = put(tmp_path, *photos, info=f"image,label\n{rows}")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    laid = lay_out(home)
    assert laid.told.startswith("28 photos. Left out: ")
    assert laid.told.endswith("info.csv (the folder names are the labels)")


@pytest.mark.parametrize("codes", [False, True])
def test_a_small_class_that_counts_from_zero_too_keeps_its_photos(
    tmp_path: Path, codes: bool
) -> None:
    """Most photos of the big class have a name of their own, and those of the small one none."""
    many = {"well": 60, "sick": 4}
    photos = [f"{kind}/{n}.jpg" for kind, k in many.items() for n in range(k)]
    rows = "".join(f"{one.split('/')[1]},{one.split('/')[0]}\n" for one in photos)
    rows = rows.replace("well", "0").replace("sick", "1") if codes else rows
    home = put(tmp_path, *photos, info=f"image,label\n{rows}")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    laid = lay_out(home)
    assert laid.told == "64 photos. Left out: info.csv (the folder names are the labels)"
    assert labels(laid) == many


def test_a_plus_makes_another_label(tmp_path: Path) -> None:
    photos = [f"grade {'AB'[n % 2]}/a{n}.jpg" for n in range(36)]
    rows = "".join(f"a{n}.jpg,{'AB'[n % 2]}{('', '+', '-')[n % 9 // 3]}\n" for n in range(36))
    laid = lay_out(put(tmp_path, *photos, info=f"image,label\n{rows}"))
    assert labels(laid) == dict.fromkeys(["A", "A+", "A-", "B", "B+", "B-"], 6)


def test_rows_on_train_photos_that_did_not_come_label_no_test_photo(tmp_path: Path) -> None:
    """Both sides count from 0, so nothing tells which photo such a row is about."""
    photos = [f"train/{'cd'[n % 2]}/{n}.jpg" for n in range(40)]
    rows = "".join(f"{n},{'cd'[n % 2]}\n" for n in range(50))
    home = put(tmp_path, *photos, *(f"test/{n}.jpg" for n in range(200)), info=f"id,label\n{rows}")
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    laid = lay_out(home)
    assert labels(laid) == {"c": 20, "d": 20}
    assert "test (200 photos, " in laid.told


@pytest.mark.parametrize("sides", [("",), ("train/", "test/")])
def test_persons_called_by_numbers_are_not_the_labels_that_are_numbers_too(
    tmp_path: Path, sides: tuple[str, ...]
) -> None:
    """Each person has photos from 0, and the labels 0 and 1 are persons as well."""
    photos = [f"{side}{person}/{n}.jpg" for side in sides for person in range(8) for n in range(6)]
    rows = "image,label\n" + "".join(
        f"{one.rpartition('/')[2]},{n // 3 % 2}\n" for n, one in enumerate(photos)
    )
    home = put(tmp_path, *photos, info=rows)
    for one in photos:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert "the folder names are the labels" not in laid.told
    with pytest.raises(linking.LinkError, match="looks like the label table"):
        labels(laid)


def test_a_photo_called_by_a_number_does_not_say_its_folder(tmp_path: Path) -> None:
    """Digits to read: the classes are called by numbers, and so are the photos of each."""
    photos = [
        f"{top}/{kind}/{n}.jpg" for top in ("train", "test") for kind in range(6) for n in range(6)
    ]
    rows = "image,label\n" + "".join(
        f"{one.rpartition('/')[2][:-4]},{one.split('/')[1]}\n" for one in photos
    )
    home = put(tmp_path, *photos, info=rows)
    for one in photos:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert laid.told == "72 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("folders", ["part1 part2 part3", "cat dog mixed"])
def test_where_neither_the_photos_nor_the_labels_tell_nothing_is_proven(
    tmp_path: Path, folders: str
) -> None:
    files = _counted(folders, "cat dog fox", "label")
    home = put(tmp_path, *(one for one in files if one != "info.csv"), info=files["info.csv"])
    for one in files.keys() - {"info.csv"}:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert laid.told == "30 photos"
    with pytest.raises(linking.LinkError, match="looks like the label table"):
        labels(laid)


def test_a_folder_that_no_label_is_called_like_is_no_class_there(tmp_path: Path) -> None:
    files = _counted("cat dog fox", "cat dog fox", "label")
    more = [f"extra/{n}.jpg" for n in range(5)]
    home = put(
        tmp_path, *(one for one in files if one != "info.csv"), *more, info=files["info.csv"]
    )
    for one in [*files.keys() - {"info.csv"}, *more]:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert labels(laid) == {"cat": 8, "dog": 12, "fox": 10}
    assert "extra (5 photos, without a label in info.csv)" in laid.told


def test_a_third_folder_with_the_same_file_names_is_known_by_its_path(tmp_path: Path) -> None:
    photos = [
        f"{top}/{n}.jpg"
        for top, many in (("train", 9), ("val", 4), ("extra", 6))
        for n in range(many)
    ]
    home = put(tmp_path, *photos, info=_rows([f"old/{one}" for one in photos]))
    for one in photos:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert labels(laid) == {"cat": 4, "dog": 5, "cat held back": 2, "dog held back": 2}
    assert laid.told == "13 photos. Left out: extra (6 photos, neither train nor test)"


@pytest.mark.parametrize("between", ["/", "\\"])
def test_a_photo_in_a_folder_of_its_class_is_known_by_its_path(
    tmp_path: Path, between: str
) -> None:
    """Both classes number their photos."""
    photos = [
        f"{a}/{b}/{n}.jpg" for a in ("train", "test") for b in ("ace", "two") for n in range(3)
    ]
    rows = "file,label\n" + "".join(
        f"{one},{one.split('/')[1][0]}\n" for one in photos if "train" in one
    )
    home = put(tmp_path, *photos, info=rows.replace("/", between))
    for one in photos:
        (home / one).write_text(one)
    told = lay_out(home).told
    assert told == "12 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize("sides", [("",), ("train/", "test/")])
def test_class_folders_with_folders_in_them_need_the_table_that_says_the_same(
    tmp_path: Path, sides: tuple[str, ...]
) -> None:
    """No rule reads them without it."""
    photos = [
        f"{side}{kind}/patient{n % 2}/{side[:2]}{kind}{n}.jpg"
        for side in sides
        for kind in ("cat", "dog")
        for n in range(4)
    ]
    rows = "image,label\n" + "".join(
        f"{one.rpartition('/')[2]},{'cat' if 'cat' in one else 'dog'}\n" for one in photos
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    held = {"cat held back": 4, "dog held back": 4} if "test/" in sides else {}
    assert labels(laid) == {"cat": 4, "dog": 4, **held}
    assert laid.told == f"{len(photos)} photos"


def test_a_split_in_a_table_that_no_rule_can_join_does_not_hide_the_folders(tmp_path: Path) -> None:
    """Each class counts from 0, and the table has no paths."""
    photos = [f"{kind}/{n}.jpg" for kind in ("cat", "dog") for n in range(8)]
    rows = "image,label,split\n" + "".join(
        f"{one.partition('/')[2]},{one[:3]},{'test' if n % 4 == 0 else 'train'}\n"
        for n, one in enumerate(photos)
    )
    home = put(tmp_path, *photos, info=rows)
    for one in photos:
        (home / one).write_text(one)
    laid = lay_out(home)
    assert labels(laid) == {"cat": 8, "dog": 8}
    assert laid.told == "16 photos. Left out: info.csv (the folder names are the labels)"


@pytest.mark.parametrize(
    ("parts", "counts", "why"),
    [
        ("train test", {"cat": 6, "dog": 6, "cat held back": 2, "dog held back": 2}, ""),
        ("train test val", {"cat": 8, "dog": 8}, "info.csv (the folder names are the labels)"),
    ],
    ids=["two sides", "three, which no rule takes"],
)
def test_a_split_that_the_table_alone_says_is_kept(
    tmp_path: Path, parts: str, counts: dict[str, int], why: str
) -> None:
    photos = [f"{kind}/{kind}{n}.jpg" for kind in ("cat", "dog") for n in range(8)]
    some = [*parts.split()[1:], *["train"] * 4][:4]
    rows = "image,label,split\n" + "".join(
        f"{one.partition('/')[2]},{one[:3]},{some[n % 4]}\n" for n, one in enumerate(photos)
    )
    laid = lay_out(put(tmp_path, *photos, info=rows))
    assert labels(laid) == counts
    assert laid.told == "16 photos" + (f". Left out: {why}" if why else "")


@pytest.mark.parametrize(
    ("table", "above"), [("info", ""), ("info", "data/"), ("notes__csv__info", "../../data/")]
)
def test_a_folder_that_is_left_out_does_not_count_for_the_paths(
    tmp_path: Path, table: str, above: str
) -> None:
    """Both sides have a folder that is alone in them, and the same file names."""
    photos = [f"data/{side}/images/{n}.jpg" for side in ("train", "test") for n in range(6)]
    rows = _rows([above + one.removeprefix("data/") for one in photos])
    laid = lay_out(put(tmp_path, *photos, "figures/a.png", **{table: rows}))
    assert labels(laid) == {"cat": 3, "dog": 3, "cat held back": 3, "dog held back": 3}


@pytest.mark.parametrize("table", ["labels", "{where}__labels"])
@pytest.mark.parametrize(
    ("where", "more"), [("train", 0), ("images", 0), ("data/images", 0), ("train", 60)]
)
def test_a_row_of_another_folder_labels_no_photo_of_its_number(
    tmp_path: Path, where: str, more: int, table: str
) -> None:
    """Some photos have no row, and another folder, which did not come or is left out, has one of
    the same number."""
    photos = [f"{where}/{n}.jpg" for n in range(60)]
    rows = _rows([*photos[:32], *(f"phone/{n}.jpg" for n in range(32, 60))])
    at = table.format(where=where.replace("/", "__"))
    home = put(tmp_path, *photos, *(f"phone/{n}.jpg" for n in range(more)), **{at: rows})
    for one in (home / "phone").glob("*"):
        one.write_text("phone")
    laid = lay_out(home)
    with pytest.raises(linking.LinkError, match="looks like the label table"):
        labels(laid)


@pytest.mark.parametrize(
    ("where", "first", "told"),
    [
        ("images", 32, "120 photos"),
        ("images", 57, "120 photos"),
        ("train", 57, "60 photos. Left out: phone (60 photos, neither train nor test)"),
    ],
)
def test_rows_on_two_folders_label_the_photos_of_each(
    tmp_path: Path, where: str, first: int, told: str
) -> None:
    """Both count from 0. Of one that is left out no row may label a photo of the other."""
    photos = [f"{where}/{n}.jpg" for n in range(60)]
    rows = [*photos[:first], *(f"phone/{n}.jpg" for n in range(first, 60))]
    home = put(tmp_path, *photos, *(f"phone/{n}.jpg" for n in range(60)), labels=_rows(rows))
    for one in home.rglob("*.jpg"):
        one.write_text(one.relative_to(home).as_posix())
    laid = lay_out(home)
    assert laid.told == told
    inv = linking.inventory(laid.folder)
    found = linking.apply(linking.plan(inv), inv).train
    assert {Path(one).read_text() for one in found["image"]} == {
        one for one in rows if told == "120 photos" or one.startswith(where)
    }


def test_a_folder_that_is_alone_in_its_parent_loses_no_label(tmp_path: Path) -> None:
    """Three kinds in each family but one in the last, and rows with the whole path."""
    kinds = ["a/a1", "a/a2", "a/a3", "b/b1", "b/b2", "b/b3", "c/c1"]
    photos = [f"images/{kind}/{kind[2:]}_{n}.jpg" for kind in kinds for n in range(4)]
    rows = "path,label\n" + "".join(f"{one},{one.split('/')[2]}\n" for one in photos)
    assert labels(lay_out(put(tmp_path, *photos, labels=rows))) == dict.fromkeys(
        (kind[2:] for kind in kinds), 4
    )


def test_a_table_beside_the_folder_of_the_split_can_lead_into_it(tmp_path: Path) -> None:
    """Each place has a folder that is alone in it, and the same names."""
    photos = [
        f"pets/{side}/{place}/images/{n}.jpg"
        for side, many in (("train", 6), ("test", 4))
        for place in ("north", "south")
        for n in range(many)
    ]
    home = put(tmp_path, *photos, notes__csv__info=_rows(photos, "../../{path}"))
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    assert labels(lay_out(home)) == {"cat": 6, "dog": 6, "cat held back": 4, "dog held back": 4}


def test_a_row_on_a_photo_that_did_not_come_takes_none_of_its_name(tmp_path: Path) -> None:
    photos = [f"images/train/{n}.jpg" for n in range(9)]
    rows = _rows([*photos, "images/more/0.jpg"])
    laid = lay_out(put(tmp_path, *photos, "images/test/9.jpg", labels=rows))
    assert labels(laid) == {"cat": 4, "dog": 5}


def test_a_table_beside_its_photos_says_nothing_of_others_with_their_names(tmp_path: Path) -> None:
    photos = [f"pets/{n}.jpg" for n in range(12)]
    home = put(
        tmp_path, *photos, *(f"extra/{n}.jpg" for n in range(6)), pets__data=_rows(photos, "{name}")
    )
    for one in home.rglob("*.jpg"):
        one.write_text(str(one))
    assert labels(lay_out(home)) == {"cat": 6, "dog": 6}


@pytest.mark.parametrize("up", ["", "../../"])
def test_photos_that_their_whole_path_tells_apart_keep_their_folders(
    tmp_path: Path, up: str
) -> None:
    """Each place has a folder that is alone in it, and the same file names."""
    photos = [f"data/{place}/images/{n}.jpg" for place in ("north", "south") for n in range(6)]
    table = "notes__csv__info" if up else "info"
    rows = _rows([up + one if up else one.removeprefix("data/") for one in photos])
    home = put(tmp_path, *photos, "figures/a.png", **{table: rows})
    for one in photos:
        (home / one).write_text(one)
    assert labels(lay_out(home)) == {"cat": 6, "dog": 6}


@pytest.mark.parametrize("place", ["train/train", "images"])
def test_rows_that_begin_further_down_find_their_photos(tmp_path: Path, place: str) -> None:
    """And a folder that is left out does not count for where the others begin."""
    photos = [f"{place}/{'cd'[n % 2]}{n // 2 % 2}/{n}.jpg" for n in range(12)]
    rows = _rows([one.removeprefix(f"{place}/") for one in photos])
    laid = lay_out(put(tmp_path, *photos, "figures/a.png", info=rows))
    assert labels(laid) == {"cat": 6, "dog": 6}


def test_it_takes_no_room_and_is_made_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = put(tmp_path, *under("train"), "test/7.jpg")
    laid = lay_out(home)
    assert (laid.folder / "cat/0.jpg").samefile(home / "train/cat/0.jpg")
    (laid.folder / ".DS_Store").write_text("a Mac had it open")
    monkeypatch.setattr(laid_out, "_link", lambda *_: pytest.fail("made again"))
    assert lay_out(home) == laid


@pytest.mark.parametrize("links", [True, False], ids=["with links", "with copies"])
def test_a_dataset_that_was_changed_is_laid_out_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: bool
) -> None:
    if not links:
        _no_links(monkeypatch)
    photos = [f"img/{n}.jpg" for n in range(6)]
    home = put(
        tmp_path,
        *photos,
        "img/7.jpg",
        tags="id,kind\n" + "".join(f"{n},{n % 2}\n" for n in range(6)),
    )
    assert held(lay_out(home)) == {*(f"{n}.jpg" for n in (*range(6), 7)), "tags.csv"}
    if not links:
        monkeypatch.setattr(laid_out, "_link", lambda *_: pytest.fail("made again"))
        lay_out(home)
        monkeypatch.undo()
        _no_links(monkeypatch)
    (home / "img/7.jpg").unlink()
    if links:
        assert held(lay_out(home)) == {*(f"{n}.jpg" for n in range(6)), "tags.csv"}
    # As an editor saves a file: a new one takes its place.
    (home / "new").write_text("id,kind\n" + "".join(f"{n},{n % 3}\n" for n in range(6)))
    (home / "new").replace(home / "tags.csv")
    laid = lay_out(home)
    assert labels(laid) == {"0": 2, "1": 2, "2": 2}
    assert laid.told == "6 photos"
    (home / "new").write_text("id,kind\n" + "".join(f"{n},{n // 3}\n" for n in range(6)))
    (home / "new").replace(home / "tags.csv")
    assert labels(lay_out(home)) == {"0": 3, "1": 3}


def _no_links(monkeypatch: pytest.MonkeyPatch) -> None:
    def none(*_: object) -> None:
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(os, "link", none)


def test_a_disk_without_hard_links_gets_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_links(monkeypatch)
    laid = lay_out(put(tmp_path, *PETS))
    assert held(laid) == {*PETS}
    assert (laid.folder / "cat/0.jpg").read_text() == "0.jpg"


def test_a_stop_leaves_no_half_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made, links = list[str](), os.link

    def stops(source: Path, to: Path) -> None:
        made.append(str(to))
        if len(made) == 3:
            raise KeyboardInterrupt
        links(source, to)

    monkeypatch.setattr(os, "link", stops)
    home = put(tmp_path, *PETS)
    with pytest.raises(KeyboardInterrupt):
        lay_out(home)
    assert [one.name for one in home.parent.iterdir()] == ["pets"]
    monkeypatch.setattr(os, "link", links)
    assert held(lay_out(home)) == {*PETS}


def test_another_run_that_was_faster_keeps_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = put(tmp_path, *PETS)
    links, its = os.link, list[int]()

    def slowly(source: Path, to: Path) -> None:
        monkeypatch.setattr(os, "link", links)
        monkeypatch.setattr(os, "getpid", lambda: 1)
        its.append(lay_out(home).folder.stat().st_ino)
        monkeypatch.undo()
        links(source, to)

    monkeypatch.setattr(os, "link", slowly)
    laid = lay_out(home)
    assert held(laid) == {*PETS}
    assert [laid.folder.stat().st_ino] == its
    assert {one.name for one in home.parent.iterdir()} == {"pets", "photos.1"}
    assert [one.name for one in laid.folder.parent.iterdir()] == ["pets"]


def test_what_a_killed_run_left_is_cleared_with_the_dataset(tmp_path: Path) -> None:
    home = put(tmp_path, *PETS)
    left = kaggle.half(home).with_suffix(".999999999")
    (left / "cat").mkdir(parents=True)
    kaggle._clear(home)
    assert not left.exists()
