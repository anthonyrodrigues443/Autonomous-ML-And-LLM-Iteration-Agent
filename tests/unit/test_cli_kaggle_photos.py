"""`iterate run` with a link to photos on Kaggle: what is refused before the download, the folder
it gets, the yes that it always waits for, and that the run is a photo run that names its link."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING
from urllib.parse import unquote

import pytest
from PIL import Image

from iterate import cli as cli_module
from iterate.adapters.compute import deps
from iterate.adapters.data import kaggle, laid_out
from iterate.schemas.experiment import Candidate, Experiment
from tests.unit.test_cli_columns import _churn, _Desk, _error, desk
from tests.unit.test_cli_kaggle import LINK, _csv, _nothing_came, site
from tests.unit.test_cli_run_folder import _FakeLinker, fake_linker
from tests.unit.test_kaggle import Kaggle, zipped
from tests.unit.test_kaggle_key import CALLED, PAGE, RIGHT, Sails, _judging, has, races, sails

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

__all__ = ["desk", "fake_linker", "races", "sails", "site"]

pytestmark = pytest.mark.unit

ASK = "yes to continue, or no to stop"
# What is beside the photos of a dataset that has both.
LEAVES = "image,leaves,tall,sick\n" + "".join(f"{n},{n % 7},{n * 3},{n % 2}\n" for n in range(40))
TO_A_TABLE = f"for a run on a table in it: iterate run '{LINK}?select=plants.csv'"
# What stands in front of each refusal after the download.
LIES_IN = (
    "the dataset lies in ~/.cache/iterate/kaggle/datasets/ann/v1/churn. A folder of it can go "
    "behind --data, and the table with the labels behind --labels"
)


def _png(seed: int, klass: int) -> bytes:
    made = io.BytesIO()
    color = ((seed * 9 + klass * 71) % 255, (60 + klass * 40) % 255, 120)
    Image.new("RGB", (12, 8), color).save(made, "png")
    return made.getvalue()


def _album(top: str = "train/", *, test: int = 4) -> dict[str, bytes]:
    """Three kinds of plants, as a competition has them: test photos without labels beside them."""
    kinds = ("Maize", "Charlock", "Sugar beet")
    album = {f"{top}{kind}/{n}.png": _png(n, k) for k, kind in enumerate(kinds) for n in range(10)}
    return album | {f"test/{n}.png": _png(n, 9) for n in range(100, 100 + test)}


@pytest.fixture
def plants(desk: _Desk, site: Kaggle, monkeypatch: pytest.MonkeyPatch) -> Kaggle:
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(desk.folder / ".iterate/runs"))
    cli_module.get_settings.cache_clear()
    site.holds({**_album(), "sample_submission.csv": b"file,species\n100.png,Maize\n"})
    return site


def _tried() -> Candidate:
    cell = {"code": "1", "stdout": "", "error": None, "source": "agent", "outputs": []}
    return Candidate(description="d", rationale="r", changes={"cells": [cell]})


def test_photos_behind_a_link_start_a_photo_run_after_a_yes(desk: _Desk, plants: Kaggle) -> None:
    ran = desk(LINK, typed=["yes", "yes"])
    assert ran.exit_code == 0, ran.output
    assert (
        "30 photos. Left out: test (4 photos, without labels); sample_submission.csv (a "
        "form for answers)"
    ) in ran.lines
    shown = " ".join(ran.output.split())
    assert "your line is not read" not in shown
    assert "classes: Charlock (10), Maize (10), Sugar beet (10)" in shown
    # Not the folder that they are laid out in: that one is made anew when the dataset changes.
    assert "/.cache/iterate/kaggle/datasets/ann/v1/churn labels: the folder names" in shown
    assert ran.door is not None
    assert type(ran.door["target"]).__name__ == "DLModelTarget"
    record, rows = ran.door["run_record"], ran.door["dataset"]
    assert (record.link, record.data_file) == (f"{LINK}/versions/1", "churn")
    assert rows.n_train + rows.n_test == 30
    assert {*rows.train_target} == {"Charlock", "Maize", "Sugar beet"}


@pytest.mark.parametrize("listed", [35, 20], ids=["the whole list", "a list that goes on"])
def test_a_line_says_what_goes_on_where_there_are_many_files(
    desk: _Desk, plants: Kaggle, monkeypatch: pytest.MonkeyPatch, listed: int
) -> None:
    """Also on the run that downloads them, where laying them out takes the longest."""
    monkeypatch.setattr(kaggle, "PAGE", 20)
    monkeypatch.setattr(kaggle, "PAGES", listed // 20 + (listed > 20))
    monkeypatch.setattr(cli_module, "MANY_FILES", 34)
    line = "looking for the labels in its 35 files"
    ran = desk(LINK, "--yes")
    (told,) = (one for one in ran.lines if one.startswith("30 photos. Left out:"))
    assert ran.lines.index(line) < ran.lines.index(told)
    monkeypatch.setattr(cli_module, "MANY_FILES", 35)
    assert line not in desk(LINK, "--yes").lines


def test_the_notebook_of_a_photo_run_names_the_link(desk: _Desk, plants: Kaggle) -> None:
    desk(LINK, typed=["yes", "yes"])
    (rows,) = (desk.folder / ".iterate/data").glob("*/train.csv")
    tried = Experiment(iteration=1, hypothesis="h", candidate=_tried(), target="label")
    its = {"is_best": False, "baseline_score": 0.5, "metric": "accuracy", "target": "label"}
    notebook = cli_module._render_experiment(tried, data_path=str(rows), **its)
    assert notebook.cells[0].source.endswith(f"\n\n**Data:** <{LINK}/versions/1>")
    assert cli_module._came_from(str(rows), str(rows.with_name("holdout.csv"))) == (
        f"{LINK}/versions/1"
    )
    assert cli_module._came_from(str(desk.folder / "churn.csv"), None) == ""


@pytest.mark.parametrize("typed", [None, ()], ids=["no terminal", "--yes at one"])
def test_a_script_needs_a_yes_for_labels_that_were_found(
    desk: _Desk, plants: Kaggle, typed: Sequence[str] | None
) -> None:
    """Two folders that have nothing to do with each other can look like two classes."""
    if typed is None:
        ran = desk(LINK)
        assert (ran.exit_code, ran.door) == (2, None)
        said = "these labels were found for photos that came by a link, so look at them"
        way = "re-run with --yes to accept it, or settle it with --labels, --key and --target"
        assert f"{said}; {way}" in _error(ran)
        assert LIES_IN in ran.lines
    ran = desk(LINK, "--yes", typed=typed)
    assert ran.exit_code == 0, ran.output
    assert ran.door is not None


def test_a_script_that_names_the_labels_already_is_not_told_to(desk: _Desk, plants: Kaggle) -> None:
    album = {f"images/{n}.png": _png(n, n % 2) for n in range(40)}
    plants.holds(album)
    (desk.folder / "mine.csv").write_text(
        "photo,sick\n" + "".join(f"{n}.png,{n % 2}\n" for n in range(42))
    )
    ran = desk(LINK, "--labels", "mine.csv", "--key", "photo", "--target", "sick")
    assert "coverage is 95.2%, under 98%; re-run with --yes to accept it" in _error(ran)
    assert "settle it with" not in _error(ran)


def test_a_no_starts_nothing_and_the_next_run_asks_again(desk: _Desk, plants: Kaggle) -> None:
    for _ in range(2):
        ran = desk(LINK, typed=["no"])
        assert (ran.exit_code, ran.door) == (1, None)
        assert ASK in ran.output
    assert desk(LINK, typed=["yes", "yes"]).door is not None
    assert ASK in desk(LINK, typed=["no"]).output
    assert len(plants.downloads()) == 1


def test_a_sentence_beside_photos_is_told_to_be_of_no_use(desk: _Desk, plants: Kaggle) -> None:
    ran = desk("which plant is it", LINK, typed=["yes", "yes"])
    assert ran.exit_code == 0, ran.output
    line = "the labels of photos are found for you, so your line is not read"
    assert line in ran.lines
    # It can be about a table that lies beside them.
    plants.holds({**_album(), "plants.csv": LEAVES.encode()}, version=2)
    ran = desk("which plant is sick", f"{LINK}/versions/2", typed=["no"])
    its = TO_A_TABLE.replace("?", "/versions/2?")
    assert ran.lines.index(its) == ran.lines.index(line) + 1


def test_a_change_of_the_labels_goes_by_the_flags(desk: _Desk, plants: Kaggle) -> None:
    ran = desk(LINK, typed=["Maize and Charlock are the same", "no"])
    way = "answer yes or no, or settle it with --labels, --key and --target"
    assert way in ran.lines
    rows = [
        f"{kind}/{n}.png,{kind == 'Maize'}\n" for kind in ("Maize", "Charlock") for n in range(10)
    ]
    (desk.folder / "mine.csv").write_text("photo,maize\n" + "".join(rows))
    flags = ("--labels", "mine.csv", "--key", "photo", "--target", "maize")
    ran = desk(LINK, *flags, typed=["yes", "yes"])
    assert ran.exit_code == 0, ran.output
    assert ran.door is not None
    assert {*map(str, ran.door["dataset"].train_target)} == {"True", "False"}
    # A script that names the labels needs no yes to them.
    rows = [f"{name[6:]},{'Maize' in name}\n" for name in _album(test=0)]
    (desk.folder / "mine.csv").write_text("photo,maize\n" + "".join(rows))
    assert desk(LINK, *flags).door is not None
    assert desk(LINK, *flags[2:]).exit_code == 2
    plants.holds({"telco.csv": _csv(_churn())}, version=2)
    no = "--labels and --key describe a folder of images"
    assert no in _error(desk(f"{LINK}/versions/2", *flags))
    assert len(plants.downloads()) == 1
    # What a .zip holds is not known before it came.
    plants.holds({"telco.zip": zipped({"telco.csv": _csv(_churn())})}, version=3)
    assert no in _error(desk(f"{LINK}/versions/3", *flags))


def test_labels_that_the_linker_picked_are_asked_for_each_time(
    desk: _Desk, plants: Kaggle, fake_linker: type[_FakeLinker]
) -> None:
    rows = "file,region,species_code,by\n" + "".join(
        f"{n}.png,{'nse'[n % 3]},{'xy'[n % 2]},p{n}\n" for n in range(24)
    )
    plants.holds({**{f"img/{n}.png": _png(n, 0) for n in range(24)}, "meta.csv": rows.encode()})
    fake_linker.script = ["region", "species_code"]
    ran = desk(LINK, typed=["by species_code", "yes", "yes"])
    assert ran.exit_code == 0, ran.output
    assert f"{ASK}, or say what to change".replace("continue, or", "continue,") in ran.output
    assert ran.door is not None
    assert {*ran.door["dataset"].train_target} == {"x", "y"}
    # The yes is remembered, but the photos came by a link.
    assert desk(LINK).exit_code == 2
    assert "remembered from an earlier yes" in desk(LINK, typed=["no"]).output
    assert fake_linker.built == 1


def test_a_table_of_ones_own_can_also_name_the_photos_that_would_be_left_out(
    desk: _Desk, plants: Kaggle
) -> None:
    rows = [f"{name},{'Maize' in name}\n" for name in _album()]
    (desk.folder / "mine.csv").write_text("photo,maize\n" + "".join(rows))
    ran = desk(LINK, "--labels", "mine.csv", "--key", "photo", "--target", "maize", "--yes")
    assert ran.exit_code == 0, ran.output
    assert "34 photos. Left out: sample_submission.csv (a form for answers)" in ran.lines


def test_a_yes_from_before_the_classes_were_shown_does_not_count(
    desk: _Desk, plants: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(cli_module, "_forget_typed_ahead", lambda: asked.append("once"))
    assert desk(LINK, typed=["no"]).exit_code == 1
    assert asked == ["once"]


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (("--drop", "file"), "--drop names a column of a CSV, and a folder of images has none"),
        (("--split-by", "plant"), "--split-by names a column of a CSV"),
        (("--task", "say which plant"), "--task starts a prompt run, which reads text"),
        (("--spec",), "--spec picks a table estimator from a fixed list"),
        (
            ("--target", "species"),
            "pass --labels too, or leave them out: the labels are found for you",
        ),
        (("--key", "image"), "pass --labels too, or leave them out: the labels are found for you"),
        (("--compute", "e2b"), "an image run trains on this machine, where its images"),
    ],
)
def test_what_no_photo_run_takes_is_refused_before_the_download(
    desk: _Desk,
    plants: Kaggle,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    said: str,
) -> None:
    monkeypatch.setenv("E2B_API_KEY", "made up")
    cli_module.get_settings.cache_clear()
    ran = desk(LINK, *flags)
    assert said in _error(ran)
    assert _nothing_came(ran, plants)
    plants.holds({**_album(), "plants.csv": LEAVES.encode()})
    ran = desk(LINK, *flags)
    assert TO_A_TABLE in ran.lines
    assert said in _error(ran)


def test_the_copies_that_a_photo_run_makes_count_before_the_download(
    desk: _Desk, plants: Kaggle
) -> None:
    # An archive of photos can weigh more than what is in it.
    weighs = len(plants.versions[1])
    plants.free = 4 * weighs + kaggle.ROOM - 1
    ran = desk(LINK)
    size, run = kaggle._size(weighs), kaggle._size(2 * weighs + kaggle.ROOM)
    needs = f"it needs {size} for the download, {size} unpacked and {run} for the run itself"
    assert f"churn does not fit on the disk: {needs}" in _error(ran)
    assert _nothing_came(ran, plants)
    plants.free += 1
    assert desk(LINK, "--yes").exit_code == 0


def test_photos_that_cannot_be_laid_out_are_told_in_one_line(
    desk: _Desk, plants: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(home: Path, **_: object) -> None:
        raise PermissionError(13, "Permission denied", str(home))

    monkeypatch.setattr(laid_out, "lay_out", refuse)
    line = "churn: its photos cannot be laid out beside it: Permission denied"
    assert line in _error(desk(LINK))


def test_a_script_is_told_what_the_checks_found_first(desk: _Desk, plants: Kaggle) -> None:
    album = _album(test=0)
    album["train/Maize/twin.png"] = album["train/Charlock/1.png"]
    plants.holds(album)
    assert "the checks found something worth a look; re-run with --yes" in _error(desk(LINK))


def test_without_torch_and_a_yes_to_install_it_nothing_is_downloaded(
    desk: _Desk, plants: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    ran = desk(LINK, "--no-install")
    assert "torch" in _error(ran)
    assert _nothing_came(ran, plants)


def test_photos_in_a_zip_are_known_once_it_is_unpacked(desk: _Desk, plants: Kaggle) -> None:
    album = _album(top="", test=0)
    plants.holds({"train.zip": zipped(album), "sample_submission.csv": b"file,species\n1,Maize\n"})
    ran = desk(LINK, "--drop", "file")
    assert "--drop names a column of a CSV" in _error(ran)
    ran = desk(LINK, "--yes")
    assert ran.exit_code == 0, ran.output
    assert type(ran.door and ran.door["target"]).__name__ == "DLModelTarget"


@pytest.mark.parametrize("name", ["photos.zip", "PHOTOS.ZIP"])
def test_labels_for_photos_in_a_zip_wait_until_it_is_open(
    desk: _Desk, plants: Kaggle, name: str
) -> None:
    album = _album(top="", test=0)
    plants.holds({name: zipped(album)})
    (desk.folder / "mine.csv").write_text(
        "photo,sick\n" + "".join(f"{one},{len(one) % 2}\n" for one in album)
    )
    ran = desk(LINK, "--labels", "mine.csv", "--key", "photo", "--target", "sick")
    assert ran.exit_code == 0, ran.output


def test_of_a_very_long_list_the_first_names_say_what_it_is(
    desk: _Desk, plants: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kaggle, "PAGE", 10)
    monkeypatch.setattr(kaggle, "PAGES", 3)
    assert desk(LINK, "--yes").exit_code == 0
    assert len([one for one in plants.asked if "/list/" in one.url.path]) == 3
    plants.holds({f"{n}.csv": b"a,b\n1,2\n" for n in range(40)}, version=2)
    other = f"{LINK}/versions/2"
    ran = desk(other)
    way = "Name the table you need in the link, or the folder with the photos"
    assert f"churn: it holds more than 30 files. {way}" in _error(ran)
    assert f"for a run on a table in it: iterate run '{other}?select=0.csv'" in ran.lines
    assert len(plants.downloads()) == 1
    # One that is named can stand behind the end of the list.
    ran = desk(f"{other}?select=39.csv")
    assert "using 39.csv, as your link says" in ran.output
    assert "its first 30 files" not in ran.output
    # What is here is read to its end.
    assert "it holds 40 tables, and a run takes one" in _error(desk(other))


def test_a_long_list_that_begins_with_other_files_can_end_in_photos(
    desk: _Desk, plants: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As in Stanford Dogs, where 20,000 annotations come first."""
    monkeypatch.setattr(kaggle, "PAGE", 10)
    monkeypatch.setattr(kaggle, "PAGES", 3)
    notes = {f"annotations/{n}": b"<xml/>" for n in range(40)}
    plants.holds({**notes, **_album(top="images/", test=0)})
    ran = desk(LINK, "--yes")
    assert ran.exit_code == 0
    first = "its first 30 files hold no table and too few photos for a run"
    line = f"{first}. The others are seen once all of it is here"
    size = next(one for one in ran.lines if "to download" in one)
    assert ran.lines.index(line) < ran.lines.index(size)
    assert line not in desk(LINK, "--yes").lines


@pytest.mark.parametrize("top", ["__MACOSX/train/", "train/"])
def test_what_a_mac_adds_in_front_of_a_long_list_stands_for_the_photos(
    desk: _Desk, plants: Kaggle, monkeypatch: pytest.MonkeyPatch, top: str
) -> None:
    """As in the chest X-rays, where its 5,856 hidden files come before the photos."""
    monkeypatch.setattr(kaggle, "PAGE", 10)
    monkeypatch.setattr(kaggle, "PAGES", 3)
    hidden = {f"{top}Maize/._{n}.png": b"x" for n in range(40)}
    plants.holds({**hidden, **_album()})
    ran = desk(LINK, "--drop", "file")
    assert "--drop names a column of a CSV" in _error(ran)
    assert _nothing_came(ran, plants)
    assert desk(LINK, "--yes").exit_code == 0


@pytest.mark.parametrize(
    "opened",
    [
        "sample_submission.csv",
        "test",
        "train%2FMaize",
        "train%2FSugar%20beet",
        "train%2FMaize%2F1.png",
    ],
)
def test_any_other_thing_that_was_open_when_the_link_was_copied_picks_nothing(
    desk: _Desk, plants: Kaggle, opened: str
) -> None:
    ran = desk(f"{LINK}?select={opened}", "--yes")
    assert ran.exit_code == 0, ran.output
    assert any(line.startswith("30 photos") for line in ran.lines)
    name = unquote(opened)
    there = desk.folder / ".cache/iterate/kaggle/datasets/ann/v1/churn" / name
    line = f"your link names the folder {name}, and the run takes the whole dataset"
    assert (line in ran.lines) == there.is_dir()


def test_a_link_can_pick_a_table_among_photos(desk: _Desk, plants: Kaggle) -> None:
    plants.holds({**_album(), "plants.csv": LEAVES.encode(), "notes.txt": b"by Ann"})
    ran = desk("predict sick", f"{LINK}?select=plants.csv")
    assert ran.exit_code == 0, ran.output
    assert ran.target == "sick"
    way = "For a run on all of its photos take the link without ?select="
    line = f"your link names plants.csv, so the run goes by that table alone. {way}"
    size = next(one for one in ran.lines if "to download" in one)
    # Before the download, for the page of a label table is the one that gets copied.
    assert ran.lines.index(line) < ran.lines.index(size)
    assert ran.lines.count(line) == 1
    assert way in " ".join(desk(f"{LINK}?select=notes.txt").output.split())
    plants.holds({"telco.csv": _csv(_churn())}, version=2)
    assert "goes by that table" not in desk(f"{LINK}/versions/2?select=telco.csv").output


def test_photos_in_a_zip_beside_a_table_that_is_picked_are_told_once_it_is_open(
    desk: _Desk, plants: Kaggle
) -> None:
    plants.holds({"train.zip": zipped(_album(top="")), "plants.csv": LEAVES.encode()})
    ran = desk("predict sick", f"{LINK}?select=plants.csv")
    assert ran.exit_code == 0, ran.output
    assert sum("so the run goes by that table alone" in one for one in ran.lines) == 1


def test_a_table_beside_a_few_pictures_is_named_where_they_give_no_labels(
    desk: _Desk, plants: Kaggle
) -> None:
    logos = {f"logos/{n}.png": _png(n, 0) for n in range(24)}
    plants.holds({**logos, "plants.csv": b"site,soil,sick\na,dry,yes\nb,wet,no\n"})
    ran = desk(LINK)
    assert ran.lines.index(TO_A_TABLE) == ran.lines.index(LIES_IN) + 1
    assert "churn: 24 images and 1 table(s), and no rule links them" in _error(ran)
    assert "photos.1" not in ran.output


def test_photos_that_cannot_be_split_are_refused_with_the_folder_of_the_dataset(
    desk: _Desk, plants: Kaggle
) -> None:
    """And the lines on the data above it name no folder that is made anew."""
    plants.holds(
        {f"{kind}/{kind}.png": _png(n, n) for n, kind in enumerate("abcdefghijklmnopqrstuvwxy")}
    )
    ran = desk(LINK, "--yes")
    assert "classes with a single image cannot be split" in _error(ran)
    assert LIES_IN in ran.lines
    assert "photos.1" not in ran.output


def test_two_tables_that_could_hold_the_labels_are_told_with_where_they_lie(
    desk: _Desk, plants: Kaggle
) -> None:
    photos = {f"images/{n}.png": _png(n, n % 3) for n in range(24)}
    first, second = (
        "image,bird\n" + "".join(f"{n}.png,{n % k}\n" for n in range(24)) for k in (3, 5)
    )
    plants.holds({**photos, "a.csv": first.encode(), "b.csv": second.encode()})
    ran = desk(LINK, "--yes")
    assert "churn: a.csv and b.csv name its photos" in _error(ran)
    assert LIES_IN in ran.lines
    its = desk.folder / ".cache/iterate/kaggle/datasets/ann/v1/churn/b.csv"
    ran = desk(LINK, "--yes", "--labels", str(its), "--key", "image", "--target", "bird")
    assert ran.exit_code == 0, ran.output


def test_a_table_of_the_dataset_that_leads_out_of_its_folder_goes_behind_labels(
    desk: _Desk, plants: Kaggle
) -> None:
    photos = {f"images/{n}.png": _png(n, n % 3) for n in range(24)}
    rows = "image,leaves,tall\n" + "".join(
        f"../images/{n}.png,{n % 3},{n % 5}\n" for n in range(24)
    )
    plants.holds({**photos, "notes/plants.csv": rows.encode()})
    assert desk(LINK, "--yes").exit_code == 2
    its = desk.folder / ".cache/iterate/kaggle/datasets/ann/v1/churn/notes/plants.csv"
    ran = desk(LINK, "--yes", "--labels", str(its), "--key", "image", "--target", "leaves")
    assert ran.exit_code == 0, ran.output
    assert "classes: 0 (8), 1 (8), 2 (8)" in " ".join(ran.output.split())


def test_a_table_that_cannot_be_read_is_not_offered_for_a_run(desk: _Desk, plants: Kaggle) -> None:
    """Before the download the names of the files are all there is, and then it is the first."""
    photos = {f"{n}.png": _png(n, 1) for n in range(24)}
    some = {"a.csv": b"", "b.csv": b"one\n1\n2\n", "plants.csv": LEAVES.encode()}
    plants.holds({**photos, **some})
    ran = desk(LINK, "--yes")
    assert ran.exit_code == 2
    assert TO_A_TABLE in ran.lines


def test_what_is_changed_in_the_dataset_counts_for_the_next_run(
    desk: _Desk, plants: Kaggle
) -> None:
    """A refusal names its folder, so that is where somebody sorts the photos or adds a table."""
    plants.holds(
        {f"all/{kind}{n}.png": _png(n, k) for k, kind in enumerate("ab") for n in range(12)}
    )
    ran = desk(LINK, "--yes")
    assert LIES_IN in ran.lines
    there = desk.folder / ".cache/iterate/kaggle/datasets/ann/v1/churn"
    for one in [*(there / "all").iterdir()]:
        (there / "all" / one.name[0]).mkdir(exist_ok=True)
        one.rename(there / "all" / one.name[0] / one.name)
    ran = desk(LINK, "--yes")
    assert ran.exit_code == 0, ran.output
    assert "classes: a (12), b (12)" in " ".join(ran.output.split())
    assert len(plants.downloads()) == 1


def test_one_table_for_both_sides_keeps_the_split_of_the_dataset(
    desk: _Desk, plants: Kaggle
) -> None:
    """And a form for answers, which names the test photos too, does not count."""
    album = {
        f"{side}/{n}.png": _png(n, k)
        for k, side in enumerate(("train", "test", "val"))
        for n in range(12 * k, 12 * k + 12)
    }
    rows = "image,label\n" + "".join(
        f"{name},{'cat' if n % 2 else 'dog'}\n" for n, name in enumerate(album)
    )
    form = b"image,label\n1.png,cat\n2.png,cat\n"
    plants.holds({**album, "labels.csv": rows.encode(), "sample_submission.csv": form})
    ran = desk(LINK, "--yes")
    assert ran.exit_code == 0, ran.output
    assert (
        "24 photos. Left out: val (12 photos, one test folder is enough); "
        "sample_submission.csv (a form for answers)"
    ) in ran.lines
    assert ran.door is not None
    rows_ = ran.door["dataset"]
    assert (rows_.n_train, rows_.n_test, {*rows_.train_target}) == (12, 12, {"cat", "dog"})
    shown = " ".join(ran.output.split())
    assert "split: its own, from the folders" in shown
    assert "raw_files/ a copy of these photos" in shown


def test_the_folder_on_the_screen_is_the_dataset_where_its_photos_and_table_lie_in_one(
    desk: _Desk, plants: Kaggle
) -> None:
    """Not the folder that is made out of it, nor one of its own folders."""
    sides = [("train", range(12)), ("test", range(8))]
    album = {f"data/{side}/{n}.png": _png(n, len(side)) for side, many in sides for n in many}
    rows = "image,label\n" + "".join(
        f"{side}/{n}.png,{'cat' if n % 2 else 'dog'}\n" for side, many in sides for n in many
    )
    more = {f"samples/{n}.png": _png(n, 7) for n in range(50, 54)}
    plants.holds({**album, **more, "data/labels.csv": rows.encode()})
    ran = desk(LINK, "--yes")
    assert ran.exit_code == 0, ran.output
    shown = " ".join(ran.output.split())
    assert "/.cache/iterate/kaggle/datasets/ann/v1/churn labels: labels.csv" in shown
    assert "split: its own, from the folders, 12 train / 8 holdout" in shown


@pytest.mark.parametrize("held", ['[{"source": "a"}]', '{"sources": 5}', "{}", "no json"])
def test_a_link_file_of_another_program_beside_your_table_changes_nothing(
    tmp_path: Path, held: str
) -> None:
    (tmp_path / "link.json").write_text(held)
    assert cli_module._came_from(str(tmp_path / "train.csv"), None) == ""
    assert cli_module._came_from(None, None) == ""
    (tmp_path / "link.json").chmod(0)
    assert cli_module._came_from(str(tmp_path / "train.csv"), None) == ""


def test_the_row_on_kaggles_score_names_a_way_that_a_photo_run_takes(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Many classes that are whole numbers are read as numbers, and no typed word changes that."""
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT, ITERATE_RUNS_DIR=str(desk.folder / ".iterate/runs"))
    album = {f"train/{n}.png": _png(n, n % 25) for n in range(100)}
    rows = "image,label\n" + "".join(f"{n}.png,{n % 25}\n" for n in range(100))
    races.sails({**album, "train.csv": rows.encode()})
    ran = desk(PAGE, typed=["yes", "no"])
    way = "which takes label as labels. For that, add: --metric accuracy"
    assert _judging(ran)[0].startswith(f"{CALLED} Categorization Accuracy, {way}")
    assert desk(PAGE, "--metric", "accuracy", "--yes").exit_code == 0


def test_a_competition_of_photos_says_how_kaggle_judges_it(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT, ITERATE_RUNS_DIR=str(desk.folder / ".iterate/runs"))
    races.sails(_album())
    ran = desk(PAGE, typed=["yes", "main is accuracy", "yes"])
    way, held = "To judge the tries by it, type: main is accuracy", "on photos that this run holds"
    first, second = _judging(ran)
    assert first.startswith(f"{CALLED} Categorization Accuracy. {way}. A score here is {held}")
    assert "and this run goes by it too. " in second
    assert "its files lie in ~/.cache/iterate/kaggle/competitions/sails/v1/sails" in ran.lines
    assert ran.door is not None
    assert ran.door["run_record"].link == PAGE
