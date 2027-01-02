"""Which table of an unpacked dataset a run gets, and what it says of the rest."""

from __future__ import annotations

import re
import unicodedata
import warnings
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from iterate.adapters.data import unpacked
from iterate.adapters.data.tabular import read_table
from iterate.adapters.data.unpacked import (
    NoTable,
    Picked,
    Several,
    Table,
    are_photos,
    choose,
    expect_a_table,
    to_pick,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

pytestmark = pytest.mark.unit

PEOPLE = "id,age,left\n1,20,0\n2,30,1\n3,40,0\n"
OTHERS = "id,age,left\n4,50,1\n5,60,0\n"
NO_ANSWERS = "id,age\n4,50\n5,60\n"
FORM = "id,left\n4,0\n5,0\n"
TOWNS = "town,beds\nRome,4\n"


def put(home: Path, files: dict[str, str | bytes]) -> Path:
    for name, held in files.items():
        to = home / name
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(held if isinstance(held, bytes) else held.encode())
    return home


def took(home: Path, **how: object) -> Picked:
    picked = choose(home, **how)  # type: ignore[arg-type]
    assert picked is not None
    return picked


def names(home: Path, picked: Picked) -> list[str | None]:
    """The files of ``data``, ``train`` and ``holdout``."""
    each = (picked.data, picked.train, picked.holdout)
    return [one and one.relative_to(home).as_posix() for one in each]


def the(name: str) -> Callable[[Several], Table]:
    """The user who picks this table at the question."""
    return lambda several: next(one for one in several.tables if one.name == name)


# ─── The file that a link names ────────────────────────────────────────────


@pytest.mark.parametrize(
    "file", ["b/people.csv", "people.csv", "B/People.CSV", "/b/people.csv", "b"]
)
def test_the_file_a_link_names_is_taken_in_front_of_every_rule(tmp_path: Path, file: str) -> None:
    home = put(tmp_path, {"train.csv": PEOPLE, "test.csv": OTHERS, "b/people.csv": OTHERS})
    picked = took(home, file=file)
    assert names(home, picked) == ["b/people.csv", None, None]
    assert picked.told == "using b/people.csv, as your link says: 2 rows, 3 columns"


def test_a_name_is_found_however_its_accents_are_written(tmp_path: Path) -> None:
    written = unicodedata.normalize("NFD", "größen.csv")
    home = put(tmp_path, {written: PEOPLE, "한국어 자료.csv": OTHERS})
    assert took(home, file=unicodedata.normalize("NFC", written)).data == home / written
    assert took(home, file="한국어 자료.csv").data == home / "한국어 자료.csv"


def test_a_name_that_stands_in_two_folders_is_a_question(tmp_path: Path) -> None:
    home = put(tmp_path, {"old/a.csv": PEOPLE, "new/a.csv": OTHERS, "b.csv": PEOPLE})
    with pytest.raises(Several, match=r"^your link leads to 2 tables, and a run takes one$") as two:
        choose(home, file="a.csv")
    assert [one.name for one in two.value.tables] == ["new/a.csv", "old/a.csv"]
    assert names(home, took(home, file="old/a.csv"))[0] == "old/a.csv"


def test_a_link_to_a_folder_leaves_the_rules_to_what_is_in_it(tmp_path: Path) -> None:
    home = put(tmp_path, {"a/train.csv": PEOPLE, "a/test.csv": OTHERS, "ab.csv": PEOPLE})
    assert names(home, took(home, file="a")) == [None, "a/train.csv", "a/test.csv"]


def test_what_a_zip_held_is_found_by_the_name_of_the_zip(tmp_path: Path) -> None:
    home = put(tmp_path, {"train/train.csv": PEOPLE, "other.csv": PEOPLE})
    assert names(home, took(home, file="train.csv.zip"))[0] == "train/train.csv"
    assert names(home, took(home, file="train.zip"))[0] == "train/train.csv"


@pytest.mark.parametrize(
    ("file", "why"),
    [
        ("c.csv", "is not in it"),
        ("c.txt", "is not in it"),
        ("rows.sqlite", "is no CSV"),
        ("left/out.json", "is no CSV"),
        ("sample_submission.csv", "is a sample submission, and its answers are made up"),
    ],
)
def test_a_link_to_no_table_is_refused_with_the_tables_there_are(
    tmp_path: Path, file: str, why: str
) -> None:
    files = {"a.csv": PEOPLE, "b.csv": PEOPLE, "rows.sqlite": "", "sample_submission.csv": FORM}
    home = put(tmp_path, files)
    for refuse in (lambda: choose(home, file=file), lambda: expect_a_table(files, file=file)):
        with pytest.raises(NoTable) as refused:
            refuse()
        assert str(refused.value) == f"{file!r} {why}. The dataset holds a.csv and b.csv"


def test_a_link_to_an_empty_file_is_refused_with_the_tables_there_are(tmp_path: Path) -> None:
    home = put(tmp_path, {"empty.csv": "a,b\n", "a.csv": PEOPLE})
    with pytest.raises(NoTable) as refused:
        choose(home, file="empty.csv")
    assert str(refused.value) == (
        "there is no table in 'empty.csv' for a run: empty.csv has no rows. The dataset holds a.csv"
    )


def test_a_txt_file_is_a_table_only_where_a_link_names_it(tmp_path: Path) -> None:
    files = {"KDD.arff": "", "KDDTest+.txt": OTHERS, "KDDTrain+.txt": PEOPLE.replace(",", ";")}
    home = put(tmp_path, files)
    for refuse in (lambda: choose(home), lambda: expect_a_table(files)):
        with pytest.raises(NoTable) as refused:
            refuse()
        # Its example is no test file.
        assert str(refused.value) == (
            "there is no CSV in it, only KDD.arff, KDDTest+.txt and KDDTrain+.txt. If a .txt file "
            "holds the table, name it in the link, as in ?select=KDDTrain%2B.txt"
        )
    with pytest.raises(NoTable, match=r", as in \?select=the%20only\.txt$"):
        expect_a_table(["the only.txt"])
    expect_a_table(files, file="KDDTrain+.txt")
    told = took(home, file="KDDTrain+.txt").told
    assert told == "using KDDTrain+.txt, as your link says: 3 rows, 3 columns"
    assert names(home, took(put(home, {"a.csv": PEOPLE})))[0] == "a.csv"


def test_a_train_file_a_link_names_keeps_what_its_test_file_lacks(tmp_path: Path) -> None:
    home = put(tmp_path, {"train.csv": PEOPLE, "test.csv": NO_ANSWERS, "shops.csv": PEOPLE})
    picked = took(home, file="train.csv")
    assert picked.missing == ("left",)
    assert picked.told == (
        "using train.csv, as your link says: 3 rows, 3 columns. test.csv has no column left, so it "
        "is left out"
    )
    assert took(home, file="test.csv").missing == ()


# ─── One table ─────────────────────────────────────────────────────────────


def test_the_only_table_is_taken(tmp_path: Path) -> None:
    rows = "a,b\n" + "1,2\n" * 1234
    picked = took(put(tmp_path, {"in/People.CSV": rows, "submission.md": "a,b", "a.png": "x"}))
    told = "using in/People.CSV, the only CSV in it: 1,234 rows, 2 columns"
    assert picked == Picked(tmp_path / "in/People.CSV", None, None, told)
    assert took(put(tmp_path, {"in/People.CSV": "a\tb\n1\t2\n"})).told.endswith("1 row, 2 columns")


@pytest.mark.parametrize(
    "form",
    [
        "gender_submission.csv",
        "SampleSubmission (1).csv",
        "x/submission.csv",
        "sample_submmission.csv",
        "sample_submit.csv",
        "sample_sub.csv",
    ],
)
def test_a_form_for_answers_is_no_table_to_learn_from(tmp_path: Path, form: str) -> None:
    home = put(tmp_path, {"people.csv": PEOPLE, form: FORM})
    assert took(home).told == (
        f"using people.csv, the only table a run can use: 3 rows, 3 columns. {form} has no true "
        "answers, so it is left out"
    )
    (home / "people.csv").unlink()
    with pytest.raises(NoTable, match=r"^there is no CSV to learn from in it, only "):
        choose(home)


@pytest.mark.parametrize(
    "name", ["submissions.csv", "submitted.csv", "sample_subset.csv", "sub-01.csv"]
)
def test_a_table_is_no_form_for_answers_by_half_its_name(tmp_path: Path, name: str) -> None:
    assert names(tmp_path, took(put(tmp_path, {name: PEOPLE})))[0] == name


def test_of_a_form_for_answers_no_row_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = "id,age,casual,count,day\n1,2,3,4,5\n"
    files: dict[str, str | bytes] = {"train.csv": train, "test.csv": NO_ANSWERS}
    # Behind its header it can be read by nobody.
    files["sample_submission.csv"] = b'id,count\n\xff"\n1,"2\n'
    seen: list[str] = []
    monkeypatch.setattr(
        unpacked, "read_table", lambda path: seen.append(path.name) or read_table(path)
    )
    assert took(put(tmp_path, files)).missing == ("count", "day", "casual")
    assert seen == ["test.csv", "train.csv"]


# ─── A train and a test file ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("train", "test"),
    [
        ("train.csv", "test.csv"),
        ("Corona_NLP_train.csv", "Corona_NLP_test.csv"),
        ("fraudTrain.csv", "fraudTest.csv"),
        ("KDDTrain.csv", "KDDTest.csv"),
        ("traindata.csv", "testdata.csv"),
        ("TrainSet.tsv", "TestSet.tsv"),
        ("cs-training.1600.csv", "cs-validation.csv"),
        ("a/twitter_training.csv", "b/holdout.csv"),
    ],
)
def test_a_train_and_a_test_file_with_the_same_columns_are_the_split(
    tmp_path: Path, train: str, test: str
) -> None:
    # The order of the columns is another one.
    home = put(tmp_path, {train: PEOPLE, test: "left,age,id\n1,50,4\n0,60,5\n"})
    picked = took(home)
    assert names(home, picked) == [None, train, test]
    assert picked.told == (
        f"using {train} and {test}, the split it comes with: 3 rows to learn from, 2 to score on, 3 "
        "columns"
    )
    assert picked.missing == ()


def people(ids: Iterable[int]) -> str:
    return "id,age,left\n" + "".join(f"{n},{20 + n % 50},{n % 2}\n" for n in ids)


@pytest.mark.parametrize(
    ("test", "out"),
    [
        (range(198, 218), False),
        (range(197, 217), True),
        # Behind the first 1,000 rows nobody looks.
        ([*range(200, 1200), *range(200)], False),
    ],
)
def test_a_test_file_with_more_than_one_row_in_ten_of_the_train_file_is_left_out(
    tmp_path: Path, test: Iterable[int], out: bool
) -> None:
    home = put(tmp_path, {"train.csv": people(range(200)), "test.csv": people(test)})
    picked = took(home)
    assert picked.told.endswith(". test.csv repeats rows of train.csv, so it is left out") is out
    assert names(home, picked)[0] == ("train.csv" if out else None)


def test_a_row_is_known_again_however_it_is_written(tmp_path: Path) -> None:
    train = "id,town\n1,Köln\n2,Rom\n".encode("latin-1")
    test = '"id","town"\r\n"3","Ulm"\r\n"1","Köln"\r\n'.encode("latin-1")
    assert " repeats rows of " in took(put(tmp_path, {"train.csv": train, "test.csv": test})).told


def test_the_number_that_pandas_gives_a_row_is_no_part_of_it(tmp_path: Path) -> None:
    """It stands under no name, and each file counts its own rows."""
    train = ",age,left\n0,20,0\n1,30,1\n2,40,0\n"
    home = put(tmp_path, {"train.csv": train, "test.csv": ",age,left\n0,30,1\n"})
    assert " repeats rows of " in took(home).told
    put(home, {"test.csv": ",age,left\n0,50,0\n1,60,1\n"})
    assert names(home, took(home)) == [None, "train.csv", "test.csv"]


def test_texts_that_share_lines_are_no_rows_that_repeat(tmp_path: Path) -> None:
    def letters(ids: Iterable[int]) -> str:
        each = (f'{n},"{n} is late.\n\nKind regards\nThe shop\n"\n' for n in ids)
        return "id,text\n" + "".join(each) + "\n"

    home = put(tmp_path, {"train.csv": letters(range(5)), "test.csv": letters(range(5, 8))})
    assert names(home, took(home)) == [None, "train.csv", "test.csv"]


def test_a_very_long_cell_is_no_reason_to_stop(tmp_path: Path) -> None:
    home = put(tmp_path, {"train.csv": f"id,text\n1,{'x' * 200_000}\n", "test.csv": "id,text\n2,y"})
    assert names(home, took(home)) == [None, "train.csv", "test.csv"]


def test_of_two_test_files_the_one_called_test_is_scored_on_where_it_can_be(tmp_path: Path) -> None:
    home = put(tmp_path, {"Train.csv": PEOPLE, "Dev.csv": OTHERS, "Test.csv": OTHERS + "6,1,1\n"})
    picked = took(home)
    assert names(home, picked) == [None, "Train.csv", "Test.csv"]
    assert picked.told.endswith(". Dev.csv is one more test file, so it is left out")
    picked = took(put(home, {"Test.csv": PEOPLE}))
    assert names(home, picked) == [None, "Train.csv", "Dev.csv"]
    assert picked.told.endswith(". Test.csv repeats rows of Train.csv, so it is left out")


def test_a_validation_file_is_scored_on_where_the_test_file_has_no_answers(tmp_path: Path) -> None:
    home = put(tmp_path, {"train.csv": PEOPLE, "val.csv": OTHERS, "test.csv": NO_ANSWERS})
    picked = took(home)
    assert names(home, picked) == [None, "train.csv", "val.csv"]
    assert picked.told.endswith("3 columns. test.csv has no column left, so it is left out")
    assert picked.missing == ("left",)


def test_a_train_file_stands_alone_where_the_test_file_lacks_a_column(tmp_path: Path) -> None:
    home = put(tmp_path, {"train.csv": PEOPLE, "test.csv": NO_ANSWERS})
    picked = took(home)
    assert names(home, picked) == ["train.csv", None, None]
    assert picked.told == (
        "using train.csv: 3 rows, 3 columns. test.csv has no column left, so it is left out"
    )
    assert picked.missing == ("left",)
    assert took(put(home, {"gender_submission.csv": FORM})).told.endswith(
        ". test.csv has no column left and gender_submission.csv has no true answers, so they are "
        "left out"
    )


def test_a_test_file_can_have_one_column_alone(tmp_path: Path) -> None:
    home = put(tmp_path, {"train.csv": "text,label\nhi,1\nbye,0\n", "test.csv": "text\nhello\n"})
    picked = took(home)
    assert (names(home, picked)[0], picked.missing) == ("train.csv", ("label",))
    assert took(home, file="test.csv").told == "using test.csv, as your link says: 1 row, 1 column"


@pytest.mark.parametrize("target", ["", "left"])
@pytest.mark.parametrize(
    "files",
    [
        {"X_train.csv": NO_ANSWERS, "X_test.csv": "id,age\n6,70\n", "y_train.csv": "left\n0\n1\n"},
        {"X_train.csv": NO_ANSWERS, "y_train.csv": "left\n0\n1\n", "y_test.csv": "left\n1\n"},
        {"train_values.csv": NO_ANSWERS, "test_values.csv": "id,age\n6,7\n", "train_labels.csv": FORM},
        {"train_values.csv": NO_ANSWERS, "train_labels.csv": "id,town,left\n4,Rome,0\n5,Rome,1\n"},
        {"values.csv": NO_ANSWERS, "labels.csv": FORM},
    ],
)
def test_answers_in_a_file_of_their_own_make_a_question(
    tmp_path: Path, files: dict[str, str | bytes], target: str
) -> None:
    """Alone they have nothing to learn from. Without them the features would be the split, and
    one of the features would be predicted."""
    with pytest.raises(Several) as several:
        choose(put(tmp_path, files), target=target)
    its = [one for one in several.value.tables if "left" in one.columns]
    if target and len(its) == 1 and len(its[0].columns) > 1:
        other = next(name for name in files if "values" in name and "test" not in name)
        assert several.value.tables == (*its,)
        assert str(several.value).startswith(
            f"it holds one table with a column left, and {other} starts with the same column. A "
            f"run joins no tables, so it learns from {its[0].name} alone"
        )
    else:
        assert str(several.value).startswith("it holds ")


@pytest.mark.parametrize(
    "others",
    [
        {"towns.csv": TOWNS},
        # A test file holds nothing to learn from, and another train file has rows of its own.
        {"test.csv": "text\nhello\n", "towns.csv": TOWNS},
        {"bikes_train.csv": "day,bikes\n1,2\n", "towns.csv": TOWNS},
    ],
)
def test_a_text_and_its_label_are_a_table_beside_others(
    tmp_path: Path, others: dict[str, str | bytes]
) -> None:
    home = put(tmp_path, {"messages.csv": "text,label\nhi,1\nbye,0\n", **others})
    assert names(home, took(home, target="label"))[0] == "messages.csv"


def test_a_table_with_more_than_its_answers_is_taken_beside_one_with_the_same_ids(
    tmp_path: Path,
) -> None:
    home = put(tmp_path, {"people.csv": PEOPLE, "ages.csv": NO_ANSWERS, "towns.csv": TOWNS})
    assert names(home, took(home, target="left"))[0] == "people.csv"


def test_where_the_train_file_cannot_be_used_nothing_is_taken_unasked(tmp_path: Path) -> None:
    home = put(tmp_path, {"train.csv": 'id,age,left\n1,"2,0\n', "test.csv": OTHERS})
    for target, which in (("", ""), ("left", " with a column left")):
        with pytest.raises(Several) as several:
            choose(home, target=target)
        said = f"it holds one table{which}, and a run takes one. train.csv cannot be read as a CSV"
        assert str(several.value).startswith(said)
    picked = took(home, ask=the("test.csv"))
    assert picked.told.startswith("using test.csv, as you said: 2 rows, 3 columns. train.csv cannot")


ASKS = "sampleSubmission.csv asks for it and test.csv does not have it"


@pytest.mark.parametrize(
    ("form", "missing", "because"),
    [
        (None, ("count", "casual", "start"), ""),
        ("id,casual\n9,0\n", ("casual", "count", "start"), ASKS),
        ('\ufeff"start","id","count"\r\n9,0,0\r\n', ("start", "count", "casual"), ""),
        ("id,left\n9,0\n", ("count", "casual", "start"), ""),
    ],
)
def test_of_several_missing_columns_the_form_for_answers_says_which(
    tmp_path: Path, form: str | None, missing: tuple[str, ...], because: str
) -> None:
    home = put(
        tmp_path, {"train.csv": "id,start,age,casual,count\n1,2,3,4,5\n", "test.csv": NO_ANSWERS}
    )
    if form is not None:
        put(home, {"sampleSubmission.csv": form})
    picked = took(home)
    assert (picked.missing, picked.because) == (missing, because)
    assert f"test.csv has no column {missing[0]}" in picked.told


@pytest.mark.parametrize("train", ["train.csv", "b/train.csv"])
def test_why_the_only_missing_column_is_the_one_to_predict_is_said(
    tmp_path: Path, train: str
) -> None:
    home = put(tmp_path, {train: PEOPLE, "test.csv": NO_ANSWERS})
    assert took(home).because == "test.csv has every column but this one"
    assert took(home, file="train.csv").because == took(home).because
    assert took(put(tmp_path / "alone", {"people.csv": PEOPLE})).because == ""


def test_a_file_with_the_answers_of_the_test_file_is_not_taken_for_it(tmp_path: Path) -> None:
    home = put(
        tmp_path,
        {
            "train.csv": "id,text,toxic,insult\n1,hi,0,0\n2,you,1,1\n",
            "test.csv": "id,text\n3,hey\n",
            "test_labels.csv": "id,toxic,insult\n3,0,0\n",
        },
    )
    picked = took(home)
    assert picked.missing == ("insult", "toxic")
    assert picked.told.endswith(
        ". test.csv has no column insult and test_labels.csv has other columns, so they are left "
        "out"
    )


def test_a_test_file_can_call_the_id_something_else(tmp_path: Path) -> None:
    train = "AnimalID,age,left\n1,20,0\n2,30,1\n"
    home = put(tmp_path, {"train.csv": train, "test.csv": "ID,age\n3,40\n"})
    assert took(home).missing == ("left", "AnimalID")


def test_the_number_of_a_row_is_no_answer(tmp_path: Path) -> None:
    train = ",age,left\n0,20,0\n1,30,1\n"
    assert took(put(tmp_path, {"train.csv": train, "test.csv": "age\n50\n"})).missing == ("left",)
    # The test file has the answers, and the run cannot take it as it is.
    with pytest.raises(Several):
        choose(put(tmp_path, {"test.csv": "age,left\n50,0\n"}))


# ─── Several tables ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "files",
    [
        {"Fake.csv": PEOPLE, "True.csv": OTHERS},
        {"train.csv": PEOPLE, "test.csv": NO_ANSWERS, "stores.csv": PEOPLE},
        {"a_train.csv": PEOPLE, "b_train.csv": PEOPLE, "test.csv": NO_ANSWERS},
        {"train.csv": PEOPLE, "train_and_test.csv": PEOPLE},
        {"train_and_test.csv": PEOPLE, "test.csv": NO_ANSWERS},
        {"people.csv": PEOPLE, "test.csv": NO_ANSWERS},
        {"train_times.csv": PEOPLE, "blood_test.csv": "id,iron,zinc,b12\n1,2,3,4\n"},
        {"train.csv": PEOPLE, "testing_sites.csv": TOWNS},
    ],
)
def test_more_than_one_table_is_a_question(tmp_path: Path, files: dict[str, str | bytes]) -> None:
    with pytest.raises(Several):
        choose(put(tmp_path, files))


def test_all_tables_go_to_the_question_and_its_answer_is_taken(tmp_path: Path) -> None:
    home = put(
        tmp_path,
        {"z.csv": PEOPLE, "b/a.csv": NO_ANSWERS, "b/b.csv": "x;y\n1;2\n", "submission.csv": FORM},
    )
    asked: list[Several] = []
    assert choose(home, ask=asked.append) is None
    assert asked[0].tables == (
        Table(home / "z.csv", "z.csv", 3, ("id", "age", "left")),
        Table(home / "b/a.csv", "b/a.csv", 2, ("id", "age")),
        Table(home / "b/b.csv", "b/b.csv", 1, ("x", "y")),
    )
    picked = took(home, ask=the("b/a.csv"))
    assert names(home, picked) == ["b/a.csv", None, None]
    assert picked.told == "using b/a.csv, as you said: 2 rows, 2 columns"


def test_the_question_names_what_is_not_among_the_tables(tmp_path: Path) -> None:
    home = put(tmp_path, {"a.csv": PEOPLE, "b.csv": OTHERS, "c.csv": "", "d.csv": "a,b"})
    left = ". c.csv is empty and d.csv has no rows, so they are left out"
    with pytest.raises(Several) as several:
        choose(home)
    assert str(several.value) == f"it holds 2 tables, and a run takes one{left}"
    assert took(home, ask=the("a.csv")).told.endswith(f"3 rows, 3 columns{left}")


def test_of_many_files_that_are_left_out_three_are_named(tmp_path: Path) -> None:
    home = put(tmp_path, {"a.csv": PEOPLE, **{f"{n}.csv": "" for n in range(9)}})
    three = "0.csv is empty, 1.csv is empty, 2.csv is empty"
    assert took(home).told.endswith(f". {three} and 6 more, so they are left out")


def test_only_tables_with_the_column_to_predict_count(tmp_path: Path) -> None:
    home = put(tmp_path, {"train.csv": PEOPLE, "test.csv": NO_ANSWERS, "towns.csv": TOWNS})
    picked = took(home, target="left")
    assert (names(home, picked)[0], picked.missing) == ("train.csv", ("left",))
    assert picked.told == (
        "using train.csv, the only one with a column left: 3 rows, 3 columns. test.csv has no "
        "column left, so it is left out"
    )
    with pytest.raises(Several, match=r"^it holds 2 tables with a column age, and a ru") as several:
        choose(home, target="age")
    assert [one.name for one in several.value.tables] == ["test.csv", "train.csv"]
    with pytest.raises(Several, match=r"^it holds 3 tables, and a run takes one$"):
        choose(home, target="no such")


def test_a_picked_train_file_keeps_what_its_own_test_file_lacks(tmp_path: Path) -> None:
    home = put(
        tmp_path,
        {
            "adult_train.csv": "id,age,pay\n1,2,3\n",
            "adult_test.csv": "id,age,pay\n1,2,3\n",
            "titanic_train.csv": PEOPLE,
            "titanic_test.csv": NO_ANSWERS,
            "zoo_test.csv": "id,left\n1,1\n",
        },
    )
    picked = took(home, ask=the("titanic_train.csv"))
    assert picked.missing == ("left",)
    assert picked.told == (
        "using titanic_train.csv, as you said: 3 rows, 3 columns. titanic_test.csv has no column "
        "left, so it is left out"
    )
    assert took(home, ask=the("titanic_test.csv")).missing == ()


def test_a_picked_table_gets_no_other_test_file(tmp_path: Path) -> None:
    files: dict[str, str | bytes] = {
        "people.csv": PEOPLE,
        "ages.csv": NO_ANSWERS,
        "train.csv": "id,text,y\n1,a,0\n",
        "test.csv": "id,text\n2,b\n",
    }
    home = put(tmp_path, files)
    for picked in (took(home, file="people.csv"), took(home, ask=the("people.csv"))):
        assert (picked.missing, picked.told.count("left out")) == ((), 0)
    # One with no other columns than the table has is its test file.
    put(home, {"test.csv": NO_ANSWERS})
    for picked in (took(home, file="people.csv"), took(home, ask=the("people.csv"))):
        assert picked.missing == ("left",)


# ─── No table ──────────────────────────────────────────────────────────────


EXCEL = "file you need in Excel, save the sheet as CSV (File, Save As) and pass that"


@pytest.mark.parametrize(
    ("files", "there", "way"),
    [
        (["in/a.xlsx", "b.xlsx", "a.txt"], "a.txt, b.xlsx and a.xlsx", f"open the .xlsx {EXCEL}"),
        (["old.XLS"], "old.XLS", f"open the .xls {EXCEL}"),
        (["a.7z", "b.json"], "a.7z and b.json", "unpack the .7z file and pass the table in it"),
        (["a.csv.gz"], "a.csv.gz", "unpack the .gz file and pass the table in it"),
        (
            ["a.sqlite"],
            "a.sqlite",
            "save the table you need of the .sqlite database as CSV and pass that",
        ),
        (
            ["a.json"],
            "a.json",
            "turn the .json file into a CSV, a row for each record, and pass that",
        ),
        (
            ["a.parquet", "1.png"],
            "1.png and a.parquet",
            "turn the table you need into a CSV and pass that",
        ),
        (
            [*(f"{n}.wav" for n in range(1200)), "a", "a.npy"],
            "1,200 .wav, 1 without an ending and 1 .npy",
            "turn the table you need into a CSV and pass that",
        ),
        (
            [f"{n}.{kind}" for n in range(3) for kind in ("xls", "md", "pdf", "py", "r")],
            "3 .md, 3 .pdf, 3 .py and 6 more",
            f"open the .xls {EXCEL}",
        ),
    ],
)
def test_without_a_table_it_says_what_is_there_and_what_helps(
    tmp_path: Path, files: list[str], there: str, way: str
) -> None:
    home = put(tmp_path, dict.fromkeys(files, "x"))
    for refuse in (lambda: choose(home), lambda: expect_a_table(files)):
        with pytest.raises(NoTable) as refused:
            refuse()
        assert str(refused.value) == f"there is no CSV in it, only {there}. Download it, {way}"


def test_an_empty_dataset_says_so(tmp_path: Path) -> None:
    for refuse in (lambda: choose(tmp_path), lambda: expect_a_table([])):
        with pytest.raises(NoTable, match=r"^there is no file in it$"):
            refuse()


@pytest.mark.parametrize(
    ("held", "why"),
    [
        (b"", "is empty"),
        (b"\n  \n\n", "is empty"),
        (b"id,age,left\n", "has no rows"),
        (
            b"word\nthe\na\n",
            "has only one column (commas, semicolons or tabs part the cells of a CSV)",
        ),
        (b"PK\x03\x04\x14\x00\x06\x00", "is an Excel file"),
        (
            b'a,b\n1,"x\n2,y\n',
            "cannot be read as a CSV (Error tokenizing data. C error: EOF inside",
        ),
        (b"Sales of 2020\n\na,b\n1,2\n3,4\n", "has only one column"),
        ("id\tname\n1\tZo\n".encode("utf-16"), "cannot be read as a CSV (is it in UTF-8?)"),
    ],
)
def test_a_file_no_run_can_use_is_never_taken_and_named(
    tmp_path: Path, held: bytes, why: str
) -> None:
    home = put(tmp_path, {"data.csv": held})
    with pytest.raises(NoTable) as refused:
        choose(home)
    assert str(refused.value).startswith(f"there is no table in it for a run: data.csv {why}")
    told = took(put(home, {"people.csv": PEOPLE})).told
    used = "using people.csv, the only table a run can use: 3 rows, 3 columns. data.csv "
    assert told.startswith(f"{used}{why}")
    assert told.endswith(", so it is left out")


@pytest.mark.parametrize(
    ("photos", "tables", "which"), [(20, 1, True), (19, 1, False), (21, 20, True), (20, 20, False)]
)
def test_photos_are_told_from_a_table_with_pictures(photos: int, tables: int, which: bool) -> None:
    files = [*(f"in/{n}.JPG" for n in range(photos)), *(f"{n}.csv" for n in range(tables))]
    assert are_photos(files) is which
    # A table that a link names is one all the same, and a photo that was open names nothing.
    assert not are_photos(files, file="0.csv")
    assert not are_photos(files, file="0.csv.zip")
    assert are_photos(files, file="in/0.JPG") is which


def test_a_link_to_a_folder_with_photos_is_for_photos_whatever_lies_beside_it() -> None:
    files = [*(f"photos/{n}.jpg" for n in range(20)), *(f"tables/{n}.csv" for n in range(30))]
    assert not are_photos(files)
    assert are_photos(files, file="photos")
    assert not are_photos(files, file="tables")


def test_a_few_photos_alone_are_too_few_for_a_run(tmp_path: Path) -> None:
    home = put(tmp_path, {f"{n}.png": b"x" for n in range(18)})
    way = r"A link needs 20 photos\. Download it and pass its folder with --data$"
    with pytest.raises(NoTable, match=rf"only 18 \.png\. {way}"):
        choose(home)


def test_what_a_mac_adds_to_an_archive_is_no_photo() -> None:
    assert not are_photos([f"__MACOSX/{n}.jpg" for n in range(30)])
    assert to_pick(["__MACOSX/._plants.csv", "a/test.csv", "b/plants.csv"]) == "b/plants.csv"
    assert to_pick(["__MACOSX/._plants.csv", "sample_submission.csv", "1.jpg"]) == ""


def test_a_link_is_told_a_table_that_can_be_read_where_it_is_here(tmp_path: Path) -> None:
    held = {"a.csv": "", "b.csv": "one\n1\n", "c.csv": "a,b\n1,2\n1,2,3\n", "d.csv": "a,b\n1,2\n"}
    held["test.csv"] = "image\n1.jpg\n"  # a list of the test photos
    for name, text in held.items():
        (tmp_path / name).write_text(text)
    assert to_pick(held) == "a.csv"
    assert to_pick(held, tmp_path) == "d.csv"
    assert to_pick(["a.csv", "b.csv", "test.csv"], tmp_path) == ""


# ─── In front of the download ──────────────────────────────────────────────


def test_what_a_zip_holds_is_not_known_before_the_download() -> None:
    expect_a_table(["train.csv.zip", "readme.md"])
    expect_a_table(["train.csv.zip", "a.csv"], file="train.csv")


def test_what_a_system_leaves_in_a_folder_is_no_file_of_it(tmp_path: Path) -> None:
    litter = ["__MACOSX/a.csv", ".hidden.csv", ".ipynb_checkpoints/a.csv", "b/._a.csv", "Thumbs.db"]
    home = put(tmp_path, {name: PEOPLE + name for name in litter})
    with pytest.raises(NoTable, match=r"^there is no file in it$"):
        expect_a_table(litter)
    assert names(home, took(put(home, {"b/a.csv": PEOPLE})))[0] == "b/a.csv"


# ─── What is in the files ──────────────────────────────────────────────────


def test_a_broken_file_that_lies_in_two_folders_is_no_second_one(tmp_path: Path) -> None:
    broken = 'a,b\n1,"2\n'
    home = put(tmp_path, {"a/x.csv": broken, "b/x.csv": broken})
    with pytest.raises(NoTable) as refused:
        choose(home)
    assert "The dataset holds" not in str(refused.value)
    # And a train file there twice is none that cannot be used.
    home = put(tmp_path / "2", {"a/train.csv": PEOPLE, "b/train.csv": PEOPLE, "test.csv": OTHERS})
    assert names(home, took(home)) == [None, "a/train.csv", "test.csv"]


def test_a_file_that_lies_in_two_folders_counts_once(tmp_path: Path) -> None:
    home = put(tmp_path, {"a/Heart.csv": PEOPLE, "heart.csv": PEOPLE, "a/b/heart.csv": PEOPLE})
    assert names(home, took(home))[0] == "heart.csv"
    # One of the same name and the same length is another table.
    put(home, {"a/b/heart.csv": PEOPLE.replace("40", "41")})
    with pytest.raises(Several) as several:
        choose(home)
    assert [one.name for one in several.value.tables] == ["heart.csv", "a/b/heart.csv"]


def test_what_pandas_says_of_a_column_is_kept_for_the_run(tmp_path: Path) -> None:
    rows = "".join(f"{n},{'N/K' if n > 290_000 else n}\n" for n in range(300_000))
    home = put(tmp_path, {"a.csv": f"a,b\n{rows}"})
    with pytest.warns(pd.errors.DtypeWarning):
        read_table(home / "a.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert took(home).data == home / "a.csv"


def test_a_name_cannot_break_the_line_or_reach_the_terminal(tmp_path: Path) -> None:
    home = put(tmp_path, {"a\x1b[2J\nb.csv": PEOPLE})
    assert took(home).told == "using a [2J b.csv, the only CSV in it: 3 rows, 3 columns"
    put(home, {"b.csv": OTHERS, "c\x07.csv": ""})
    with pytest.raises(Several, match=r"c \.csv is empty") as several:
        choose(home)
    with pytest.raises(NoTable, match=r"only a \[2J\.xlsx\.") as none:
        expect_a_table(["a\x1b[2J.xlsx"])
    for said in (several.value, none.value):
        assert re.search(r"[\x00-\x1f]", str(said)) is None
