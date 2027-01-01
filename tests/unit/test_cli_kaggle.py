"""`iterate run` with a link to a dataset on Kaggle in place of a file: how the link is typed, what
stops the run before a download, the table it takes and the question where there are several, what
it then proposes to predict, the way on where its rows cannot be used, and that a corrected run
downloads and asks once. A stand-in answers for Kaggle, and every model is a stand-in."""

from __future__ import annotations

import dataclasses
import io
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import nbformat
import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.adapters.data import kaggle
from iterate.adapters.data.tabular import read_table
from iterate.cli import app
from iterate.core import agent_loop, columns
from iterate.core.memory import RunRecord, SqliteMemory, saved_columns
from iterate.llm import factory
from iterate.schemas.experiment import ExperimentResult
from tests.unit.image_fixtures import class_tree
from tests.unit.test_cli_columns import (
    _IRONY,
    _LEARNS,
    _bills,
    _churn,
    _commands,
    _copied,
    _Desk,
    _error,
    _handed,
    _Ran,
    _smell,
    _tweets,
    desk,
)
from tests.unit.test_cli_eval_builder import _Asked
from tests.unit.test_cli_run_evals import _no_paper_is_fetched
from tests.unit.test_cli_run_evals import _run as _whole
from tests.unit.test_kaggle import DENIED, SIGNED, Kaggle, stop
from tests.unit.test_shell import read_back
from tests.unit.test_together import _visits

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["_no_paper_is_fetched", "desk"]

pytestmark = [pytest.mark.unit, pytest.mark.eval_builder]

# The desk ends each run at the door of it.
THE_LOOP = agent_loop.run_supervised

LINK = "https://www.kaggle.com/datasets/ann/churn"
LEAVING = "which customers will leave"
# The question in front, and the one which table it should take.
FRONT = "Enter for yes, no to stop, or type another column: "
WHICH = "Type the number or the name of the one to use, or no to stop: "
EMPTY = "empty.csv is empty, so it is left out"


@pytest.fixture
def site(desk: _Desk, monkeypatch: pytest.MonkeyPatch) -> Kaggle:
    """Kaggle with the public dataset ann/churn, for a user with room on the disk."""
    made = Kaggle()

    def client(timeout: httpx.Timeout) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(made.answer), timeout=timeout)

    monkeypatch.setattr(kaggle, "_client", client)
    monkeypatch.setattr(shutil, "disk_usage", lambda folder: SimpleNamespace(free=made.free))
    monkeypatch.setenv("HOME", str(desk.folder))
    monkeypatch.delenv("XDG_CACHE_HOME")
    made.holds({"telco.csv": _csv(_churn())})
    return made


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def _passengers(rows: int = 300) -> pd.DataFrame:
    draw = np.random.default_rng(1)
    sex = draw.choice(["male", "female"], rows)
    lives = np.where(sex == "female", 0.8, 0.2)
    return pd.DataFrame(
        {
            "PassengerId": range(1, rows + 1),
            "Survived": (draw.random(rows) < lives).astype(int),
            "Pclass": draw.integers(1, 4, rows),
            "Sex": sex,
            "Fare": (draw.random(rows) * 90).round(2),
        }
    )


def _sails(site: Kaggle, *, answers: bool = False) -> pd.DataFrame:
    """A train and a test file, as a competition has them. ``answers``: the test file's too."""
    frame = _passengers()
    test = frame[240:] if answers else frame[240:].drop(columns="Survived")
    form = frame[240:][["PassengerId"]].assign(Survived=0)
    files = {"train.csv": _csv(frame[:240]), "test.csv": _csv(test)}
    site.holds(files if answers else {**files, "gender_submission.csv": _csv(form)})
    return frame


def _shop(site: Kaggle) -> None:
    """Three tables, none of which is more likely than the others."""
    site.holds(
        {
            "b/orders.csv": _csv(_churn(60)),
            "b/my customers.csv": _csv(_churn(80).drop(columns="rooms")),
            "stores.csv": _csv(_passengers(50)),
            "empty.csv": b"",
        }
    )


def _hours(site: Kaggle, *, form: bool) -> None:
    """Rented bikes: the test file lacks the answer and the two numbers that it is the sum of."""
    draw = np.random.default_rng(0)
    warm = draw.normal(20, 8, 600)
    casual = np.maximum(0, warm * 2 + draw.normal(0, 9, 600)).astype(int)
    member = np.maximum(0, warm * 5 + draw.normal(60, 30, 600)).astype(int)
    frame = pd.DataFrame({"warm": warm.round(1), "wet": draw.integers(20, 99, 600)})
    frame = frame.assign(casual=casual, member=member, rented=casual + member)
    files = {"train.csv": _csv(frame[:500]), "test.csv": _csv(frame[500:][["warm", "wet"]])}
    if form:
        files["sample_submission.csv"] = b"row,rented\n1,0\n"
    site.holds(files)


def _nothing_came(ran: _Ran, site: Kaggle) -> bool:
    return (ran.exit_code, ran.door, site.downloads()) == (2, None, [])


def _spoiled(frame: pd.DataFrame, column: str, cell: str | None) -> pd.DataFrame:
    """The rows with something else in the first cell of a column."""
    return frame.assign(**{column: [cell, *frame[column][1:]]})


# ─── how a link is typed ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("words", "said"),
    [
        ((LEAVING, LINK), LEAVING),
        ((LINK, LEAVING), LEAVING),
        ((LEAVING, "--data", LINK), LEAVING),
        ((*LEAVING.split(), LINK), LEAVING),
        ((LINK,), ""),
        (("--data", LINK), ""),
        ((f"{LEAVING} {LINK}",), LEAVING),
        ((f"{LEAVING}? (See {LINK}.)",), f"{LEAVING}? (See"),
        ((LEAVING, "kaggle.com/datasets/ann/churn/data?select=telco.csv"), LEAVING),
        ((f"{LEAVING}, as in last.csv", LINK), f"{LEAVING}, as in last.csv"),
    ],
    ids=[
        *("line and link", "link and line", "the flag", "no quotes", "the link alone"),
        *("the flag alone", "in the line", "at the end of it", "without https", "a file named too"),
    ],
)
def test_a_link_can_stand_wherever_a_file_can(
    desk: _Desk, site: Kaggle, words: tuple[str, ...], said: str
) -> None:
    ran = desk(*words, typed=["", "yes"])
    assert (ran.exit_code, ran.target) == (0, "Churn"), ran.output
    assert desk.jobs[0][:2] == ("pick", said)
    file = desk("churn.csv", "--target", "Churn", "--memory", "other.db", typed=["yes"])
    assert _handed(ran)["train"] == _handed(file)["train"]
    assert len(site.downloads()) == 1


def test_a_file_with_a_space_in_its_name_can_be_typed_as_it_is(desk: _Desk, site: Kaggle) -> None:
    site.holds({"my table.csv": _csv(_churn()), "more.csv": _csv(_churn(50))})
    ran = desk("--data", f"{LINK}?select=my table.csv", "--target", "Churn")
    assert "using my table.csv, as your link says: 400 rows, 7 columns" in ran.lines


def test_a_file_or_a_folder_with_the_name_of_a_link_wins(desk: _Desk, site: Kaggle) -> None:
    bare = "www.kaggle.com/datasets/ann/churn"
    Path(bare).parent.mkdir(parents=True)
    shutil.copy("churn.csv", bare)
    for words in (("--data", bare), (bare,), (f"predict tenure {bare}", "--data", bare)):
        assert desk(*words, "--target", "Churn").exit_code == 0
    class_tree(Path("kaggle.com/datasets/ann/pets"), per_class=6)
    ran = desk("kaggle.com/datasets/ann/pets", typed=["yes"])
    assert type(ran.door and ran.door["target"]).__name__ == "DLModelTarget"
    assert site.asked == []


def test_a_folder_with_the_name_of_a_column_is_no_data_beside_a_link(
    desk: _Desk, site: Kaggle
) -> None:
    Path("tenure").mkdir()
    ran = desk("predict", "tenure", LINK)
    assert (ran.exit_code, ran.target) == (0, "tenure")


@pytest.mark.parametrize(
    ("words", "extra"),
    [
        ((LINK, f"{LINK}/versions/2"), f"{LINK}/versions/2"),
        ((f"predict churn of {LINK} and {LINK}-more",), f"{LINK}-more"),
        ((LINK, "churn.csv"), LINK),
        ((f"predict churn of {LINK}", "churn.csv"), LINK),
        (("pets/", "cats and dogs", LINK), LINK),
        (("./pets", f"cats and dogs from {LINK}"), LINK),
        (("--data", "churn.csv", LINK), LINK),
        (("--data", LINK, "churn.csv"), "churn.csv"),
        (("--data", LINK, f"{LINK}?select=b%2Fa.csv"), f"{LINK}?select=b%2Fa.csv"),
        (("--train", "fit.csv", "--holdout", "held.csv", LINK), LINK),
    ],
)
def test_a_second_link_file_or_folder_is_one_too_many(
    desk: _Desk, site: Kaggle, words: tuple[str, ...], extra: str
) -> None:
    for name in ("fit.csv", "held.csv"):
        shutil.copy("churn.csv", name)
    Path("pets").mkdir()
    ran = desk(*words, "--target", "Churn")
    assert _nothing_came(ran, site)
    said = f"Invalid value: a run takes one file or link, and '{extra}' is one more"
    # No split of the user's own takes a link.
    way = ". For a split of your own pass --train and --holdout"
    assert f"{said}{way if extra == 'churn.csv' else ' '}" in _error(ran)


@pytest.mark.parametrize("flags", [("--train", LINK), ("--holdout", LINK)])
def test_your_own_split_takes_no_link(desk: _Desk, site: Kaggle, flags: tuple[str, ...]) -> None:
    ran = desk(*flags)
    assert _nothing_came(ran, site)
    assert (
        f"Invalid value for '{flags[0]}': --train and --holdout take files of your own, no link. A "
        "link to a dataset on Kaggle goes behind --data, and the run takes the split that it comes "
        "with"
    ) in _error(ran)
    shutil.copy("churn.csv", "fit.csv")
    ran = desk("--data", LINK, "--train", "fit.csv", "--holdout", "churn.csv")
    assert _nothing_came(ran, site)
    assert "--data is split here; --train and --holdout are your own split" in _error(ran)


ONLY_KAGGLE = "iterate reads links of Kaggle only, and this one leads to "


@pytest.mark.parametrize(
    ("address", "said"),
    [
        ("https://www.kaggle.com/code/ann/churn-from-a-to-z", "this link leads to a notebook on"),
        ("https://www.kaggle.com/ann", "this link leads to a profile on Kaggle, not to a dataset"),
        (f"https://me:pass@example.com/churn.csv?{SIGNED}", f"{ONLY_KAGGLE}example.com. Download"),
        ("s3://bucket/churn.csv", f"{ONLY_KAGGLE}bucket. Download the file and pass its path"),
    ],
)
def test_any_other_address_in_the_place_of_the_data_is_refused_by_what_it_leads_to(
    desk: _Desk, site: Kaggle, address: str, said: str
) -> None:
    for words in ((address,), ("--data", address), (LEAVING, address), (f"{LEAVING} {address}.",)):
        ran = desk(*words)
        assert _nothing_came(ran, site)
        assert said in _error(ran)
        assert not any(secret in ran.output for secret in (SIGNED, "pass@", "No such option"))
    assert site.asked == []


@pytest.mark.parametrize(
    "line",
    [
        "which customers will leave, as in https://example.com/blog?",
        "which customers will leave? I found it on kaggle.com",
        "what https://www.kaggle.com/code/ann/churn-from-a-to-z finds",
    ],
)
def test_beside_the_data_any_other_address_is_a_word_of_yours(
    desk: _Desk, site: Kaggle, line: str
) -> None:
    for words in ((line, LINK), (f"{line} {LINK}",), (line, "--data", LINK), (line, "churn.csv")):
        ran = desk(*words, "--fresh", typed=["", "yes"])
        assert ran.exit_code == 0, ran.output
        assert desk.jobs[0][:2] == ("pick", line)
        desk.jobs.clear()


def test_an_address_in_the_line_hides_no_slip_beside_it(desk: _Desk, site: Kaggle) -> None:
    line = "predict churn, as in https://example.com/blog"
    assert "there is no file 'chrun.csv' here" in _error(desk(line, "chrun.csv"))
    class_tree(Path("pets"))
    said = _error(desk("pets", line))
    assert "the labels of a folder are found for you, so a line is not read" in said
    assert site.asked == []


def test_a_link_is_read_before_anything_that_an_install_can_move_is_loaded() -> None:
    """What the last run left to install goes in next, and it can move pandas."""
    code = (
        "import sys; from iterate import cli; "
        f"said, file, link = cli._the_line(['who leaves {LINK}'], None, own_split=False); "
        "print(said, file, link.ref, sorted({'pandas', 'numpy', 'sklearn'} & {*sys.modules}))"
    )
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert ran.stdout == "who leaves None ann/churn []\n"


def test_without_any_data_a_link_is_named_as_a_way(desk: _Desk) -> None:
    said = _error(desk(LEAVING))
    assert "name your file, as in: iterate run churn.csv" in said
    assert "the link to a dataset on Kaggle can stand in its place" in said
    for flag in ("--data", "--train"):
        assert f"Invalid value for '{flag}': path 'chrun.csv' does not exist." in _error(
            desk(flag, "chrun.csv")
        )
    Path("locked.csv").touch(mode=0o000)
    assert "path 'locked.csv' is not readable." in _error(desk("--data", "locked.csv"))


def test_the_help_says_that_a_link_works() -> None:
    shown = CliRunner(env={"COLUMNS": "300"}).invoke(app, ["run", "--help"]).output
    assert "[WHAT TO PREDICT, FILE OR LINK]" in shown
    assert "PATH|LINK" in shown
    assert "The link to a public dataset with tables on Kaggle works too" in " ".join(
        "".join(sign for sign in shown if sign not in "│╭╰─╮╯").split()
    )


# ─── what a run takes ────────────────────────────────────────────────────────


def test_the_only_table_is_named_and_the_question_you_know_follows(
    desk: _Desk, site: Kaggle
) -> None:
    ran = desk(LEAVING, LINK, typed=["", "yes"])
    size, whole = map(kaggle._size, (len(site.versions[1]), len(_csv(_churn()))))
    assert ran.lines[:5] == [
        f"churn, version 1: {size} to download, {whole} on disk, kept in ~/.cache/iterate/kaggle",
        "using telco.csv, the only CSV in it: 400 rows, 7 columns",
        "asking the Eval Builder (gemma4:12b) which column to predict",
        "I would predict Churn: it says who left.",
        FRONT.rstrip(),
    ]
    assert "Churn (No or Yes), because it says who left." in ran.blocks[0]


def test_what_is_here_is_not_downloaded_again_and_a_newer_version_is_told(
    desk: _Desk, site: Kaggle
) -> None:
    first = desk("predict churn", LINK)
    site.holds({"telco.csv": _csv(_churn(200))}, version=2)
    again = desk("predict churn", f"{LINK}?select=telco.csv")
    assert again.lines[0].startswith("churn, version 1: here from an earlier run, in ")
    assert again.lines[2] == "using telco.csv, as your link says: 400 rows, 7 columns"
    assert _handed(again)["train"] == _handed(first)["train"]
    assert len(site.downloads()) == 1
    said, _, link = again.lines[1].partition(": ")
    assert said == "Kaggle has version 2 by now. To use it, take this link"
    newer = desk("predict churn", *read_back(link))
    assert newer.door is not None
    assert newer.door["dataset"].n_train + newer.door["dataset"].n_test == 200


def test_what_there_is_to_copy_is_not_broken_by_the_width_of_the_screen(
    desk: _Desk, site: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert desk("predict churn", LINK).exit_code == 0
    site.holds({"telco.csv": _csv(_churn(200))}, version=2)
    monkeypatch.setattr(cli_module.console, "_width", 40, raising=False)
    ran = desk(LEAVING, LINK)
    assert f"take this link: {LINK}/versions/2\n" in ran.output
    assert f"  iterate run --data {LINK} --target Churn" in ran.lines


def test_a_prompt_run_takes_a_link_too(desk: _Desk, site: Kaggle) -> None:
    site.holds({"tweets.csv": _csv(_tweets())})
    ran = desk(LINK, "--target", "label", "--task", "say whether it is ironic", *_IRONY[2:])
    assert ran.exit_code == 0, ran.output
    assert type(ran.door and ran.door["target"]).__name__ == "PromptTarget"
    assert ran.door is not None
    assert ran.door["run_record"].link == f"{LINK}/versions/1?select=tweets.csv"
    refused = desk(LEAVING, LINK, "--task", "say whether it is ironic", *_IRONY[2:])
    assert f"{LEAVING!r} is one too many" in _error(refused)


def test_of_a_train_file_a_part_is_held_back_and_what_the_test_file_lacks_is_proposed(
    desk: _Desk, site: Kaggle
) -> None:
    frame = _sails(site)
    ran = desk("who survived", LINK, typed=["yes"])
    assert ran.lines[1:3] == [
        "using train.csv: 240 rows, 5 columns. test.csv has no column Survived and "
        "gender_submission.csv has no true answers, so they are left out",
        "the run predicts Survived (0 or 1), because test.csv has every column but this one. It "
        "would leave out PassengerId. Wrong? Say so at the question, or press Ctrl-C and add "
        "--target NAME",
    ]
    assert ran.blocks[0].startswith(
        "predicts Survived (0 or 1), because test.csv has every column but this one. Another one?"
    )
    assert not [job for job in desk.jobs if job[0] == "pick"]
    data = ran.door and ran.door["dataset"]
    assert (data.n_train, data.n_test, data.user_split) == (192, 48, False)
    rows = pd.concat([data.train_target, data.test_target]).sort_index()
    assert rows.tolist() == frame["Survived"][:240].tolist()


def test_a_split_that_a_dataset_comes_with_is_sealed_as_it_is(desk: _Desk, site: Kaggle) -> None:
    frame = _sails(site, answers=True)
    ran = desk("predict survived", LINK, typed=["yes"])
    assert ran.lines[1] == (
        "using train.csv and test.csv, the split it comes with: 240 rows to learn from, 60 to "
        "score on, 5 columns"
    )
    assert "your split: 240 train rows, 60 holdout rows, sealed as given" in ran.lines
    data = ran.door and ran.door["dataset"]
    assert sorted(data.test_target) == sorted(frame["Survived"][240:])
    assert sorted(data.test_features["Fare"]) == sorted(frame["Fare"][240:])


def test_several_tables_are_listed_with_their_columns_and_you_pick(
    desk: _Desk, site: Kaggle
) -> None:
    _shop(site)
    ran = desk(LEAVING, LINK, typed=["2", "", "yes"])
    at = ran.lines.index(f"churn: it holds 3 tables, and a run takes one. {EMPTY}.")
    assert [line.strip() for line in ran.lines[at + 1 : at + 7]] == [
        "1  stores.csv: 50 rows, 5 columns",
        "PassengerId, Survived, Pclass, Sex, Fare",
        "2  b/my customers.csv: 80 rows, 6 columns",
        "customerID, gender, tenure, Contract, Charges, Churn",
        "3  b/orders.csv: 60 rows, 7 columns",
        "customerID, gender, tenure, Contract, rooms, Charges, 1 more",
    ]
    assert ran.lines[at + 7].startswith(WHICH.rstrip())
    assert f"using b/my customers.csv, as you said: 80 rows, 6 columns. {EMPTY}" in ran.output
    assert (ran.target, "rooms" in ran.features) == ("Churn", False)


@pytest.mark.parametrize("answer", ["3", "b/orders.csv", "Orders", "'orders.csv'."])
def test_a_table_is_picked_by_its_number_or_its_name(
    desk: _Desk, site: Kaggle, answer: str
) -> None:
    _shop(site)
    ran = desk(LEAVING, LINK, typed=["7", "0", "what", answer, "", "yes"])
    assert ran.output.count("I cannot tell which one") == 3
    assert "I cannot tell which one '7' is. Type its number, 1 to 3, or no to stop" in ran.output
    assert "using b/orders.csv, as you said: 60 rows, 7 columns" in ran.output
    assert ran.exit_code == 0


@pytest.mark.parametrize("answer", ["stop", "No."])
def test_a_no_at_the_tables_starts_nothing(desk: _Desk, site: Kaggle, answer: str) -> None:
    _shop(site)
    ran = desk(LEAVING, LINK, typed=[answer, "1", "", "yes"])
    assert (ran.exit_code, ran.door, desk.jobs, desk.client.sent) == (1, None, [], [])
    assert not desk.db.exists()


def test_a_name_in_two_folders_is_asked_about_and_told_by_its_number(
    desk: _Desk, site: Kaggle
) -> None:
    site.holds(
        {"a/x.csv": _csv(_churn(60)), "b/x.csv": _csv(_churn(70)), "c.csv": _csv(_churn(80))}
    )
    ran = desk("predict churn", f"{LINK}?select=x.csv", typed=["x.csv", "2", "yes"])
    assert "churn: your link leads to 2 tables, and a run takes one." in ran.lines
    assert (
        "I cannot tell which one 'x.csv' is. Type its number, 1 to 2, or no to stop" in ran.output
    )
    assert "using b/x.csv, as you said: 70 rows, 7 columns" in ran.output


def test_of_very_many_tables_thirty_are_shown_and_the_others_can_be_named(
    desk: _Desk, site: Kaggle
) -> None:
    site.holds({f"day{n:02}.csv": _csv(_churn(20 + n)) for n in range(34)})
    ran = desk("predict churn", LINK, typed=["33", "day32", "yes"])
    assert "and 4 more, each to be picked by its name" in ran.lines
    assert ("  30  day29.csv" in ran.output, "day30.csv" in ran.output) == (True, False)
    assert "I cannot tell which one '33' is. Type its number, 1 to 30, or no to stop" in ran.output
    assert "using day32.csv, as you said: 52 rows, 7 columns" in ran.output
    script = desk(LINK)
    assert [command[1] for command in _commands(script)] == [
        f"{LINK}?select=day{n:02}.csv" for n in range(30)
    ]
    assert script.lines[-1] == "or the same with another file behind ?select="


def test_with_a_target_only_the_tables_that_have_it_count(desk: _Desk, site: Kaggle) -> None:
    _shop(site)
    script = desk(LINK, "--target", "Churn")
    head = "churn: it holds 2 tables with a column Churn, and a run takes one"
    assert f"{head}. {EMPTY}. No run was started. Type the one you mean:" in script.lines
    assert [command[1].partition("=")[2] for command in _commands(script)] == [
        "b%2Fmy%20customers.csv",
        "b%2Forders.csv",
    ]
    assert [desk(*command).target for command in _commands(script)] == ["Churn"] * 2
    asked = desk(LINK, "--target", "Churn", typed=["2", "yes"])
    assert ("stores.csv" in asked.output, asked.target) == (False, "Churn")
    assert "using b/orders.csv, as you said: 60 rows, 7 columns" in asked.output


@pytest.mark.parametrize("typed", [None, ["2"]])
def test_a_slip_in_the_target_is_told_before_a_table_is_picked(
    desk: _Desk, site: Kaggle, typed: Sequence[str] | None
) -> None:
    _shop(site)
    ran = desk(LINK, "--target", "churn", typed=typed)
    said = f"--target: there is no column 'churn' in any of its tables. {EMPTY}. Did you mean Churn?"
    assert said in _error(ran)
    assert (ran.exit_code, ran.door, WHICH in ran.output) == (2, None, False)


def test_a_target_in_a_file_that_was_left_out_is_not_told_without_it(
    desk: _Desk, site: Kaggle
) -> None:
    rows = _churn(60)
    features, answers = _csv(rows.drop(columns="Churn")), _csv(rows[["Churn"]])
    site.holds({"X_train.csv": features, "X_test.csv": features, "y_train.csv": answers})
    said = _error(desk(LINK, "--target", "Churn"))
    assert "no column 'Churn' in any of its tables. y_train.csv has only one column (" in said


@pytest.mark.parametrize("typed", [None, ["yes"]])
def test_the_only_table_with_the_target_is_taken_without_a_question(
    desk: _Desk, site: Kaggle, typed: Sequence[str] | None
) -> None:
    _shop(site)
    ran = desk(LINK, "--target", "Survived", typed=typed)
    said = "using stores.csv, the only one with a column Survived: 50 rows, 5 columns"
    assert f"{said}. {EMPTY}" in ran.lines
    assert ran.target == "Survived"


def test_answers_without_what_tells_them_take_a_yes(desk: _Desk, site: Kaggle) -> None:
    rows = _churn(60)
    answers = rows[["customerID", "Churn"]]
    site.holds({"values.csv": _csv(rows.drop(columns="Churn")), "labels.csv": _csv(answers)})
    said = (
        "churn: it holds one table with a column Churn, and values.csv starts with the same "
        "column. A run joins no tables, so it learns from labels.csv alone."
    )
    ran = desk(LINK, "--target", "Churn", typed=["what", "no"])
    assert (ran.exit_code, ran.door, said in ran.lines) == (1, None, True)
    assert "I cannot tell which one 'what' is. Type yes, or no to stop" in ran.lines
    ran = desk(LINK, "--target", "Churn", typed=["yes", "yes"])
    assert "using labels.csv, as you said: 60 rows, 2 columns" in ran.output
    script = desk(LINK, "--target", "Churn")
    assert [command[1] for command in _commands(script)] == [f"{LINK}?select=labels.csv"]


def test_what_was_typed_while_it_downloads_picks_no_table(
    desk: _Desk, site: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    asks = cli_module._a_line

    def a_line(question: str, **how: Any) -> str:
        order.append("asks")
        return asks(question, **how)

    monkeypatch.setattr(cli_module, "_forget_typed_ahead", lambda *_: order.append("forgets") or [])
    monkeypatch.setattr(cli_module, "_a_line", a_line)
    _shop(site)
    desk(LEAVING, LINK, typed=["what", "no"])
    assert order == ["forgets", "asks", "forgets", "asks"]


# ─── a script ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("typed", [None, ()], ids=["no terminal", "--yes at one"])
def test_with_several_tables_a_script_stops_with_a_command_for_each(
    desk: _Desk, site: Kaggle, typed: Sequence[str] | None
) -> None:
    _shop(site)
    flags = ("--until", "8h", "--api-key", "sk-secret", *(["--yes"] if typed is not None else []))
    line = "who's going to leave"
    ran = desk(line, LINK, *flags, typed=typed)
    assert (ran.exit_code, ran.door, desk.client.sent) == (2, None, [])
    head = f"churn: it holds 3 tables, and a run takes one. {EMPTY}"
    at = ran.lines.index(f"{head}. No run was started. Type the one you mean:")
    picks = ["stores.csv", "b%2Fmy%20customers.csv", "b%2Forders.csv"]
    said, rest = "'who'\"'\"'s going to leave'", "--until 8h"
    rest = rest if typed is None else f"--yes {rest} --plain"
    assert ran.lines[at + 1 :] == [
        *(f"  iterate run {said} --data '{LINK}?select={pick}' {rest}" for pick in picks),
        "Not shown above, so type it again: --api-key",
    ]
    # Each of them gets the table that it names, and the same sentence.
    for command, table in zip(
        _commands(ran), ("stores", "b/my customers", "b/orders"), strict=True
    ):
        again = desk(*command, typed=typed)
        assert f"using {table}.csv, as your link says: " in again.output
        assert command[0] == line
    assert len(site.downloads()) == 1


def test_where_nobody_named_the_column_the_commands_hold_the_link_as_it_was_typed(
    desk: _Desk, site: Kaggle
) -> None:
    site.holds({"b/telco.csv": _csv(_churn()), "x.csv": _csv(_churn(50))})
    picked = f"{LINK}/versions/1?select=b%2Ftelco.csv"
    ran = desk(LEAVING, picked)
    assert (ran.exit_code, ran.door, desk.jobs) == (2, None, [])
    assert f"  iterate run --data '{picked}' --target Churn" in ran.lines
    assert "/.cache/" not in "".join(line for line in ran.lines if "iterate run" in line)
    for command in _commands(ran):
        again = desk(*command)
        assert (again.exit_code, again.target) == (0, command[-1])


def test_what_the_test_file_lacks_starts_no_script_and_comes_first(
    desk: _Desk, site: Kaggle
) -> None:
    _sails(site)
    ran = desk("who survived", LINK)
    assert (ran.exit_code, ran.door) == (2, None)
    assert _commands(ran)[0][-1] == "Survived"
    assert desk("predict survived", LINK).target == "Survived"


# ─── which column ────────────────────────────────────────────────────────────


def test_a_column_that_you_name_wins_over_the_one_that_the_test_file_lacks(
    desk: _Desk, site: Kaggle
) -> None:
    _sails(site)
    assert desk("predict the fare", LINK, typed=["yes"]).target == "Fare"
    assert desk(LINK, "--target", "Fare", "--fresh", typed=["yes"]).target == "Fare"
    ran = desk(LINK, "--fresh", typed=["predict fare", "yes"])
    assert ran.target == "Fare"
    # What the test file lacks is not known when that is asked.
    assert "Survived, because it is missing in the test file" in ran.blocks[1]
    assert "Another one? Type: predict Survived" in ran.blocks[1]


def test_a_wish_in_words_of_your_own_is_read_by_the_model(desk: _Desk, site: Kaggle) -> None:
    _sails(site)
    desk.agent.picks = ("Fare", "it is what a ticket costs")
    ran = desk("predict the ticket price", LINK, typed=["", "yes"])
    assert "I would predict Fare: it is what a ticket costs." in ran.lines
    assert ran.target == "Fare"
    assert desk.jobs[0][:2] == ("pick", "predict the ticket price")
    # And where it has no answer, the test file has one.
    desk.agent.picks = None
    ran = desk("predict the ticket price", LINK, "--fresh", typed=["", "yes"])
    assert "I would predict Survived: test.csv has every column but this one." in ran.lines


def test_a_line_that_names_no_column_is_asked_about_and_read_by_no_model(
    desk: _Desk, site: Kaggle
) -> None:
    """It can mean another column than the one that the test file lacks."""
    _sails(site)
    line = "how much did each passenger pay"
    ran = desk(line, LINK, typed=["predict fare", "yes"])
    assert "I would predict Survived: test.csv has every column but this one." in ran.lines
    assert ran.target == "Fare"
    assert desk(line, LINK, "--fresh", typed=["", "yes"]).target == "Survived"
    assert not [job for job in desk.jobs if job[0] == "pick"]
    script = desk(line, LINK, "--fresh")
    assert (script.exit_code, _commands(script)[0][-1]) == (2, "Survived")


_LACKS = "it is missing in the test file, so a score with it can be too good"


@pytest.mark.parametrize("form", [True, False])
def test_of_several_that_the_test_file_lacks_one_is_proposed_and_the_others_left_out(
    desk: _Desk, site: Kaggle, form: bool
) -> None:
    """The two numbers beside the answer add up to it, and no look at the rows finds that."""
    _hours(site, form=form)
    ran = desk("how many bikes are rented", LINK, typed=["yes"] if form else ["", "yes"])
    assert (ran.target, ran.features) == ("rented", ["warm", "wet"])
    guess = "it is one of several that the test file does not have."
    why = "sample_submission.csv asks for it and test.csv does not have it."
    assert f"because {why if form else guess} Another one? Type: predict member" in ran.blocks[0]
    assert (f"I would predict rented: {guess}" in ran.lines) is not form
    assert not [job for job in desk.jobs if job[0] == "pick"]
    each = _LACKS.replace("it is", "each is", 1)
    assert (
        f"2 of the other 4 are used. Left out: casual and member, because {each}. "
        "Wrong? Type: keep casual"
    ) in ran.blocks[0]


@pytest.mark.parametrize("wish", ["keep casual", "don't leave out casual"])
def test_what_your_first_line_keeps_stays_in_though_the_test_file_lacks_it(
    desk: _Desk, site: Kaggle, wish: str
) -> None:
    _hours(site, form=False)
    ran = desk(f"predict rented, {wish}", LINK, typed=["yes"])
    assert (ran.target, ran.features) == ("rented", ["warm", "wet", "casual"])
    assert f"Left out: member, because {_LACKS}." in ran.blocks[0]


def test_a_script_leaves_none_of_them_out_and_names_the_flags(desk: _Desk, site: Kaggle) -> None:
    _hours(site, form=True)
    each = f"casual ({_LACKS}), member ({_LACKS})"
    way = "To leave them out, add: --drop casual --drop member"
    ran = desk(LINK, "--target", "rented")
    assert ran.features == ["warm", "wet", "casual", "member"]
    assert f"still in the run: {each}. {way}" in ran.lines
    stopped = desk(LINK)
    said = f"For --target rented, better left out: {each}. {way}"
    assert (stopped.exit_code, stopped.lines[-1]) == (2, said)


def test_a_likeliest_column_that_cannot_be_predicted_is_told_with_the_way_on(
    desk: _Desk, site: Kaggle
) -> None:
    frame = _passengers()
    test = frame[240:].drop(columns=["Survived", "Fare"])
    site.holds({"train.csv": _csv(_spoiled(frame[:240], "Survived", None)), "test.csv": _csv(test)})
    ran = desk("who survived", LINK)
    assert [command[-1] for command in _commands(ran)] == ["Fare", "Sex", "Pclass"]
    assert ran.lines[-1].startswith("Survived cannot be predicted: ")
    assert "'Survived' is empty in 1 of the 240 rows" in ran.lines[-1]
    assert ran.lines[-1].endswith("train.csv: pass a corrected copy of it in place of the link")


def _seen(*names: str, aside: str = "") -> list[columns.Column]:
    return [
        columns.Column(name, "number", "it names rows" if name == aside else "", "", "", True, 30)
        for name in names
    ]


@pytest.mark.parametrize(
    ("line", "target", "sure", "by"),
    [
        ("", "left", True, "file"),
        ("who has left", "left", True, "file"),
        ("who will be gone", "left", False, "file"),
        ("who has left, by age", "left", False, "rules"),
        ("predict who goes", "left", False, "rules"),
        ("don't predict who left", "left", False, "rules"),
        ("predict age", "age", True, "line"),
        ("ignore left", "class", True, "rules"),
    ],
)
def test_a_missing_column_is_sure_without_a_line_and_where_the_line_names_it(
    line: str, target: str, sure: bool, by: str
) -> None:
    seen = _seen("id", "age", "left", "class", aside="id")
    choice = columns.choose(seen, line, missing=("left",), because="test.csv lacks it")
    assert (choice.target, choice.sure, choice.by) == (target, sure, by)
    assert choice.why == "test.csv lacks it" or target != "left"
    assert "left" in (choice.target, choice.others[0], choice.others[-1])


def test_of_several_missing_columns_your_line_says_which() -> None:
    seen = _seen("text", "toxic", "threat", "insult")
    missing = ("toxic", "threat", "insult")
    guess = "it is one of several that the test file does not have"
    choice = columns.choose(seen, "which comments are insults", missing=missing)
    assert (choice.target, choice.why, choice.sure) == ("insult", guess, False)
    assert choice.others[:2] == ("toxic", "threat")
    # The reason is about the first one, and goes with no other.
    because = "a form asks for it"
    assert columns.choose(seen, missing=missing, because=because).why == because
    line = "are there threats in it"
    named = columns.choose(seen, line, missing=missing, because=because)
    assert (named.target, named.why, named.sure) == ("threat", guess, False)


def test_in_a_guess_a_column_called_like_an_answer_goes_first() -> None:
    seen = _seen("age", "target", "kfold", "rented")
    missing = ("kfold", "target", "rented")
    assert columns.choose(seen, missing=missing).target == "target"
    assert columns.choose(seen, "how many are rented", missing=missing).target == "rented"
    # What a form asks for is no guess.
    form = columns.choose(seen, missing=("rented", "kfold", "target"), because="a form asks for it")
    assert form.target == "rented"


def test_a_missing_column_that_can_be_no_answer_is_not_proposed() -> None:
    seen = _seen("AnimalID", "age", "left", aside="AnimalID")
    choice = columns.choose(seen, missing=("AnimalID", "left"), because="a form asks for it")
    assert (choice.target, choice.sure) == ("left", False)
    assert columns.choose(seen, missing=("AnimalID",), because="test.csv lacks it").target == "left"


def test_a_missing_column_keeps_the_reason_it_had() -> None:
    named = dataclasses.replace(_seen("AnimalID")[0], why="every row has its own")
    seen = columns.beside_a_test_file([named, *_seen("age", "left")], ("AnimalID", "left"))
    assert [column.why for column in seen] == ["every row has its own", "", _LACKS]


def test_what_the_test_file_lacks_is_still_offered_but_not_where_you_left_it_out() -> None:
    seen = columns.beside_a_test_file(_seen("a", "b", "c", "d"), ("c", "d"))
    choice = columns.choose(seen, missing=("c", "d"))
    assert (choice.target, choice.drop, choice.another()) == ("c", ("d",), "d")
    assert dataclasses.replace(choice, out=("d",)).another() == "b"
    other = columns.settled(choice, "a", "", "you")
    assert ({*other.drop}, other.another()) == ({"c", "d"}, "c")


# ─── a correction ────────────────────────────────────────────────────────────


def test_a_corrected_run_downloads_and_asks_for_the_table_once(desk: _Desk, site: Kaggle) -> None:
    _shop(site)
    typed = ["orders", "", "leave out gender", "predict tenure", "undo", "yes"]
    ran = desk(LEAVING, LINK, typed=typed)
    assert (ran.exit_code, ran.target) == (0, "Churn")
    assert "gender" not in ran.features
    assert ran.output.count("starting over: ") == 3
    assert len(site.downloads()) == 1
    for once in ("churn, version 1", "a run takes one.", WHICH.strip(), "using b/orders.csv"):
        assert ran.output.count(once) == 1
    site.asked.clear()
    flags = ("--target", "Churn", "--drop", "customerID", "--drop", "gender")
    named = desk(f"{LINK}?select=b%2Forders.csv", *flags, typed=["yes"])
    assert _handed(named)["record"] == _handed(ran)["record"]


# ─── before a download ───────────────────────────────────────────────────────


def test_photos_and_a_competition_stop_a_run_before_the_download(desk: _Desk, site: Kaggle) -> None:
    site.names = [(f"cats/{n}.jpg", 900) for n in range(40)]
    for typed in (None, ["yes"]):
        ran = desk("which cat is it", LINK, typed=typed)
        assert _nothing_came(ran, site)
        assert "churn: it holds 40 photos, and iterate takes no photos from a link" in _error(ran)
    site.asked.clear()
    ran = desk("who survived", "https://www.kaggle.com/c/titanic")
    assert _nothing_came(ran, site)
    assert "titanic is a competition, and Kaggle gives its files only with a key" in _error(ran)
    assert site.asked == []


@pytest.mark.parametrize(
    ("names", "select", "said"),
    [
        (["a.xlsx", "b.pdf"], "", "churn: there is no CSV in it, only a.xlsx and b.pdf. "),
        (["a.csv"], "?select=b.csv", "churn: 'b.csv' is not in it. The dataset holds a.csv"),
    ],
)
def test_a_dataset_without_the_table_stops_a_run_before_the_download(
    desk: _Desk, site: Kaggle, names: list[str], select: str, said: str
) -> None:
    site.names = [(name, 900) for name in names]
    ran = desk(LINK + select)
    assert _nothing_came(ran, site)
    assert said in _error(ran)


def test_what_is_wrong_only_after_it_came_is_told_too(desk: _Desk, site: Kaggle) -> None:
    site.holds({"a.csv": b"", "b.csv": b"only\n1\n"})
    ran = desk(LINK)
    assert (ran.exit_code, ran.door, len(site.downloads())) == (2, None, 1)
    assert "churn: there is no table in it for a run: a.csv is empty and b.csv has" in _error(ran)


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (("--labels", "churn.csv"), "--labels and --key describe a folder of images"),
        (("--compute", "e2b"), "--compute e2b needs an E2B API key"),
        (("--baseline", "0.8", "--spec"), "--baseline requires --source"),
        (("--metric", "f2"), "unknown metric 'f2'"),
        (("--metric", "rmse", "--labels-as", "classes"), "--metric rmse scores numbers"),
        (("--serving-budget", "-1"), "--serving-budget is dollars a month above zero"),
        (("--memory", "churn.csv"), "this run could not keep its tries in churn.csv"),
    ],
)
def test_a_flag_that_is_wrong_with_any_data_is_refused_before_kaggle_is_asked(
    desk: _Desk, site: Kaggle, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...], said: str
) -> None:
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    ran = desk(LINK, *flags, "--target", "Churn", typed=["yes"])
    assert (ran.exit_code, ran.door, site.asked) == (2, None, [])
    assert said in _error(ran)


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (("--target", "churn"), "--target: there is no column 'churn' in telco.csv. Did you mean"),
        (("--target", "Churn", "--drop", "Churn"), "--target and --drop both name 'Churn'"),
        (("--split-by", "gender", "--split-by", "x"), "--split-by: The rows are split by one"),
    ],
)
def test_a_flag_that_is_wrong_about_the_columns_costs_one_download(
    desk: _Desk, site: Kaggle, flags: tuple[str, ...], said: str
) -> None:
    ran = desk(LINK, *flags)
    assert (ran.exit_code, ran.door) == (2, None)
    assert said in _error(ran)
    assert desk(LINK, "--target", "Churn").exit_code == 0
    assert len(site.downloads()) == 1


def test_a_model_that_is_not_there_stops_a_run_before_kaggle_is_asked(
    desk: _Desk, site: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(factory, "_ollama_models", lambda host, timeout: ["gemma4:12b"])
    ran = desk(LEAVING, LINK, "--model", "nobody:1b", typed=["", "yes"])
    assert (ran.exit_code, ran.door, site.asked) == (2, None, [])
    assert "nobody:1b" in _error(ran)
    assert desk(LEAVING, LINK, "--model", "gemma4:12b", typed=["", "yes"]).exit_code == 0


# ─── the network ─────────────────────────────────────────────────────────────


def test_without_a_network_a_run_goes_on_with_what_is_here(desk: _Desk, site: Kaggle) -> None:
    site.instead["www.kaggle.com"] = httpx.ConnectError("no route to host")
    ran = desk("predict churn", LINK)
    assert _nothing_came(ran, site)
    assert (
        "Invalid value: Kaggle did not answer (ConnectError). Check the network and type the same "
        "command again"
    ) in _error(ran)
    site.instead.clear()
    first = desk("predict churn", LINK)
    site.instead["."] = httpx.ConnectError("no route to host")
    again = desk("predict churn", LINK)
    assert (again.exit_code, _handed(again)["train"]) == (0, _handed(first)["train"])
    assert again.lines[0].startswith("churn, version 1: here from an earlier run, in ")


def test_a_dataset_that_kaggle_does_not_open_is_refused_like_a_flag(
    desk: _Desk, site: Kaggle
) -> None:
    site.instead["ann/churn"] = httpx.Response(403, json=DENIED)
    ran = desk(LINK, typed=["yes"])
    assert _nothing_came(ran, site)
    assert f"Invalid value: Kaggle does not open {LINK}. The link is wrong or the" in _error(ran)


def test_ctrl_c_keeps_what_came_and_the_same_command_goes_on(desk: _Desk, site: Kaggle) -> None:
    site.between = stop
    ran = desk("predict churn", LINK)
    half = len(site.versions[1]) // 2
    came, size = kaggle._size(half), kaggle._size(len(site.versions[1]))
    assert (ran.exit_code == 0, ran.door) == (False, None)
    assert f"stopped at {came} of {size}. The same command goes on from there" in ran.lines
    assert "Traceback" not in ran.output
    site.between = lambda: None
    assert desk("predict churn", LINK).target == "Churn"
    assert site.downloads() == ["bytes=0-", f"bytes={half}-"]


# ─── a split of its own, and flags that take one table ───────────────────────


def test_a_run_from_a_fixed_list_gets_the_command_for_the_train_file_of_a_split(
    desk: _Desk, site: Kaggle
) -> None:
    _sails(site, answers=True)
    ran = desk("predict survived", LINK, "--spec")
    assert (ran.exit_code, ran.door) == (2, None)
    assert ran.lines[-2:] == [
        "churn comes with a split of its own, train.csv and test.csv, and --spec takes one table, "
        "so no run was started. To split train.csv here, type:",
        f"  iterate run 'predict survived' --data '{LINK}?select=train.csv' --spec",
    ]
    (command,) = _commands(ran)
    ran = desk(*command)
    assert ran.exit_code == 0
    assert "using train.csv, as your link says: 240 rows, 5 columns" in ran.lines


def test_a_split_by_a_column_names_the_link_that_can_do_it(desk: _Desk, site: Kaggle) -> None:
    visits = _visits()
    site.holds({"train.csv": _csv(visits[:500]), "test.csv": _csv(visits[500:])})
    pick = "put ?select=train.csv behind the link, all in quotes"
    why = f"the rows stay on the side where its two files have them. To split one, {pick}"
    typed = desk(LINK, "--target", "back", typed=["split by patient_id", "no"])
    assert f"I cannot split by patient_id: {why}. Nothing changed." in typed.lines
    flags = ("--target", "back", "--split-by", "patient_id")
    assert f"--split-by: {why}" in _error(desk(LINK, *flags))
    ran = desk(f"{LINK}?select=train.csv", *flags).door
    assert ran is not None
    assert ran["run_record"].split_by == "patient_id"
    # It has no link for two files of the user's own.
    for name, part in (("fit.csv", visits[:500]), ("held.csv", visits[500:])):
        part.to_csv(name, index=False)
    own = _error(desk("--train", "fit.csv", "--holdout", "held.csv", *flags))
    assert ("It works with --data" in own, "select" in own) == (True, False)
    # No file at all has such a split for a prompt.
    asked = desk(LINK, *flags, "--task", "say who comes back", *_IRONY[2:])
    assert "a prompt run compares its prompts on single rows" in _error(asked)


def test_single_rows_go_with_a_split_of_its_own(desk: _Desk, site: Kaggle) -> None:
    _sails(site, answers=True)
    assert desk("predict survived", LINK, "--split-by", "rows").exit_code == 0


# ─── the way on where its rows cannot be used ────────────────────────────────


@pytest.mark.parametrize(
    ("alone", "flags", "cell", "said"),
    [
        (True, ("Survived",), None, "'Survived' is empty in 1 of the 240 rows"),
        (True, ("Fare", "--metric", "mae"), "free", "'Fare' is not a number in 1 of the 240 rows"),
        (True, ("Fare",), "free", "for a number correct the 1 row that holds none and use"),
        (False, ("Survived",), None, "the train file has 1 empty 'Survived' value(s)"),
        (False, ("Fare", "--metric", "mae"), "free", "'Fare' is not a number in 1 of the 300 rows"),
    ],
)
def test_a_file_with_a_row_to_correct_is_named_and_a_corrected_copy_runs(
    desk: _Desk, site: Kaggle, alone: bool, flags: tuple[str, ...], cell: str | None, said: str
) -> None:
    frame = _passengers()
    files = {"train.csv": _csv(_spoiled(frame[:240], flags[0], cell))}
    site.holds(files if alone else {**files, "test.csv": _csv(frame[240:])})
    refused = _error(desk(LINK, "--target", *flags))
    assert said in refused
    way = re.search(r"\. The file is (~/\S+): pass a corrected copy of it in place of", refused)
    assert way is not None, refused
    pd.read_csv(Path(way[1]).expanduser())[1:].to_csv("fixed.csv", index=False)
    assert desk("fixed.csv", "--target", *flags).exit_code == 0


@pytest.mark.parametrize(
    ("target", "spoils", "said"),
    [
        ("Survived", lambda x: _spoiled(x, "Survived", None), "the holdout file has 1 empty 'Sur"),
        ("Fare", lambda x: _spoiled(x, "Fare", "free"), "'Fare' is not a number in 1 of the 300"),
        ("Sex", lambda x: _spoiled(x, "Fare", "free"), "'Fare' holds numbers in the train file"),
        ("Sex", lambda x: x.assign(Sex=x["Sex"] + "."), "no training row has a label the holdout"),
        ("Sex", lambda x: x.assign(Sex="male"), "every holdout row is 'male'"),
    ],
    ids=["an empty answer", "a word for a number", "in an input", "other labels", "one label"],
)
def test_where_the_test_file_cannot_be_used_the_train_file_can_be_split(
    desk: _Desk,
    site: Kaggle,
    target: str,
    spoils: Callable[[pd.DataFrame], pd.DataFrame],
    said: str,
) -> None:
    frame = _passengers()
    site.holds({"train.csv": _csv(frame[:240]), "test.csv": _csv(spoils(frame[240:]))})
    refused = _error(desk(LINK, "--target", target))
    assert said in refused
    way = ". To split train.csv here instead, put ?select=train.csv behind the link, all in quotes"
    assert way in refused
    assert desk(f"{LINK}?select=train.csv", "--target", target).exit_code == 0


def test_a_word_among_the_numbers_of_one_column_stops_no_prompt_run(
    desk: _Desk, site: Kaggle
) -> None:
    tweets = _tweets().assign(code=lambda x: range(len(x))).assign(code=lambda x: x["code"] % 5)
    half = len(tweets) // 2
    held = tweets[half:].assign(code=lambda x: "h" + x["code"].astype(str))
    site.holds({"train.csv": _csv(tweets[:half]), "test.csv": _csv(held)})
    flags = ("--target", "label")
    ironic = ("--task", "say whether it is ironic", *_IRONY[2:])
    asked = desk(LINK, *flags, *ironic)
    assert asked.exit_code == 0, asked.output
    # And it can be what a prompt has to say.
    assert "code" in [command[-1] for command in _commands(desk(LINK, *ironic))]
    refused = _error(desk(LINK, *flags))
    assert "'code' holds numbers in the train file and 'h" in refused
    assert "Write it one way in both or leave it out" in refused
    assert desk(LINK, *flags, "--drop", "code").exit_code == 0


def test_an_empty_column_is_not_said_to_hold_numbers(desk: _Desk, site: Kaggle) -> None:
    frame = _passengers()
    test = frame[240:].assign(note="called twice")
    site.holds({"train.csv": _csv(frame[:240].assign(note=None)), "test.csv": _csv(test)})
    said = "'note' holds nothing in the train file and 'called twice' in the holdout file"
    assert said in _error(desk(LINK, "--target", "Survived"))


def test_a_word_among_the_numbers_of_an_input_makes_no_answer_of_it(
    desk: _Desk, site: Kaggle
) -> None:
    """Of all the columns, the run would start for that one alone."""
    frame = _passengers()
    train, test = _spoiled(frame[:240], "Pclass", None), _spoiled(frame[240:], "Pclass", "?")
    site.holds({"train.csv": _csv(train), "test.csv": _csv(test)})
    why = "Survived cannot be predicted: 'Pclass' holds numbers in the train file"
    script = _error(desk("who survived", LINK))
    assert f"no --target was given, and {why}" in script
    assert "To split train.csv here instead" in script
    desk.agent.picks = ("Survived", "it says who is alive")
    asked = desk("who survived", LINK, typed=["", "no"])
    assert "I cannot predict Survived: 'Pclass' holds numbers in the train file" in asked.output
    assert "I would predict Pclass" not in asked.output


@pytest.mark.parametrize(
    ("link", "flags", "said"),
    [
        (LINK, ("Survived", "--metric", "f1 of 7"), "no row of 'Survived' is labelled '7'"),
        (LINK, ("Fare", "--metric", "accuracy"), "accuracy scores labels, and 'Fare' has"),
        (
            f"{LINK}?select=train.csv",
            ("Survived", *(f"--drop={x}" for x in ("PassengerId", "Pclass", "Sex", "Fare"))),
            "no column is left to learn from",
        ),
    ],
)
def test_where_a_flag_is_at_fault_no_other_file_is_asked_for(
    desk: _Desk, site: Kaggle, link: str, flags: tuple[str, ...], said: str
) -> None:
    _sails(site, answers=True)
    refused = _error(desk(link, "--target", *flags))
    assert said in refused
    assert not re.search("The file is|To split train.csv", refused)


# ─── what a terminal must not obey ───────────────────────────────────────────

# Clear the line, ring, and write from the left again: a name can begin with all of it.
_SIGNS = "\x1b[2K\x07\x9b1G"
_OBEYED = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _marked(name: str) -> str:
    return f"{_SIGNS} {name}"


def _all_marked(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """The table with such signs in every name and in the labels of the target."""
    return frame.assign(**{target: frame[target].map(_marked)}).rename(columns=_marked)


def _days() -> pd.DataFrame:
    day = pd.date_range("2024-01-01", periods=400, freq="D").strftime("%Y-%m-%d")
    return _churn().drop(columns="customerID").assign(day=day)


@pytest.mark.parametrize(
    ("made", "names", "said"),
    [
        (_copied, ("Churn", "Charges"), "still in the run: "),
        (_smell, ("Churn", "Charges"), " alone tells nearly everything about "),
        (_bills, ("Churn", "Charges"), "Numbers stored as text: "),
        (_days, ("Churn", "Charges"), "The rows follow "),
        (_visits, ("back", "pulse"), " repeats: 600 rows are about 120 of them"),
        (_visits, ("back", "pulse", "--split-by", "patient_id"), "The rows are split by "),
    ],
    ids=["a copy", "a strong one", "numbers as text", "days", "patients", "whole patients"],
)
def test_no_sign_in_a_name_or_a_label_reaches_the_terminal(
    desk: _Desk,
    site: Kaggle,
    made: Callable[[], pd.DataFrame],
    names: tuple[str, ...],
    said: str,
) -> None:
    """A dataset is somebody else's. What is to be copied names the column all the same."""
    frame, (target, other) = _all_marked(made(), names[0]), map(_marked, names[:2])
    desk.agent.picks = (target, f"it says {_SIGNS} who left")
    site.holds({"telco.csv": _csv(frame)})
    started = desk(LINK, "--target", target, *(x if x[0] == "-" else _marked(x) for x in names[2:]))
    assert said in started.output
    stopped = desk(LINK)
    to_copy = [command[-1] for command in _commands(stopped)]
    for line in started.lines:
        # Behind each flag in it stands a column.
        to_copy += read_back(line.partition(" add: ")[2])[1::2]
    assert {*to_copy} <= {*frame}
    shown = _OBEYED.sub("", other)
    asked = desk(LEAVING, LINK, "--fresh", typed=["", f"predict {shown}", "no"])
    assert f"starting over: the run predicts {shown} now" in asked.output
    refused = desk(LINK, "--target", shown)
    assert read_back(_error(refused).partition("Did you mean ")[2].partition("?")[0]) == [other]
    for ran in (started, stopped, asked, refused):
        assert _OBEYED.findall(ran.output) == []


def test_no_sign_in_a_name_reaches_the_terminal_by_a_refusal(desk: _Desk, site: Kaggle) -> None:
    """The box around a refusal is drawn on a console that is not ours."""
    name = _marked("mood")
    site.holds({"telco.csv": _csv(_churn().assign(**{name: [None, *["a", "b"] * 199, "a"]}))})
    refused = desk(LINK, "--target", name)
    assert "is empty in 1 of the 400 rows" in _error(refused)
    assert _OBEYED.findall(refused.output) == []


def test_the_lines_on_the_columns_hold_no_sign_for_the_full_screen_either() -> None:
    """It draws them on a console of its own."""
    shown = io.StringIO()
    parts = cli_module._screen_parts([("columns", [f"Left out: {_marked('state')}."])], 80)
    Console(file=shown, width=80).print(*parts)
    assert "Left out: [2K1G state." in shown.getvalue()
    assert _OBEYED.findall(shown.getvalue()) == []


def test_no_sign_in_the_name_of_a_file_reaches_the_terminal(desk: _Desk, site: Kaggle) -> None:
    names = [f"{_marked(name)}.csv" for name in ("orders", "customers")]
    site.holds({name: _csv(_churn(60)) for name in names})
    script = desk(LINK)
    picked = [desk(*command) for command in _commands(script)]
    assert ["as your link says: 60 rows" in ran.output for ran in picked] == [True, True]
    for ran in (script, *picked, desk(LINK, typed=["what", "1", "no"])):
        assert _OBEYED.findall(ran.output) == []


# ─── what a run leaves ───────────────────────────────────────────────────────


def test_a_run_remembers_its_link_with_the_version_and_the_file(desk: _Desk, site: Kaggle) -> None:
    site.holds({"b/telco.csv": _csv(_churn())}, version=4)
    ran = desk("predict churn", LINK)
    assert ran.door is not None
    record = ran.door["run_record"]
    assert (record.data_file, record.link) == (
        "telco.csv",
        f"{LINK}/versions/4?select=b%2Ftelco.csv",
    )
    _sails(site, answers=True)
    split = desk("predict survived", f"{LINK}/versions/1").door
    assert split is not None
    assert split["run_record"].data_file == "train.csv + test.csv"
    assert split["run_record"].link == f"{LINK}/versions/1"
    own = desk("predict churn", "churn.csv").door
    assert own is not None
    assert own["run_record"].link == ""
    # It is what the memory file holds.
    with sqlite3.connect(desk.db) as db:
        kept = [
            json.loads(text)["link"]
            for (text,) in db.execute("SELECT record_json FROM run_records")
        ]
    assert sorted(kept) == ["", f"{LINK}/versions/1", f"{LINK}/versions/4?select=b%2Ftelco.csv"]


def test_a_memory_file_from_before_links_still_opens(tmp_path: Path) -> None:
    record = RunRecord(
        "churn.csv", "9f2c", ("age",), "left", "classification", "f1", "maximize", 8, 2, ("id",)
    )
    kept = json.loads(record.to_json())
    assert kept.pop("link") == ""
    memory = SqliteMemory(tmp_path / "m.db")
    run = memory.start_run("tabular-model", ExperimentResult(experiment_id="b", error="none"))
    memory.describe_run(run, record)
    with sqlite3.connect(tmp_path / "m.db") as db:
        db.execute("UPDATE run_records SET record_json = ?", (json.dumps(kept),))
    (earlier,) = memory.earlier_runs("tabular-model")
    assert earlier.record == record
    last = saved_columns(tmp_path / "m.db", "churn.csv", ["id", "age", "left"])
    assert last is not None
    assert (last.target, last.dropped) == ("left", ("id",))
    assert RunRecord.from_json(json.dumps({**kept, "link": 7})) is None


@pytest.mark.parametrize("lane", ["--code", "--spec"])
def test_a_whole_run_says_where_its_data_came_from_and_shows_no_secret_and_no_sign(
    desk: _Desk, site: Kaggle, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    """With its loop, its roles and its coder real. The signed address is the secret."""
    monkeypatch.setattr(agent_loop, "run_supervised", THE_LOOP)
    monkeypatch.setattr(cli_module, "_eval_builder", lambda *args, **kwargs: None)
    draw = np.random.default_rng(0)
    pulse = draw.normal(80, 12, 800).round(1)
    frame = pd.DataFrame({"pulse": pulse, _marked("age"): draw.integers(20, 80, 800)})
    frame["y"] = np.where(pulse + draw.normal(0, 4, 800) > 80, _marked("yes"), _marked("no"))
    site.holds({"b/visits.csv": _csv(frame)})
    # The first lines of that script read rows that only a split by patients has.
    learns = [cell.replace("VAL", "(X_train.index % 5 == 0)") for cell in _LEARNS]
    models = _Asked("sklearn.linear_model.LogisticRegression" if lane == "--spec" else learns)
    result = _whole(desk.folder, monkeypatch, models, "--data", LINK, lane)

    assert result.exit_code == 0, result.output
    (folder,) = (desk.folder / ".iterate" / "runs").iterdir()
    notebook = nbformat.read(folder / "best.ipynb", as_version=4)
    came_from = f"{LINK}/versions/1?select=b%2Fvisits.csv"
    assert notebook.cells[0].source.endswith(f"\n\n**Data:** <{came_from}>")
    table = desk.folder / ".cache/iterate/kaggle/datasets/ann/v1/churn/b/visits.csv"
    loads = [cell.source for cell in notebook.cells if f"load_csv({str(table)!r}" in cell.source]
    assert len(loads) == (1 if lane == "--spec" else 0)
    assert len(read_table(table)) == 800
    assert SIGNED not in result.output + json.dumps(models.asked)
    assert "rows each try got right" in result.output
    assert _OBEYED.findall(result.output) == []
    held = [path for path in desk.folder.rglob("*") if path.is_file()]
    assert (len(held) > 10, [path for path in held if SIGNED.encode() in path.read_bytes()]) == (
        True,
        [],
    )
