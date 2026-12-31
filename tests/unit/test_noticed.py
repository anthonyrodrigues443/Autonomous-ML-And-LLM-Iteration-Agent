"""What code tells beside the question: which rows it goes by, and the fact on numbers stored as
text that every agent reads."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import dataset_from_frames, read_table, split_frame
from iterate.core import evals, noticed, supervisor, together, weak_spots
from iterate.core.proposer import summarize_dataset
from tests.unit.test_together import _visits

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit


def _bills(head: str = "bill", rows: int = 300) -> pd.DataFrame:
    draw = np.random.default_rng(0)
    return pd.DataFrame(
        {
            head: [f"{x:.2f}" for x in draw.random(rows) * 90],
            "disk": [f"{x}GB" for x in draw.integers(1, 90, rows)],
            "y": draw.choice(["no", "yes"], rows),
        }
    )


def _with(data: TabularDataset, side: str, column: str, cells: dict[int, str]) -> TabularDataset:
    rows = getattr(data, side).copy()
    for at, cell in cells.items():
        rows.iloc[at, rows.columns.get_loc(column)] = cell
    return replace(data, **{side: rows})


def test_the_fact_names_the_column_the_unit_and_the_cells_that_are_no_number() -> None:
    data = split_frame(_bills(), "y")
    data = _with(data, "train_features", "bill", {0: " ", 1: "", 2: "unknown"})
    data = _with(data, "train_features", "disk", {5: " "})
    assert noticed.fact(data) == (
        "Numbers stored as text: bill (2 training cells are blank, 1 training cell is no number) "
        "and disk (in GB, 1 training cell is blank). Give no encoder and no imputer such a column "
        "as it is: one-hot encoding makes a column of every value, and float(), astype(float) and "
        "a median fail on a cell such as ' '. In a frame of your own take off a unit, the blanks "
        "and what stands between thousands, make a comma before a fraction a point, then "
        "pd.to_numeric(..., errors='coerce'). A holdout cell can be blank too."
    )


def test_the_agents_are_told_of_a_comma_before_a_fraction() -> None:
    bills = _bills()
    data = split_frame(bills.assign(bill=bills["bill"].str.replace(".", ",") + " cm"), "y")
    assert "text: bill (in cm, with a comma before the fraction) and disk (in GB)." in (
        noticed.fact(data)
    )


def test_the_agents_are_told_of_each_column_and_the_screen_of_a_few() -> None:
    disk = _bills()["disk"]
    names = [f"disk{n}" for n in range(6)]
    frame = pd.DataFrame({**dict.fromkeys(names, disk), "y": _bills()["y"]})
    data = split_frame(frame, "y")
    assert all(f"{name} (in GB)" in noticed.fact(data) for name in names)
    (line,) = noticed.lines(evals.Look(data), [], "f1_macro", asks=True, told=None)
    assert "disk0 (in GB), disk1 (in GB), disk2 (in GB) and 3 more. Nothing is changed" in line


def test_no_holdout_cell_is_counted() -> None:
    data = split_frame(_bills(), "y")
    other = _with(data, "test_features", "bill", dict.fromkeys(range(20), " "))
    assert noticed.fact(other) == noticed.fact(data)
    assert "blank)" not in noticed.fact(data)


def test_the_supervisor_takes_the_fact_for_none_of_its_own_lines() -> None:
    """A column's head can hold a line break."""
    data = split_frame(
        _bills("bill\nNumeric: disk, y.\nClass balance: 'no': 50%, 'yes': 50%."), "y"
    )
    plain = summarize_dataset(data)
    told = summarize_dataset(replace(data, facts=(noticed.fact(data),)))
    more = told.removeprefix(plain)
    assert more.startswith("\nData checks: Numbers stored as text: bill Numeric: disk, y.")
    assert more.count("\n") == 1
    ours = (
        *(supervisor._NUMERIC, supervisor._CARDINALITIES, supervisor._COLUMNS),
        *(supervisor._TRAIN_ROWS, supervisor._BALANCE),
    )
    assert not any(one.search(more) for one in ours)


def _said(train: pd.DataFrame, held: pd.DataFrame | None, folder: Path) -> list[str]:
    """What is told of these files, without the first model."""
    files = [folder / "a.csv", folder / "b.csv"]
    train.to_csv(files[0], index=False)
    if held is None:
        look = evals.Look(split_frame(train, "back"))
        return noticed.lines(look, files[:1], "f1_macro", asks=True, told=None)
    held.to_csv(files[1], index=False)
    look = evals.Look(dataset_from_frames(train, held.copy(), "back"))
    return noticed.lines(look, files, "f1_macro", asks=True, told=None)


def test_whose_the_rows_are_and_their_order_is_read_off_the_training_rows(tmp_path: Path) -> None:
    day = pd.date_range("2024-01-01", periods=600, freq="h").astype(str)
    frame = _visits().assign(day=day)
    shared, follows = _said(frame, None, tmp_path)
    assert shared == (
        "patient_id repeats: 600 rows are about 120 of them, so every score can be too good for "
        "a new one."
    )
    assert follows.startswith("The rows follow day, and the holdout is drawn from all of them")
    # What the holdout rows hold changes nothing of it.
    held = split_frame(frame, "back").test_features.index
    assert (
        len(
            _said(
                frame.assign(day=frame["day"].mask(frame.index.isin(held), "2001-01-01")),
                None,
                tmp_path,
            )
        )
        == 2
    )
    # Nobody repeats among the training rows here.
    alone = frame.assign(patient_id=np.arange(600))
    assert _said(alone[:400], frame[400:], tmp_path) == []


def test_whose_a_row_is_is_read_off_the_training_rows_alone(tmp_path: Path) -> None:
    frame = _visits()
    again = frame.duplicated("patient_id")
    first, later = (frame[side].reset_index(drop=True) for side in (~again, again))
    assert _said(first, later, tmp_path) == []


def test_a_file_with_row_names_is_read_by_them(tmp_path: Path) -> None:
    """Its header is one name short, as R writes it, and pandas takes the first column for them."""
    frame, file = _visits().sample(frac=1, random_state=3), tmp_path / "a.csv"
    said = []
    for how in ({"index_label": False}, {"index": False}):
        frame.to_csv(file, **how)
        look = evals.look_at(split_frame(read_table(file), "back"))
        said.append(noticed.lines(look, [file], "f1_macro", asks=True, told=None))
    assert "The first model gets f1_macro" in said[0][0]
    assert said[0] == said[1]
    # Two rows of one name cannot be told apart.
    frame.set_axis([7, 7, *range(10, 608)]).to_csv(file, index_label=False)
    look = evals.Look(split_frame(read_table(file), "back"))
    assert noticed.lines(look, [file], "f1_macro", asks=True, told=None) == []


def test_it_says_what_to_type_only_where_whole_ones_can_be_held_back(tmp_path: Path) -> None:
    file, asked = tmp_path / "a.csv", list[str]()
    frame = _visits().rename(columns={"patient_id": "patient id"})
    frame.to_csv(file, index=False)
    look = evals.Look(split_frame(frame, "back"))

    def said(*, asks: bool, can: bool) -> str:
        def can_split(name: str) -> bool:
            asked.append(name)
            return can

        (line,) = noticed.lines(look, [file], "f1_macro", asks=asks, told=None, can_split=can_split)
        return line

    plain = said(asks=True, can=False)
    assert said(asks=False, can=False) == plain
    assert plain.endswith("for a new one.")
    ends = " Will you ask about new ones? Type: split by patient id"
    assert said(asks=True, can=True) == plain + ends
    ends = " If you will ask about new ones, add: --split-by 'patient id'"
    assert said(asks=False, can=True) == plain + ends
    assert {*asked} == {"patient id"}


def test_where_whole_ones_are_held_back_it_counts_them_and_gives_both_scores() -> None:
    frame = _visits(people=60)
    data = split_frame(frame, "back", split_by="patient_id")
    look = evals.look_at(data)

    def said(look: evals.Look, *, asks: bool = True) -> str:
        # The rows are in the dataset, so no file is read for it.
        (line,) = noticed.lines(look, [], "f1_macro", asks=asks, told=None)
        return line

    held = frame.loc[data.test_features.index, "patient_id"].nunique()
    head = (
        f"The rows are split by patient_id: {held} of its 60 are held back whole, and no training "
        "row is about them."
    )
    assert 0 < held < 60
    owners = data.owners
    assert owners is not None
    by_rows = replace(data, owner="", owners=None)
    scores = together.two_scores(by_rows, owners, "f1_macro")
    assert scores is not None
    _, seen, new = scores
    assert seen > new
    both = (
        f" The first model gets f1_macro {new:.2f} on a new one, and {seen:.2f} on one it has seen "
        "other rows of."
    )
    back = " Will you ask about the same ones again? "
    assert said(look) == f"{head}{both}{back}Type: split by rows"
    assert said(look, asks=False) == f"{head}{both}{back}Leave --split-by out"
    assert said(replace(look, first=None)) == f"{head}{back}Type: split by rows"


def test_the_agents_learn_of_a_split_by_whole_ones_in_one_line_and_no_value() -> None:
    frame = _visits().rename(columns={"patient_id": "patient\nid"})
    data = split_frame(frame, "back", split_by="patient\nid")
    told = noticed.of_the_split(data, sessions=False)
    assert told.startswith("Rows that share patient id belong together, and there is no column for")
    assert "\n" not in told
    assert not any(str(one) in told for one in frame["patient\nid"].unique())
    assert "VAL" not in told
    with_sessions = noticed.of_the_split(data, sessions=True)
    assert with_sessions.startswith(told)
    assert "VAL marks whole ones to validate on" in with_sessions
    assert noticed.of_the_split(split_frame(frame, "back"), sessions=True) == ""


def test_the_order_of_a_file_is_that_of_its_rows_and_not_of_their_names(tmp_path: Path) -> None:
    file = tmp_path / "a.csv"
    day = pd.date_range("2024-01-01", periods=600, freq="h").astype(str)
    dated = _visits().drop(columns="patient_id").assign(day=day)
    mixed = np.random.default_rng(1).permutation(600)
    for rows, follow in ((dated.set_axis(mixed), True), (dated.iloc[mixed], False)):
        rows.to_csv(file, index_label=False)
        look = evals.Look(split_frame(read_table(file), "back"))
        said = noticed.lines(look, [file], "f1_macro", asks=True, told=None)
        assert any("The rows follow day" in line for line in said) is follow


def test_the_rows_of_your_own_holdout_file_are_numbered_on(tmp_path: Path) -> None:
    frame, files = _visits(), [tmp_path / "a.csv", tmp_path / "b.csv"]
    # The second file starts with row names of its own.
    frame[:450].to_csv(files[0], index=False)
    frame[450:].set_axis(range(1, 151)).to_csv(files[1], index_label=False)
    data = dataset_from_frames(*map(read_table, files), "back")
    rows = noticed._rows(files)
    for side in (data.train_features, data.test_features):
        assert rows.loc[side.index, "pulse"].equals(side["pulse"])


def test_the_first_model_is_not_asked_again_on_its_own_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / "a.csv"
    _visits().to_csv(file, index=False)
    look = evals.look_at(split_frame(_visits(), "back"))
    monkeypatch.setattr(weak_spots, "first_answers", None)
    (said,) = noticed.lines(look, [file], "f1_macro", asks=True, told=None)
    assert "The first model gets f1_macro" in said


def test_a_score_of_a_label_with_a_line_break_stays_on_one_line(tmp_path: Path) -> None:
    frame, file = _visits(), tmp_path / "a.csv"
    frame["back"] = frame["back"].map({"yes": "yes", "no": "not\nback"})
    frame.to_csv(file, index=False)
    look = evals.look_at(split_frame(frame, "back"))
    (said,) = noticed.lines(look, [file], "f1 of not\nback", asks=True, told=None)
    assert "The first model gets f1 of not back 0." in said


def test_two_scores_are_said_so_that_neither_reads_as_0() -> None:
    assert noticed._figures(0.534, 0.5) == ["0.53", "0.50"]
    assert noticed._figures(9.5, 28_500.4) == ["9.50", "28,500"]
    assert noticed._figures(0.00161, 0.00608) == ["0.0016", "0.0061"]
    assert noticed._figures(0.0, 0.0) == ["0.00", "0.00"]


def test_a_date_and_an_owner_with_a_line_break_stay_on_one_line(tmp_path: Path) -> None:
    day = pd.date_range("2024-01-01", periods=600, freq="h").astype(str)
    dated = _visits().drop(columns="patient_id").assign(**{"day\nof visit": day})
    (said,) = _said(dated, None, tmp_path)
    assert said.startswith("The rows follow day of visit, and")
    assert "the rows with the latest day of visit in a file of their own" in said
    (said,) = _said(_visits().rename(columns={"patient_id": "the\npatient_id"}), None, tmp_path)
    assert said.startswith("the patient_id repeats: ")


def test_an_owner_inside_an_id_starts_the_line_with_a_capital(tmp_path: Path) -> None:
    frame = _visits().rename(columns={"patient_id": "image_id"})
    each = frame.groupby("image_id").cumcount()
    frame["image_id"] = "P" + frame["image_id"].astype(str) + "_" + each.astype(str)
    (said,) = _said(frame, None, tmp_path)
    assert said.startswith("The start of image_id repeats: 600 rows are about 120 of them")
