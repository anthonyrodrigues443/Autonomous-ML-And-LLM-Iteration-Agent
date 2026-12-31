"""Rows that share a patient, a customer or a storm, what the first model gets on a new one, and
rows in the order of time."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import dataset_from_frames, load_csv, read_table, split_frame
from iterate.core import noticed, profile, scoring, weak_spots
from iterate.core import together as tg
from iterate.targets.model import ModelTarget

if TYPE_CHECKING:
    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit

EXAMPLES = Path(__file__).parents[2] / "examples"


def _visits(own: float = 3.0, *, people: int = 120, each: int = 5, labels: bool = True) -> Any:
    """Made-up visits. ``own``: how much of the answer is the patient's own, which nothing but
    their number and their height tells."""
    rng = np.random.default_rng(1)
    who = rng.permutation(np.repeat(np.arange(people), each))
    risk = own * rng.normal(size=people)[who] + rng.normal(size=len(who))
    pulse = rng.normal(size=len(who)).round(3)
    risk = risk + pulse
    return pd.DataFrame(
        {
            "patient_id": who + 1000,
            "height": rng.normal(170, 10, people).round(3)[who],
            "pulse": pulse,
            "back": np.where(risk > 0, "yes", "no") if labels else risk,
        }
    )


def _of(column: str, cells: Any, target: Any = None) -> str:
    """The owner that is found where a file has this column beside one of random numbers."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, len(cells)) if target is None else target
    frame = pd.DataFrame({"x": rng.normal(size=len(cells)), column: list(cells), "y": y})
    before = frame.copy()
    found = tg.owner(frame, "y")
    pd.testing.assert_frame_equal(frame, before)
    return found


SHARED = [f"A{n % 100}" for n in range(500)]
NUMBERED = [n % 100 for n in range(500)]


# ─── Whose a row is ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    [
        *("patient_id", "patient_nbr", "PatientID", "Patient ID", "patientId", "PATIENT_NO"),
        *("customer", "customerID", "Customer Id", "customer_unique_id", "Client Name", "userid"),
        *("user_id", "fullVisitorId", "id_client", "household_key", "MouseID", "Storm ID"),
        *("subject", "subject#", "subject_no.", "account_number", "family_id", "patient_id.1"),
    ],
)
def test_a_name_says_whose_a_row_is(name: str) -> None:
    assert _of(name, SHARED) == _of(name, NUMBERED) == name


@pytest.mark.parametrize(
    "name",
    [
        # They come back every week, so rows of the same ones are what a model is asked about.
        *("Product", "store", "Store ID", "station_id", "machine", "artist", "host_id"),
        *("patient_age", "customer_segment", "user_rating", "account_length", "customer_zip_code"),
        # Counts.
        *("Customers", "users", "months_as_customer", "num_customers", "days_since_last_account"),
        *("family_size", "subject_name", "family_name", "personality", "superuser", "x_id", "id"),
    ],
)
def test_a_name_that_does_not_say_so_is_passed_by(name: str) -> None:
    assert _of(name, SHARED) == _of(name, NUMBERED) == ""


def test_a_name_that_can_mean_a_kind_needs_numbers_in_its_cells() -> None:
    kinds = [f"kind {'abcdefghijkl'[n % 12]}" for n in range(500)]
    assert _of("subject", kinds) == _of("family", kinds) == _of("animal", kinds) == ""
    assert _of("subject_id", kinds) == "subject_id"
    assert _of("customer", kinds) == "customer"
    # A digit in some of them is not enough.
    some = [f"{('maths 1', 'maths 2', 'art')[n % 3]} {'abcdefgh'[n % 8]}" for n in range(500)]
    assert (_of("subject", some), _of("customer", some)) == ("", "customer")


def _repeated(alone: int, *times: int) -> list[str]:
    """So many values on one row each, then one on so many rows for each number."""
    shared = [f"P{n}" for n, many in enumerate(times) for _ in range(many)]
    return [f"one{n}" for n in range(alone)] + shared


@pytest.mark.parametrize(
    ("cells", "found"),
    [
        (_repeated(80, *[2] * 10), True),
        (_repeated(73, *[3] * 9), False),
        (_repeated(161, 3, *[2] * 18), False),
        # Two that stand for nobody, and everybody else once.
        (_repeated(80, 10, 10), False),
        (_repeated(0, 20, *[8] * 10), True),
        (_repeated(0, 21, *[8] * 9, 7), False),
        # A measurement, as a number and as text.
        ([n % 50 / 10 for n in range(500)], False),
        ([str(n % 50 / 10) for n in range(500)], False),
        ([float(n % 50) for n in range(499)] + [None], True),
        ([n % 2 == 0 for n in range(500)], False),
    ],
)
def test_enough_rows_share_an_owner_and_none_has_too_many(cells: list[Any], found: bool) -> None:
    assert _of("patient_id", cells) == ("patient_id" if found else "")


@pytest.mark.parametrize("name", ["patient_id", "SubjectID", "user no", "patient_id.1"])
def test_a_few_patients_with_many_rows_each_are_owners(name: str) -> None:
    assert _of(name, [f"P{n % 6}" for n in range(500)]) == name
    assert _of(name, [n % 3 for n in range(500)]) == name
    assert _of(name, [n % 2 for n in range(500)]) == ""
    # One of them stands for nobody, most rows are nobody's, or many came once.
    assert _of(name, _repeated(0, 300, *[40] * 5)) == ""
    assert _of(name, [f"P{n % 6}" for n in range(200)] + [None] * 300) == ""
    assert _of(name, _repeated(100, *[80] * 5)) == ""


def test_a_flag_and_the_number_of_a_person_are_no_owners() -> None:
    assert _of("member", [n % 3 for n in range(500)]) == ""
    assert _of("customer", [("new", "old", "vip")[n % 3] for n in range(500)]) == ""
    assert _of("child_no", [n % 3 + 1 for n in range(500)]) == ""
    persons = {
        "household_id": [n // 4 for n in range(500)],
        "person_id": [n % 4 for n in range(500)],
    }
    assert tg.owner(pd.DataFrame(persons).assign(y=0), "y") == "household_id"


def test_a_name_with_blanks_around_it_says_whose_a_row_is() -> None:
    assert _of(" patient ", SHARED) == " patient "


def test_a_few_ids_with_a_fraction_do_not_hide_the_owner() -> None:
    assert _of("patient_id", [float(n % 100) for n in range(998)] + [3.5, 4.5]) == "patient_id"


def test_the_target_is_nobodys_owner() -> None:
    frame = pd.DataFrame({"customer": SHARED, "x": range(500)})
    assert tg.owner(frame, "x") == "customer"
    assert tg.owner(frame, "customer") == ""


def test_of_a_household_and_its_persons_the_household_is_the_owner() -> None:
    frame = pd.DataFrame({"person_id": NUMBERED, "household_id": [n // 4 for n in NUMBERED]})
    assert tg.owner(frame.assign(y=0), "y") == "household_id"


def _frames(names: list[str], each: int = 20, first: int = 0) -> list[str]:
    return [f"{name}_{first + n:03d}" for name in names for n in range(each)]


STORMS = [a + b + c for a in "abc" for b in "def" for c in "ghi"]


def test_an_id_can_hold_the_owner() -> None:
    images = _frames(STORMS)
    assert _of("Image ID", images) == "Image ID"
    assert _of("Image ID", images, np.linspace(0, 1, 540)) == "Image ID"
    frame = pd.DataFrame({"Image ID": images, "Storm ID": [one[:3] for one in images], "y": 0})
    assert tg.owner(frame, "y") == "Storm ID"
    by_image, by_storm = tg.owners(frame, "Image ID"), tg.owners(frame, "Storm ID")
    assert by_image.tolist() == by_storm.tolist()
    assert (by_image.name, by_storm.name) == ("the start of Image ID", "Storm ID")


@pytest.mark.parametrize(
    ("name", "cells"),
    [
        # The third patient of a clinic, and the fifth order of a day.
        ("patient_id", _frames([f"SITE{n:02d}" for n in range(27)])),
        ("order_id", _frames(STORMS)),
        ("Image ID", _frames([f"2024-01-{n:02d}" for n in range(1, 28)])),
        ("Image ID", _frames([f"202401{n:02d}" for n in range(1, 28)])),
        # Numbered on through the file, so the count is of no storm.
        ("Image ID", [f"{STORMS[n % 27]}_{n + 100}" for n in range(540)]),
        ("Image ID", [f"img_{n}" for n in range(540)]),
        ("Image ID", _frames(STORMS[:5], 108)),
        ("Image ID", [f"{one}.jpg" for one in _frames(STORMS)]),
        ("Image ID", _frames(STORMS)[:270] + [f"other{n}x" for n in range(270)]),
    ],
)
def test_an_id_that_may_hold_something_else_is_passed_by(name: str, cells: list[str]) -> None:
    assert _of(name, cells) == ""


def test_photos_named_by_their_label_have_no_owner() -> None:
    images = _frames(STORMS)
    label = [STORMS.index(one[:3]) % 20 for one in images]
    assert _of("Image ID", images, [STORMS.index(one[:3]) for one in images[:400]] + [0] * 140)
    assert _of("Image ID", _frames(STORMS[:20], 27), [n // 27 for n in range(540)]) == ""
    assert _of("Image ID", images, label) == "Image ID"


@pytest.mark.parametrize(
    ("file", "target"),
    [("churn_tabular/data.csv", "Churn"), ("hate_speech_davidson/labeled_data.csv", "class")],
)
def test_the_examples_have_no_owner_and_no_order(file: str, target: str) -> None:
    frame = read_table(EXAMPLES / file)
    assert (tg.owner(frame, target), tg.in_time_order(frame, target)) == ("", "")


def test_each_row_has_the_number_of_its_owner_and_an_empty_cell_is_nobodys() -> None:
    frame = pd.DataFrame({"patient_id": ["b", None, "a", "b", None]}, index=[7, 3, 5, 1, 9])
    whose = tg.owners(frame, "patient_id")
    assert whose.index.tolist() == [7, 3, 5, 1, 9]
    assert whose[7] == whose[1]
    assert whose.nunique() == 4


def test_one_id_is_one_owner_with_a_blank_around_it_and_as_a_number() -> None:
    cells = ["P12", "P12 ", " P12", 1234, "1234", "", " ", None]
    whose = tg.owners(pd.DataFrame({"patient_id": cells}), "patient_id").tolist()
    assert whose[0] == whose[1] == whose[2]
    assert whose[3] == whose[4]
    assert len({*whose}) == 5


# ─── How many share ────────────────────────────────────────────────────────


def test_what_is_counted_of_our_own_split() -> None:
    frame = _visits()
    frame.loc[:59, "patient_id"] = None
    data = split_frame(frame, "back")
    ids, held = data.train_features["patient_id"], data.test_features["patient_id"]
    both = int((held.isin(ids.dropna()) & held.notna()).sum())
    assert 0 < both < len(held)
    # The sixty rows without an id are about nobody known.
    counts = frame["patient_id"].nunique(), len(frame) - 60, both
    assert tg.shared(data, tg.owners(frame, "patient_id")) == counts


@pytest.mark.parametrize("apart", [True, False])
def test_what_is_counted_of_a_split_of_the_users_own(apart: bool) -> None:
    frame = _visits()
    held = frame["patient_id"] < 1020 if apart else pd.Series(range(len(frame))) < 100
    files = frame[~held].reset_index(drop=True), frame[held].reset_index(drop=True)
    data = dataset_from_frames(*files, "back")
    whole = pd.concat(files, ignore_index=True)
    both = 0 if apart else int(files[1]["patient_id"].isin(files[0]["patient_id"]).sum())
    assert tg.shared(data, tg.owners(whole, "patient_id")) == (120, 600, both)


def test_the_owner_is_known_where_its_column_is_left_out(tmp_path: Path) -> None:
    file, frame = tmp_path / "visits.csv", _visits()
    frame.to_csv(file, index=False)
    read = read_table(file)
    data = load_csv(file, "back", drop=[tg.owner(read, "back")])
    whose = tg.owners(read, "patient_id")
    assert "patient_id" not in data.features
    assert tg.shared(data, whose) == tg.shared(split_frame(frame, "back"), whose)
    assert tg.two_scores(data, whose) is not None


# ─── Whole owners on one side ──────────────────────────────────────────────


@pytest.mark.parametrize("target", ["back", "risk"])
def test_owners_are_dealt_whole_into_parts_that_are_alike(target: str) -> None:
    rng = np.random.default_rng(3)
    who = np.repeat(np.arange(200), 1 + rng.poisson(6, 200))
    sick = rng.random(200)[who]
    risk = pd.Series(sick + rng.normal(0, 0.2, len(who)))
    y = {"back": pd.Series(np.where(risk > 0.8, "yes", "no")), "risk": risk}[target]
    part = tg.dealt(who, y, target == "back", parts=5, seed=0)
    assert pd.Series(part).groupby(who).nunique().eq(1).all()
    assert np.bincount(part) == pytest.approx(np.full(5, len(who) / 5), rel=0.05)
    high = pd.Series(risk > 0.8).groupby(part).mean()
    assert high.to_numpy() == pytest.approx(np.full(5, high.mean()), abs=0.03)
    assert (part != tg.dealt(who, y, target == "back", parts=5, seed=1)).mean() > 0.5


def test_labels_on_fewer_rows_than_there_are_parts_are_dealt_too(
    recwarn: pytest.WarningsRecorder,
) -> None:
    who, y = np.repeat(np.arange(40), 4), pd.Series(np.arange(160) % 80).astype(str)
    part = tg.dealt(who, y, True, parts=5, seed=0)
    assert np.bincount(part).tolist() == [32] * 5
    assert pd.Series(part).groupby(who).nunique().eq(1).all()
    rare = pd.Series(["ill" if n < 3 else "well" for n in range(160)])
    assert np.bincount(tg.dealt(who, rare, True, parts=5, seed=0)).tolist() == [32] * 5
    assert not recwarn.list


@pytest.mark.parametrize("answers", [[None, 1.5, 2.5, 3.5], [None] * 4, ["1_000", 7.5, "x", 9.0]])
def test_answers_that_are_no_number_are_dealt_too(answers: list[Any]) -> None:
    who, y = np.repeat(np.arange(40), 4), pd.Series(np.resize(np.array(answers, dtype=object), 160))
    held = tg.held_back(who, y, False, seed=0)
    assert not {*who[held]} & {*who[~held]}
    assert held.sum() == 32


def test_many_owners_are_dealt_in_bundles(monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    split, dealt = StratifiedGroupKFold.split, []

    def counted(self: Any, x: Any, y: Any, groups: Any) -> Any:
        dealt.append(len(np.unique(groups)))
        return split(self, x, y, groups)

    monkeypatch.setattr(StratifiedGroupKFold, "split", counted)
    who = np.repeat(np.arange(5000), 2)
    part = tg.dealt(who, pd.Series(np.arange(10_000) % 3).astype(str), True, parts=5, seed=0)
    assert dealt == [2000]
    assert (part[::2] == part[1::2]).all()
    assert np.bincount(part) == pytest.approx(np.full(5, 2000), rel=0.01)


def _rows_of(*rows: tuple[int, str]) -> tuple[np.ndarray, pd.Series]:
    """Owners one after the other, each with so many rows of a label, and some with two."""
    who = np.repeat(np.arange(len(rows)), [many for many, _ in rows])
    return who, pd.Series([label for many, label in rows for _ in range(many)])


def test_the_part_nearest_to_the_table_is_held_back() -> None:
    giant = _rows_of((160, "a"), *[(5, "a")] * 40)
    pairs = _rows_of(*[(many, "a") for many in (26, 23, 21, 20, 5, 5)])
    for seed in range(5):
        assert 0.12 < tg.held_back(*giant, True, seed=seed).mean() < 0.16
        assert tg.held_back(*pairs, True, seed=seed).sum() in (20, 21)


def test_the_owner_with_the_fewest_rows_goes_for_a_label() -> None:
    who, y = _rows_of((40, "ill"), (40, "ill"), (30, "well"), *[(5, "well")] * 60)
    who[who == 2] = 1
    for seed in range(5):
        held = tg.held_back(who, y, True, seed=seed)
        assert (held[0], held[40]) == (True, False)


def test_an_owner_who_goes_for_a_label_is_not_the_last_with_another() -> None:
    who, y = _rows_of((1, "c"), (16, "e"), (4, "e"), (30, "c"), *[(5, "a")] * 40)
    who[who == 1] = 0
    for seed in range(5):
        held = tg.held_back(who, y, True, seed=seed)
        assert {*who[held]} & {0, 2, 3} == {2, 3}
        assert {*y[held]} == {*y[~held]} == {*"ace"}


def test_no_patient_is_on_both_sides_of_a_long_file_with_one_odd_id(tmp_path: Path) -> None:
    """pandas reads such a file in pieces, and 01005 is a number in all but the last one."""
    rng, file = np.random.default_rng(0), tmp_path / "visits.csv"
    ids = [f"0{n}" for n in rng.integers(1000, 3000, 20_000)]
    ids[-3:] = ["unknown"] * 3
    answers = rng.choice(["yes", "no"], len(ids))
    rows = (f"{one},{y}{',1' * 40}" for one, y in zip(ids, answers, strict=True))
    names = ["patient_id", "back", *(f"x{n}" for n in range(40))]
    file.write_text("\n".join([",".join(names), *rows]))

    data, whose = load_csv(file, "back", split_by="patient_id"), pd.Series(ids)

    train, held = ({*whose[x.index]} for x in (data.train_features, data.test_features))
    assert (len(train | held), train & held) == (len({*ids}), set())
    # The rows that the screen counts by are read apart from these.
    assert tg.owners(noticed._rows([file]), "patient_id").nunique() == len({*ids})


def test_a_split_by_patients_keeps_the_share_it_is_asked_for() -> None:
    frame = _visits(people=200)
    data = split_frame(frame, "back", test_size=0.5, split_by="patient_id")
    assert data.n_test == pytest.approx(0.5 * len(frame), rel=0.1)


@pytest.mark.parametrize("target", ["back", "risk"])
def test_a_session_validates_on_whole_patients(target: str) -> None:
    frame = _visits(people=150).assign(risk=lambda x: x["pulse"] + x["height"])
    data = split_frame(frame, target, split_by="patient_id")
    val, ids = tg.to_validate(data), frame.loc[data.train_features.index, "patient_id"].to_numpy()
    assert val is not None
    assert (val.dtype, len(val)) == (bool, data.n_train)
    assert not {*ids[val]} & {*ids[~val]}
    assert {*ids[val]} | {*ids[~val]} == {*ids}
    assert val.mean() == pytest.approx(0.2, abs=0.02)
    if target == "back":
        yes = (data.train_target == "yes").to_numpy()
        assert yes[val].mean() == pytest.approx(yes.mean(), abs=0.03)
    assert tg.to_validate(split_frame(frame, target)) is None


def test_a_session_learns_from_each_label_that_two_patients_have() -> None:
    """A fold with a label that nothing was learned of cannot be scored."""
    for seed in range(20):
        kinds = np.r_[np.repeat(np.arange(6), 3), np.random.default_rng(seed).integers(0, 3, 32)]
        who = np.repeat(np.arange(50), 4)
        frame = pd.DataFrame({"patient_id": who, "x": range(200), "kind": kinds[who].astype(str)})
        data = split_frame(frame, "kind", split_by="patient_id")
        val, y = tg.to_validate(data), data.train_target.to_numpy()
        two = pd.Series(who).loc[data.train_features.index].groupby(y).nunique() > 1
        assert {*two.index[two]} <= {*y[val]} & {*y[~val]}


@pytest.mark.parametrize("labels", [True, False])
def test_the_first_screen_says_what_tells_of_a_new_patient(labels: bool) -> None:
    """A name that each patient keeps tells all about the visits of one that is known."""
    frame = _visits(people=300, labels=labels)
    who = frame["patient_id"].to_numpy() - 1000
    frame["name"] = [f"n{n}" for n in who]
    frame["street"] = np.random.default_rng(1).choice([f"s{n}" for n in range(60)], 300)[who]
    by_rows, whole = (
        {c for c, _ in profile.study(split_frame(frame, "back", split_by=by)).tells}
        for by in ("", "patient_id")
    )
    assert {"name", "street", "pulse"} <= by_rows
    assert whole == {"pulse"}


@pytest.mark.parametrize("seed", [2, 9, 12])
def test_what_luck_gives_a_ward_that_patients_keep_is_not_said_to_tell(seed: int) -> None:
    """Counted by visits, one of these wards tells something of a new patient too."""
    frame = _visits(people=300, labels=False)
    who = frame["patient_id"].to_numpy() - 1000
    for n in range(6):
        frame[f"ward {n}"] = np.random.default_rng([seed, n]).choice(list("abcd"), 300)[who]
    data = split_frame(frame, "back", split_by="patient_id")
    assert [column for column, _ in profile.study(data).tells] == ["pulse"]


def test_a_big_table_is_studied_by_whole_patients_on_the_rows_drawn_from_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _visits(people=300).assign(name=lambda x: "n" + x["patient_id"].astype(str))
    monkeypatch.setattr(profile, "MOST_ROWS", 700)
    data = split_frame(frame, "back", split_by="patient_id")
    assert data.n_train > 700
    assert [column for column, _ in profile.study(data).tells] == ["pulse"]


# ─── Both scores ───────────────────────────────────────────────────────────


def _scores(frame: pd.DataFrame, metric: str = "", **how: Any) -> Any:
    return tg.two_scores(split_frame(frame, "back"), tg.owners(frame, "patient_id"), metric, **how)


def test_the_first_model_is_worse_on_a_patient_it_has_not_seen() -> None:
    name, seen, new = _scores(_visits())
    assert name == "f1_macro"
    assert seen > new + 0.1
    name, seen, new = _scores(_visits(labels=False))
    assert name == "mae"
    assert new > seen * 1.3


def test_there_is_no_such_gap_where_a_patient_says_nothing() -> None:
    _, seen, new = _scores(_visits(0.0, people=300))
    assert abs(seen - new) < 0.05


def test_the_scores_are_of_the_training_rows_alone() -> None:
    frame = _visits()
    data, whose = split_frame(frame, "back"), tg.owners(frame, "patient_id")
    nothing = replace(data, test_features=data.test_features[:0], test_target=data.test_target[:0])
    assert tg.two_scores(nothing, whose) == tg.two_scores(data, whose)


def test_answers_that_are_there_are_not_asked_for_again(monkeypatch: pytest.MonkeyPatch) -> None:
    data, whose = split_frame(frame := _visits(), "back"), tg.owners(_visits(), "patient_id")
    both, first = _scores(frame), weak_spots.first_answers(data)
    monkeypatch.setattr(weak_spots, "first_answers", None)
    assert tg.two_scores(data, whose, first=first) == both


@pytest.mark.parametrize("labels", [True, False])
def test_both_scores_are_of_the_same_rows_and_each_says_what_it_is(
    labels: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _visits(people=250, each=2, labels=labels)
    alone = frame.index[:60]
    frame.loc[alone, "patient_id"] = 5000 + np.arange(60)
    data, whose = split_frame(frame, "back"), tg.owners(frame, "patient_id")
    folds, scored = [], []
    answer, score = ModelTarget.answer, scoring.score

    def asked(self: ModelTarget, *args: Any, **kwargs: Any) -> Any:
        folds.append((self._dataset.train_features.index, self._dataset.test_features.index))
        return answer(self, *args, **kwargs)

    def counted(task: Any, truth: Any, said: Any, **kwargs: Any) -> Any:
        scored.append(list(truth))
        return score(task, truth, said, **kwargs)

    monkeypatch.setattr(ModelTarget, "answer", asked)
    monkeypatch.setattr(scoring, "score", counted)
    assert tg.two_scores(data, whose) is not None
    assert len(folds) == 10
    single, whole = folds[:5], folds[5:]
    assert all(not {*whose[held]} & {*whose[fit]} for fit, held in whole)
    known = {row for fit, held in single for row in held if whose[row] in {*whose[fit]}}
    assert 0 < len(known) < data.n_train
    truth = [t for row, t in data.train_target.items() if row in known]
    assert scored == [truth, truth]


@pytest.mark.parametrize("metric", ["f1 of yes", "precision of no", "roc_auc", "log_loss"])
def test_the_score_is_the_one_of_the_question(metric: str) -> None:
    name, seen, new = _scores(_visits(), metric)
    assert name == metric
    assert seen < new if metric == "log_loss" else seen > new


def test_chances_are_read_by_their_own_label() -> None:
    frame = _visits()
    # As text 10 stands before 9.
    risk = pd.qcut(frame["height"] + frame["pulse"], 3, labels=False).map({0: 9, 1: 10, 2: 11})
    _, seen, new = _scores(frame.assign(back=risk), "roc_auc")
    assert min(seen, new) > 0.95


def test_past_ten_labels_the_forest_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _visits(people=200, each=6)
    frame["back"] = pd.qcut(frame["pulse"], 12, labels=False)
    quick = {**weak_spots.FOREST, "params": {"n_estimators": 5, "random_state": 0}}
    monkeypatch.setattr(weak_spots, "FOREST", quick)
    answer, asked = ModelTarget.answer, []

    def of(self: ModelTarget, spec: dict[str, Any], **how: Any) -> Any:
        asked.append(spec)
        return answer(self, spec, **how)

    monkeypatch.setattr(ModelTarget, "answer", of)
    assert _scores(frame) is not None
    assert asked == [quick] * 10


def test_no_scores_where_whole_owners_cannot_be_dealt(recwarn: pytest.WarningsRecorder) -> None:
    assert _scores(_visits(0.0, people=10, each=30)) is not None
    assert _scores(_visits(0.0, people=9, each=30)) is None
    # A label that four patients have is missing in a fold.
    rare = _visits(people=60, each=10)
    ill = rare["patient_id"] < 1004
    assert _scores(rare.assign(back=np.where(ill, "ill", "well"))) is None
    # And one on four rows.
    few = rare.assign(back=["ill" if n < 5 else "well" for n in range(600)])
    assert _scores(few) is None
    assert not recwarn.list


def test_a_label_of_patients_that_came_once_is_in_neither_score() -> None:
    frame = _visits(people=150, each=4)
    frame["back"] = pd.qcut(frame["pulse"], 3, labels=["a", "b", "c"]).astype(str)
    frame.loc[:99, "patient_id"], frame.loc[:99, "back"] = 5000 + np.arange(100), "d"
    assert _scores(frame) is not None


def test_no_scores_where_hardly_a_patient_came_twice() -> None:
    frame = _visits(people=400, each=1)
    frame.loc[:29, "patient_id"] = 2000 + np.arange(30) // 2
    assert _scores(frame) is None


def test_of_a_big_table_some_owners_are_asked_with_all_their_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _visits(people=300)
    data, whose = split_frame(frame, "back"), tg.owners(frame, "patient_id")
    first, asked = weak_spots.first_answers(data), []
    monkeypatch.setattr(tg, "MOST_ROWS", 400)
    answers = weak_spots.first_answers

    def of(some: TabularDataset) -> weak_spots.First:
        asked.append(some.train_features.index)
        return answers(some)

    monkeypatch.setattr(weak_spots, "first_answers", of)
    assert tg.two_scores(data, whose, first=first) is not None
    [rows] = asked
    every = whose[data.train_features.index]
    assert 390 < len(rows) <= 400
    assert every.isin(whose[rows]).sum() == len(rows)


def test_the_owners_of_a_big_table_are_drawn() -> None:
    frame = _visits(people=300)
    data, whose = split_frame(frame, "back"), tg.owners(frame, "patient_id")
    mine = whose.loc[tg._some(data, whose, 400).train_features.index]
    assert {*mine} != {*whose.loc[data.train_features.index].unique()[: mine.nunique()]}


def test_with_many_labels_fewer_rows_are_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _visits(people=300)
    data, whose = split_frame(frame, "back"), tg.owners(frame, "patient_id")
    first, asked = weak_spots.first_answers(data), []
    answers = weak_spots.first_answers

    def of(some: TabularDataset) -> weak_spots.First:
        asked.append(some.n_train)
        return answers(some)

    monkeypatch.setattr(weak_spots, "first_answers", of)
    monkeypatch.setattr(weak_spots, "MOST_CELLS", 800)
    assert tg.two_scores(data, whose, first=first) is not None
    [rows] = asked
    assert 390 < rows <= 400


# ─── The order of time ─────────────────────────────────────────────────────


def _dated(when: Any, **more: Any) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=len(when)), "date": list(when), **more, "y": 1})


DAYS = pd.date_range("2024-01-25", periods=200, freq="D")


@pytest.mark.parametrize(
    "when",
    [
        DAYS,
        DAYS.strftime("%Y-%m-%d"),
        DAYS[::-1].strftime("%Y-%m-%d"),
        DAYS.strftime("%d/%m/%Y"),
        DAYS[9:].strftime("%d/%m/%Y"),
        DAYS.strftime("%m/%d/%Y"),
        DAYS.strftime("%d %B %Y"),
        DAYS.strftime("%Y-%m-%dT%H:%M:%SZ"),
        # Over the start of summer time.
        [
            x.isoformat()
            for x in pd.date_range("2024-03-30", periods=200, freq="h", tz="Europe/Oslo")
        ],
        # Many rows a day, and one store's weeks below another's.
        DAYS.repeat(5).strftime("%Y-%m-%d"),
        [*DAYS.strftime("%Y-%m-%d")] * 4,
        [*DAYS.strftime("%Y-%m-%d")[:-50], *[None] * 50],
        [*DAYS.strftime("%Y-%m-%d")[:-15], *["2024-13-45"] * 15],
        DAYS[:11].repeat(20).strftime("%Y-%m-%d"),
    ],
)
def test_rows_follow_a_date(when: Any) -> None:
    assert tg.in_time_order(_dated(when), "y") == "date"


@pytest.mark.parametrize(
    "when",
    [
        np.random.default_rng(0).permutation(DAYS.strftime("%Y-%m-%d")),
        np.random.default_rng(0).permutation(DAYS.repeat(5).strftime("%d/%m/%Y")),
        # Five visits a patient: the file runs by patient.
        [*DAYS.strftime("%Y-%m-%d")[:5]] * 40,
        DAYS[:10].repeat(20).strftime("%Y-%m-%d"),
        range(200),
        [str(1800 + n) for n in range(200)],
        # The day that a few of them left.
        [day if n % 4 == 0 else None for n, day in enumerate(DAYS.strftime("%Y-%m-%d"))],
        # Of two ways to write a date only the first is read, and the other rows are in no order.
        [*DAYS.strftime("%Y-%m-%d")[:100], *DAYS[:99:-3].strftime("%d %B %Y")],
    ],
)
def test_rows_follow_no_date(when: Any) -> None:
    assert tg.in_time_order(_dated(when), "y") == ""


def test_the_date_that_the_rows_follow_is_named() -> None:
    born = np.random.default_rng(0).permutation(DAYS.strftime("%Y-%m-%d"))
    frame = _dated(DAYS.strftime("%Y-%m-%d"), seen=DAYS.strftime("%Y-%m-%d"))
    frame.insert(0, "born", born)
    before = frame.copy()
    assert tg.in_time_order(frame, "y") == "date"
    assert tg.in_time_order(frame, "date") == "seen"
    pd.testing.assert_frame_equal(frame, before)


# ─── What fails ────────────────────────────────────────────────────────────


def test_a_look_that_fails_costs_its_line_alone(caplog: pytest.LogCaptureFixture) -> None:
    data, nobody = split_frame(_visits(), "back"), pd.Series([1, 2], index=[-1, -2])
    broken: Any = None
    with caplog.at_level(logging.DEBUG, logger="iterate.core.together"):
        assert tg.owner(broken, "y") == tg.in_time_order(broken, "y") == ""
        assert tg.shared(data, nobody) is None
        assert tg.two_scores(data, nobody) is None
        assert tg.two_scores(data, tg.owners(_visits(), "patient_id"), "no_such_score") is None
    assert [r.message for r in caplog.records] == [
        f"together: {name} failed"
        for name in ("owner", "in_time_order", "shared", "two_scores", "two_scores")
    ]
