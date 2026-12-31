"""What code reads off the training rows before the first try: which columns tell the most,
which say the same, what is odd, and the two lines of it on the screen."""

from __future__ import annotations

import dataclasses
import functools
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from iterate.adapters.data.tabular import dataset_from_frames, split_frame
from iterate.core import profile
from iterate.core.profile import Study, lines, rounded, study
from tests.unit.evals_fixtures import churn, frame, table

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit

ROWS = 120
_AT = np.arange(ROWS)
# ``X`` tells ``Y`` on every row, and makes no two rows the same.
Y = np.where(_AT < ROWS / 4, "yes", "no")
X = _AT / 2
FIRST = "25 of 100 rows have y = yes. x tells the most about it."
FREE_TEXT = "y reads as free text: {} different answers in {} rows."


def _rows(y: Sequence[Any], **columns: Any) -> TabularDataset:
    train = pd.DataFrame({**columns, "y": y})
    return dataset_from_frames(train, train.copy(), "y")


# ─── Churn ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("share", "said"),
    [
        (0, "0 of 100"),
        (0.0001, "under 1 of 100"),
        (0.005, "under 1 of 100"),
        (0.006, "1 of 100"),
        (0.51, "51 of 100"),
        (0.994, "99 of 100"),
        (0.995, "over 99 of 100"),
        (0.9999, "over 99 of 100"),
        (1, "100 of 100"),
    ],
)
def test_none_and_all_are_said_of_none_and_all_only(share: float, said: str) -> None:
    assert profile.of_100(share) == said


@functools.cache
def _churn() -> Study:
    return study(churn())


def test_the_two_lines_of_churn() -> None:
    assert lines(_churn()) == [
        "27 of 100 rows have Churn = 1."
        " Contract, tenure and OnlineSecurity tell the most about it.",
        "8 cells of TotalCharges are empty, and 15 rows repeat an earlier one.",
    ]


def test_how_much_a_column_tells_matches_a_second_count() -> None:
    """0 is no better than chance, 1 puts every row in order. Here a row counts in the group it
    is ordered by, which gains it very little."""
    leaves = churn().train_target
    told = dict(_churn().tells)
    for column in ("Contract", "tenure", "OnlineSecurity", "MonthlyCharges", "SeniorCitizen"):
        cells = churn().train_features[column]
        groups = pd.qcut(cells, 10) if cells.nunique() > 12 else cells
        usual = leaves.groupby(groups.astype(str)).transform("mean")
        assert told[column] == pytest.approx(2 * roc_auc_score(leaves, usual) - 1, abs=0.03)


# ─── What tells the most, and what says the same ────────────────────────────


def _plans(cost: bool) -> Study:
    """The plan tells the most about each row, the size some, and the third column nothing."""
    rng = np.random.default_rng(4)
    left = rng.random(1200) < 0.3
    plan = np.where(left ^ (rng.random(1200) < 0.1), "month", "year")
    size = 2.0 * left + rng.normal(0, 2, 1200)
    nothing = rng.random(1200)
    paid = 100.5 * (plan == "month") + 4 * size + rng.normal(0, 16, 1200)
    y = paid if cost else np.where(left, "yes", "no")
    return study(_rows(y, size=size, nothing=nothing, plan=plan))


@pytest.mark.parametrize(
    ("studied", "strongest"),
    [
        (_churn, "Contract, tenure and OnlineSecurity"),
        (lambda: _plans(cost=False), "plan and size"),
        (lambda: _plans(cost=True), "plan and size"),
    ],
    ids=["churn", "a label", "a number"],
)
def test_the_strongest_columns_come_first_words_included(
    studied: Callable[[], Study], strongest: str
) -> None:
    assert lines(studied())[0].endswith(f". {strongest} tell the most about it.")


def test_a_column_of_one_word_or_nothing_can_tell_the_most() -> None:
    flag = np.where(Y == "yes", "Y", None)
    assert lines(study(_rows(Y, flag=flag, n=_AT % 10)))[0] == (
        "25 of 100 rows have y = yes. flag tells the most about it."
    )


_U = np.linspace(-1, 1, ROWS)
_A = np.array(["red", "green", "blue"] * (ROWS // 3), dtype=object)
_B = np.array(["r", "g", "b"] * (ROWS // 3), dtype=object)
_12 = np.array([f"v{at % 12}" for at in _AT])
_13 = np.array([f"v{at % 13}" for at in _AT])
_EARLY = ROWS / 2 > _AT


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        pytest.param(_U, np.exp(9 * _U), True, id="numbers in one order"),
        pytest.param(_U, -(_U**3), True, id="numbers the other way round"),
        pytest.param(_U, _U**2, False, id="numbers in another order"),
        pytest.param(_AT % 3, 2 * (_AT % 3), True, id="numbers of three values, named once"),
        pytest.param(_A, _B, True, id="words one to one"),
        pytest.param(_A == "red", np.where(_A == "red", "Y", "N"), True, id="true and Y"),
        pytest.param(_A, np.where(_AT == 7, "r", _B), False, id="words but for one row"),
        pytest.param(_A, _12, False, id="words that say more"),
        pytest.param(_12, np.char.add(_12, "!"), True, id="12 words"),
        pytest.param(_13, np.char.add(_13, "!"), False, id="13 words"),
        pytest.param(_A, np.where(_EARLY, _B, None), False, id="words, half of them empty"),
        pytest.param(
            np.where(_EARLY, _A, None),
            np.where(_EARLY, None, _B),
            False,
            id="words never on one row",
        ),
        pytest.param(
            np.where(_AT < 61, _U, np.nan),
            np.where(_AT < 59, np.nan, _U**2),
            False,
            id="numbers on two rows",
        ),
        pytest.param(np.where(_EARLY, _U, np.nan), _U**3, True, id="numbers on half of the rows"),
        pytest.param(np.where(_AT < 59, _U, np.nan), _U**3, False, id="numbers on fewer"),
        pytest.param(
            np.where(_EARLY, _A, None), np.where(_EARLY, _B, None), True, id="words empty together"
        ),
        pytest.param(
            np.where(_EARLY, "Y", None), np.where(_EARLY, "on", "off"), True, id="Y or nothing"
        ),
    ],
)
def test_near_copies_are_named(one: Any, other: Any, same: bool) -> None:
    found = study(_rows(Y, one=one, other=other))
    assert found.copies == ((("one", "other"),) if same else ())
    said = " ".join(lines(dataclasses.replace(found, empty=(), twice=0)))
    assert ("one and other say nearly the same." in said) is same


def test_the_closest_copies_come_first() -> None:
    near = _U + np.where(_AT % 2, 0.2, -0.2)
    columns = {"n": _U, "near": near, "a": _A, "w": _12, "b": _B, "v": _12, "c": _A}
    assert profile._copies(pd.DataFrame(columns)) == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
        ("w", "v"),
        ("n", "near"),
    ]


def test_exact_copies_come_in_the_order_of_the_columns() -> None:
    """Of two exact copies one can agree in 0.9999999999999999 of the other."""
    for seed in range(60):
        rng = np.random.default_rng(seed)
        one, two = rng.normal(size=(2, 40))
        one[rng.random(40) < 0.2] = np.nan
        columns = {"one": one, "less": -one, "two": two, "cubed": two**3}
        assert profile._copies(pd.DataFrame(columns)) == [("one", "less"), ("two", "cubed")], seed


@pytest.mark.parametrize("kind", ["words", "numbers with empty cells"])
def test_the_copies_in_a_wide_table_are_found_at_once(kind: str) -> None:
    """400 columns are 79,800 pairs. One at a time they take minutes."""
    rng = np.random.default_rng(0)
    if kind == "words":
        wide = pd.DataFrame(rng.choice(["yes", "no", "maybe"], (300, 400))).add_prefix("q")
        wide["again"] = wide["q7"].map({"yes": "b", "no": "c", "maybe": "a"})
    else:
        wide = pd.DataFrame(rng.normal(size=(5000, 400))).add_prefix("q")
        wide["again"] = np.exp(-wide["q7"])
        wide = wide.mask(rng.random(wide.shape) < 0.05)
    began = time.process_time()
    assert profile._copies(wide) == [("q7", "again")]
    assert time.process_time() - began < 20


def test_columns_that_say_one_thing_where_they_are_read_are_no_copies() -> None:
    """Of a long table a part is read, and a rare word may not be in it."""
    assert profile._copies(pd.DataFrame({"one": ["a"] * ROWS, "other": ["b"] * ROWS})) == []


def test_an_amount_that_is_0_on_most_rows_is_measured_apart_from_them() -> None:
    draw = np.random.default_rng(3)
    lost = draw.random(2_000) < 0.05
    back = np.where(lost, draw.uniform(40, 900, 2_000), 0)
    frame = pd.DataFrame({"back": back, "lost": np.where(lost, "yes", "no")})
    assert profile.study(split_frame(frame, "lost")).tells == (("back", 1.0),)


@pytest.mark.parametrize(
    ("labels", "each"), [(2, 5), (12, 3), (0, 5)], ids=["two labels", "12 labels", "a number"]
)
def test_a_column_of_noise_is_not_said_to_tell(labels: int, each: int) -> None:
    """The best of a few columns looks like it tells something on a few hundred rows."""
    rng, rows, named = np.random.default_rng(3), 240, 0
    for _ in range(25):
        columns = {f"n{at}": rng.normal(size=rows) for at in range(each)}
        columns |= {f"w{at}": rng.choice(list("abcdefghijkl"), rows) for at in range(each)}
        y = [f"k{at % labels}" for at in range(rows)] if labels else rng.normal(size=rows)
        named += lines(study(_rows(y, **columns)))[0].endswith("the most about it.")
    assert named <= 4


def test_a_missing_number_hides_no_column() -> None:
    """What the columns tell is read on the rows that have a number to tell."""
    y = np.where(_AT % 9 == 4, np.nan, X)
    rows = pd.DataFrame({"x": X, "twice": 2 * X, "z": _AT % 7, "y": y})
    found = study(split_frame(rows, "y"))
    assert [column for column, _ in found.tells] == ["x", "twice"]
    assert found.copies == (("x", "twice"),)
    assert lines(found)[0].endswith(" x and twice tell the most about it.")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("known", range(5))
def test_a_few_numbers_among_missing_ones_are_told_by_no_column(known: int) -> None:
    y = pd.Series(np.where(known > _AT, X, np.nan))
    assert study(dataclasses.replace(_rows(X, x=X, w=_12), train_target=y)).tells == ()


# ─── Which rows are read ────────────────────────────────────────────────────


class _Sealed:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the holdout was asked for its {name}")


def test_the_study_reads_training_rows_only() -> None:
    found = study(table())
    others = frame(90, share=0.9, seed=7).assign(plan=None, y="never seen")
    assert study(dataset_from_frames(frame(1200), others, "y")) == found
    sealed: dict[str, Any] = {"test_features": _Sealed(), "test_target": _Sealed()}
    assert study(dataclasses.replace(table(), **sealed)) == found


def test_a_long_table_is_measured_on_some_rows_and_counted_on_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measured = []
    strength = profile._strength

    def counted(cells: pd.Series, *args: Any) -> float:
        measured.append(len(cells))
        return strength(cells, *args)

    monkeypatch.setattr(profile, "_strength", counted)
    monkeypatch.setattr(profile, "MOST_ROWS", 60)
    gaps = [None if at % 40 == 0 else "ab"[at % 2] for at in range(ROWS)]
    found = study(_rows([*Y, "yes"], x=[*X, 0.0], gaps=[*gaps, None]))
    assert set(measured) == {60}
    assert (found.rows, found.empty, found.twice) == (121, (("gaps", 4),), 1)


# ─── Odd tables ─────────────────────────────────────────────────────────────


_DAYS = pd.date_range("2026-01-01", periods=ROWS)
_ANSWERS = [f"answer {at}" for at in range(ROWS)]


@pytest.mark.parametrize(
    ("y", "columns", "said"),
    [
        pytest.param(Y, {}, [FIRST], id="nothing odd"),
        pytest.param(
            Y, {"e": [None] * ROWS}, [FIRST, "120 cells of e are empty."], id="an empty column"
        ),
        pytest.param(Y, {"c": ["a"] * ROWS}, [FIRST, "c has one value only."], id="one value"),
        pytest.param(Y, {"id": _AT}, [FIRST, "id is different on every row."], id="an id"),
        pytest.param(Y, {"day": _DAYS}, [FIRST, "day is different on every row."], id="dates"),
        pytest.param(
            Y,
            {"day": _DAYS.strftime("%d/%m/%Y")},
            [FIRST, "day is different on every row."],
            id="dates as text",
        ),
        pytest.param(
            Y,
            {'the "new" one': ["a"] * ROWS, "it's": np.where(_AT == 5, None, _A)},
            [FIRST, '1 cell of it\'s is empty, and the "new" one has one value only.'],
            id="quotes in names",
        ),
        pytest.param(["a"], {}, [FREE_TEXT.format(1, 1), "x has one value only."], id="one row"),
        pytest.param(_ANSWERS, {}, [FREE_TEXT.format(120, 120)], id="free text"),
        pytest.param(
            ["not said"] * 900 + [f"answer {at}" for at in range(1100)],
            {},
            [FREE_TEXT.format("1,101", "2,000")],
            id="free text, 45 in 100 rows with the same",
        ),
        pytest.param(
            [f"label {at // 12}" for at in range(1200)],
            {},
            ["y has 100 labels, each about as common. x tells the most about it."],
            id="100 labels",
        ),
    ],
)
def test_odd_tables_are_studied(y: Sequence[Any], columns: dict[str, Any], said: list[str]) -> None:
    assert lines(study(_rows(y, x=np.arange(len(y)) / 2, **columns))) == said


def test_infinite_numbers_are_studied() -> None:
    x = np.where(_AT == 90, np.inf, np.where(_AT == 0, -np.inf, X))
    assert lines(study(_rows(Y, x=x))) == [FIRST]


def test_a_column_of_lists_is_left_out() -> None:
    dataset = _rows(Y, x=X)
    tags = pd.Series([["a", "b"], ["c"]] * (ROWS // 2), dtype=object)
    with_lists = dataset.train_features.assign(tags=tags)
    assert lines(study(dataclasses.replace(dataset, train_features=with_lists))) == [FIRST]


def test_a_row_there_three_times_repeats_an_earlier_one_twice() -> None:
    dataset = _rows([*Y, "yes", "yes"], x=[*X, 0.0, 0.0])
    assert lines(study(dataset)) == [
        "26 of 100 rows have y = yes. x tells the most about it.",
        "2 rows repeat an earlier one.",
    ]
    tags = pd.Series([[at] for at in dataset.train_features.index], dataset.train_features.index)
    other = dataclasses.replace(dataset, train_features=dataset.train_features.assign(tags=tags))
    assert study(other).twice == 0


@pytest.mark.parametrize(
    ("y", "said"),
    [
        pytest.param(
            [*"a" * 36, *"b" * 34, *"c" * 30],
            "y has 3 labels, each about as common. x tells the most about it.",
            id="labels about as common",
        ),
        pytest.param(
            [*"a" * 40, *"b" * 31, *"c" * 29],
            "y has 3 labels, from a (40 of 100 rows) to c (29 of 100). x tells the most about it.",
            id="labels less so",
        ),
        pytest.param(
            [*"a" * 200, *"b" * 99, "c"],
            "y has 3 labels, from a (67 of 100 rows) to c (under 1 of 100). x tells the most about"
            " it.",
            id="a label on one row",
        ),
        pytest.param(
            ["b", *"a" * 299],
            "Under 1 of 100 rows have y = b. No column tells much about it by itself.",
            id="one row of 300",
        ),
        pytest.param(
            np.arange(1, 1201) * 1.5,
            "y is a number: half are at most 900.8, 95 of 100 at most 1,710, the largest is"
            " 1,800. x tells the most about it.",
            id="a number",
        ),
        pytest.param(
            [0.0] * 161 + [at / 2 for at in range(1, 141)],
            "y is a number: half are at most 0, 95 of 100 at most 62.5, the largest is 70."
            " x tells the most about it.",
            id="a number that is mostly 0",
        ),
        pytest.param(
            [*[-0.0] * 160, *(at / 2 for at in range(1, 141))],
            "y is a number: half are at most 0, 95 of 100 at most 62.53, the largest is 70."
            " x tells the most about it.",
            id="a rounded number that is mostly minus 0",
        ),
        pytest.param(
            np.arange(1, 1201) * 3.5,
            "y is a number: half are at most 2,102, 95 of 100 at most 3,990, the largest is"
            " 4,200. x tells the most about it.",
            id="a larger number",
        ),
        pytest.param(
            [1880 + at / 10 // 1 for at in range(1400)],
            "y is a number: half are at most 1950, 95 of 100 at most 2012, the largest is 2019."
            " x tells the most about it.",
            id="years",
        ),
    ],
)
def test_the_first_line_says_what_is_predicted(y: Sequence[Any], said: str) -> None:
    assert lines(study(_rows(y, x=np.arange(len(y)) / 2)))[0] == said


def test_one_label_is_studied() -> None:
    found = study(_rows(["a"] * ROWS, x=X))
    assert (found.labels, found.tells) == ((("a", 1.0),), ())
    assert lines(found)[0].startswith("Every row has y = a.")


def test_free_text_names_no_answer() -> None:
    """Not even one that stands on a few rows, which ``x`` could tell."""
    found = study(_rows(["not said"] * 5 + _ANSWERS[5:], x=X, word=_A))
    assert lines(found) == [FREE_TEXT.format(116, 120)]
    assert "not said" not in str(found)
    assert "answer 5" not in str(found)


@pytest.mark.parametrize(
    ("odd", "said"),
    [
        ({"empty": (("a", 1),)}, "1 cell of a is empty."),
        (
            {"empty": (("a", 1234), ("b", 2), ("c", 1))},
            "1,234 cells of a are empty, as are some of 2 more columns.",
        ),
        ({"twice": 1}, "1 row repeats an earlier one."),
        ({"names": ("id", "code")}, "id and code are different on every row."),
        ({"names": tuple("abcd")}, "a, b and 2 more columns are different on every row."),
        ({"single": tuple("abc")}, "a, b and c have one value only."),
        ({"copies": (("a", "b"), ("c", "d"))}, "a and b say nearly the same."),
        (
            {"copies": (("a", "b"),), "single": ("c",), "names": ("id",)},
            "id is different on every row, and c has one value only.",
        ),
        (
            {"names": ("id",), "twice": 2, "empty": (("a", 3), ("b", 1))},
            "3 cells of a are empty, as are some of 1 more column, and 2 rows repeat an earlier"
            " one.",
        ),
    ],
)
def test_the_second_line_names_two_things_at_most(odd: dict[str, Any], said: str) -> None:
    plain = Study(
        rows=ROWS,
        target="y",
        columns=4,
        labels=(("no", 0.75), ("yes", 0.25)),
        spread=None,
        tells=(("x", 1.0),),
        copies=(),
        empty=(),
        twice=0,
        single=(),
        names=(),
    )
    assert lines(plain) == [FIRST]
    assert lines(dataclasses.replace(plain, **odd)) == [FIRST, said]


def test_numbers_close_together_keep_the_digits_that_tell_them_apart() -> None:
    assert rounded([2008, 2013, 2018]) == [2008, 2013, 2018]
    assert rounded([0.0123, 0.456, 7.89]) == [0.012, 0.46, 7.9]
    assert rounded([18_234, 70_350, 118_750]) == [18_000, 70_000, 120_000]
    assert rounded([5, 5, 5]) == [5, 5, 5]
