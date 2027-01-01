"""Which column a run predicts and which it leaves out: what code sees of each column, the one it
names, the two lines of the screen, and what it reads of a line that a person types."""

from __future__ import annotations

import functools
import json
import re
import string
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import read_table
from iterate.core.columns import (
    ONE_SPLIT,
    OWN,
    TRIED,
    Choice,
    Column,
    Correction,
    TextNumbers,
    as_number,
    asks_for_a_split,
    beside,
    beside_photos,
    choose,
    keeps_all,
    lines,
    look,
    mentioned,
    nearest,
    pick,
    proposed,
    read,
    reason,
    settled,
    split_by_nothing,
    split_in,
    still_in,
    text_numbers,
    to_keep,
)
from iterate.prompts import PROMPTS

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parents[2]
EXAMPLES = ROOT / "examples"
CASES = json.loads((ROOT / "evals/builder_cases.json").read_text(encoding="utf-8"))
RNG = np.random.default_rng(7)


def ints(low: int, high: int, many: int) -> pd.Series:
    """Whole numbers in no order, none of them twice."""
    drawn = np.unique(RNG.integers(low, high, 3 * many))
    return pd.Series(RNG.permutation(drawn)[:many])


def texts(one: Callable[[int], str], many: int) -> pd.Series:
    return pd.Series([one(n) for n in range(many)])


def some(letters: str, many: int) -> str:
    return "".join(RNG.choice(list(letters), many))


def seen(name: str, cells: Any) -> Column:
    return look(pd.DataFrame({name: cells}))[0]


def cols(*names: str, texts: tuple[str, ...] = ()) -> list[Column]:
    """Columns of numbers, but for those of long texts."""
    kinds = dict.fromkeys(texts, ("long text", "it holds long texts"))
    return [Column(n, *kinds.get(n, ("number", "")), "", "", n not in texts, 30) for n in names]


# ─── What a column holds ─────────────────────────────────────────────────────

AZ, HEX = string.ascii_uppercase, "0123456789abcdef"
WORDS = ["red", "cotton", "shirt", "blue", "wool", "coat", "old", "lamp", "green", "tea", "pot"]
FULL = "every row has its own"
COUNTS = "it only numbers the rows"

# In the format and the size of well-known public files, from memory.
IDS = {
    "PassengerId": (pd.Series(range(1, 892)), COUNTS),
    "EmployeeNumber": (ints(1, 2069, 1000).sort_values(), COUNTS),
    "instant": (pd.Series(range(1, 5000)), COUNTS),
    "S.No.": (pd.Series(range(1, 301)), COUNTS),
    "Unnamed: 0": (ints(0, 25297, 5000).sort_values(), COUNTS),
    "id with a gap": (pd.Series([None if n % 40 == 7 else n for n in range(1000)]), COUNTS),
    "CustomerId": (ints(15565701, 15815691, 5000), FULL),
    "CLIENTNUM": (ints(708082083, 828343083, 5000), FULL),
    "id": (ints(8670, 911320502, 569), FULL),
    "Loan_ID": (texts(lambda n: f"LP{1002 + 3 * n:06d}", 614), FULL),
    "customerID": (texts(lambda n: f"{7000 + n}-{some(AZ, 5)}", 900), FULL),
    "sha256": (texts(lambda n: some(HEX, 64), 300), FULL),
    "nameOrig": (texts(lambda n: f"C{10**8 + 7 * n}", 2000), FULL),
    "e-mail": (texts(lambda n: f"{some('abcdef', 6)}{n}@example.com", 300), FULL),
    "account no": (texts(lambda n: f"{n:08d}", 300), FULL),
    "xy": (pd.Series([f"A{n}" for n in range(980)] + ["A1"] * 20), f"nearly {FULL}"),
}


@pytest.mark.parametrize("name", IDS)
def test_a_column_that_only_names_its_rows_is_left_out(name: str) -> None:
    cells, why = IDS[name]
    column = seen(name, cells.reset_index(drop=True))
    assert (column.kind, column.why) == ("row name", why)
    assert column.aside


STAY = {
    "Time": pd.Series(np.sort(RNG.integers(0, 172793, 5000)).astype(float)),
    "pickup_datetime": pd.Series(pd.date_range("2016-01-01", periods=5000, freq="37min")).map(str),
    "date": pd.Series(pd.date_range("2013-01-01", periods=1800).strftime("%Y-%m-%d")),
    "year": pd.Series(range(1958, 2024)),
    "founded": pd.Series(range(1958, 2024)),
    "population": pd.Series(RNG.lognormal(15.5, 2, 227).astype(int)),
    "salary": pd.Series(RNG.integers(30000, 180000, 60)),
    "Volume": pd.Series(RNG.lognormal(17, 0.5, 1258).astype(int)),
    "smiles": texts(
        lambda n: "".join(RNG.choice(["C", "c1ccccc1", "O", "(C)", "=O", "Cl", "C2"], n % 9 + 5)),
        900,
    ).drop_duplicates(),
    "url": texts(
        lambda n: f"{some('abcdef', n % 8 + 4)}.com/{'x/' * (n % 4)}{'' if n % 3 else f'?q={n}'}",
        3000,
    ),
    "sequence": texts(lambda n: some("acgt", 57), 106),
    "password": texts(lambda n: some("abcdef", n % 5 + 3) + str(n) + "ab" * (n % 2), 3000),
    "Name": texts(lambda n: f"{some('abcdef', 6)}, Mr. {some('abcdef', 5)}", 891),
    "product name": texts(lambda n: " ".join(RNG.choice(WORDS, 5)) + f" {n}", 900),
    "views": pd.Series(RNG.lognormal(13, 1.6, 4000).astype(int)),
    "price as text": texts(lambda n: f"${1000 + 97 * n:,}.{n % 100:02d}", 900),
    "loan amount": pd.Series(RNG.integers(20, 1400, 80) * 25),
    "epoch timestamp": pd.Series(np.sort(RNG.integers(1500000000, 1600000000, 3000))),
    "sensor reading": pd.Series(RNG.normal(0, 1, 2000)),
    "day": pd.Series(range(1, 731)),
    "coordinates": texts(lambda n: f"POINT ({-74 + n / 1000:.4f} {40 + n / 900:.4f})", 500),
    "country": texts(lambda n: some("abcdefghijklmnop", 7).title(), 190),
    "land area m2": pd.Series(RNG.integers(200, 200000, 400)),
    "firstname": texts(lambda n: some("abcdefghijklmnop", n % 6 + 5), 2000),
    "tweet": texts(lambda n: " ".join(RNG.choice(WORDS, 9)), 1500),
    # Tight enough to repeat by luck, as they do.
    "income": pd.Series(RNG.lognormal(10.8, 0.35, 5000).astype(int)),
    "bank balance": pd.Series(RNG.normal(40000, 20000, 5000).astype(int)),
    "loan": pd.Series(RNG.integers(1000, 200000, 5000)),
    "event": pd.Series(np.sort(RNG.integers(0, 90000, 4000))),
    "weight": texts(lambda n: f"{100 + n}.5kg", 400),
    "price in euros": texts(lambda n: f"{100 + n},50", 400),
    "domain": texts(lambda n: f"{some('abcdefghij', 9)}.com", 400),
    "pay": pd.Series([2_000 + 7 * n % 19_997 for n in (*range(1_985), *range(15))]),
}


@pytest.mark.parametrize("name", STAY)
def test_a_look_alike_of_an_id_stays_in(name: str) -> None:
    cells = STAY[name]
    assert cells.nunique() >= OWN * len(cells)
    assert seen(name, cells).why == ""


ROWS = 60


@pytest.mark.parametrize(
    "cells",
    [
        # A customer with two rows, some with two, too few rows to tell, and a number that only
        # some rows have.
        [f"C{n // 2:05d}" for n in range(200)],
        [f"C{n % 80:05d}" for n in range(100)],
        [f"C{n:05d}" for n in range(12)],
        [f"C{n:05d}" if n % 3 == 0 else None for n in range(200)],
    ],
)
def test_an_id_that_names_no_single_row_stays_in(cells: list[Any]) -> None:
    assert seen("customer_id", cells).why == ""


@pytest.mark.parametrize(
    ("cells", "kind", "aside", "why", "holds"),
    [
        ([None] * ROWS, "nothing", "it is empty on every row", True, "empty on every row"),
        (["  "] * ROWS, "nothing", "it is empty on every row", True, "empty on every row"),
        ([3] * ROWS, "one value", "it is the same on every row", True, "the same on every row"),
        # One value or nothing can still tell something.
        (["x", None] * 30, "labels", "it holds one value and empty cells", False, "x"),
        (["No", "Yes", "No"] * 20, "yes or no", "", False, "No or Yes"),
        ([True, False] * 30, "yes or no", "", False, None),
        ([2, 0, 1] * 20, "labels", "", False, "0, 1 or 2"),
        ([1, 2, 3, 4, 5, 6] * 10, "labels", "", False, "whole numbers, 1 to 6"),
        ([*"aaabbcdefg"] * 6, "labels", "", False, "7 labels, such as a and b"),
        ([n / 7 for n in range(ROWS)], "number", "", False, "numbers, 0 to 8.429"),
        ([1952 + n // 2 for n in range(ROWS)], "number", "", False, "whole numbers, 1952 to 1981"),
        ([f"{n % 9}GB" for n in range(ROWS)], "numbers as text", "", False, None),
        ([f"{n}.wav" for n in range(ROWS)], "files", "it holds names of files", True, None),
        # Pictures are what a photo run learns from.
        ([f"a/{n}.png" for n in range(ROWS)], "files", "it holds names of files", False, None),
        (
            [f"{n % 28 + 1} May 2024" for n in range(ROWS)],
            "dates",
            "it holds dates",
            False,
            "dates",
        ),
        (
            [f"one of {n} long texts" for n in range(ROWS)],
            "long text",
            "it holds long texts",
            False,
            None,
        ),
    ],
)
def test_what_a_column_holds_is_said_by_its_kind(
    cells: list[Any], kind: str, aside: str, why: bool, holds: str | None
) -> None:
    column = seen("it", cells)
    assert (column.kind, column.aside, column.why) == (kind, aside, aside if why else "")
    assert holds in (None, column.holds)


def test_columns_are_looked_at_in_the_order_of_the_file_and_change_nothing() -> None:
    frame = pd.DataFrame({"b": [1, 2] * 20, "a": ["x", " "] * 20, 3: range(40)})
    before = frame.copy()
    assert [column.name for column in look(frame)] == ["b", "a", "3"]
    pd.testing.assert_frame_equal(frame, before)


def test_no_reason_and_no_kind_holds_a_value_of_the_file() -> None:
    frame = pd.DataFrame(
        {"a": ["zorp"] * 40, "b": ["quib", None] * 20, "c": ["vint", "drusk"] * 20}
    )
    said = " ".join(f"{c.kind} {c.aside} {c.why}" for c in look(frame))
    assert not re.search("zorp|quib|vint|drusk", said)


@pytest.mark.parametrize(
    ("cells", "unit", "numbers"),
    [
        (["8GB", "16GB", "4 gb", "32GB"], "GB", [8, 16, 4, 32]),
        (["1.37kg", "2kg", ".5kg"], "kg", [1.37, 2, 0.5]),
        (["1,234", "999", "-12,345.5"], "", [1234, 999, -12345.5]),
        (["$1,200", "$ 80", "$7.5"], "$", [1200, 80, 7.5]),
        (["12 %", "3%", "1.5%"], "%", [12, 3, 1.5]),
        # A comma can stand before a fraction.
        (["1,37 kg", "2 kg", "0,125 kg"], "kg", [1.37, 2, 0.125]),
        (["1e3", "2E-1", "30"], "", [1000, 0.2, 30]),
        (["29.85", " ", None, "56.95", "42.3"], "", [29.85, None, None, 56.95, 42.3]),
        ([*["5GB", "6GB", "7GB"] * 40, "call us", "1TB"], "GB", [*[5, 6, 7] * 40, None, None]),
        # Two numbers with a unit, the unit of most, and one mark for what is missing.
        ([" 36 months", " 60 months"], "months", [36, 60]),
        (["8 gb", "16GB", "4GB", "32GB"], "GB", [8, 16, 4, 32]),
        (["1", "?", "7", "?", "10", "4", "2"], "", [1, None, 7, None, 10, 4, 2]),
    ],
)
def test_numbers_stored_as_text_are_read_with_their_unit(
    cells: list[Any], unit: str, numbers: list[Any]
) -> None:
    given = pd.Series(cells, index=range(5, 5 + len(cells)))
    read = as_number(given)
    assert read is not None
    pd.testing.assert_series_equal(
        read[0], pd.Series(numbers, given.index, dtype=float), check_names=False, check_dtype=False
    )
    assert read[1] == unit


_POINTS, _COMMAS = "a point between thousands", "a comma before the fraction"


@pytest.mark.parametrize(
    ("cells", "written", "numbers"),
    [
        (["1.628 \u20ac", "290 \u20ac", "2.506 \u20ac"], _POINTS, [1628, 290, 2506]),
        # A weight, not money.
        (["1.250 kg", "2 kg", "3.125 kg"], "", [1.25, 2, 3.125]),
        (["0.250 m", "300 m", "1.125 m"], "", [0.25, 300, 1.125]),
        (["3,62", "4,1", "3,625"], "a comma before the fraction", [3.62, 4.1, 3.625]),
        # One slip of the hand among prices, few of which are over a thousand.
        ([*["$4,260", "$950"] * 20, "$1,2500"], "", [*[4260, 950] * 20, None]),
        ([*["$950"] * 420, *["$1,260"] * 11, "$1,2500"], "", [*[950] * 420, *[1260] * 11, None]),
        ([*["$950", "$870"] * 210, "$1,2500"], "", [*[950, 870] * 210, None]),
        # A frequency and a dose stand beside whole ones of their own size.
        (["145.500 MHz", "146.520 MHz", "146 MHz"], "", [145.5, 146.52, 146]),
        (["180.156 mg", "342.297 mg", "200 mg"], "", [180.156, 342.297, 200]),
        # Rents and houses, and an amount in the millions.
        (["125.000 \u20ac", "310.000 \u20ac", "950 \u20ac"], _POINTS, [125_000, 310_000, 950]),
        (["1.628 EUR", "1.234.567 EUR", "2.506 EUR"], _POINTS, [1628, 1_234_567, 2506]),
        # A half hour that few worked.
        ([*["8", "6"] * 300, *["7,5"] * 5], _COMMAS, [*[8, 6] * 300, *[7.5] * 5]),
        # A litre of petrol.
        (["1.659 \u20ac", "1.719 \u20ac", "1.689 \u20ac"], "", [1.659, 1.719, 1.689]),
    ],
    ids=[
        *("money", "weight", "below one", "fraction", "a slip", "a slip among few", "a slip alone"),
        *("frequency", "dose", "houses", "millions", "half hours", "petrol"),
    ],
)
def test_how_the_numbers_are_written_is_read_off_most_of_them(
    cells: list[str], written: str, numbers: list[Any]
) -> None:
    read = as_number(pd.Series(cells))
    assert read is not None
    assert read[2] == written
    assert [None if pd.isna(x) else x for x in read[0]] == numbers


@pytest.mark.parametrize(
    "cells",
    [
        [1.5, 2, 3],
        [True, False, True],
        ["a", "b", "c"],
        ["4GB", "5kg", "6m", "7GB"],
        ["2024-05-01", "2024-05-02", "2024-05-03"],
        ["2 of 10", "3 of 10", "4 of 10"],
        [None, " ", None],
        pd.Series(pd.date_range("2024-01-01", periods=3)),
        ["0", "1", " "],
        ["ok", "ok", "ok", "404", "500", "502"],
        ["?", "-", *map(str, range(20))],
    ],
    ids=[
        *("numbers", "flags", "words", "many units", "dates", "two numbers", "nothing", "times"),
        *("two marks", "mostly a word", "many marks"),
    ],
)
def test_a_column_of_anything_else_is_not_read_as_numbers(cells: Any) -> None:
    assert as_number(pd.Series(cells)) is None


def test_the_columns_with_numbers_stored_as_text_are_told_with_their_odd_cells() -> None:
    frame = pd.DataFrame(
        {
            "weight": [f"{n / 7:.2f}kg" for n in range(300)],
            "charges": [" " if n < 11 else None if n < 14 else f"{n * 1.5}" for n in range(300)],
            "price": ["call us" if n in (3, 9) else f"${n % 90}" for n in range(300)],
            "phone no": [f"{n:08d}" for n in range(300)],
            "day": [f"2024-{n % 12 + 1:02d}-{n % 28 + 1:02d}" for n in range(300)],
            "rooms": range(300),
            "town": ["Oslo", "Bergen", "Moss"] * 100,
            "ram": ["4GB", "8GB", "16GB"] * 100,
            "term": [" 36 months", " 60 months"] * 150,
            "nuclei": ["?" if n % 20 == 0 else str(n % 10) for n in range(300)],
            "width": [f"{n % 70},{n % 9} cm" for n in range(300)],
            "photo": [f"{n}.jpg" for n in range(300)],
        }
    )
    before = frame.copy()
    assert text_numbers(frame) == (
        TextNumbers("weight", "kg", 0, 0),
        # An empty cell is no trouble for float(), and one of spaces is.
        TextNumbers("charges", "", 11, 0),
        TextNumbers("price", "$", 0, 2),
        TextNumbers("ram", "GB", 0, 0),
        TextNumbers("term", "months", 0, 0),
        TextNumbers("nuclei", "", 0, 15),
        TextNumbers("width", "cm", 0, 0, "a comma before the fraction"),
    )
    pd.testing.assert_frame_equal(frame, before)


def test_the_churn_file_has_one_column_of_numbers_stored_as_text() -> None:
    frame = read_table(EXAMPLES / "churn_tabular/data.csv")
    assert text_numbers(frame) == (TextNumbers("TotalCharges", "", 11, 0),)
    assert text_numbers(read_table(EXAMPLES / "churn_tabular/data.clean.csv")) == ()


# ─── Which one is predicted ──────────────────────────────────────────────────


@functools.cache
def example(name: str) -> tuple[Column, ...]:
    return look(read_table(EXAMPLES / name))


CHURN, TWEETS = "churn_tabular/data.csv", "hate_speech_davidson/labeled_data.csv"
LEAVING = "which customers are about to leave us"


@pytest.mark.parametrize(
    ("file", "line", "target", "sure", "drop"),
    [
        (CHURN, "", "Churn", False, ("customerID",)),
        (CHURN, LEAVING, "Churn", False, ("customerID",)),
        (CHURN, "predict churn", "Churn", True, ("customerID",)),
        (CHURN, "predict customer id", "customerID", True, ()),
        (TWEETS, "", "class", True, ("Unnamed: 0",)),
        ("hate_speech_davidson/data.csv", "", "label", True, ()),
    ],
)
def test_the_column_of_the_projects_own_files(
    file: str, line: str, target: str, sure: bool, drop: tuple[str, ...]
) -> None:
    choice = choose(example(file), line)
    assert (choice.target, choice.sure, choice.drop) == (target, sure, drop)
    assert choice.by == ("line" if line.startswith("predict") else "rules")
    assert choice.target not in choice.others


LEAVERS = ("customerID", "tenure", "Contract", "MonthlyCharges", "TotalCharges", "Churn")
HOUSES = ("households", "Product", "rooms", "price", "medianHouseValue")
TIPS = ("total_bill", "tip", "table", "size")
STAYS = ("time", "time_in_hospital", "age")


@pytest.mark.parametrize(
    ("line", "names", "target"),
    [
        ("predict churn", LEAVERS, "Churn"),
        ("Churn", LEAVERS, "Churn"),
        ("I want to predict the monthly charges", LEAVERS, "MonthlyCharges"),
        ("predict totalcharges by contract", LEAVERS, "TotalCharges"),
        ("predict if a customer will churn", LEAVERS, "Churn"),
        ("use tenure to estimate churn", LEAVERS, "Churn"),
        ("predict the type of contract", LEAVERS, "Contract"),
        ("guess the tip from the bill", TIPS, "tip"),
        ("predict how much a table will tip", TIPS, "tip"),
        ("predict what the price will be", HOUSES, "price"),
        ("predict prices", HOUSES, "price"),
        ("predict the number of rooms", HOUSES, "rooms"),
        ("predict the number of rooms", (*HOUSES, "number_of_rooms"), "number_of_rooms"),
        ("predict time in hospital", STAYS, "time_in_hospital"),
        ("predict G3", ("G1", "G2", "G3", "sex"), "G3"),
        ("predict Class", ("Class", "class", "x"), "Class"),
        # What a person asks for goes before a name that sounds like the answer.
        ("predict price", ("class", "price", "rooms"), "price"),
        ("predict price estimate", ("price", "price_estimate", "rooms"), "price_estimate"),
        ("find out who leaves and predict churn", LEAVERS, "Churn"),
        # A goal that is taken back is none, and neither is one of before.
        ("don't predict churn, predict tenure", LEAVERS, "tenure"),
        ("don\u2019t predict churn, predict tenure", LEAVERS, "tenure"),
        ("dont predict churn, predict tenure", LEAVERS, "tenure"),
        ("we used to predict churn, now predict tenure", LEAVERS, "tenure"),
        ("stop predicting churn and predict tenure", LEAVERS, "tenure"),
        ("instead of predicting churn, predict tenure", LEAVERS, "tenure"),
        ("predict churn, do not predict tenure", LEAVERS, "Churn"),
        ("predict churn but not tenure", LEAVERS, "Churn"),
        # What stands beside the target is no other target.
        ("predict churn, ignore contract", LEAVERS, "Churn"),
        ("predict churn without contract", LEAVERS, "Churn"),
        ("predict churn but leave out contract", LEAVERS, "Churn"),
        ("predict churn - ignore contract", LEAVERS, "Churn"),
    ],
)
def test_a_line_that_asks_for_a_column_by_its_whole_name_settles_it(
    line: str, names: tuple[str, ...], target: str
) -> None:
    choice = choose(cols(*names), line)
    assert (choice.target, choice.sure, choice.by) == (target, True, "line")


@pytest.mark.parametrize(
    ("line", "names"),
    [
        ("find customers who are about to cancel their contract", LEAVERS),
        ("predict contract cancellations", LEAVERS),
        ("predict whether the contract is cancelled", LEAVERS),
        ("predict which customers will stop paying their monthly charges", LEAVERS),
        ("predict how tenure is linked to churn", LEAVERS),
        ("predict customer churn", LEAVERS),
        ("which customers will churn", LEAVERS),
        ("predict house prices", HOUSES),
        ("estimate product prices", HOUSES),
        ("classify the product by price", HOUSES),
        ("predict price and rooms", HOUSES),
        ("predict customers who leave", ("customers", "tenure", "left")),
        ("predict customers at risk", ("customers", "tenure", "left")),
        ("detect fraud", ("amount", "is_fraud", "hour")),
        ("", LEAVERS),
        ("do not predict churn", LEAVERS),
        ("I don't want you to predict churn", LEAVERS),
        ("we never predict churn", LEAVERS),
        ("don't predict churn predict tenure", LEAVERS),
        ("predict churn and estimate tenure", LEAVERS),
        ("do not predict class", ("class", "age", "hour")),
        ("predict year on year price growth", ("year", "price", "rooms")),
    ],
)
def test_a_line_that_only_names_a_feature_settles_nothing(
    line: str, names: tuple[str, ...]
) -> None:
    choice = choose(cols(*names), line)
    assert (choice.sure, choice.by) == (False, "rules")
    assert choice.target


def test_a_house_is_no_household() -> None:
    choice = choose(cols("medianHouseValue", "households", "age"), "predict house prices")
    assert choice.target == "age"
    assert "guess" in choice.why


def test_what_is_sorted_is_not_what_is_asked_for() -> None:
    columns = cols("review", "stars", "sentiment", "hour", texts=("review",))
    assert choose(columns, "classify the review").sure is False
    choice = choose(columns, "Predict the sentiment of the review")
    assert (choice.target, choice.by) == ("sentiment", "line")


@pytest.mark.parametrize("name", ["target", "Label", "labels", "class", "Y", "outcome"])
def test_a_column_with_the_name_of_an_answer_is_the_answer(name: str) -> None:
    choice = choose(cols(name, "age", "hour"))
    assert (choice.target, choice.sure, choice.by) == (name, True, "rules")
    # A line that asks for another one leaves a doubt.
    assert choose(cols(name, "hours_open", "age"), "predict the open hours of a shop").sure is False
    assert choose(cols(name, "class", "target", "age")).sure is False


@pytest.mark.parametrize(
    ("line", "sure"),
    [
        ("which passengers survived", False),
        ("I want to know who survived", False),
        ("classify the passengers", True),
        ("say the class of each passenger", True),
    ],
)
def test_a_line_that_names_another_column_leaves_a_doubt_about_class(line: str, sure: bool) -> None:
    choice = choose(cols("survived", "pclass", "sex", "class", "alive"), line)
    assert (choice.target, choice.sure, choice.by) == ("class", sure, "rules")


def test_the_only_column_left_is_no_yes_to_a_goal_that_is_taken_back() -> None:
    columns = cols("tweet", "verdict", texts=("tweet",))
    assert choose(columns, "do not predict the verdict").sure is False


def test_a_name_that_sounds_like_an_answer_is_a_guess() -> None:
    choice = choose(cols("Diagnosis", "age", "hour"))
    assert (choice.target, choice.sure) == ("Diagnosis", False)


def test_a_column_the_line_wants_out_is_not_guessed() -> None:
    wishes = ("leave out gender", "ignore gender, contract and tenure", "dont use gender")
    for line in (f"{wish}, {LEAVING}" for wish in wishes):
        choice = choose(example(CHURN), line)
        assert (choice.target, choice.sure) == ("Churn", False)
        assert choice.others.index("gender") > 12


def test_y_beside_x_is_a_place() -> None:
    assert choose(cols("X", "Y", "month", "area")).target == "area"


def test_the_only_column_that_could_be_it_is_it() -> None:
    choice = choose(cols("tweet", "verdict", texts=("tweet",)))
    assert (choice.target, choice.sure, choice.others) == ("verdict", True, ())
    assert choose(cols("tweet", "verdict", "hour", texts=("tweet",))).sure is False


def test_an_answer_can_be_a_long_text() -> None:
    written = [f"a text of a few words {n}" for n in range(ROWS)]
    named = look(pd.DataFrame({"article": written, "target": written}))
    assert [column.aside for column in named] == ["it holds long texts", ""]
    assert choose(named).target == "target"
    columns = cols("article", "summary", texts=("article", "summary"))
    assert (choose(columns).target, choose(columns).sure) == ("summary", False)
    assert choose(columns, "predict the summary").sure is True


def test_the_code_of_a_thing_comes_after_the_thing() -> None:
    choice = choose(cols("petal_width", "species", "species_id"))
    assert (choice.target, choice.others[-1]) == ("species", "species_id")


def test_no_column_could_be_the_answer() -> None:
    choice = choose(look(pd.DataFrame({"id": range(ROWS), "land": ["x"] * ROWS})))
    assert (choice.target, choice.sure, choice.drop) == ("", False, ("land",))


@pytest.mark.parametrize(
    ("frame", "drop"),
    [
        ({"id": range(ROWS), "age": [1, 2, 3] * 20, "y": [0, 1] * 30}, ("id",)),
        # Nothing else is left to learn from.
        ({"id": range(ROWS), "y": [0, 1] * 30}, ()),
        (
            {"clip": [f"{n}.wav" for n in range(ROWS)], "land": ["x"] * ROWS, "y": [0, 1] * 30},
            ("land",),
        ),
        ({"land": ["x"] * ROWS, "y": [0, 1] * 30}, ()),
    ],
)
def test_the_last_column_to_learn_from_is_never_left_out(
    frame: dict[str, Any], drop: tuple[str, ...]
) -> None:
    assert choose(look(pd.DataFrame(frame))).drop == drop


def test_another_column_to_predict_changes_what_is_left_out() -> None:
    choice = choose(example(CHURN), LEAVING)
    model = settled(choice, "tenure", "it says how long they stay", "model")
    assert (model.target, model.why, model.by) == ("tenure", "it says how long they stay", "model")
    assert (model.others[0], model.drop) == ("Churn", ("customerID",))
    assert "tenure" not in model.others
    assert settled(choice, "customerID", "", "command").drop == ()
    assert settled(settled(choice, "customerID", "", "command"), "Churn", "", "you") == settled(
        choice, "Churn", "", "you"
    )


def photos(*drop: str) -> Choice:
    """A list of photos with two more columns beside the label."""
    frame = pd.DataFrame(
        {
            "image": [f"{n}.png" for n in range(ROWS)],
            "camera": ["a", "b"] * 30,
            "photo_id": range(ROWS),
            "label": ["x", "y", "z"] * 20,
        }
    )
    assert choose(look(frame)).drop == ("photo_id",)
    columns = beside_photos(look(frame), "image")
    assert proposed(columns, "label") == ("camera", "photo_id")
    return Choice(columns, "label", drop=drop, sure=True, by="command")


def test_beside_photos_every_other_column_can_go() -> None:
    assert dict(lines(photos("camera", "photo_id"), asks=True))["columns"] == [
        "image is used. Left out: camera and photo_id, because a photo run learns from the photos "
        "alone.",
        "To use camera and look at no photo, type: keep camera",
    ]


def test_a_list_of_photos_that_runs_as_a_table_says_that_no_photo_is_looked_at() -> None:
    kept = read("keep camera", photos("camera", "photo_id"))
    assert kept == Correction("label", ("photo_id",))
    told = "The photos are not looked at, only the names of their files."
    screen = dict(lines(photos(*kept.drop), asks=True))["columns"]
    assert screen[1:] == [
        f"{told} For a photo run, type: leave out camera",
        "Wrong? Type: keep photo_id",
    ]
    both = dict(lines(photos(), asks=True))["columns"]
    assert both[1:] == [f"{told} For a photo run, type: leave out camera, photo_id"]
    assert dict(lines(photos(), asks=False))["columns"][1:] == [told]
    back = read("leave out camera, photo_id", photos())
    assert back == Correction("label", ("camera", "photo_id"))


# ─── The two lines of the screen ─────────────────────────────────────────────


def test_the_two_lines_say_what_and_why_and_what_to_type() -> None:
    assert lines(choose(example(TWEETS)), asks=True) == [
        (
            "predicts",
            [
                "class (0, 1 or 2), because a column with that name is usually the answer.",
                "Another one? Type: predict neither",
            ],
        ),
        (
            "columns",
            [
                "5 of the other 6 are used. Left out: Unnamed: 0, because it only numbers the rows.",
                "Wrong? Type: keep Unnamed: 0",
            ],
        ),
    ]


def test_a_column_that_is_left_out_is_not_offered_to_predict() -> None:
    choice = Choice(tuple(cols("day", "tip", "size")), "size", "", ("day", "tip"), ("day",))
    assert "Another one? Type: predict tip" in str(lines(choice, asks=True))


def test_a_column_that_cannot_be_predicted_is_not_offered() -> None:
    choice = leaving()
    assert choice.others[0] == "TotalCharges"
    assert "Another one? Type: predict MonthlyCharges" in str(lines(choice, asks=True))
    assert choice.another() == "MonthlyCharges"

    def cannot(name: str) -> str:
        return "" if name in ("TotalCharges", "Contract") else "it cannot be split"

    assert "Another one? Type: predict Contract" in str(lines(choice, asks=True, cannot=cannot))
    assert "Another one?" not in str(lines(choice, asks=True, cannot=lambda _: "no"))
    # The split takes no answer with empty cells, and no text that is another one on most rows.
    gaps = look(pd.DataFrame({"tip": [1.5, None, 2.5] * 20, "y": [1, 2] * 30}))
    assert Choice(gaps, "y", others=("tip",)).another() == ""
    texts_of_numbers = look(
        pd.DataFrame({"size": [f"{n}GB" for n in range(ROWS)], "y": [1, 2] * 30})
    )
    assert Choice(texts_of_numbers, "y", others=("size",)).another() == ""
    # However many of them stand in front of one that can be.
    holes = {f"q{n}": [1.5, None, 2.5] * 20 for n in range(TRIED)}
    many = look(pd.DataFrame({**holes, "tip": [1, 2, 3] * 20, "y": [1, 2] * 30}))
    assert Choice(many, "y", others=(*holes, "tip")).another() == "tip"


def test_where_nobody_is_asked_nothing_is_offered() -> None:
    # To find out what can be predicted takes a look at the whole file.
    told = lines(choose(example(CHURN)), asks=False, cannot=lambda _: pytest.fail("asked"))
    assert "Type" not in str(told)
    assert [head for head, _ in told] == ["predicts", "columns"]


@pytest.mark.parametrize(
    ("by", "said"),
    [
        ("model", "Churn (No or Yes), because it says who left."),
        ("run", "Churn (No or Yes), because it says who left."),
        ("command", "Churn (No or Yes), as you said."),
        ("you", "Churn (No or Yes), as you said."),
    ],
)
def test_the_line_goes_by_who_named_the_column(by: str, said: str) -> None:
    choice = settled(choose(example(CHURN)), "Churn", "it says\nwho left. ", by)
    assert lines(choice, asks=False)[0] == ("predicts", [said])


def test_columns_with_one_reason_stand_together_and_yours_apart() -> None:
    frame = pd.DataFrame({f"empty{n}": [None] * ROWS for n in range(6)})
    frame = frame.assign(id=range(ROWS), age=[1, 2, 3] * 20, sex=["m", "f"] * 30, y=[0, 1] * 30)
    choice = choose(look(frame))
    assert dict(lines(choice, asks=False))["columns"] == [
        "2 of the other 9 are used. Left out: empty0, empty1, empty2 and 3 more, because each is "
        "empty on every row; id, because it only numbers the rows."
    ]
    yours = Choice(choice.columns, "y", "", (), ("id", "sex"), True, "you")
    said = "id, because it only numbers the rows; sex, {}."
    assert said.format("as you said") in str(lines(yours, asks=False))
    last = replace(yours, last=("id", "sex"))
    assert said.format("as your last run did") in str(lines(last, asks=False))
    more = replace(yours, drop=("id", "sex", "age"), last=("sex",))
    assert "age, as you said; sex, as your last run did." in str(lines(more, asks=False))


def test_a_prompt_run_says_what_goes_to_the_model() -> None:
    choice = choose(cols("tweet", "verdict", texts=("tweet",)))
    assert dict(lines(choice, asks=True, sent=True))["columns"] == [
        "tweet goes to the model with every record."
    ]
    more = choose(cols("a", "b", "label"))
    said = dict(lines(more, asks=True, sent=True))["columns"]
    assert said == ["a and b go to the model with every record."]


@pytest.mark.parametrize(
    ("task", "labels_as", "holds", "offer"),
    [
        ("classification", None, "whole numbers, 1 to 6, taken as labels", "as numbers"),
        ("regression", None, "whole numbers, 1 to 6, taken as numbers", "as labels"),
        ("", "numbers", "whole numbers, 1 to 6, taken as numbers", "as labels"),
        # Not said before it is known, for a typed score decides it too.
        ("", None, "whole numbers, 1 to 6", "as numbers"),
    ],
)
def test_a_rating_says_how_it_is_read(
    task: str, labels_as: str | None, holds: str, offer: str
) -> None:
    columns = look(pd.DataFrame({"tip": np.arange(ROWS) / 7, "size": [1, 2, 3, 4, 5, 6] * 10}))
    choice = Choice(columns, "size", "", ("tip",), (), True, "you", labels_as)
    predicts = dict(lines(choice, asks=True, task=task))["predicts"]
    assert predicts[0] == f"size ({holds}), as you said."
    assert predicts[-1] == f"To predict it {offer}, type: {offer}"


# ─── What a person types ─────────────────────────────────────────────────────


def leaving() -> Choice:
    return choose(example(CHURN), LEAVING)


def sizes(labels_as: str | None = None) -> Choice:
    """The size of a party, 1 to 6, with the day left out."""
    frame = {
        "total_bill": np.arange(ROWS) / 7,
        "tip": np.arange(ROWS) / 9,
        "smoker": ["No", "Yes"] * 30,
        "day": ["Sat", "Sun", "Fri"] * 20,
        "land": ["x"] * ROWS,
        "size": [1, 2, 3, 4, 5, 6] * 10,
    }
    others = ("tip", "total_bill", "smoker", "day")
    return Choice(look(pd.DataFrame(frame)), "size", "", others, ("day",), True, "you", labels_as)


ID = ("customerID",)


@pytest.mark.parametrize(
    ("said", "target", "drop"),
    [
        ("predict tenure", "tenure", ID),
        ("Predict the Monthly Charges.", "MonthlyCharges", ID),
        ("no, tenure", "tenure", ID),
        ("no, it\u2019s tenure", "tenure", ID),
        ("the target is tenure", "tenure", ID),
        ("it should be tenure", "tenure", ID),
        ("tenure instead", "tenure", ID),
        ("use tenure instead", "tenure", ID),
        ("predict tenure, not churn", "tenure", ID),
        ("predict tenure instead of churn", "tenure", ID),
        ("can you predict tenure?", "tenure", ID),
        ("--target tenure", "tenure", ID),
        ("predict customerID", "customerID", ()),
        ("leave out gender", "Churn", (*ID, "gender")),
        ("leave gender out", "Churn", (*ID, "gender")),
        ("drop the gender column", "Churn", (*ID, "gender")),
        ("ignore gender please", "Churn", (*ID, "gender")),
        ("yes, but leave out gender", "Churn", (*ID, "gender")),
        ("leave out gender because it is not allowed", "Churn", (*ID, "gender")),
        ("drop gender, we may not use it", "Churn", (*ID, "gender")),
        (
            "leave out gender, partner and Dependents",
            "Churn",
            (*ID, "gender", "Partner", "Dependents"),
        ),
        ("--drop gender --drop Partner", "Churn", (*ID, "gender", "Partner")),
        ("keep customerID", "Churn", ()),
        ("bring customer id back", "Churn", ()),
        ("don't leave out customerID", "Churn", ()),
        ("keep all columns", "Churn", ()),
        ("predict tenure and leave out gender", "tenure", (*ID, "gender")),
        ("leave out gender and keep customerID", "Churn", ("gender",)),
        ("leave out gender, don't drop customerID", "Churn", ("gender",)),
        # The reason of the first wish does not swallow the second.
        ("leave out gender because it is private, predict tenure", "tenure", (*ID, "gender")),
        ("leave out gender because it is private, keep it simple", "Churn", (*ID, "gender")),
        ("change target to tenure", "tenure", ID),
        ("change the target to tenure", "tenure", ID),
        ("set target to tenure", "tenure", ID),
        ("set target = tenure", "tenure", ID),
        ("switch to tenure", "tenure", ID),
        ("I meant tenure", "tenure", ID),
        ("no, I meant tenure", "tenure", ID),
        ("use tenure as the target", "tenure", ID),
        ("make tenure the target", "tenure", ID),
        ("tenure is the target", "tenure", ID),
        ("tenure should be the target column", "tenure", ID),
        ("tenure is the column to predict", "tenure", ID),
        ("leave out gender and change the target to tenure", "tenure", (*ID, "gender")),
    ],
)
def test_a_correction_in_plain_words(said: str, target: str, drop: tuple[str, ...]) -> None:
    assert read(said, leaving()) == Correction(target, drop)


@pytest.mark.parametrize(
    ("said", "asked"),
    [
        ("as numbers", Correction("size", ("day",), "numbers")),
        ("as a number", Correction("size", ("day",), "numbers")),
        ("as labels", Correction("size", ("day",), "classes")),
        ("it's a number, not a label", Correction("size", ("day",), "numbers")),
        ("read size as numbers", Correction("size", ("day",), "numbers")),
        ("--labels-as numbers", Correction("size", ("day",), "numbers")),
        ("predict tip as numbers", Correction("tip", ("day",), "numbers")),
        ("predict smoker as labels", Correction("smoker", ("day",))),
        ("leave out tip and as numbers", Correction("size", ("day", "tip"), "numbers")),
        ("predict the bill", Correction("total_bill", ("day",))),
    ],
)
def test_whole_numbers_are_read_as_you_say(said: str, asked: Correction) -> None:
    assert read(said, sizes()) == asked


def test_how_numbers_are_read_stays_with_the_target_only() -> None:
    typed = sizes("numbers")
    assert read("leave out tip", typed) == Correction("size", ("day", "tip"), "numbers")
    assert read("keep day", typed) == Correction("size", (), "numbers")
    assert read("predict smoker", typed) == Correction("smoker", ("day",))
    assert read("as labels", typed) == Correction("size", ("day",), "classes")
    assert read("as numbers", typed) == "size is predicted as numbers already."


def test_a_reading_that_the_run_has_already_starts_nothing_over() -> None:
    """The run reads its rows one way before anybody said how."""
    already = "size is predicted as {} already.".format
    assert read("as numbers", sizes(), task="regression") == already("numbers")
    assert read("as labels", sizes(), task="classification") == already("labels")
    other = read("as labels", sizes(), task="regression")
    assert other == Correction("size", ("day",), "classes")
    # What else the line says is done, and the evals can stay.
    more = read("leave out tip and as numbers", sizes(), task="regression")
    assert more == Correction("size", ("day", "tip"))
    typed = read("leave out tip", sizes("numbers"), task="regression")
    assert typed == Correction("size", ("day", "tip"), "numbers")
    # It is said of the column that the run predicts, not of another one.
    asked = read("predict tip as numbers", sizes(), task="regression")
    assert asked == Correction("tip", ("day",), "numbers")


@pytest.mark.parametrize(
    ("said", "back"),
    [
        ("predict Churn", "Churn is what it predicts already."),
        ("predict charges", "Which one? Type: predict MonthlyCharges   or: predict TotalCharges"),
        (
            "leave out charges",
            "Which one? Type: leave out MonthlyCharges   or: leave out TotalCharges",
        ),
        ("predict tenur", "There is no column 'tenur'. Type: predict tenure"),
        ("drop gendr", "There is no column 'gendr'. Type: leave out gender"),
        ("keep custmerID", "There is no column 'custmerID'. Type: keep customerID"),
        # Words that may mean some of the rows change no column by themselves.
        ("ignore the seniors", "There is no column 'the seniors'. Type: leave out SeniorCitizen"),
        ("no, the seniors", "There is no column 'the seniors'. Type: predict SeniorCitizen"),
        ("change target to gendr", "There is no column 'gendr'. Type: predict gender"),
        (
            "use charges as the target",
            "Which one? Type: predict MonthlyCharges   or: predict TotalCharges",
        ),
        (
            "leave out Churn",
            "Churn is what it predicts. For another one, type: predict MonthlyCharges",
        ),
        ("leave out customerID", "customerID is left out already."),
        ("keep tenure", "tenure is used already."),
        ("as numbers", "Churn does not hold plain numbers, so it is predicted as labels."),
        (
            "predict gender as numbers",
            "gender does not hold plain numbers, so it is predicted as labels.",
        ),
        (
            "read tenure as labels",
            "Only Churn, which the run predicts, is read as numbers or as labels.",
        ),
    ],
)
def test_a_line_that_cannot_be_done_says_what_to_type(said: str, back: str) -> None:
    assert read(said, leaving()) == back


def test_a_column_that_does_not_exist_gets_the_names_of_some() -> None:
    back = read("predict the weather", leaving())
    assert isinstance(back, str)
    assert back.startswith("There is no column 'the weather'. The columns: customerID, gender, ")
    assert back.endswith(" and 9 more")


def test_a_word_that_only_points_names_no_column() -> None:
    choice = Choice(tuple(cols("UCS_1", "UCS_2", "last_login", "age")), "age")
    assert read("leave out UCS 2", choice) == Correction("age", ("UCS_2",))
    for said in ("predict 2", "leave out the last"):
        assert "The columns: UCS_1, UCS_2, last_login and age" in str(read(said, choice))


def test_leaving_out_the_target_offers_only_what_can_be_predicted() -> None:
    assert read("leave out Churn", replace(leaving(), others=())) == "Churn is what it predicts."


@pytest.mark.parametrize(
    ("said", "target", "drop"),
    [
        ("don't predict churn, predict tenure", "tenure", ID),
        ("dont predict churn, predict tenure", "tenure", ID),
        ("predict tenure, do not predict churn", "tenure", ID),
        ("instead of predicting churn, predict tenure and leave out gender", "tenure", None),
    ],
)
def test_a_target_that_is_taken_back_is_no_wish_of_its_own(
    said: str, target: str, drop: tuple[str, ...] | None
) -> None:
    asked = Correction(target, drop or (*ID, "gender"))
    assert read(said, leaving()) == pick(said, leaving()) == asked


def test_only_a_column_is_taken_back() -> None:
    back = read("don't predict too many leavers, predict tenure", leaving())
    assert back == "Type them one at a time: predict tenure   then: don't predict too many leavers"
    # With no other one to predict that is not passed over.
    back = read("leave out gender, don't predict churn", leaving())
    assert back == "Type them one at a time: leave out gender   then: don't predict churn"


@pytest.mark.parametrize(
    ("said", "why"),
    [
        ("leave out gender, we must not miss a leaver", "we must not miss a leaver"),
        ("leave out gender because it is not allowed", "because it is not allowed"),
        ("drop gender, it is private, and predict tenure", "it is private"),
        ("no, the target is tenure, I want to plan", "I want to plan"),
        # The name of the column it is not is no reason, and neither is the wish itself.
        *(("predict tenure, not churn", ""), ("predict tenure instead of churn", "")),
        *(("no, it's tenure", ""), ("leave out gender and Partner", ""), ("undo", "")),
        ("leave out paid, so far", ""),
    ],
)
def test_words_that_pass_for_a_reason_are_said_back(said: str, why: str) -> None:
    assert reason(said, [*leaving().names, "paid, so far"]) == why


def test_a_column_to_predict_can_be_all_that_was_left_to_learn_from() -> None:
    frame = pd.DataFrame({"code": [f"C{n:05d}" for n in range(ROWS)], "age": [1, 2, 3] * 20})
    choice = settled(choose(look(frame)), "code", "", "command")
    assert read("predict age", choice) == Correction("age", ())


def test_an_id_that_was_predicted_is_left_out_again() -> None:
    choice = settled(leaving(), "customerID", "", "command")
    assert read("predict churn", choice) == Correction("Churn", ID)


def test_what_can_never_be_done_is_refused_before_anything_starts_over() -> None:
    assert read("predict land", sizes()) == "I cannot predict land: it is the same on every row."
    everything = "leave out total_bill, tip, smoker and land"
    assert read(everything, sizes()) == "Then no column is left to learn from."
    nothing = Choice(sizes().columns, "size")
    assert read("keep all columns", nothing) == "Every column is used already."


# Lines about how a try is judged, which another reader takes.
OF_THE_EVALS = [
    *("yes", "no", "", "help", "undo", "start over", "main is accuracy", "use f1", "--metric f1"),
    *("score by recall", "f1 instead", "main is recall of Yes, then drop the bar on Churn = Yes"),
    *("Contract = Month-to-month must not get worse", "group 2 must not get worse"),
    *("tenure over 10 must not get worse", "SeniorCitizen = 1 must not get worse"),
    *("watch Contract", "watch Churn = Yes where Contract is Month-to-month", "only watch group 2"),
    *("find at least 80% of Churn = Yes", "Churn = Yes means the customer left"),
    *(
        "drop group 1",
        "drop all groups",
        "drop the bar on Churn = Yes",
        "drop all bars",
        "no groups",
    ),
    *("drop SeniorCitizen = 1", "keep group 1", "keep the bar on Churn = Yes", "leave out group 2"),
    *("drop the tenure one and hold the security one", "drop the tenure one"),
    *("ignore the last one", "drop number 5", "drop the rest", "keep Contract = Month-to-month"),
    *("I use it to predict churn so we can call them", "we use it to decide who gets a call"),
    *("the other mistake is worse", "no, the other mistake is worse", "both are as bad"),
    *("no, missing a leaver is worse", "it is worse to miss a leaver", "that is wrong"),
    *("predict fewer false alarms", "predict at least 80% of the leavers", "predict tenure?"),
    *("what is tenure?", "why do you leave out customerID?", "should it predict tenure?"),
    *(
        "I use it to predict tenure so we can call them",
        "I use it to call them, predict who leaves",
    ),
    *("watch the ones without Partner", "Yes is the target", "I meant the tenure one"),
    *("switch to accuracy", "change it to recall of Yes", "set the target to 80%"),
]


@pytest.mark.parametrize("said", OF_THE_EVALS)
def test_a_line_about_the_evals_is_left_to_their_reader(said: str) -> None:
    assert read(said, leaving()) is None
    assert read(said, sizes()) is None


def test_no_sentence_that_people_typed_about_the_evals_is_taken() -> None:
    typed = [case["typed"] for case in CASES["sentences"]]
    assert len(typed) > 80
    others = cols("sex", "age", "occupation", "hba1c", "price", "battery", "target")
    of_a_line = (leaving(), sizes(), choose(others))
    assert [said for said in typed for choice in of_a_line if read(said, choice) is not None] == []


@pytest.mark.parametrize(
    ("said", "mine", "rest"),
    [
        ("the other mistake is worse, leave out gender", "leave out gender", ""),
        ("I use it to call them and leave out gender", "leave out gender", ""),
        ("drop group 1 and leave out gender", "leave out gender", ""),
        ("both are as bad. Keep customerID.", "Keep customerID", ""),
        ("main is f1, and can you leave out gender?", "leave out gender", "main is f1"),
        ("--metric f1 --drop gender", "--drop gender", "--metric f1"),
        ("Contract = One year must not get worse, predict tenure", "predict tenure", ""),
        # The other way round, where the second one could pass for a name or a reason.
        ("leave out gender and the other mistake is worse", "leave out gender", ""),
        ("leave out gender, main is f1", "leave out gender", ""),
        ("leave out gender, we use it to call them", "leave out gender", ""),
        ("leave out gender, it is worse to miss a leaver", "leave out gender", ""),
        ("leave out gender, watch Contract", "leave out gender", ""),
        ("leave out gender & no groups", "leave out gender", ""),
        ("predict tenure, main is rmse", "predict tenure", ""),
        (
            "predict tenure, main is rmse and leave out gender",
            "predict tenure, leave out gender",
            "main is rmse",
        ),
        # A wish that cannot be done as it stands is not lost either.
        ("main is f1, leave out gendr", "leave out gendr", ""),
        ("main is f1, leave out sex", "leave out sex", ""),
        ("main is f1, leave out Churn", "leave out Churn", ""),
        ("main is f1, split by Partner", "split by Partner", ""),
    ],
)
def test_a_line_with_a_wish_of_both_kinds_loses_neither(said: str, mine: str, rest: str) -> None:
    back = read(said, leaving())
    first, *then = str(back).split("   then: ")
    assert first == f"Type them one at a time: {mine}"
    assert " ".join(then) == rest or (not rest and len(then) == 1 and then[0] in said)
    assert read(mine, leaving()) is not None
    assert [read(one, leaving()) for one in then] == [None] * len(then)


def test_a_wish_that_is_so_already_does_not_hold_up_one_about_the_evals() -> None:
    for said in ("main is f1, leave out customerID", "main is f1, predict churn"):
        assert read(said, leaving()) is None


def test_the_names_of_scores_can_be_names_of_columns() -> None:
    choice = Choice(tuple(cols("recall", "precision", "age", "y")), "y")
    assert read("leave out recall and precision", choice) == Correction(
        "y", ("recall", "precision")
    )


def test_drop_a_column_that_a_group_stands_on_asks_which_is_meant() -> None:
    watched = {"Contract": 1, "tenure": 2}
    for name, number in watched.items():
        assert read(f"drop {name}", leaving(), watched) == (
            f"Out of the run, or only the group? Type: leave out {name}   or: drop group {number}"
        )
    asked = read("leave out Contract", leaving(), watched)
    assert asked == Correction("Churn", (*ID, "Contract"))


def test_keep_a_column_that_a_group_stands_on_is_about_the_group() -> None:
    assert read("keep Contract", leaving(), {"Contract": 1}) is None


def test_a_column_can_be_called_group_or_bar() -> None:
    choice = Choice(tuple(cols("group", "bar", "age", "y")), "y")
    assert read("leave out group", choice) == Correction("y", ("group",))
    assert read("leave out the bar", choice) == Correction("y", ("bar",))
    assert read("drop the bar", choice) is None


def test_names_that_differ_in_their_signs_are_told_apart() -> None:
    assert nearest("AB", ["a_b", "ab"]) == ["ab"]
    assert nearest("a-b", ["a_b", "ab"]) == ["a_b", "ab"]


def test_a_name_that_ends_in_a_question_mark_is_a_name() -> None:
    columns = cols("tenure", "Do you\n smoke?", "id?", "Churn?")
    choice = Choice(tuple(columns), "Churn?", others=("tenure", "Do you\n smoke?"), drop=("id?",))
    assert read("predict Do you smoke?", choice) == Correction("Do you\n smoke?", ("id?",))
    assert read("keep id?", choice) == Correction("Churn?", ())
    left = ("id?", "Do you\n smoke?")
    for said in ("leave out do you smoke?", "can you leave out Do you smoke?"):
        assert read(said, choice) == Correction("Churn?", left)
    assert read("leave out Churn?", choice) == (
        "Churn? is what it predicts. For another one, type: predict tenure"
    )
    for said in ("what is Churn?", "why do you leave out id?", "predict tenure?"):
        assert read(said, choice) is None


def test_a_target_called_target_is_not_named_by_its_own_name() -> None:
    choice = choose(cols("age", "bad", "target"))
    assert read("target is bad", choice) is None
    for said in ("predict bad", "change the target to bad", "use bad as the target"):
        assert read(said, choice) == Correction("bad", ())


def test_a_name_with_a_comma_or_a_line_break_is_one_column() -> None:
    columns = cols("Price, in euros", "total\n bill", "drop off", "Y", "y")
    choice = Choice(tuple(columns), "Y", others=("y",))
    assert read("leave out Price, in euros", choice) == Correction("Y", ("Price, in euros",))
    assert read("leave out total bill", choice) == Correction("Y", ("total\n bill",))
    assert read("leave out drop off", choice) == Correction("Y", ("drop off",))
    assert read("predict y", choice) == Correction("y", ())


def _types_offered(told: str) -> list[str]:
    return re.split(r"   or: ", told.split("ype: ", 1)[1].rstrip("."))


def test_every_line_that_is_offered_can_be_typed() -> None:
    wrong = (
        "predict charges",
        "leave out charges",
        "drop gendr",
        "leave out Churn",
        "predict tenur",
    )
    for choice in (leaving(), choose(example(TWEETS)), sizes(), sizes("numbers")):
        screen = [line for _, told in lines(choice, asks=True) for line in told]
        back = [answer for said in wrong if isinstance(answer := read(said, choice), str)]
        offered = [
            one for told in (*screen, *back) if "ype: " in told for one in _types_offered(told)
        ]
        assert len(offered) >= 2
        for line in offered:
            asked = read(line, choice)
            assert isinstance(asked, Correction), line
            assert asked != Correction(choice.target, choice.drop, choice.labels_as), line


# ─── Whole ones held back ────────────────────────────────────────────────────


def visits(split_by: str = "", *drop: str) -> Choice:
    """Visits of patients, with an age beside their id and an id that holds the storm."""
    many = np.arange(200)
    frame = pd.DataFrame(
        {
            "patient_id": many % 40,
            "patient_age": 20 + many % 40,
            "Image ID": [f"hig_{n}" for n in many],
            "ward": many % 11,
            "back": np.where(many % 3, "no", "yes"),
        }
    )
    choice = settled(choose(look(frame)), "back", "", "command")
    return replace(choice, drop=drop, split_by=split_by)


BY_PATIENT = Correction("back", (), None, "patient_id")


@pytest.mark.parametrize(
    "said",
    [
        *("split by patient_id", "split by patient", "Split by patients.", "by patient_id"),
        *(
            "by patient",
            "split it by patient id",
            "split the rows by patient_id",
            "split per patient",
        ),
        *("yes, split by patient_id", "no, split by patient_id", "can you split by patient_id?"),
        *(
            "please split on patient_id",
            "split by patient_id instead of rows",
            "hold back whole patients",
        ),
        *("hold whole patients back", "--split-by patient_id", "--split-by=patient_id"),
        "split by patient_id, because we will see new ones",
    ],
)
def test_a_line_that_holds_whole_ones_back(said: str) -> None:
    assert read(said, visits()) == BY_PATIENT
    assert read(said, visits("patient_id")) == "The rows are split by patient_id already."


@pytest.mark.parametrize(
    "said",
    ["split by rows", "by rows", "split by row", "split by single rows again", "--split-by rows"],
)
def test_a_line_that_goes_back_to_single_rows(said: str) -> None:
    assert read(said, visits("patient_id", "ward")) == Correction("back", ("ward",))
    assert read(said, visits()) == "The rows are split one by one already."


def test_the_name_is_taken_as_the_screen_says_it() -> None:
    for said in ("split by the start of Image ID", "split by Image ID", '--split-by "Image ID"'):
        assert read(said, visits()) == replace(BY_PATIENT, split_by="Image ID")
    # Whatever stands around a name can be a part of one.
    named = replace(visits(), columns=tuple(cols("customer id", "new customer id", "back")))
    assert read("split by new customer id", named) == replace(
        BY_PATIENT, split_by="new customer id"
    )


def test_a_split_goes_with_the_other_wishes_of_a_line() -> None:
    both = replace(BY_PATIENT, drop=("ward",))
    assert read("split by patient_id and leave out ward", visits()) == both
    assert read("leave out ward, split by patient_id", visits()) == both
    assert read("split by patient_id, predict ward", visits()) == replace(BY_PATIENT, target="ward")
    by_rows = Correction("back", ())
    for said in (
        *("keep patient_id, split by rows", "split by rows, keep patient_id"),
        *("keep all, split by rows", "split by rows and keep every column"),
    ):
        assert read(said, visits("patient_id")) == by_rows, said
    for said in ("keep all, split by patient_id", "split by patient_id, keep every column"):
        assert read(said, visits()) == read(said, visits("", "ward")) == BY_PATIENT, said
    for said in ("leave out ward, keep all", "keep all, leave out ward"):
        new = read(said, visits("patient_id"))
        assert new == Correction("back", ("ward",), None, "patient_id"), said
        assert read(said, visits("", "patient_age")) == Correction("back", ("ward",)), said
    assert read("--split-by patient_id --drop ward", visits()) == both
    assert read("--drop ward --split-by patient_id", visits()) == both
    back = "Type them one at a time: split by patient_id   then: main is recall"
    assert read("split by patient_id, main is recall", visits()) == back
    assert reason("split by patient_id, because we see new ones", visits().names) == (
        "because we see new ones"
    )


@pytest.mark.parametrize(
    ("said", "back"),
    [
        ("split by pateint_id", "There is no column 'pateint_id'. Type: split by patient_id"),
        ("split by doctor", "There is no column 'doctor'. The columns: patient_id, patient_age, "),
        ("by ward", "To hold whole ones of ward back, type: split by ward"),
    ],
)
def test_a_split_by_no_one_column_says_what_to_type(said: str, back: str) -> None:
    assert str(read(said, visits())).startswith(back)
    names = replace(visits(), columns=tuple(cols("ward name", "ward head", "back")))
    which = "Which one? Type: split by ward name   or: split by ward head"
    assert read("split by ward", names) == read("by ward", names) == which


@pytest.mark.parametrize(
    "said",
    [
        *("split by patient_id and ward", "split by patient_id, ward", "split by patient_id & ward"),
        *("split by patient_id and split by ward", "--split-by patient_id --split-by ward"),
        *("hold back whole patient_id and ward", "leave out Image ID, split by patient_id and ward"),
    ],
)
def test_the_rows_are_split_by_one_column_at_a_time(said: str) -> None:
    back = f"{ONE_SPLIT}. Type: split by patient_id   or: split by ward"
    assert read(said, visits()) == back
    assert read(said, visits("patient_id")) == back


def test_one_column_to_split_by_is_no_several() -> None:
    assert read("split by patient_id and leave out ward", visits()) == replace(
        BY_PATIENT, drop=("ward",)
    )
    assert read("split by patient_id, patient_id", visits()) == BY_PATIENT
    assert ONE_SPLIT not in str(read("no split by ward, split by patient_id", visits()))
    km = replace(visits(), columns=tuple(cols("split per km", "km", "pulse", "back")))
    assert read("leave out split per km, pulse", km) == Correction("back", ("split per km", "pulse"))
    # What is predicted is none to split by, so there is no choice of two.
    assert ONE_SPLIT not in str(read("split by patient_id and back", visits()))
    named = replace(visits(), columns=tuple(cols("sales and returns", "sales", "returns", "back")))
    assert read("split by sales and returns", named) == replace(
        BY_PATIENT, split_by="sales and returns"
    )


def test_which_lines_ask_for_a_split_while_a_run_goes() -> None:
    names = ["ward", "age", "patient name"]
    for said in (
        *("split by ward", "please split by age", "split by rows", "split by patient_id"),
        *("split by patient_id and doctor_id", "hold back whole wards", "--split-by customerID"),
        *("split the rows by patient name", "split by ward and age"),
        *("split by patient_id and split by doctor_id", "--split-by ward --split-by age"),
    ):
        assert asks_for_a_split(said, names), said
    for said in (
        *("split the trees by gain", "split on age at 50 and build two models", "by ward"),
        *("split on ward", "split by index", "split by key", "split by ward, use fewer trees", ""),
        *("split by ward and leave out age", "predict age, split by ward"),
        *("split by time", "use ward", "don't split by ward", "add a split by ward to the tree"),
    ):
        assert not asks_for_a_split(said, names), said


def test_a_line_that_only_sounds_like_a_split_is_left_to_the_evals() -> None:
    for said in (
        *("by accuracy", "score by accuracy", "judge by patient", "split", "split by", "by"),
        *("no split by patient_id", "don't split by patient_id", "split by patient_id?"),
        *("I use it to split the data by ward", "watch ward", "back = no is split by ward"),
    ):
        assert read(said, visits()) is None, said
        assert read(said, visits("patient_id")) is None, said


@pytest.mark.parametrize(
    ("line", "by"),
    [
        ("predict back, split by patient_id", "patient_id"),
        ("predict back split by patient_id", "patient_id"),
        ("split by patient_id and predict back", "patient_id"),
        ("predict back, hold whole patients back", "patient_id"),
        ("predict back, split by ward for new wards", "ward"),
        ("predict back, split by doctor", ""),
        ("predict back by patient_id", ""),
        ("predict back, split by rows", ""),
    ],
)
def test_a_first_line_can_ask_for_a_split_beside_the_column(line: str, by: str) -> None:
    choice = choose(visits().columns, line)
    assert (choice.target, choice.sure) == ("back", True)
    assert split_in(line, choice) == by
    if by:
        assert split_in(line, replace(choice, split_by=by)) == ""


def test_a_column_can_have_the_name_of_a_split() -> None:
    columns = cols("split per km", "runner_id", "pace", "steps")
    line = "tell me what moves the pace, split per km"
    choice = choose(columns, line)
    assert (split_in(line, choice), split_by_nothing(line, choice)) == ("", False)
    assert choose(columns, "split per km").target == "split per km"
    assert split_in("predict pace, split by runner_id", choice) == "runner_id"


def test_what_the_first_line_splits_by_is_not_what_it_predicts() -> None:
    columns = visits().columns
    assert choose(columns, "who came, split by patient_id").target != "patient_id"
    assert choose(columns, "who came, split by ward").others == choose(columns, "who came").others
    assert split_in("split by rows", visits("patient_id")) == "rows"


def test_no_try_sees_the_column_that_the_rows_are_split_by() -> None:
    told = dict(lines(visits("patient_id"), asks=True))["columns"]
    assert told == [
        "3 of the other 4 are used. Left out: patient_id, because the rows are split by it."
    ]
    # Nothing brings it back but another split.
    keep = (
        "No model sees patient_id where the rows are split by it. To have it in the run, type: "
        "split by rows, keep patient_id"
    )
    rows = Correction(visits().target, ())
    for said in ("split by rows, keep patient_id", "split by rows, keep all"):
        assert read(said, visits("patient_id")) == rows
        assert read(said, visits("patient_id", "patient_id")) == rows
    every = (
        "No model sees patient_id where the rows are split by it (to have it in the run, type: "
        "split by rows). Every other column is used already."
    )
    for said, answer in (("keep patient_id", keep), ("keep all", every)):
        assert read(said, visits("patient_id")) == answer
        assert read(said, visits("patient_id", "patient_id")) == answer
    assert read("keep all", visits("patient_id", "ward")) == Correction(
        "back", (), None, "patient_id"
    )
    # A wish that the next one takes back is not half done.
    for said in ("split by patient_id, keep patient_id", "split by patient_id but keep patient_id"):
        assert read(said, visits()) == f"Nothing changed. {keep}"
    out = "patient_id is left out already."
    assert read("leave out patient_id", visits("patient_id")) == out
    both = read("leave out patient_id and ward", visits("patient_id"))
    assert both == Correction("back", ("patient_id", "ward"), None, "patient_id")
    everything = "leave out patient_age, Image ID and ward"
    assert read(everything, visits("patient_id")) == "Then no column is left to learn from."
    # An id that is left out all the same has the reason that holds now, and the way back of others.
    id_too = dict(lines(visits("Image ID", "Image ID", "ward"), asks=True))["columns"]
    assert id_too == [
        "2 of the other 4 are used. Left out: Image ID, because the rows are split by it; ward, as "
        "you said.",
        "Wrong? Type: keep ward",
    ]
    last = replace(visits("patient_id"), last=("patient_id",))
    assert "because the rows are split by it, as in your last run." in str(lines(last, asks=True))


def test_the_column_that_the_rows_are_split_by_is_nowhere_counted_as_used() -> None:
    alone = replace(visits("patient_id", "patient_age", "Image ID"), away=(("ward", "it is back"),))
    assert still_in(alone, ["ward"], asks=True).endswith("no other column is left to learn from.")
    # The first line can say to leave it out, and that is done.
    line = "predict back, ignore patient_id"
    assert beside(line, visits())[0] == ["patient_id"]
    assert beside(line, visits("patient_id"))[0] == []


def test_what_is_predicted_is_not_what_the_rows_are_split_by() -> None:
    assert read("predict patient_id", visits("patient_id")) == Correction("patient_id", ())
    assert read("predict ward", visits("patient_id")) == replace(BY_PATIENT, target="ward")
    offered = replace(visits("ward"), others=("ward", "patient_age"))
    assert offered.another() == "patient_age"


# ─── The question in front ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("said", "asked"),
    [
        ("", Correction("Churn", ID)),
        ("Churn", Correction("Churn", ID)),
        ("predict churn", Correction("Churn", ID)),
        ("tenure", Correction("tenure", ID)),
        ("the monthly charges", Correction("MonthlyCharges", ID)),
        ("no, tenure", Correction("tenure", ID)),
        ("tenure as numbers", Correction("tenure", ID, "numbers")),
        ("leave out gender", Correction("Churn", (*ID, "gender"))),
        ("charges", "Which one? Type: predict MonthlyCharges   or: predict TotalCharges"),
        ("gendr", "There is no column 'gendr'. Type: predict gender"),
    ],
)
def test_in_front_the_name_of_a_column_is_enough(said: str, asked: Correction | str) -> None:
    assert pick(said, leaving()) == asked


def test_in_front_the_flag_for_labels_goes_for_the_column_that_is_picked() -> None:
    choice = replace(sizes("numbers"), target="tip", others=("size",))
    for said in ("size", "predict size", "the size instead", "I meant size"):
        assert pick(said, choice) == Correction("size", ("day",), "numbers")
    assert pick("size as labels", choice) == Correction("size", ("day",), "classes")
    # A column of words cannot take it, and that is said before the flag goes.
    assert pick("smoker", choice) == (
        "smoker does not hold plain numbers, so it cannot be read as numbers. Type: "
        "predict smoker as labels"
    )
    assert pick("predict smoker as labels", choice) == Correction("smoker", ("day",))
    labels = replace(choice, labels_as="classes")
    assert pick("smoker", labels) == Correction("smoker", ("day",), "classes")


def test_in_front_words_that_name_no_column_get_the_names() -> None:
    for said in ("the ones that will cancel more often than the others do", "42", "is it Churn?"):
        back = pick(said, leaving())
        assert isinstance(back, str)
        assert "There is no column" in back


# ─── The line behind run ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("line", "told"),
    [
        ("predict churn, ignore gender", ["gender"]),
        ("predict churn, don\u2019t use gender", ["gender"]),
        ("predict churn, dont use gender", ["gender"]),
        ("predict churn (without gender)", ["gender"]),
        ("predict churn; no gender", ["gender"]),
        ("predict churn, not gender", ["gender"]),
        ("predict churn - ignore gender", ["gender"]),
        ("leave out gender. which customers will churn", ["gender"]),
        ("don't use gender to predict churn", ["gender"]),
        ("predict churn ignoring gender and partner", ["gender", "Partner"]),
        (
            "predict churn, leave out gender, partner and monthly charges",
            ["gender", "Partner", "MonthlyCharges"],
        ),
        ("ignore gender, who will leave us and drop their contract", ["gender", "Contract"]),
        ("predict churn, don't leave out gender", []),
        ("predict churn, never drop gender but ignore partner", ["Partner"]),
        ("predict churn for people without internet service", ["InternetService"]),
        ("predict churn and drop rows without totalcharges", ["TotalCharges"]),
        # A column to go by is no wish, and what the run would leave out is on the screen.
        ("predict churn from tenure and contract", []),
        ("which gender leaves us", []),
        ("predict churn, keep customerID", []),
        ("predict churn, leave out customerID", []),
        ("predict churn or monthly charges", []),
        ("predict churn, ignore monthly charges", ["MonthlyCharges"]),
        *((LEAVING, []), ("predict churn", []), ("", [])),
    ],
)
def test_the_other_columns_that_a_first_line_names_are_told(line: str, told: list[str]) -> None:
    assert beside(line, leaving()) == (told, "", False)


def test_a_first_line_of_leaving_out_with_no_name_in_it_is_told_too() -> None:
    only = "predict churn using only contract and tenure"
    odd = "predict churn without the odd rows"
    for line in ("predict churn, ignore gendr", odd, "keep it", only):
        assert beside(line, leaving()) == ([], "", True)
    quiet = ("which students will drop out", "who will leave us", "who will drop to no churn")
    for line in quiet:
        assert beside(line, leaving()) == ([], "", False)


def test_a_name_inside_another_name_is_not_told() -> None:
    names = ["time", "time_in_hospital", "age"]
    assert mentioned("predict time in hospital by age", names) == ["time_in_hospital", "age"]
    assert mentioned("sort by zip code, then by TotalCharges", ["zipcode", "total_charges"]) == [
        "zipcode",
        "total_charges",
    ]
    assert mentioned("a page of words " * 5_000 + "age", names) == ["age"]
    # Small words stand in many lines.
    choice = Choice(tuple(cols("a", "value", "size")), "size")
    assert beside("predict the size of a house by its value", choice)[0] == []
    assert beside("predict size, leave out value", choice)[0] == ["value"]


@pytest.mark.parametrize(
    ("line", "how"),
    [
        ("predict size as numbers", "numbers"),
        # They are read so already.
        ("predict size as labels", ""),
        ("predict tip as numbers", ""),
        ("predict tip as labels", "classes"),
        ("predict smoker as labels", ""),
    ],
)
def test_a_first_line_on_how_numbers_are_read_is_told(line: str, how: str) -> None:
    choice = settled(sizes(), line.split()[1], "", "line")
    assert beside(line, choice)[1] == how
    assert beside(line, replace(choice, labels_as="numbers"))[1] == ""


def test_what_the_rules_tell_a_model_to_say_can_be_typed() -> None:
    rules = PROMPTS["eval_words"]["system"]
    told = re.findall(r"`([a-z ]+) NAME`", rules)
    assert told == ["leave out", "keep", "predict"]
    names = {"leave out": "gender", "keep": "customerID", "predict": "tenure"}
    for verb in told:
        assert isinstance(read(f"{verb} {names[verb]}", leaving()), Correction)
    assert "change the data" not in rules


@pytest.mark.parametrize(
    ("said", "target", "drop"),
    [
        ("predict churn, leave out gender", "Churn", ("customerID", "gender")),
        ("leave out gender, predict churn", "Churn", ("customerID", "gender")),
        ("predict churn without gender", "Churn", ("customerID", "gender")),
        ("yes, predict churn, leave out gender", "Churn", ("customerID", "gender")),
        ("leave out customerID, leave out gender", "Churn", ("customerID", "gender")),
        ("leave out gender, keep partner", "Churn", ("customerID", "gender")),
        ("predict tenure, leave out churn", "tenure", ("customerID", "Churn")),
        ("leave out churn, predict tenure", "tenure", ("customerID", "Churn")),
        ("take gender out", "Churn", ("customerID", "gender")),
        ("leave gender out please", "Churn", ("customerID", "gender")),
        ("take out gender", "Churn", ("customerID", "gender")),
    ],
)
def test_no_wish_of_a_line_is_lost_to_another_that_holds_already(
    said: str, target: str, drop: tuple[str, ...]
) -> None:
    for answer in (read(said, leaving()), pick(said, leaving())):
        assert answer == Correction(target, drop)


def test_wishes_that_all_hold_already_are_said_back() -> None:
    assert read("predict churn, leave out customerID", leaving()) == (
        "Churn is what it predicts already."
    )


def test_a_group_on_the_column_is_asked_about_beside_another_wish_too() -> None:
    asks = "Out of the run, or only the group? Type: leave out tenure   or: drop group 1"
    for said in ("drop tenure and predict MonthlyCharges", "exclude tenure. predict Contract"):
        assert read(said, leaving(), {"tenure": 1}) == asks


def test_a_column_the_line_ignores_is_the_last_one_to_be_predicted() -> None:
    columns = example(TWEETS)
    assert choose(columns, "who is rude, ignore class").target != "class"
    assert choose(columns, "who is rude, ignore class").others[-1] == "class"


def test_a_first_line_can_say_as_a_number_too() -> None:
    choice = replace(sizes(), target="size")
    for line in ("predict size as numbers", "predict size as a number"):
        assert beside(line, choice)[1] == "numbers"


# ─── columns that give the answer away ───────────────────────────────────────

_TOGETHER = "together they give class away"


def _votes_out(*kept: str) -> Choice:
    """The tweets with the votes behind the answer left out, but for ``kept``."""
    choice = choose(example(TWEETS))
    votes = ("neither", "offensive_language", "hate_speech")
    drop = (*choice.drop, *(vote for vote in votes if vote not in kept))
    return replace(choice, drop=drop, away=tuple((vote, _TOGETHER) for vote in votes))


def test_what_gives_the_answer_away_stands_last_with_one_reason_and_its_way_back() -> None:
    head = "Left out: Unnamed: 0, because it only numbers the rows; "
    assert dict(lines(_votes_out(), asks=True))["columns"] == [
        f"2 of the other 6 are used. {head}neither, offensive_language and hate_speech, because "
        f"{_TOGETHER}.",
        "Wrong? Type: keep neither",
    ]
    assert dict(lines(_votes_out("neither", "hate_speech"), asks=True))["columns"] == [
        f"4 of the other 6 are used. {head}offensive_language, because with others it gives class "
        "away.",
        "Wrong? Type: keep offensive_language",
    ]
    same = "it is class written another way"
    copies = replace(_votes_out(), away=(("neither", same), ("hate_speech", same)))
    assert f"neither and hate_speech, because each{same[2:]}" in str(lines(copies, asks=True))


def test_every_column_that_gives_the_answer_away_is_named() -> None:
    names = [f"vote {n}" for n in range(10)]
    choice = Choice(tuple(cols(*names, "class", "other")), "class", drop=tuple(names))
    choice = replace(choice, away=tuple((name, _TOGETHER) for name in names))
    assert all(name in str(lines(choice, asks=True)) for name in names)


def test_what_stays_in_is_told_with_what_to_type() -> None:
    choice = _votes_out("neither", "hate_speech")
    said = "neither and hate_speech, because together they give class away. With them in, every"
    end = f"till in the run: {said} score can look better than it is. To leave them out, "
    names = ["neither", "hate_speech"]
    assert still_in(choice, names, asks=True) == f"S{end}type: leave out neither, hate_speech"
    assert still_in(choice, names, asks=False) == f"s{end}add: --drop neither --drop hate_speech"
    spaced = replace(choice, away=(("Unnamed: 0", "it is class written another way"),))
    assert still_in(spaced, ["Unnamed: 0"], asks=False).endswith("add: --drop 'Unnamed: 0'")


def test_a_name_with_a_line_break_is_typed_on_one_line() -> None:
    choice = replace(_votes_out("neither"), away=(("a\nvote", "it is class written another way"),))
    assert still_in(choice, ["a\nvote"], asks=True).endswith("type: leave out a vote")


def test_which_lines_keep_every_column() -> None:
    for said in ("keep all", "split by rows, keep all", "keep every column, predict count"):
        assert keeps_all(said), said
    for said in ("keep all bars", "keep neither", "do not keep all", "leave out neither", ""):
        assert not keeps_all(said), said


@pytest.mark.parametrize(
    ("line", "names"),
    [
        ("predict class, keep neither", ["neither"]),
        ("keep hate_speech and offensive language", ["hate_speech", "offensive_language"]),
        ("put back count", ["count"]),
        ("bring count back", ["count"]),
        ("which authors bring count along", []),
        ("which authors don't drop out, by count", []),
        ("keep count, leave out Unnamed: 0, keep neither", ["count", "neither"]),
        ("predict class, keep: count, neither", ["count", "neither"]),
        ("predict class, keep count, because neither is filled in later", ["count"]),
        ("predict class, keep Unnamed: 0, count and neither in the run", ["Unnamed: 0", "count", "neither"]),
        ("predict class, keep neither in the run", ["neither"]),
        ("predict class, keeping count even if it tells a lot", ["count"]),
        ("predict class, keep both count and neither", ["count", "neither"]),
        ("predict class, do not keep neither", []),
        ("predict class, don't keep neither", []),
        ("predict class, keep neither out", []),
        ("keep all but neither", []),
        ("keep count but not neither", ["count"]),
        ("predict class, keep count, leave neither out", ["count"]),
        ("predict class, keep count and leave neither out", ["count"]),
        ("predict class, keep count, leave out neither", ["count"]),
        ("predict class, keep all, drop neither", []),
        ("keep count, not neither", ["count"]),
        ("keep count instead of neither", ["count"]),
        ("keep all columns excluding neither", []),
        ("keep count, neither", ["count", "neither"]),
        ("predict class, don't drop count", ["count"]),
        ("predict class, don't leave out count or neither", ["count", "neither"]),
        ("predict class, ignore neither", []),
        ("predict class", []),
        ("", []),
    ],
)
def test_what_a_line_says_to_keep(line: str, names: list[str]) -> None:
    assert to_keep(line, choose(example(TWEETS)).names) == names


KEEPS = ("keep", "keeping", "keep both", "keep:", "bring back", "don't drop", "never leave out")
KEEPS_NOT = ("don't keep", "never keep", "leave out", "drop")
BEHIND = (
    *("", " in the run", " for the model", ", because sex comes later", " even if sex tells a lot"),
    *(" but not sex", ", not sex", " except sex", ", leave out sex", " and leave sex out"),
    *(" then ignore sex", ", split by sex", ", predict sex", ". drop sex"),
)


def test_of_two_names_that_share_a_word_a_line_holds_one() -> None:
    names = ["Total Pay", "Pay Rate", "Rate without tax"]
    assert to_keep("keep total pay rate without tax", names) == ["Total Pay", "Rate without tax"]
    assert to_keep("keep pay rate and total pay", names) == ["Total Pay", "Pay Rate"]


@pytest.mark.parametrize("front", ["", "predict pay, ", "who will leave? ", "leave out sex, "])
def test_a_wish_to_keep_ends_where_the_next_thing_starts(front: str) -> None:
    names = ["id", "height", "Sick Leave", "TotalPay", "Pay without tax", "Time Out", "sex"]
    for said, its in (
        *(("height", [1]), ("id, height and sick leave", [0, 1, 2]), ("total pay", [3])),
        *(("height, pay without tax", [1, 4]), ("time out and sick_leave", [2, 5])),
    ):
        for behind in BEHIND:
            for verb in KEEPS:
                line = f"{front}{verb} {said}{behind}"
                assert to_keep(line, names) == [names[n] for n in its], line
            for verb in KEEPS_NOT:
                line = f"{front}{verb} {said}{behind}"
                assert to_keep(line, names) == [], line


def test_what_gives_one_answer_away_goes_with_that_answer_alone() -> None:
    choice = _votes_out("neither")
    count = Correction("count", ("Unnamed: 0",))
    assert read("predict count", choice) == count
    assert read("predict count, leave out hate_speech", choice) == Correction(
        "count", ("Unnamed: 0", "hate_speech")
    )
    new = settled(choice, "count", "", "you")
    assert (new.drop, new.away) == (("Unnamed: 0",), None)
    # What was found out about a choice makes it no other one, or its rows would be read again.
    assert {choice, replace(choice, away=None)} == {choice}
    # The same answer, read another way or named again, is given away by the same columns.
    assert settled(choice, "class", "", "command").away == choice.away
    assert read("as numbers", choice) == Correction("class", choice.drop, "numbers")
    assert read("keep hate_speech", choice) == Correction(
        "class", ("Unnamed: 0", "offensive_language")
    )
