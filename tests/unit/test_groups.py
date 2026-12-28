"""A group of rows as a rule in plain text: the rows each word of it picks, that a saved one is
the same group when it is read again, and that a text which is no rule is refused in words and
never run."""

from __future__ import annotations

import contextlib
import functools
import io
import random
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.core import groups, weak_spots
from iterate.core.groups import NoValueError, Rule, RuleError, Test, as_numbers, listed, read

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.unit

# Read as a user's file is. A cell with only a space in it is as empty as one with nothing.
TABLE = pd.read_csv(
    io.StringIO(
        "plan,months,ram,note,paid\n"
        "month,1,2GB,not now,True\n"
        "month,60,4GB,aXb is none,False\n"
        "month,,2GB,,True\n"
        "month,12,8GB,call back,\n"
        "One year,10,16GB,nothing to say,False\n"
        "One year,70,,knot,\n"
        "One year,9,8GB,a.b is a site,True\n"
        "Two year,55,8GB,do NOT call,True\n"
        "Two year,10,16GB, ,True\n"
        ",56,16GB,call me,False\n"
        " ,5,4GB,not a. b,False\n"
    )
)


def _text(cell: object) -> str:
    return cell.strip() if isinstance(cell, str) else ""


def _known(number: float) -> bool:
    return not np.isnan(number)


# ─── The rows a rule picks ──────────────────────────────────────────────────

_PICKS: dict[str, Callable[[Any], bool]] = {
    'plan == "One year"': lambda r: r.plan == "One year",
    'plan != "One year"': lambda r: r.plan in ("month", "Two year"),
    'plan in ["month", "Two year"]': lambda r: r.plan in ("month", "Two year"),
    'plan not in ["month", "Two year"]': lambda r: r.plan == "One year",
    "months == 10": lambda r: r.months == 10,
    "months != 10": lambda r: _known(r.months) and r.months != 10,
    "months < 10": lambda r: r.months < 10,
    "months <= 10": lambda r: r.months <= 10,
    "months > 56": lambda r: r.months > 56,
    "months >= 56": lambda r: r.months >= 56,
    "months in [10, 55]": lambda r: r.months in (10, 55),
    "months not in [10, 55]": lambda r: _known(r.months) and r.months not in (10, 55),
    'note contains "not"': lambda r: "not" in _text(r.note).lower(),
    'note has word "not"': lambda r: "not" in _text(r.note).lower().split(),
    # Never a pattern: a dot is a dot.
    'note contains "a.b"': lambda r: "a.b" in _text(r.note),
    'note has word "a.b"': lambda r: "a.b" in _text(r.note).split(),
    "plan is empty": lambda r: _text(r.plan) == "",
    "plan is not empty": lambda r: _text(r.plan) != "",
    "months is empty": lambda r: not _known(r.months),
    "months is not empty": lambda r: _known(r.months),
    "length(note) > 7": lambda r: len(_text(r.note)) > 7,
    "length(note) < 7": lambda r: 0 < len(_text(r.note)) < 7,
    "length(plan) != 5": lambda r: len(_text(r.plan)) not in (0, 5),
    "words(note) == 2": lambda r: len(_text(r.note).split()) == 2,
    "words(note) < 3": lambda r: 0 < len(_text(r.note).split()) < 3,
    "paid == true": lambda r: r.paid is True,
    "paid != true": lambda r: r.paid is False,
    "plan == month and months > 10": lambda r: r.plan == "month" and r.months > 10,
    "plan == month or months > 60": lambda r: r.plan == "month" or r.months > 60,
    # "and" binds closer than "or", and a bracket closer than both.
    'plan == month or plan == "One year" and months > 10': lambda r: (
        r.plan == "month" or (r.plan == "One year" and r.months > 10)
    ),
    '(plan == month or plan == "One year") and months > 10': lambda r: (
        r.plan in ("month", "One year") and r.months > 10
    ),
    "months > 10 and (paid == true or (plan is empty))": lambda r: (
        r.months > 10 and (r.paid is True or _text(r.plan) == "")
    ),
    # Other ways to write the same.
    'PLAN = "one YEAR"': lambda r: r.plan == "One year",
    "plan is One year": lambda r: r.plan == "One year",
    "plan is not One year": lambda r: r.plan in ("month", "Two year"),
    "months == missing": lambda r: not _known(r.months),
    "plan != empty": lambda r: _text(r.plan) != "",
    # In the words a screen has for it.
    "plan is One year or Two year": lambda r: r.plan in ("One year", "Two year"),
    "plan is not One year or Two year": lambda r: r.plan == "month",
    "plan is month, or One year": lambda r: r.plan in ("month", "One year"),
    "plan is month or months over 60": lambda r: r.plan == "month" or r.months > 60,
    "plan is month or One year and months over 60": lambda r: (
        r.plan in ("month", "One year") and r.months > 60
    ),
    "months over 10": lambda r: r.months > 10,
    "months is over 10": lambda r: r.months > 10,
    "months is above 10": lambda r: r.months > 10,
    "months more  than 10": lambda r: r.months > 10,
    "months greater than 10": lambda r: r.months > 10,
    "months under 10": lambda r: r.months < 10,
    "months below 10": lambda r: r.months < 10,
    "months is less than 10": lambda r: r.months < 10,
    "months fewer than 10": lambda r: r.months < 10,
    "months at least 10": lambda r: r.months >= 10,
    "months at most 10": lambda r: r.months <= 10,
    "months Up To 10": lambda r: r.months <= 10,
    "months over 9, at most 56": lambda r: 9 < r.months <= 56,
    "months over 9 and at most 56": lambda r: 9 < r.months <= 56,
    "months at least 9, but under 56": lambda r: 9 <= r.months < 56,
    "months > 9, <= 56": lambda r: 9 < r.months <= 56,
    "months over 9, at most 60 and plan is month": lambda r: (
        9 < r.months <= 60 and r.plan == "month"
    ),
    "months over 9 and plan is month": lambda r: r.months > 9 and r.plan == "month",
    "ram over 2, at most 8": lambda r: _text(r.ram) in ("4GB", "8GB"),
    "length(note) over 7, under 12": lambda r: 7 < len(_text(r.note)) < 12,
    "plan is one of its 2 most common values": lambda r: r.plan in ("month", "One year"),
    "plan is not one of its 1 most common values": lambda r: r.plan in ("One year", "Two year"),
    "months is not one of its 1 most common values": lambda r: _known(r.months) and r.months != 10,
    "plan is not one of its 1 most common values and months under 10": lambda r: (
        r.plan in ("One year", "Two year") and r.months < 10
    ),
}


@pytest.mark.parametrize("text", _PICKS)
def test_every_operator_picks_the_rows_it_says(text: str) -> None:
    held = [_PICKS[text](row) for row in TABLE.itertuples(index=False)]
    assert 0 < sum(held) < len(held)
    rule = read(text, TABLE)
    assert rule.mask(TABLE).tolist() == held
    assert read(str(rule), TABLE) == rule


@pytest.mark.parametrize(
    "text",
    ["monthly charges > 30", "`Monthly Charges` > 30", "'monthly charges'>$30", "monthly < 30"],
)
def test_a_column_is_found_as_it_is_typed(text: str) -> None:
    frame = pd.DataFrame({"monthly": [50, 10], "monthly charges": [10, 50]})
    assert read(text, frame).mask(frame).tolist() == [False, True]


@pytest.mark.parametrize(
    ("text", "test"),
    [
        ("age is empty", groups.Test("age", "is empty")),
        ("age is empty and total > 5", groups.Test("age", "is empty")),
        ("(age is empty) and total > 5", groups.Test("age", "is empty")),
        ("age is empty == 4", groups.Test("age is empty", "==", (4.0,))),
        ("age is empty is not empty", groups.Test("age is empty", "is not empty")),
        ("age in years > 4", groups.Test("age in years", ">", (4.0,))),
        ("age in [4]", groups.Test("age", "in", (4.0,))),
        ("AGE > 4", groups.Test("age", ">", (4.0,))),
    ],
)
def test_of_two_columns_the_one_the_words_mean_is_read(text: str, test: groups.Test) -> None:
    frame = pd.DataFrame({name: [4.0, 5.0] for name in ("age", "age is empty", "age in years")})
    assert read(text, frame.assign(total=[1, 9])).ways[0][0] == test


# What the writer meant. None: no rule can mean it, so it has to be refused.
_SLIPS: dict[str, Callable[[Any], bool] | None] = {
    "months => 10": lambda r: r.months >= 10,
    "months =< 10": lambda r: r.months <= 10,
    "months > = 10": lambda r: r.months >= 10,
    "months <> 10": lambda r: _known(r.months) and r.months != 10,
    "months == not 10": lambda r: _known(r.months) and r.months != 10,
    "months>9&paid==true": lambda r: r.months > 9 and r.paid is True,
    "months>60|paid==true": lambda r: r.months > 60 or r.paid is True,
    "months > 9 paid == true": lambda r: r.months > 9 and r.paid is True,
    "months == [10, 55]": lambda r: r.months in (10, 55),
    'plan == ["month", "Two year"]': lambda r: r.plan in ("month", "Two year"),
    'note contains ["now", "site"]': lambda r: "now" in _text(r.note) or "site" in _text(r.note),
    "months > [10, 55]": None,
}


@pytest.mark.parametrize("text", _SLIPS)
def test_a_slip_is_refused_or_read_as_meant(text: str) -> None:
    try:
        rule = read(text, TABLE)
    except RuleError:
        return
    meant = _SLIPS[text]
    assert meant is not None, f"read as {rule}"
    held = [meant(row) for row in TABLE.itertuples(index=False)]
    assert rule.mask(TABLE).tolist() == held, f"read as {rule}"
    assert read(str(rule), TABLE).mask(TABLE).tolist() == held, f"saved as {rule}"


@pytest.mark.parametrize(
    ("cells", "text", "held"),
    [
        (["2GB", "16GB", "8GB", None], "size > 2", ["16GB", "8GB"]),
        (["2GB", "16GB", "8GB", None], "size < 16GB", ["2GB", "8GB"]),
        (["2GB", "16GB", "8GB", None], "size == 16GB", ["16GB"]),
        (["950", "1,200", "15,000"], "size >= 1,200", ["1,200", "15,000"]),
        (["$950", "$1,200", "$15,000"], "size > 1000", ["$1,200", "$15,000"]),
        (["2.5kg", "1.2 kg", "10kg"], "size > 1.2kg", ["2.5kg", "10kg"]),
        (["-4C", "3C", "12C"], "size < -3.5", ["-4C"]),
        ([950, 1200, 15000], "size < 1,200", [950]),
        # In a list a comma parts two values.
        ([1, 200, 1200], "size in [1,200]", [1, 200]),
        ([950, 1200, 15000], 'size in ["15,000", 950]', [950, 15000]),
        # Short for a big number, which a column of numbers never holds itself.
        ([950, 1200, 15000], "size over 5k", [15000]),
        ([950, 1200, 15000], "size over $1.1 K", [1200, 15000]),
        ([950, 1200, 15000], "size at least 15 thousand", [15000]),
        ([2e5, 3e6, 4e7], "size under 3 lakh", [2e5]),
        ([2e5, 3e6, 4e7], "size over 3 million", [4e7]),
        ([2e5, 3e6, 4e7], "size at least 4 Crore", [4e7]),
        ([2e5, 3e6, 4e9], "size at least 4bn", [4e9]),
        ([0.5, 12.0, 90.0], "size over 24 hours", [90.0]),
        # Here the letter is one of the column's own, on every row of it.
        (["2k", "16k", "8k"], "size over 5k", ["16k", "8k"]),
        (["2m", "16m", "8m"], "size over 5m", ["16m", "8m"]),
    ],
)
def test_numbers_with_units_and_commas_are_numbers(
    cells: list[Any], text: str, held: list[Any]
) -> None:
    frame = pd.DataFrame({"size": cells})
    assert frame["size"][read(text, frame).mask(frame)].tolist() == held


@pytest.mark.parametrize(
    ("typed", "both"),
    [("5m", "5 or 5,000,000"), ("1.5 L", "1.5 or 150,000"), ("$2b", "2 or 2,000,000,000")],
)
def test_a_letter_that_can_be_a_unit_or_a_big_number_is_asked_about(typed: str, both: str) -> None:
    frame = pd.DataFrame({"size": [950, 1200, 15000]})
    with pytest.raises(RuleError) as refused:
        read(f"size over {typed}", frame)
    assert str(refused.value) == f"{typed!r} can be {both}; write the number in full"


def test_a_length_in_thousands_is_one() -> None:
    frame = pd.DataFrame({"note": ["a" * 900, "a" * 1100]})
    assert read("length(note) over 1k", frame).mask(frame).tolist() == [False, True]


@pytest.mark.parametrize("text", ["length (cm) over 60", "x over 1 and length (cm) at most 70"])
def test_a_column_can_be_called_like_a_length(text: str) -> None:
    frame = pd.DataFrame({"x": [1, 2, 3], "length (cm)": [50, 70, 80]})
    over = "over 60" in text
    assert read(text, frame).mask(frame).tolist() == (
        [False, True, True] if over else [False, True, False]
    )


def test_the_length_of_a_column_is_still_its_length() -> None:
    frame = pd.DataFrame({"note": ["ab", "abcd"], "length": [9, 1]})
    assert read("length(note) > 3", frame).mask(frame).tolist() == [False, True]
    assert read("length > 3", frame).mask(frame).tolist() == [True, False]


@pytest.mark.parametrize(
    ("words", "number"), [(1, 5.0), (2, np.nan)], ids=["nine in ten", "eight in ten"]
)
def test_a_column_is_numbers_where_nine_in_ten_cells_are(words: int, number: float) -> None:
    cells = pd.Series(["5GB"] * (10 - words) + ["none"] * words + [None] * 5)
    expected = [number] * (10 - words) + [np.nan] * (words + 5)
    np.testing.assert_array_equal(as_numbers(cells), expected)


@pytest.mark.parametrize(
    "cells",
    [["8GB"] * 9 + ["16GB"] * 9 + ["none"], ["8GB", "16GB", "none"]],
    ids=["on the rows it was read on", "on fewer rows"],
)
def test_one_stray_word_hides_no_number(cells: list[str]) -> None:
    rule = read("ram > 8", pd.DataFrame({"ram": ["8GB"] * 9 + ["16GB"] * 9 + ["none"]}))
    assert rule.mask(pd.DataFrame({"ram": cells})).tolist() == [cell == "16GB" for cell in cells]


@pytest.mark.parametrize(
    ("text", "rows"),
    [
        ('plan == "year"', 1000),
        ('plan != "year"', 2000),
        ('plan contains "e"', 2000),
        ("length(plan) < 5", 2000),
        ("plan is empty", 0),
        # The brackets put the last condition on both sides of the "or".
        ("(row < 30 or row >= 2970) and plan == year", 20),
    ],
)
def test_each_distinct_cell_is_read_once(text: str, rows: int) -> None:
    reads = []

    class Cell:
        def __init__(self, word: str) -> None:
            self.word = word

        def __str__(self) -> str:
            reads.append(self.word)
            return self.word

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Cell) and other.word == self.word

        def __hash__(self) -> int:
            return hash(self.word)

    def frame(rows: int) -> pd.DataFrame:
        cells = [Cell(("month", "year", "week")[row % 3]) for row in range(rows)]
        return pd.DataFrame({"plan": pd.Series(cells, dtype=object), "row": range(rows)})

    rule, long = read(text, frame(3)), frame(3000)
    reads.clear()
    assert rule.mask(long).sum() == rows
    assert sorted(reads) == ["month", "week", "year"]


# ─── A saved rule is the same group when it is read again ───────────────────

# A column and its values, the odd one first. All the columns stand in one table.
_ODD: dict[str, tuple[str, list[Any]]] = {
    "a name of two words": ("monthly charges", [29.85, 30.0, 45.5]),
    "a name that starts another": ("monthly", [5.0, 6.0, 7.0]),
    "a name with brackets": ("size (cm)", [2.0, 3.0, 4.0]),
    "a name like a function": ("length(note)", [3.0, 4.0, 5.0]),
    "a name of the rule's words": ("is empty or", ["x", "y", "z"]),
    "a name with quotes": ('the "new" one\'s', ["x", "y", "z"]),
    "a name with a tick": ("a`b", ["x", "y", "z"]),
    "a name led by a space": (" plan", ["x", "y", "z"]),
    "a name in small letters": ("contract", ["x", "y", "z"]),
    "the same name in capitals": ("CONTRACT", ["x", "y", "z"]),
    "two words in small letters": ("home town", ["x", "y", "z"]),
    "the same two in capitals": ("Home Town", ["x", "y", "z"]),
    "a comma": ("colours", ["red, green", "red", "green"]),
    "double quotes": ("screen", ['15" (wide)', '15"', "15"]),
    "a single quote": ("answer", ["it's [a] list", "its", "it"]),
    "a backslash": ("folder", ["C:\\new\\data", "C:\\new", "C:"]),
    "two lines": ("address", ["1 Main St\nMumbai", "Main St", "Mumbai"]),
    "the rule's words": ("order", ["salt and pepper or not", "salt", "pepper"]),
    "capitals": ("reply", ["Yes", "yes", "no"]),
    "a unit": ("ram", ["16GB", "2GB", "8GB"]),
    "a number's comma": ("price", ["1,200", "1", "200"]),
    "the word none": ("smoking", ["none", "daily", "seldom"]),
    "a number under zero": ("change", [-0.05, 0.0, 0.05]),
    "a number that never ends": ("share", [1 / 3, 2 / 3, 0.5]),
    "13 digits": ("made at", [1734567890123.0, 1734567890124.0, 5.0]),
}


@functools.cache
def _odd() -> pd.DataFrame:
    """Each column holds its values and some empty cells, on rows of its own."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            name: [[*values, None][at] for at in rng.integers(0, 4, 60)]
            for name, values in _ODD.values()
        }
    )


@pytest.mark.parametrize("out", [False, True], ids=["in", "out"])
@pytest.mark.parametrize("many", [1, 2], ids=["one", "two"])
@pytest.mark.parametrize("odd", _ODD)
def test_a_rule_reads_back_as_written(odd: str, many: int, out: bool) -> None:
    column, values = _ODD[odd]
    frame, named = _odd(), values[:many]
    held = [not pd.isna(cell) and (cell in named) is not out for cell in frame[column]]
    saved = str(listed(column, named, out=out))
    assert read(saved, frame).mask(frame).tolist() == held, saved


def _drawn(values: list[Any], rows: int = 300) -> pd.Series:
    return pd.Series([values[row * 7 % len(values)] for row in range(rows)], dtype=object)


@functools.cache
def _spoken() -> pd.DataFrame:
    """Values and names that hold a rule's own words, and numbers a screen writes shorter or with
    a comma."""
    rng, rows = np.random.default_rng(0), 300
    return pd.DataFrame(
        {
            "pay": _drawn(["Bank transfer (automatic)", "Mailed check", "Bank transfer"]),
            "taste": _drawn(["salt and pepper or not", "salt", "pepper", "salt and pepper"]),
            "colours": _drawn(["red, green", "red", "green", "blue"]),
            "age band": _drawn(["over 50", "under 18", "18 to 50", "up to 5"]),
            "reply": _drawn(["Yes", "yes", "No", "No internet service", None]),
            "folder": _drawn(["C:\\new\\data", "C:\\new", "at least 3", '15" (wide)', "it's"]),
            "is over": _drawn(["a", "b", "c or d", "d"]),
            "hours over 40": rng.normal(size=rows),
            "hours": rng.integers(0, 60, rows),
            "built": rng.integers(1900, 2020, rows),
            "price": rng.lognormal(10, 2, rows),
            "big": rng.integers(10**12, 10**13, rows).astype(float),
            "share": _drawn([1 / 3, 2 / 3, 0.5]).astype(float),
            "job": [f"job {row % 30:02d}" for row in range(rows)],
        }
    )


@functools.cache
def _named() -> list[tuple[Rule, str]]:
    columns = weak_spots._columns(_spoken())
    return [*weak_spots.every_group(_spoken()), *weak_spots._ends_in(_spoken(), columns)]


def test_the_words_of_every_group_read_back_as_its_rule() -> None:
    said = {words: rule for rule, words in _named()}
    assert {
        "pay is Bank transfer (automatic)",
        "taste is salt and pepper or not",
        "job is not one of its 12 most common values",
        "reply is empty",
        "share is 0.333333",
    } <= set(said)
    assert any(words.startswith("built over 19") for words in said)
    assert any(words.count(",") > 5 and "at most" in words for words in said)
    assert {words: read(words, _spoken()) for words in said} == said


def test_the_words_of_more_than_one_group_read_back_as_their_rule() -> None:
    rng, frame = random.Random(1), _spoken()
    each = [rule.ways[0] for rule, _ in _named()]
    for _ in range(500):
        ways = tuple(
            tuple(test for way in rng.choices(each, k=rng.randint(1, 2)) for test in way)
            for _ in range(rng.randint(1, 2))
        )
        words = groups.in_words(Rule(ways), {"built"})
        again = read(words, frame)
        assert np.array_equal(again.mask(frame), Rule(ways).mask(frame)), words


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ('plan in ["One year", "Two year"]', "plan is One year or Two year"),
        ('plan != "month" and months >= 10', "plan is not month and months at least 10"),
        ("months > 9 and months <= 56", "months over 9, at most 56"),
        ("months > 9 and plan is empty", "months over 9 and plan is empty"),
        ("months < 1200 or months > 1200.5", "months under 1,200 or months over 1,200.5"),
        ('note has word "not"', "note has word not"),
        ("length(note) > 3 and length(note) < 9", "length(note) over 3, under 9"),
        ("length(note) > 3 and months > 9", "length(note) over 3 and months over 9"),
    ],
)
def test_a_rule_is_said_in_a_screens_words(text: str, words: str) -> None:
    rule = read(text, TABLE)
    assert groups.in_words(rule) == words
    assert read(words, TABLE) == rule


def test_a_number_shown_short_is_the_one_the_column_holds() -> None:
    frame = pd.DataFrame({"share": [1 / 3, 0.5, 2 / 3, 0.123456789]})
    assert read("share is 0.333333", frame).mask(frame).tolist() == [True, False, False, False]
    assert read("share is not 0.123457", frame).mask(frame).tolist() == [True, True, True, False]
    # In full it is that number and no other: a rule that was saved stays what it was.
    rounded = pd.DataFrame({"share": [0.333333, 0.5]})
    saved = str(read("share is 0.333333", frame))
    assert not read(saved, rounded, saved=True).mask(rounded).any()
    # A number the column does not hold is not the one beside it.
    assert not read("share is 0.33333", frame).mask(frame).any()


def test_a_zero_has_no_minus_and_counts_once() -> None:
    """A rounded column holds minus zeros beside the others."""
    change = pd.Series([-0.0, 0.0, -0.0, 0.0, 1.0, 1.0, 1.0])
    assert [str(value) for value in groups.by_count(change)] == ["0.0", "1.0"]
    rule = groups.listed("change", [-0.0])
    assert (str(rule), groups.in_words(rule)) == ("change == 0", "change is 0")


@pytest.mark.parametrize("letters", [10, 60])
def test_every_rule_code_writes_can_be_read_back(letters: int) -> None:
    """The longest one names the 12 most common values of a column."""
    jobs = [f"job {i:02d} ".ljust(letters, "x") for i in range(14)]
    frame = pd.DataFrame({"job": jobs * 3, "n": np.arange(42) / 7})
    written = [rule for rule, _ in weak_spots.every_group(frame)]
    assert written
    for rule in written:
        again = read(str(rule), frame, saved=True)
        assert again.mask(frame).tolist() == rule.mask(frame).tolist(), str(rule)


@pytest.mark.parametrize(
    "twin",
    [
        *("age ", "age)", "age is empty", "age is not empty", "age <= 22", "age <= -22", "age in"),
        *("age not in", 'age contains "4"', 'age has word "4"'),
    ],
)
def test_a_rule_reads_back_beside_a_column_named_like_it(twin: str) -> None:
    """The other column is named after a rule, or as the first one with a sign more."""
    words = pd.DataFrame({twin: ["4", "5", None], "age": ["4 b", None, "5"]})
    numbers = pd.DataFrame({twin: [4.0, 5.0, None], "age": [5.0, None, 40.0]})

    def tests(column: str) -> list[tuple[pd.DataFrame, groups.Test]]:
        return [
            *(
                (numbers, groups.Test(column, op, (number,)))
                for op in ("<", "<=", ">", ">=", "==", "!=")
                for number in (22.0, -22.0)
            ),
            *((numbers, groups.Test(column, op, (-5.0, 40.0))) for op in ("in", "not in")),
            *((words, groups.Test(column, op, ("4",))) for op in ("contains", "has word")),
            *((words, groups.Test(column, op, (2.0,), "length")) for op in ("<", ">=")),
            *(
                (frame, groups.Test(column, op))
                for frame in (words, numbers)
                for op in ("is empty", "is not empty")
            ),
        ]

    for frame, test in (*tests("age"), *tests(twin)):
        other = groups.Test("age", "is empty")
        for ways in (((test,),), ((test, other),), ((other,), (test,)), ((other, test), (test,))):
            assert read(str(Rule(ways)), frame, saved=True) == Rule(ways), str(Rule(ways))


# ─── A text that is no rule ─────────────────────────────────────────────────

_WRITE = 'write a rule such as Contract == "One year" and tenure > 55'
_KNOWN = "the columns are plan, months, ram, note, paid"


def test_a_long_list_says_how_many_more_there_are() -> None:
    wide = pd.DataFrame({f"c{n}": [f"v{n % 9}"] for n in range(14)})
    with pytest.raises(groups.RuleError, match=r"c10, c11 and 2 more$"):
        groups.read("zzz == 1", wide)
    tall = pd.DataFrame({"code": [f"v{n}" for n in range(1010)]})
    with pytest.raises(groups.RuleError, match=r"it has v0, .+, v7 and 1,002 more$"):
        groups.read("code == zzz", tall)


_REFUSED = {
    "": f"no column ''; {_KNOWN}",
    "contract == month": f"no column 'contract'; {_KNOWN}",
    "month > 5": "no column 'month'; did you mean months?",
    "months": "after months write ==, !=, <, <=, >, >=, in, contains, has word or is empty",
    "months between 1 and 9": (
        "after months write ==, !=, <, <=, >, >=, in, contains, has word or is empty"
    ),
    "months >": "months > what? Write a number, or a value in quotes",
    "months > ten": "months > needs a number, not 'ten'",
    "months in [10, ten]": "months in needs a number, not 'ten'",
    "months > 10 and": f"no column ''; {_KNOWN}",
    'months contains "1"': "months is a number, so it holds no words; use < or >",
    "length(note) contains 1": "length(note) is a number, so it holds no words; use < or >",
    "plan > 5": "plan holds words, so it has no order; use == or length(plan)",
    "plan over 5": "plan holds words, so it has no order; use == or length(plan)",
    "months over": "months > what? Write a number, or a value in quotes",
    "months over ten": "months > needs a number, not 'ten'",
    "months over 9, at most": "months <= what? Write a number, or a value in quotes",
    "plan is month or weekly": "plan has no value 'weekly'; it has month, One year, Two year",
    "plan is month or weekly > 5": f"no column 'weekly'; {_KNOWN}",
    "plan is one of its 0 most common values": (
        "plan has no value 'one of its 0 most common values'; it has month, One year, Two year"
    ),
    "plan == monthly": "plan has no value 'monthly'; it has month, One year, Two year",
    "ram == 32GB": "ram has no value '32GB'; it has 8GB, 16GB, 2GB, 4GB",
    "plan in month": 'write the values in brackets, as in plan in ["a", "b"]',
    'plan in ["month", "One year"': "the list of values after plan in is not closed",
    "plan in []": "plan in what? Write a number, or a value in quotes",
    "(months > 10": "a bracket is not closed in '(months > 10'",
    "length(note > 5": "write length(note), with nothing else in the brackets",
    'plan == "month" please': f"cannot read 'please'; {_WRITE}",
    "months > 10)": f"cannot read ')'; {_WRITE}",
}


@pytest.mark.parametrize("text", _REFUSED)
def test_a_refusal_says_what_to_write(text: str) -> None:
    with pytest.raises(RuleError) as refused:
        read(text, TABLE)
    assert str(refused.value) == _REFUSED[text]
    assert isinstance(refused.value, ValueError)


@pytest.mark.parametrize(
    "text",
    ['plan == "C:\\data"', 'note contains "not\tnow!"', 'plan == "One\nyear"', "(" * 500],
    ids=["a stray backslash", "a tab", "a line break", "brackets only"],
)
def test_a_refusal_is_never_an_error_of_python(text: str) -> None:
    with contextlib.suppress(RuleError):
        read(text, TABLE)


def test_an_empty_column_has_no_common_value() -> None:
    with pytest.raises(RuleError, match=r"^gone holds no value at all$"):
        read("gone is one of its 3 most common values", pd.DataFrame({"gone": [None, " "]}))


def test_a_backslash_that_escapes_nothing_is_one_of_the_value() -> None:
    frame = pd.DataFrame({"folder": ["C:\\data", "C:"]})
    assert read('folder == "C:\\data"', frame).mask(frame).tolist() == [True, False]


@pytest.mark.parametrize(
    ("text", "holds"),
    [
        (" and ".join(["months > 5"] * 8), lambda r: r.months > 5),
        (" or ".join(["months > 5"] * 8), lambda r: r.months > 5),
        (
            "(months > 60 or months < 2 or plan is empty) and (paid == true or paid == false)",
            lambda r: (
                (r.months > 60 or r.months < 2 or _text(r.plan) == "") and r.paid in (True, False)
            ),
        ),
        ("months > 5".ljust(500), lambda r: r.months > 5),
    ],
    ids=["8 and", "8 or", "5 in brackets", "500 letters"],
)
def test_a_rule_can_have_8_conditions_and_500_letters(
    text: str, holds: Callable[[Any], bool]
) -> None:
    held = [holds(row) for row in TABLE.itertuples(index=False)]
    rule = read(text, TABLE)
    assert rule.mask(TABLE).tolist() == held
    # Brackets print as more conditions than were typed.
    assert read(str(rule), TABLE, saved=True) == rule


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (" and ".join(["months > 5"] * 9), "too many conditions; use at most 8"),
        (" or ".join(["months > 5"] * 9), "too many conditions; use at most 8"),
        ("months over 5" + ", at most 60" * 8, "too many conditions; use at most 8"),
        (
            "months > 5".ljust(501),
            'a rule is at most 500 letters; write one such as Contract == "One year" and'
            " tenure > 55",
        ),
    ],
    ids=["9 and", "9 or", "9 of one column", "501 letters"],
)
def test_a_longer_rule_is_refused_in_words(text: str, why: str) -> None:
    with pytest.raises(RuleError) as refused:
        read(text, TABLE)
    assert str(refused.value) == why


_NUMBERS = (
    ["months", "`months`", "length(note)", "words( plan )", "ram"],
    ["<", "<=", ">", ">="],
    ["10", "1,200", "-2.5", "16GB", "1e3"],
)
_WORDS = (["plan", "note", '"ram"'], ["contains", "has word"], ["year", '"a.b"', "'not now'"])
_VALUES = (["plan", "`plan`"], ["==", "!=", "=", "is", "is not"], ["month", '"One year"', "empty"])
_LISTS = (["plan"], ["in", "not in"], ['["month", "One year"]', "(month, Two year)"])
_CELLS = (["plan", "months", "note"], ["is empty", "is not empty"], [""])
_SPOKEN = (["months", "ram"], ["over", "is under", "at most"], ["10", "1,200, at least 5", "9, <"])
_COMMON = (["plan", "months"], ["is", "is not"], ["one of its 2 most common values"])
_SEVERAL = (["plan"], ["is", "is not"], ["month or One year", "Two year, month", "month or"])
_KINDS = [_NUMBERS, _WORDS, _VALUES, _LISTS, _CELLS, _SPOKEN, _COMMON, _SEVERAL]
_SYMBOLS = [*"()[]\"'`,\\&|{}$*.-=<>\n\t\0", "%s", "\u00e9", "\u8fd4", "\u202e", "\U0001f642"]
_PIECES = [*(piece for kind in _KINDS for pieces in kind for piece in pieces), *_SYMBOLS]


def _any_text(rng: random.Random) -> str:
    """Loose pieces, one piece up to the last letter, or a rule, most times with a slip in it."""
    sort = rng.random()
    if sort < 0.02:
        return ((rng.choice(_PIECES) or "(") * 500)[:500]
    if sort < 0.9:
        loose = rng.choices(_PIECES, k=rng.randint(1, 14))
        return "".join(piece + rng.choice(("", " ")) for piece in loose)
    said: list[str] = []
    for _ in range(rng.randint(1, 3)):
        said += [*map(rng.choice, rng.choice(_KINDS)), rng.choice(("and", "or"))]
    said.pop()
    if rng.random() < 0.6:
        at = rng.randrange(len(said))
        quoted = f'"{"".join(rng.choices(_PIECES, k=2))}"'
        said[at] = rng.choice((rng.choice(_PIECES), quoted, f"({said[at]}", f"{said[at]})", ""))
    return " ".join(said)


@functools.cache
def _made_of_any_text() -> tuple[list[Rule], list[str]]:
    """What the reader makes of 20,000 texts, the same ones on every run: the rules, and what
    is neither a rule nor a refusal."""
    rng = random.Random(0)
    rules, neither = [], []
    for _ in range(20_000):
        text = _any_text(rng)
        try:
            rules.append(read(text, TABLE))
        except Exception as error:
            if type(error) not in (RuleError, NoValueError) or not str(error):
                neither.append(f"{type(error).__name__}: {text[:60]!r}")
    return list(dict.fromkeys(rules)), neither


def test_a_refusal_of_a_value_says_which_it_is_and_of_which_column() -> None:
    with pytest.raises(NoValueError) as refused:
        read("plan == monthly", TABLE)
    assert (refused.value.column, refused.value.value) == ("plan", "monthly")


def test_a_line_break_in_a_name_or_a_value_can_be_typed_as_a_blank() -> None:
    table = pd.DataFrame({"plan\r\n(of  a year)": ["one\nyear", "month"], "plan": [1.0, 2.0]})
    wanted = Rule(((Test("plan\r\n(of  a year)", "==", ("one\nyear",)),),))
    for text in (
        'plan (of a year) == "one year"',
        "`Plan (of a year)` is One Year",
        "`plan\r\n(of  a year)` == one\nyear",
        str(wanted),
    ):
        assert read(text, table) == wanted
    assert read("plan > 1", table) == Rule(((Test("plan", ">", (1.0,)),),))


@pytest.mark.parametrize(
    ("names", "typed", "meant"),
    [
        ((" lead", "lead"), "lead over 5", "lead"),
        (("lead", " lead"), " lead over 5", "lead"),
        (("lead", " lead"), "` lead` over 5", " lead"),
        ((" lead", "Lead"), "lead over 5", " lead"),
        ((" lead", "Lead"), "Lead over 5", "Lead"),
        ((" lead",), "LEAD over 5", " lead"),
        (("lead", "lead\ntime"), "lead time over 5", "lead\ntime"),
        (("lead", "Lead"), "lead over 5", "lead"),
        (("Lead", "lead"), "lead over 5", "lead"),
    ],
)
def test_of_two_columns_that_differ_in_a_blank_or_capitals_the_one_typed_is_meant(
    names: tuple[str, ...], typed: str, meant: str
) -> None:
    table = pd.DataFrame({name: [1.0, 9.0] for name in names})
    assert read(typed, table) == Rule(((Test(meant, ">", (5.0,)),),))


def test_any_text_is_a_rule_or_a_refusal() -> None:
    rules, neither = _made_of_any_text()
    assert len(rules) > 300
    assert not neither


def test_a_rule_read_from_any_text_can_be_used_and_saved() -> None:
    rules, _ = _made_of_any_text()
    conditions = dict.fromkeys(test for rule in rules for way in rule.ways for test in way)
    assert {test.mask(TABLE).shape for test in conditions} == {(len(TABLE),)}
    another = []
    for rule in rules:
        with contextlib.suppress(RuleError):
            if read(str(rule), TABLE) == rule:
                continue
        another.append(str(rule))
    assert not another


# ─── Never run ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('touch made')",
        "months > 5 and __import__('os').system('touch made')",
        "months > __import__('pathlib').Path('made').touch()",
        "months == open('made', 'w')",
        "open('made', 'w')",
        "plan in [open('made', 'w')]",
        "length(open('made', 'w')) > 1",
        "plan == month or exec(\"open('made', 'w')\")",
        "`months` > @open('made', 'w')",
    ],
)
def test_no_rule_is_ever_run_as_code(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    before = TABLE.copy()
    with pytest.raises(RuleError):
        read(text, TABLE)
    # In quotes it is a value like any other.
    cells = pd.DataFrame({"note": [text, "month", None]})
    assert read(str(listed("note", [text])), cells).mask(cells).tolist() == [True, False, False]
    assert not list(tmp_path.iterdir())
    pd.testing.assert_frame_equal(TABLE, before)
