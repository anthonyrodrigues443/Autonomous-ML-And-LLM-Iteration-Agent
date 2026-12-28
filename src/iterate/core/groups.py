"""A group of records as a rule in plain text, read here and never run as code.

    Contract in ["One year", "Two year"]
    tenure > 55 and InternetService == "DSL"
    length(tweet) > 140 or tweet has word "not"
    Income is empty

or in the words a screen has for it:

    Contract is One year or Two year
    tenure over 10, at most 29 and InternetService is not DSL

A column is matched against the table's own and a value against the ones the column holds,
so a slip is refused with what to write. A rule reads back as the text it prints. An empty
cell matches ``is empty`` and nothing else."""

from __future__ import annotations

import contextlib
import itertools
import json
import re
from dataclasses import dataclass
from difflib import get_close_matches
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence

MOST_TESTS = 8
LONGEST = 500
EXAMPLE = 'Contract == "One year" and tenure > 55'
_NUMBER_IN = re.compile(r"^\s*[^\d\-+.]{0,3}\s*([-+]?\d+(?:[.,]\d+)*(?:e[-+]?\d+)?)\s*\D{0,12}$")
# A number as it is typed: with commas, a currency or a unit, and nothing else around it.
_TYPED = re.compile(
    r"[$€£¥₹]?\s*([-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)"
    r"\s*(?P<unit>[^\d\s<>=!&|,;#]{0,12})",
    re.I,
)
# What a number is multiplied by where one of these stands behind it.
_TIMES = (
    dict.fromkeys(("k", "thousand"), 1e3)
    | dict.fromkeys(("lakh", "lakhs", "lac", "lacs"), 1e5)
    | dict.fromkeys(("mn", "million"), 1e6)
    | dict.fromkeys(("cr", "crore", "crores"), 1e7)
    | dict.fromkeys(("bn", "billion"), 1e9)
)
# These can be a unit too: 5m is five metres, 5l is five litres.
_CAN_BE = {"l": 1e5, "m": 1e6, "b": 1e9}
_OF = re.compile(r"(length|words)\s*\(\s*", re.I)
# A comparison in words, the first of each sign as a screen writes it.
_IN_WORDS = {
    ">": ("over", "above", "more than", "greater than"),
    "<": ("under", "below", "less than", "fewer than"),
    ">=": ("at least",),
    "<=": ("at most", "up to"),
}
_COMPARED = "|".join(
    rf"{words}\b".replace(" ", r"\s+") for each in _IN_WORDS.values() for words in each
)
_OP = re.compile(
    r"\s*(==|!=|>=|<=|=|>|<|is\s+not\s+empty\b|is\s+empty\b|is\s+not\b|is\b|not\s+in\b|in\b"
    rf"|contains\b|has\s+(?:the\s+)?word\b|{_COMPARED})\s*",
    re.I,
)
# What follows "is" or a first comparison of the same column: "is over 10", ", at most 29".
_ORDERED = re.compile(rf"({_COMPARED})\s*", re.I)
_ALSO = re.compile(rf"\s*(?:,|,?\s*(?:and|but)\b)\s*(?={_COMPARED}|[<>])", re.I)
_MORE = re.compile(r"\s*(?:,\s*or\b|,|or\b)\s*", re.I)
_COMMON = re.compile(r"\s*is\s+(not\s+)?one\s+of\s+its\s+(\d+)\s+most\s+common\s+values\b", re.I)
_THOUSANDS = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![.,]?\d)")
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"|\'([^\']*)\'')
_BARE = re.compile(r"[^\s\"'()\[\],]+(?:\s+(?!(?:and|or)\b|&|\|)[^\s\"'()\[\],]+)*", re.I)
# What follows a column in a rule as it is written, where a name of one word stands bare.
_WRITTEN = re.compile(
    r'\)| (?:(?:[=!<>]=|[<>]|contains|has word) ["\d-]|(?:not )?in \['
    r"|is (?:not )?empty(?= and | or |\)|$))"
)
_AND = re.compile(r"\s*(?:and\b|&&?)\s*", re.I)
_OR = re.compile(r"\s*(?:or\b|\|\|?)\s*", re.I)
_SAME = {"=": "==", "is": "==", "is not": "!=", "has the word": "has word"} | {
    words: sign for sign, each in _IN_WORDS.items() for words in each
}
_ORDER = tuple(_IN_WORDS)
# What a cell with nothing in it gets called where ``is empty`` is meant.
_NOTHING = ("empty", "missing", "nan", "null", "none")


class RuleError(ValueError):
    """The rule cannot be read; the message says why and what to write."""


class NoValueError(RuleError):
    """A column of texts does not hold ``value``. The message names the most common it holds."""

    def __init__(self, column: str, value: str, known: str) -> None:
        super().__init__(f"{column} has no value {value!r}; it has {known}")
        self.column, self.value = column, value


@dataclass(frozen=True)
class Test:
    """One condition on one column. ``values``: numbers for a column of numbers, a length
    or an order, else texts. ``of``: length or words, of the cell."""

    column: str
    op: str
    values: tuple[str, ...] | tuple[float, ...] = ()
    of: str = ""

    def __str__(self) -> str:
        name = self.column if re.fullmatch(r"\w+", self.column) else f"`{self.column}`"
        name = f"{self.of}({name})" if self.of else name
        said = [
            _written(v) if isinstance(v, float) else json.dumps(v, ensure_ascii=False)
            for v in self.values
        ]
        listed = f"[{', '.join(said)}]" if self.op in ("in", "not in") else "".join(said)
        return f"{name} {self.op} {listed}".rstrip()

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """The rows it holds. A column of texts is read a distinct cell at a time."""
        cells = frame[self.column]
        if is_numeric_dtype(cells) and not is_bool_dtype(cells):
            return self._holds(cells)
        codes, distinct = pd.factorize(cells, use_na_sentinel=False)
        return np.asarray(self._holds(pd.Series(distinct))[codes], dtype=bool)

    def _holds(self, cells: pd.Series) -> np.ndarray:
        numbers_only = is_numeric_dtype(cells) and not is_bool_dtype(cells)
        by_number = not self.of and (not self.values or isinstance(self.values[0], float))
        text = pd.Series("x", cells.index) if numbers_only and by_number else _text(cells)
        empty = cells.isna() | (text == "")
        if self.op == "is empty":
            return np.asarray(empty, dtype=bool)
        if self.op == "is not empty":
            return np.asarray(~empty, dtype=bool)
        if self.of:
            cells = text.str.len() if self.of == "length" else text.str.split().str.len()
        first = self.values[0]
        if isinstance(first, float):
            numbers = _numbers(cells)
            hit = {
                "<": numbers < first,
                "<=": numbers <= first,
                ">": numbers > first,
                ">=": numbers >= first,
            }.get(self.op, numbers.isin(self.values))
        elif self.op == "contains":
            hit = text.str.contains(first, case=False, regex=False)
        elif self.op == "has word":
            hit = text.str.contains(rf"(?<!\w){re.escape(first)}(?!\w)", case=False, regex=True)
        else:
            hit = text.isin(self.values)
        if self.op in ("!=", "not in"):
            hit = ~hit
        return np.asarray(hit & ~empty, dtype=bool)


def _written(number: float) -> str:
    """The number in few digits where that is still the same number, else in all of them."""
    number += 0.0  # A rounded column holds minus zeros.
    short = f"{number:.10g}"
    return short if float(short) == number else repr(float(number))


def _text(cells: pd.Series) -> pd.Series:
    return cells.astype(str).str.strip()


def _some(names: Sequence[str], most: int) -> str:
    """The first names, and how many more there are."""
    more = f" and {len(names) - most:,} more" if len(names) > most else ""
    return f"{', '.join(names[:most])}{more}"


def on_one_line(text: str) -> str:
    """A name or a value as a line shows it: the head of a column can hold a line break."""
    return " ".join(text.split())


@dataclass(frozen=True)
class Rule:
    """True where every test of one of its ways holds."""

    ways: tuple[tuple[Test, ...], ...]

    def __str__(self) -> str:
        return " or ".join(" and ".join(map(str, tests)) for tests in self.ways)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """The rows the rule holds, in the frame's order."""
        seen: dict[Test, np.ndarray] = {}
        for test in itertools.chain(*self.ways):
            if test not in seen:
                seen[test] = test.mask(frame)
        ways = [np.all([seen[test] for test in tests], axis=0) for tests in self.ways]
        return np.asarray(np.any(ways, axis=0), dtype=bool)


def as_numbers(cells: pd.Series) -> pd.Series:
    """The cells as numbers; ``16GB`` and ``2.5kg`` read as 16 and 2.5 where nine in ten do."""
    plain = pd.to_numeric(cells, errors="coerce").astype(float)
    filled = int(cells.notna().sum())
    if plain.notna().sum() >= 0.9 * filled:
        return plain
    unit = _numbers(cells)
    return unit if unit.notna().sum() >= 0.9 * filled else plain


def _numbers(cells: pd.Series) -> pd.Series:
    """Each cell's own number, with a unit or without, whatever the other cells hold: a rule
    reads the same cell alike in every file."""
    plain = pd.to_numeric(cells, errors="coerce").astype(float)
    if plain.notna().equals(cells.notna()):
        return plain
    found = cells.astype(str).str.extract(_NUMBER_IN)[0].str.replace(",", "")
    unit = pd.to_numeric(found, errors="coerce").where(cells.notna()).astype(float)
    return plain.fillna(unit)


_Ways = tuple[tuple[Test, ...], ...]


def read(text: str, frame: pd.DataFrame, *, saved: bool = False) -> Rule:
    """The rule ``text`` spells, its columns and values as ``frame`` has them. ``saved``: one
    that code wrote, which may be longer than a person or a model may type."""
    if len(str(text)) > LONGEST and not saved:
        raise RuleError(f"a rule is at most {LONGEST} letters; write one such as {EXAMPLE}")
    left = itertools.repeat(None) if saved else iter([None] * MOST_TESTS)
    try:
        ways, rest = _any(str(text).strip(), frame, left)
    except RecursionError:
        raise RuleError(f"too many brackets; write a rule such as {EXAMPLE}") from None
    if rest.strip():
        raise RuleError(f"cannot read {rest.strip()[:60]!r}; write a rule such as {EXAMPLE}")
    return Rule(ways)


def _spend(left: Iterator[None]) -> None:
    if next(left, "none left") is not None:
        raise RuleError(f"too many conditions; use at most {MOST_TESTS}")


def _any(text: str, frame: pd.DataFrame, left: Iterator[None]) -> tuple[_Ways, str]:
    """``left``: one item for each condition the rule may still have."""
    ways, text = _all(text, frame, left)
    while (joined := _OR.match(text)) is not None:
        more, text = _all(text[joined.end() :], frame, left)
        ways += more
    return ways, text


def _all(text: str, frame: pd.DataFrame, left: Iterator[None]) -> tuple[_Ways, str]:
    ways, text = _one(text, frame, left)
    while (joined := _AND.match(text)) is not None:
        more, text = _one(text[joined.end() :], frame, left)
        if len(ways) * len(more) > 2**MOST_TESTS:
            raise RuleError(f"too many conditions; use at most {MOST_TESTS}")
        ways = tuple(a + b for a, b in itertools.product(ways, more))
    return ways, text


def _one(text: str, frame: pd.DataFrame, left: Iterator[None]) -> tuple[_Ways, str]:
    text = text.lstrip()
    if text.startswith("("):
        ways, rest = _any(text[1:], frame, left)
        if not rest.lstrip().startswith(")"):
            raise RuleError(f"a bracket is not closed in {text[:60]!r}")
        return ways, rest.lstrip()[1:]
    _spend(left)
    of = ""
    if (function := _function(text, frame)) is not None:
        of, text = function[1].lower(), text[function.end() :]
    column, text = _column(text, frame)
    if of:
        if not text.lstrip().startswith(")"):
            raise RuleError(f"write {of}({column}), with nothing else in the brackets")
        text = text.lstrip()[1:]
    elif (most := _COMMON.match(text)) is not None and int(most[2]):
        top = by_count(frame[column])[: int(most[2])]
        if not top:
            raise RuleError(f"{column} holds no value at all")
        return listed(column, top, out=bool(most[1])).ways, text[most.end() :]
    found = _OP.match(text)
    if found is None:
        raise RuleError(
            f"after {column} write ==, !=, <, <=, >, >=, in, contains, has word or is empty"
        )
    op, text = " ".join(found[1].lower().split()), text[found.end() :]
    order = _ORDERED.match(text) if op == "is" else None
    # "over 50" can be a value of the column too.
    if order is not None and (of or not _own(text, frame[column])):
        op, text = " ".join(order[1].lower().split()), text[order.end() :]
    op = _SAME.get(op, op)
    if op.endswith("empty"):
        return ((Test(column, op),),), text
    said, text = _values(text, column, op, of, frame)
    if len(said) > 1 and op not in ("in", "not in"):
        if op not in ("==", "!="):
            raise RuleError(f"write one value after {column} {op}, not {len(said)}")
        op = "in" if op == "==" else "not in"
    if op in ("==", "!=") and said[0].lower() in _NOTHING and not of:
        held = frame[column].dropna().astype(str).str.strip().str.lower()
        if not held.eq(said[0].lower()).any():
            return ((Test(column, "is empty" if op == "==" else "is not empty"),),), text
    tests = [_checked(column, op, said, of, frame)]
    while op in _ORDER and (more := _ALSO.match(text)) is not None:
        rest = text[more.end() :]
        found = _OP.match(rest)
        if found is None or _a_test(rest, frame):
            break
        _spend(left)
        op, rest = " ".join(found[1].lower().split()), rest[found.end() :]
        op = _SAME.get(op, op)
        said, text = _values(rest, column, op, of, frame)
        tests.append(_checked(column, op, said, of, frame))
    return (tuple(tests),), text


def _function(text: str, frame: pd.DataFrame) -> re.Match[str] | None:
    """The start of ``length(column)``. A column of its own can be called "length (cm)"."""
    found = _OF.match(text)
    if found is not None:
        with contextlib.suppress(RuleError):
            rest = _column(text, frame)[1]
            return None if _OP.match(rest) is not None else found
    return found


def _a_test(text: str, frame: pd.DataFrame) -> bool:
    """Whether a condition of its own starts here."""
    if text.startswith("(") or _function(text, frame) is not None:
        return True
    with contextlib.suppress(RuleError):
        rest = _column(text, frame)[1]
        return _OP.match(rest) is not None
    return False


def _column(text: str, frame: pd.DataFrame) -> tuple[str, str]:
    quote = text[:1] if text[:1] in "`\"'" else ""
    body = text[1:] if quote else text
    names = [str(c) for c in frame.columns]
    bare = re.match(r"\w+", text)
    if bare is not None and bare[0] in names and _WRITTEN.match(text, bare.end()):
        return bare[0], text[bare.end() :]
    written = dict.fromkeys((shown, name) for name in names for shown in (name, on_one_line(name)))

    def order(one: tuple[str, str]) -> tuple[int, bool, bool]:
        """The longest first. Of names that differ in capitals or blanks alone, the one typed."""
        shown, name = one
        return -len(shown), body[: len(shown)] != shown, shown != name

    for shown, name in sorted(filter(all, written), key=order):
        rest = body[len(shown) :]
        fits = rest.startswith(quote) if quote else not re.match(r"\w", rest)
        if fits and body[: len(shown)].lower() == shown.lower():
            return name, rest[1:] if quote else rest
    said = body.split(quote)[0] if quote else re.split(r"[\s=<>!)]", body, maxsplit=1)[0]
    near = get_close_matches(said, names, n=1)
    known = f"did you mean {near[0]}?" if near else f"the columns are {_some(names, 12)}"
    raise RuleError(f"no column {said!r}; {known}")


def _own(text: str, cells: pd.Series) -> str:
    """The longest value of a column of texts that ``text`` starts with, as it is typed there:
    a value can hold a comma, a bracket or an "or"."""
    if is_numeric_dtype(cells) and not is_bool_dtype(cells):
        return ""
    fits = (
        text[: len(value)]
        for value in _text(cells.dropna()).unique()
        if value.lower() == text[: len(value)].lower()
        and re.match(r"$|[\s,)&|]", text[len(value) :])
    )
    return max(fits, key=len, default="")


def _values(text: str, column: str, op: str, of: str, frame: pd.DataFrame) -> tuple[list[str], str]:
    """The values after the operator, and what follows them. After ``==`` or ``!=`` there can be
    more than one with no brackets: "One year or Two year"."""
    if op in ("==", "!=") and not of and (own := _own(text, frame[column])):
        return _and_more([own], text[len(own) :], column, op, of, frame)
    listed = text[:1] in "[(" and text[:1] != ""
    if op in ("in", "not in") and not listed:
        raise RuleError(f'write the values in brackets, as in {column} {op} ["a", "b"]')
    text = text[1:].lstrip() if listed else text
    said: list[str] = []
    while (
        found := (None if listed else _THOUSANDS.match(text))
        or _QUOTED.match(text)
        or _BARE.match(text)
    ) is not None:
        if found.re is _QUOTED:
            said.append(_unquoted(found[1]) if found[1] is not None else found[2])
        else:
            said.append(found[0])
        text = text[found.end() :].lstrip() if listed else text[found.end() :]
        if not listed:
            break
        text = text[1:].lstrip() if text.startswith(",") else text
    if listed:
        if text[:1] not in ("]", ")") or not text:
            raise RuleError(f"the list of values after {column} {op} is not closed")
        text = text[1:]
    said = [value.strip() for value in said]
    if not said or not all(said):
        raise RuleError(f"{column} {op} what? Write a number, or a value in quotes")
    if op in ("==", "!=") and not listed:
        return _and_more(said, text, column, op, of, frame)
    return said, text


def _and_more(
    said: list[str], text: str, column: str, op: str, of: str, frame: pd.DataFrame
) -> tuple[list[str], str]:
    """``said`` with the values that follow it after an "or" or a comma."""
    more = _MORE.match(text)
    if more is None:
        return said, text
    rest = text[more.end() :]
    if _a_test(rest, frame):
        return said, text
    if of or not _own(rest, frame[column]):
        # A column that is not there, or nothing at all: what is wrong with it is said there.
        first = re.match(r"[^\s=<>!]+", rest)
        if first is None or _OP.match(rest, first.end()) is not None:
            return said, text
    others, text = _values(rest, column, op, of, frame)
    return [*said, *others], text


def _unquoted(text: str) -> str:
    """The text between two quote marks; a backslash that escapes nothing is one of its own."""
    try:
        return str(json.loads(f'"{text}"', strict=False))
    except json.JSONDecodeError:
        return text


def _checked(column: str, op: str, said: list[str], of: str, frame: pd.DataFrame) -> Test:
    cells = frame[column]
    numeric = bool(of) or (is_numeric_dtype(cells) and not is_bool_dtype(cells))
    name = f"{of}({column})" if of else column
    if op in ("contains", "has word"):
        if numeric:
            raise RuleError(f"{name} is a number, so it holds no words; use < or >")
        return Test(column, op, (said[0],))
    if of or op in _ORDER or numeric:
        if not of and not as_numbers(cells).notna().any():
            raise RuleError(f"{column} holds words, so it has no order; use == or length({column})")
        numbers = []
        for value in said:
            number = _typed_number(value, in_full=numeric)
            if not isfinite(number):
                raise RuleError(f"{name} {op} needs a number, not {value!r}")
            numbers.append(number if of or op in _ORDER else _as_held(number, cells))
        return Test(column, op, tuple(numbers), of)
    texts = _text(cells.dropna())
    counts = texts[texts != ""].value_counts()
    spelled = {on_one_line(str(value)).lower(): str(value) for value in counts.index[::-1]}
    values: list[str] = []
    for value in said:
        as_held = value if value in counts.index else spelled.get(value.lower())
        if as_held is None:
            raise NoValueError(column, value, _some([*map(str, counts.index)], 8))
        values.append(as_held)
    return Test(column, op, tuple(dict.fromkeys(values)))


def _typed_number(value: str, *, in_full: bool) -> float:
    """The number these words name, infinity where they name none. ``in_full``: 5k is 5,000,
    and not the 5 that a column of texts like "5k" is read as."""
    found = _TYPED.fullmatch(value)
    if found is None:
        return float("inf")
    number, unit = float(found[1].replace(",", "")), found["unit"].lower()
    if in_full and unit in _CAN_BE:
        both = f"{plain(number)} or {plain(round(number * _CAN_BE[unit], 6))}"
        raise RuleError(f"{value!r} can be {both}; write the number in full")
    return round(number * _TIMES[unit], 6) if in_full and unit in _TIMES else number


def _as_held(number: float, cells: pd.Series) -> float:
    """The number of the column that a screen writes as this one: 1/3 for 0.333333."""
    if float(plain(number, year=True)) != number or (cells == number).any():
        return number
    near = cells[np.isclose(cells, number, rtol=1e-5, atol=0)].unique()
    return next((float(own) for own in near if plain(float(own)) == plain(number)), number)


def by_count(cells: pd.Series) -> list[str] | list[float]:
    """The different values of a column, the most common first."""
    number = is_numeric_dtype(cells) and not is_bool_dtype(cells)
    filled = cells.dropna()
    if number:
        filled = filled[np.isfinite(filled)]
        filled = filled.mask(filled == 0, 0)  # a minus zero, too
    text = filled.astype(str).str.strip()
    counts = text[text != ""].value_counts()
    return [float(value) for value in counts.index] if number else list(counts.index)


def in_words(rule: Rule, years: Collection[str] = ()) -> str:
    """The rule as a screen says it, which ``read`` takes back. ``years``: the columns whose
    numbers are written with no comma."""
    return " or ".join(" and ".join(_way_in_words(way, years)) for way in rule.ways)


def _way_in_words(way: tuple[Test, ...], years: Collection[str]) -> Iterator[str]:
    for same, tests in itertools.groupby(way, key=lambda t: (t.column, t.of, t.op in _ORDER)):
        column, of, ordered = same
        name = f"{of}({column})" if of else column
        said = [_test_in_words(test, column in years) for test in tests]
        yield from [f"{name} {', '.join(said)}"] if ordered else (f"{name} {one}" for one in said)


def _test_in_words(test: Test, year: bool) -> str:
    values = " or ".join(plain(value, year) for value in test.values)
    if test.op in _ORDER:
        return f"{_IN_WORDS[test.op][0]} {values}"
    said = {"==": "is", "in": "is", "!=": "is not", "not in": "is not"}.get(test.op, test.op)
    return f"{said} {values}".rstrip()


def plain(value: str | float, year: bool = False) -> str:
    """A value as a person writes it: a whole or a large number in full, any other in six
    figures, a year with no comma."""
    if not isinstance(value, float):
        return str(value)
    value += 0.0
    in_full = (value.is_integer() or abs(value) >= 1e5) and abs(value) < 1e21
    text = f"{value:,.0f}" if in_full else f"{value:,.6g}"
    return text.replace(",", "") if year else text


def listed(column: str, values: Sequence[str] | Sequence[float], *, out: bool = False) -> Rule:
    """The rule for one or more values of a column, or for every filled cell but them."""
    one = len(values) == 1
    op = ("!=" if out else "==") if one else ("not in" if out else "in")
    return Rule(((Test(column, op, tuple(values)),),))  # type: ignore[arg-type]
