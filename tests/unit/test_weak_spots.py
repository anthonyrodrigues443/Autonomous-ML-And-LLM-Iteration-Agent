"""Where the base goes wrong and is not just unlucky, whom a new best costs records, and the
columns the base itself is given. Most bases here are made up: they miss the rows a test says."""

from __future__ import annotations

import functools
import json
import math
import os
import warnings
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.metrics import log_loss

from iterate.adapters.data.tabular import dataset_from_frames, split_frame
from iterate.core import codegen, evals
from iterate.core import weak_spots as ws
from iterate.core.groups import Rule, listed, read
from iterate.targets import model as base_model
from iterate.targets.model import ModelTarget
from tests.unit import evals_fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit


# ─── a base that misses what a test says ─────────────────────────────────────


def _dealt(shares: Any, seed: int = 0) -> np.ndarray:
    """The rows a base gets wrong, at random: of those with a share of 0.2 a fifth, to the row."""
    rng, shares = np.random.default_rng(seed), np.asarray(shares)
    wrong = np.zeros(len(shares), dtype=bool)
    for share in np.unique(shares):
        rows = rng.permutation(np.flatnonzero(shares == share))
        wrong[rows[: round(share * len(rows))]] = True
    return wrong


def _asked(data: TabularDataset, wrong: np.ndarray) -> ws.First:
    """What a base says that gets these training rows wrong and no others."""
    truth = data.train_target.astype(str).to_numpy(dtype=object)
    labels = sorted(set(truth))
    other = dict(zip(labels, labels[1:] + labels[:1], strict=True))
    said = np.where(wrong, np.array([other[t] for t in truth], dtype=object), truth)
    odds = pd.DataFrame(1 / len(labels), index=range(len(truth)), columns=labels)
    return ws.First(said, truth, odds, np.arange(len(truth)))


def _is(data: TabularDataset, label: str = "yes") -> np.ndarray:
    return (data.train_target == label).to_numpy()


def _mostly_yes(train: pd.DataFrame, holdout: pd.DataFrame) -> TabularDataset:
    """These rows, all "yes" but the last 20: too few of a label to look for its groups."""
    sides = [side.assign(y=["yes"] * (len(side) - 20) + ["no"] * 20) for side in (train, holdout)]
    return dataset_from_frames(*sides, "y")


def _words(spots: Sequence[ws.Spot]) -> list[str]:
    return [spot.words for spot in spots if spot.label == "yes"]


@functools.cache
def _shop() -> TabularDataset:
    """A column of every kind that can name a group."""

    def side(rows: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        shops = [f"s{i:02}" for i in range(12)] + [f"t{i:02}" for i in range(40)]
        return pd.DataFrame(
            {
                "city": rng.choice(list("abcdefghij"), rows),
                "shop": rng.choice(shops, rows, p=[0.06] * 12 + [0.007] * 40),
                "age": 20 + 5 * (rng.permutation(rows) % 13),
                "income": np.where(rng.random(rows) < 0.2, np.nan, rng.normal(50, 10, rows)),
            }
        )

    return _mostly_yes(side(1200, 0), side(600, 1))


# ─── the groups it finds ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("words", "where"),
    [
        ("city is b", lambda x: x["city"] == "b"),
        ("shop is not one of its 12 most common values", lambda x: x["shop"].str.startswith("t")),
        ("income is empty", lambda x: x["income"].isna()),
        ("age at most 35", lambda x: x["age"] <= 35),
        ("age over 50", lambda x: x["age"] > 50),
        ("age over 35, at most 50", lambda x: (x["age"] > 35) & (x["age"] <= 50)),
    ],
    ids=["a value", "the rest", "empty", "a quarter", "a half", "between"],
)
def test_a_planted_weakness_is_found(
    words: str, where: Callable[[pd.DataFrame], pd.Series]
) -> None:
    data, yes = _shop(), _is(_shop())
    inside = where(data.train_features).to_numpy() & yes
    wrong = _dealt(np.where(inside, 0.6, 0.2), seed=1)
    (spot,) = ws.find(data, _asked(data, wrong))
    assert (spot.label, spot.words) == ("yes", words)
    assert np.array_equal(spot.rule.mask(data.train_features) & yes, inside)
    held = where(data.test_features) & (data.test_target == "yes")
    assert (spot.records, spot.holdout) == (inside.sum(), held.sum())
    assert spot.here == pytest.approx(wrong[inside].mean())
    assert spot.elsewhere == pytest.approx(wrong[yes & ~inside].mean())

    # 9 points more missed: past any luck, and too little to name.
    assert ws.find(data, _asked(data, _dealt(np.where(inside, 0.11, 0.02)))) == []


@functools.cache
def _sizes() -> TabularDataset:
    """Each of 100 sizes on as many rows."""
    sides = [np.random.default_rng(n).permutation(1200) % 100 for n in (0, 1)]
    return _mostly_yes(*(pd.DataFrame({"size": side}) for side in sides))


def _evenly(data: TabularDataset, twelfths: Any) -> ws.First:
    """A base that misses this many of each 12 rows of a size, so no part is weaker by luck."""
    size, yes = data.train_features["size"], _is(data)
    place = size[yes].groupby(size[yes]).cumcount().reindex(size.index, fill_value=12)
    return _asked(data, (place < twelfths).to_numpy())


@pytest.mark.parametrize(
    ("words", "missed"),
    [("size over 95", 7), ("size over 90", 5), ("size at most 5", 7), ("size at most 10", 5)],
    ids=["last twentieth", "last tenth", "first twentieth", "first tenth"],
)
def test_the_end_of_a_number_is_named_where_no_quarter_is_weak(words: str, missed: float) -> None:
    data = _sizes()
    rule = read(words, data.train_features)
    there = rule.mask(data.train_features)
    (spot,) = ws.find(data, _evenly(data, np.where(there, missed, 3)))
    assert (spot.words, spot.rule, spot.label) == (words, rule, "yes")
    assert spot.records == (there & _is(data)).sum()

    # With the rest of its quarter weak as well, the end alone would leave most of the misses out.
    size = data.train_features["size"]
    around = size > 74 if "over" in words else size <= 25
    (spot,) = ws.find(data, _evenly(data, np.select([there, around], [11, 6], 3)))
    assert np.array_equal(spot.rule.mask(data.train_features), around)


def test_luck_gets_to_pick_the_ends_of_a_number_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each number adds four groups, and the best of more groups is a luckier one."""
    given: list[str] = []
    by_luck = ws._Marks.by_luck

    def asked(marks: Any, groups: list[tuple[Rule, str]], *rest: Any) -> np.ndarray:
        given.extend(words for _, words in groups)
        return by_luck(marks, groups, *rest)

    monkeypatch.setattr(ws._Marks, "by_luck", asked)
    ws.find(_sizes(), _asked(_sizes(), _is(_sizes()) & (np.arange(1200) % 5 == 0)))
    assert given[-4:] == ["size at most 5", "size at most 10", "size over 90", "size over 95"]
    assert len(given) == 8 + 4


@pytest.mark.parametrize(
    ("shares", "words"),
    [
        ({"b": 0.62, "e": 0.58}, "city is b or e"),
        ({"b": 0.64, "e": 0.62, "h": 0.6}, "city is b or e or h"),
        ({"b": 0.64, "e": 0.62, "h": 0.6, "c": 0.5}, "city is b or e or h"),
    ],
    ids=["two", "three", "four"],
)
def test_up_to_three_weak_values_are_one_group(shares: dict[str, float], words: str) -> None:
    data = _shop()
    missed = data.train_features["city"].map(shares).fillna(0.2)
    assert _words(ws.find(data, _asked(data, _dealt(missed)))) == [words]


@pytest.mark.parametrize(
    ("records", "inside", "missed", "elsewhere", "named"),
    [
        (300, 30, 24, 27, True),
        (300, 29, 24, 27, False),
        (4000, 40, 30, 396, True),
        (4000, 39, 30, 396, False),
        (300, 150, 90, 30, True),
        (300, 151, 90, 30, False),
        (4000, 1000, 121, 60, True),
        (4000, 1000, 119, 60, False),
        (600, 100, 31, 89, True),
        (600, 100, 30, 90, False),
    ],
    ids=[
        "30 records",
        "29 records",
        "1 of 100 records",
        "fewer than 1 of 100",
        "half of the records",
        "more than half",
        "10 points worse",
        "less than 10 points",
        "3.01 standard errors",
        "2.74 standard errors",
    ],
)
def test_a_group_is_big_and_clearly_worse_or_not_named(
    records: int, inside: int, missed: int, elsewhere: int, named: bool
) -> None:
    def side(rows: int, years: int) -> pd.DataFrame:
        return pd.DataFrame({"plan": ["year"] * years + ["month"] * (rows + 20 - years)})

    data = _mostly_yes(side(records, inside), side(200, 100))
    year, yes = (data.train_features["plan"] == "year").to_numpy(), _is(data)
    shares = np.where(year, missed / inside, elsewhere / (records - inside))
    wrong = _dealt(np.where(yes, shares, 0))
    assert (wrong[year].sum(), wrong[~year].sum()) == (missed, elsewhere)
    first = _asked(data, wrong)
    assert _words(ws.find(data, first)) == ["plan is year"] * named

    # The same of a group that somebody names, not only of one that is found.
    spot = ws.measure(data, first, listed("plan", ["year"]), "yes", "")
    assert spot is not None
    assert ws.weak_test(data, first)(spot) is named


def test_what_a_column_can_name() -> None:
    """An id, a free text and a column that says one thing only name nothing."""
    frame = pd.DataFrame(
        {
            "id": range(40),
            "city": ["a"] * 20 + ["b"] * 10 + [None] * 10,
            "rooms": [1, 1, 1, 2] * 10,
            "garden": [True, False, False, False] * 10,
            "age": np.arange(40) + 20.5,
            "note": [f"note {i % 30}" for i in range(40)],
            "land": ["nl"] * 40,
            "pool": ["Y"] * 10 + [None] * 30,
        }
    )
    assert [words for _, words in ws.every_group(frame)] == [
        "city is empty",
        "city is a",
        "city is b",
        "rooms is 1",
        "rooms is 2",
        "garden is False",
        "garden is True",
        "age at most 30.25",
        "age over 30.25",
        "age at most 40",
        "age over 40",
        "age at most 49.75",
        "age over 49.75",
        "age over 30.25, at most 40",
        "age over 40, at most 49.75",
        "pool is empty",
        "pool is Y",
    ]


def test_a_large_number_is_written_out() -> None:
    frame = pd.DataFrame(
        {"branch": [1234567, 1234568, 1234569] * 40, "price": np.linspace(1e6, 9e6, 120)}
    )
    words = [words.replace(",", "") for _, words in ws.every_group(frame)]
    assert words[:5] == [
        "branch is 1234567",
        "branch is 1234568",
        "branch is 1234569",
        "price at most 3000000",
        "price over 3000000",
    ]


@pytest.mark.parametrize(
    ("cells", "said"),
    [
        ([1234567] * 9 + [1234567.8] * 6, ["is 1,234,567", "is 1,234,568"]),
        ([0.1234567] * 9 + [12345.678] * 6, ["is 0.123457", "is 12,345.7"]),
        ([1800] * 9 + [2015] * 6 + [2100] * 3, ["is 1800", "is 2015", "is 2100"]),
        ([1799] * 9 + [2015] * 6, ["is 1,799", "is 2,015"]),
        ([2101] * 9 + [2015] * 6, ["is 2,101", "is 2,015"]),
        ([2015.5] * 9 + [2015] * 6, ["is 2,015.5", "is 2,015"]),
        (
            [*np.linspace(1e6, 9e6, 21)] * 5,
            ["at most 3,000,000", "over 3,000,000", "at most 5,000,000", "over 5,000,000"],
        ),
        ([*range(2000, 2021)] * 5, ["at most 2005", "over 2005", "at most 2010", "over 2010"]),
    ],
    ids=["large", "small", "years", "1799", "2101", "half a year", "quarters", "quarters of years"],
)
def test_a_number_is_written_as_a_person_does(cells: list[float], said: list[str]) -> None:
    words = [words for _, words in ws.every_group(pd.DataFrame({"it": cells}))]
    assert words[:4] == [f"it {it}" for it in said]


@pytest.mark.parametrize("sign", [1, -1])
def test_an_infinite_cell_is_no_place_to_cut(sign: int) -> None:
    """What a group says is read back as the rule, and nobody types an infinite number."""
    numbers = [*range(80), *[sign * np.inf] * 60]
    frame = pd.DataFrame({"size": numbers, "stars": [1.0, 2.0, sign * np.inf, 2.0] * 35})
    groups = ws.every_group(frame)
    assert [words for _, words in groups] == [
        "size at most 19.75",
        "size over 19.75",
        "size at most 39.5",
        "size over 39.5",
        "size at most 59.25",
        "size over 59.25",
        "size over 19.75, at most 39.5",
        "size over 39.5, at most 59.25",
        "stars is 2",
        "stars is 1",
    ]
    assert [read(str(rule), frame) for rule, _ in groups] == [rule for rule, _ in groups]


_TOWNS = [f"town {i}" for i in range(480)]
_SHOPS = [f"s{i:02}" for i in range(12)]


@pytest.mark.parametrize(
    ("yes", "no", "where", "words"),
    [
        (range(600), [*range(600)] * 3, lambda it: it < 150, "it at most 149.75"),
        (["main"] * 120 + _TOWNS, _TOWNS * 4, lambda it: it == "main", "it is main"),
        (
            ["main"] * 40 + _SHOPS * 45,
            ["main"] * 1400 + _SHOPS * 50,
            lambda it: it == "main",
            "it is main",
        ),
    ],
    ids=["a number", "a text", "the most common value"],
)
def test_a_column_is_judged_by_the_whole_table(
    yes: Sequence[Any], no: Sequence[Any], where: Callable[[pd.Series], pd.Series], words: str
) -> None:
    """By the "yes" alone the number is an id, the text is free text, and the most common value
    of all is not among the 12 most common ones."""
    frame = pd.DataFrame({"it": [*yes, *no], "y": ["yes"] * len(yes) + ["no"] * len(no)})
    data = dataset_from_frames(frame, frame.copy(), "y")
    weak = where(data.train_features["it"]).to_numpy() & _is(data)
    assert _words(ws.find(data, _asked(data, _dealt(np.where(weak, 0.8, 0.2))))) == [words]


def test_a_column_is_judged_by_the_rows_nobody_asked_about_too() -> None:
    """Each size stands on two rows, and of a big table only one of them is asked about."""
    frame = pd.DataFrame({"size": [*range(600)] * 2, "y": ["yes"] * 600 + ["no"] * 600})
    data = dataset_from_frames(frame, frame.copy(), "y")
    first = _asked(data, _dealt(np.where(data.train_features["size"] < 150, 0.8, 0.2)))
    assert first.odds is not None
    rows = np.flatnonzero(_is(data))
    part = ws.First(first.said[rows], first.truth[rows], first.odds.iloc[rows], rows)
    assert _words(ws.find(data, part)) == ["size at most 149.75"]


def test_the_12_most_common_values_are_those_of_the_whole_table() -> None:
    rare = [f"r{i}" for i in range(20)]
    whole = pd.DataFrame({"shop": [*_SHOPS * 30, *rare * 2]})
    for part in (whole, whole[whole["shop"].isin(["s00", *rare])]):
        (rule, words) = ws.every_group(part, whole)[-1]
        assert words == "shop is not one of its 12 most common values"
        assert set(rule.ways[0][0].values) == set(_SHOPS)


def test_joined_numbers_are_written_as_each_of_them_is() -> None:
    def side(rows: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        made, branch = rng.integers(2014, 2019, rows), rng.integers(1234561, 1234566, rows)
        return pd.DataFrame({"made": made, "branch": branch})

    data = _mostly_yes(side(1200, 0), side(600, 1))
    for column, first, words in (
        ("made", 2015, "made is 2015 or 2016"),
        ("branch", 1234562, "branch is 1,234,562 or 1,234,563"),
    ):
        missed = data.train_features[column].map({first: 0.7, first + 1: 0.6}).fillna(0.2)
        assert _words(ws.find(data, _asked(data, _dealt(missed)))) == [words]


# ─── and what is only luck, or said already ──────────────────────────────────


@pytest.mark.parametrize(
    ("labels", "each", "columns", "values", "alike"),
    [
        (2, 400, 4, 12, False),
        (10, 200, 2, 5, False),
        (2, 300, 12, 12, True),
        (0, 300, 12, 12, False),
    ],
    ids=["two", "ten", "no value on 30 records", "a number"],
)
def test_nothing_weak_gives_no_group(
    labels: int, each: int, columns: int, values: int, alike: bool
) -> None:
    """Misses dealt out at random. Of a hundred groups the worst is three standard errors off in
    a third of these tables, and that is luck. ``alike``: each value on as many records."""
    rng, rows, named = np.random.default_rng(2), (labels or 1) * each, 0
    names = list("abcdefghijkl")[:values]

    def column() -> np.ndarray:
        if not alike:
            return rng.choice(names, rows)
        return np.array([rng.permutation(np.resize(names, each)) for _ in range(labels)]).T.ravel()

    for _ in range(10):
        frame = pd.DataFrame({f"c{i}": column() for i in range(columns)})
        frame["y"] = [f"k{i % labels}" for i in range(rows)] if labels else rng.normal(9, 1, rows)
        data = dataset_from_frames(frame, frame.copy(), "y")
        if labels:
            first = _asked(data, rng.random(rows) < 0.3)
        else:
            truth = data.train_target.to_numpy()
            first = ws.First(truth + rng.normal(size=rows), truth, None, np.arange(rows))
        named += bool(ws.find(data, first))
    assert named <= 1


def _one_at_a_time(
    groups: list[tuple[Rule, str]], held: np.ndarray, shuffles: np.ndarray, like: ws._Marks
) -> np.ndarray:
    """How clear the best joined group and the best of all are, a shuffle after the other."""
    everyone, lift = held.shape[1], 0.2 if like.number else 0.1
    best = []
    for missed in shuffles.T:
        marks = ws._Marks(missed, like.level, like.number)
        joined = [rows for _, rows in ws._joined(groups, held, marks)]
        got = marks.weigh(np.array([*held, *joined]))
        big = (got.records >= max(30, everyone / 100)) & (got.records <= everyone / 2)
        clear = np.where(big & (got.gap >= lift), got.clear, 0)
        best.append((clear[len(held) :].max(initial=0), clear.max()))
    return np.array(best).T


@pytest.mark.parametrize("number", [False, True], ids=["a label", "a number"])
def test_the_counted_shuffles_are_the_slow_ones(
    number: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A number has ten levels here, and one record that is alone in its own."""
    rng = np.random.default_rng(11)
    dealt: list[tuple[list[list[np.ndarray]], list[np.ndarray]]] = []
    count = ws._joined_by_luck

    def kept(values: Any, shuffled: list[np.ndarray], marks: ws._Marks) -> np.ndarray:
        dealt.append((values, [part.copy() for part in shuffled]))
        return count(values, shuffled, marks)

    monkeypatch.setattr(ws, "_joined_by_luck", kept)
    monkeypatch.setattr(ws, "SHUFFLES", 25)
    found = 0
    for many, share, values in ((200, 0.4, 6), (300, 0.3, 10), (900, 0.6, 12)):
        letters = list("abcdefghijkl")[:values]
        frame = pd.DataFrame({f"c{i}": rng.choice(letters[i:], many) for i in range(4)})
        groups = ws.every_group(frame)
        held = np.array([rule.mask(frame) for rule, _ in groups])
        missed, level = (rng.random(many) < share).astype(float), np.zeros(many, dtype=int)
        if number:
            level = np.array([10, *rng.integers(0, 10, many - 1)])
            missed = rng.gamma(1 + share, 1e25 * (1 + level))
        marks = ws._Marks(missed, level, number)
        best = marks.by_luck(groups, held, 0)
        ((columns, parts),) = dealt
        dealt.clear()
        shuffles, unit = np.empty((many, 25)), missed.mean() if number else 1
        for rows, part in zip(marks._by_level, parts, strict=True):
            np.testing.assert_allclose(
                np.sort(part, axis=0), np.tile(np.sort(missed[rows] / unit)[:, None], 25), rtol=1e-6
            )
            shuffles[rows] = part

        joined, every = _one_at_a_time(groups, held, shuffles, marks)
        exact = [[part.astype(float) for part in column] for column in columns]
        np.testing.assert_allclose(
            count(exact, [part.astype(float) for part in parts], marks), joined, atol=1e-6
        )
        np.testing.assert_allclose(best, every, atol=1e-4)
        found += np.count_nonzero(joined)
    assert found >= 5


def test_two_groups_never_say_the_same() -> None:
    """``contract`` is ``plan`` in other words, ``term`` nearly is, and more is missed where
    ``colour`` is red only because most red rows are on a year."""

    def side(rows: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        year = rng.random(rows) < 0.25
        nearly = year ^ (rng.random(rows) < 0.03)
        return pd.DataFrame(
            {
                "contract": np.where(year, "twelve months", "one month"),
                "term": np.where(nearly, "long", "short"),
                "plan": np.where(year, "year", "month"),
                "colour": np.where(rng.random(rows) < np.where(year, 0.9, 0.1), "red", "blue"),
                "size": np.where(rng.random(rows) < 0.3, "big", "small"),
            }
        )

    data = _mostly_yes(side(1600, 0), side(800, 1))
    x, yes = data.train_features, _is(data)
    missed = np.select([x["plan"] == "year", x["size"] == "big"], [0.7, 0.45], 0.15)
    wrong = _dealt(np.where(yes, missed, 0))
    red = (x["colour"] == "red").to_numpy() & yes
    assert wrong[red].mean() - wrong[yes & ~red].mean() > 0.2
    assert _words(ws.find(data, _asked(data, wrong))) == ["plan is year", "size is big"]


def _wrong_on_a_year(data: TabularDataset) -> np.ndarray:
    """Most "yes" on a year are missed, and more "no" than elsewhere."""
    year = (data.train_features["plan"] == "year").to_numpy()
    return _dealt(np.select([year & _is(data), year], [0.85, 0.2], 0.05))


def test_a_label_and_its_opposite_are_two_groups() -> None:
    data = fx.table()
    wrong = _wrong_on_a_year(data)
    spots = ws.find(data, _asked(data, wrong))
    assert [(s.label, s.words) for s in spots] == [("yes", "plan is year"), ("no", "plan is year")]
    year = (data.train_features["plan"] == "year").to_numpy()
    held = data.test_target[data.test_features["plan"] == "year"]
    for spot in spots:
        its = _is(data, spot.label)
        assert (spot.records, spot.holdout) == ((its & year).sum(), (held == spot.label).sum())
        assert spot.here == pytest.approx(wrong[its & year].mean())
        assert spot.elsewhere == pytest.approx(wrong[its & ~year].mean())


# ─── what it reads of the holdout, and how it takes a number ─────────────────


def _dealt_again(data: TabularDataset) -> pd.DataFrame:
    """Other holdout rows of which every group holds as many: each column is dealt out again
    inside its label, and a number is another one of the same quarter."""
    rng = np.random.default_rng(4)
    held, truth = data.test_features, data.test_target.to_numpy()
    out = held.copy()
    for label in np.unique(truth):
        rows, its = np.flatnonzero(truth == label), data.train_features[_is(data, label)]
        for at, column in enumerate(held.columns):
            cells = held[column].to_numpy()[rng.permutation(rows)]
            if pd.api.types.is_numeric_dtype(held[column]):
                ends = np.quantile(its[column], [0, 0.25, 0.5, 0.75, 1])
                middles = (ends[:-1] + ends[1:]) / 2
                cells = middles[np.searchsorted(ends[1:-1], cells)]
            out.iloc[rows, at] = cells
    return out


def test_the_holdout_is_only_counted() -> None:
    data, look = fx.table(), fx.look()
    assert look.first is not None
    other = replace(data, test_features=_dealt_again(data))
    assert not (other.test_features == data.test_features).all(axis=1).any()
    assert np.array_equal(ws.first_answers(other).said, look.first.said)
    assert ws.find(other, look.first) == list(look.spots)

    first = _asked(data, _wrong_on_a_year(data))
    where = ((data.test_features["plan"] == "year") & (data.test_target == "yes")).to_numpy()
    for left, named in ((30, True), (29, False)):
        rows = ~where | (where.cumsum() <= left)
        cut = replace(
            data, test_features=data.test_features[rows], test_target=data.test_target[rows]
        )
        spots = {(s.label, s.words): s.holdout for s in ws.find(cut, first)}
        assert spots.get(("yes", "plan is year")) == (left if named else None)
        assert ("no", "plan is year") in spots


def _prices(times: float, new: float = 0.25) -> tuple[TabularDataset, ws.First]:
    """A base that is off by about a tenth of the price it says. ``brand`` is dear where that
    price is high. A ``new`` share of the sellers sells at any price, and there it is ``times`` as
    far off."""
    rng, rows = np.random.default_rng(0), 1500
    said, seller = rng.uniform(100, 2000, rows), rng.choice(["new", "old"], rows, p=[new, 1 - new])
    off = said * rng.uniform(0.05, 0.15, rows) * np.where(seller == "new", times, 1)
    frame = pd.DataFrame(
        {"brand": np.where(said > 1100, "dear", "cheap"), "seller": seller, "y": said + off}
    )
    data = dataset_from_frames(frame, frame.copy(), "y")
    said = said[data.train_features.index]
    return data, ws.First(said, data.train_target.to_numpy(), None, np.arange(rows))


def test_a_number_is_compared_on_its_own_level() -> None:
    data, first = _prices(1.6)
    off = np.abs(first.said - first.truth)
    dear = (data.train_features["brand"] == "dear").to_numpy()
    new = (data.train_features["seller"] == "new").to_numpy()
    assert off[dear].mean() > 2 * off[~dear].mean()
    (spot,) = ws.find(data, first)
    assert (spot.label, spot.words) == ("", "seller is new")
    assert (spot.records, spot.holdout) == (new.sum(), new.sum())
    tenth = first.said.argsort().argsort() * 10 // len(off)
    others = pd.Series(off[~new]).groupby(tenth[~new]).mean()
    assert spot.here == pytest.approx(off[new].mean())
    assert spot.elsewhere == pytest.approx(others[tenth[new]].mean())

    # 15 in 100 further off: past any luck, and too little to name.
    assert ws.find(*_prices(1.15)) == []


def test_a_group_with_a_level_to_itself_is_put_beside_the_others() -> None:
    """The level nobody else is in says nothing, unless there is no other."""
    missed, level = np.array([9.0, 9, 4, 4, 1, 3, 7]), np.array([0, 0, 1, 1, 1, 1, 2])
    marks = ws._Marks(missed, level, True)
    assert marks.elsewhere(level + np.array([0, 0, 0, 0, 5, 5, 5]) < 2) == 2
    assert marks.elsewhere(level == 0) == pytest.approx((4 + 4 + 1 + 3 + 7) / 5)


def test_a_base_that_says_one_number_is_looked_at_too() -> None:
    data, first = _prices(1.6)
    off = np.abs(first.said - first.truth)
    new = (data.train_features["seller"] == "new").to_numpy()
    spots = ws.find(data, replace(first, said=np.zeros(len(off)), truth=off))
    (spot,) = (spot for spot in spots if spot.words == "seller is new")
    assert (spot.here, spot.elsewhere) == pytest.approx((off[new].mean(), off[~new].mean()))


# ─── churn, as the pause shows it ────────────────────────────────────────────


@pytest.mark.skipif(
    tuple(map(int, sklearn.__version__.split(".")[:2])) >= (1, 9),
    reason="scikit-learn 1.9 builds another base, which is weak on other rows",
)
def test_the_groups_of_churn() -> None:
    look = fx.churn_look()
    shown = []
    for number, group in enumerate(evals.by_code(look).groups, 1):
        spot = look.spot(group.on)
        assert spot is not None
        of_100 = round(100 * spot.here), round(100 * spot.elsewhere)
        shown.append((group.label, number, group.words, *of_100, spot.holdout))
    assert shown == [
        ("1", 1, "tenure over 10", 66, 30, 171),
        ("1", 2, "OnlineSecurity is No internet service or Yes", 82, 38, 86),
        ("1", 3, "InternetService is DSL", 70, 40, 97),
        ("0", 4, "Contract is Month-to-month", 24, 1, 444),
    ]


def test_a_kept_group_is_weighed_as_a_found_one() -> None:
    look, (prices, off) = fx.churn_look(), _prices(1.6)
    assert look.first is not None
    for data, first, spots in (
        (look.dataset, look.first, look.spots),
        (prices, off, ws.find(prices, off)),
    ):
        for spot in spots:
            again = ws.measure(data, first, spot.rule, spot.label, spot.words)
            assert again == replace(spot, cause="", there=0.0, overall=0.0)
    for nobody in (listed("Contract", ["Weekly"]), listed("Contract", ["Weekly"], out=True)):
        assert ws.measure(look.dataset, look.first, nobody, "1", "") is None


def test_a_found_group_passes_the_test_of_one_that_somebody_names() -> None:
    look, (prices, off) = fx.churn_look(), _prices(1.6)
    assert look.first is not None
    for data, first, spots in (
        (look.dataset, look.first, look.spots),
        (prices, off, ws.find(prices, off)),
    ):
        is_weak = ws.weak_test(data, first)
        assert spots
        assert all(map(is_weak, spots))
        assert is_weak(replace(spots[0], holdout=30))
        assert not is_weak(replace(spots[0], holdout=29))
    # A number has to be a fifth further off, and here it is 15 in 100.
    prices, off = _prices(1.15)
    new = ws.measure(prices, off, listed("seller", ["new"]), "", "")
    assert new is not None
    assert new.clear > 5
    assert not ws.weak_test(prices, off)(new)


def test_a_big_group_of_a_number_is_as_weak_as_its_two_numbers_say() -> None:
    # Nearly half of the rows are 30 in 100 further off than the rest, so 15 in 100 than all.
    prices, off = _prices(1.3, new=0.45)
    spot = ws.measure(prices, off, listed("seller", ["new"]), "", "")
    assert spot is not None
    assert 0.2 < spot.here / spot.elsewhere - 1 < 0.4
    assert ws.weak_test(prices, off)(spot)


def test_a_base_that_is_right_everywhere_else_has_a_weak_group() -> None:
    prices, off = _prices(1.5)
    new = (prices.train_features["seller"] == "new").to_numpy()
    exact = replace(off, said=np.where(new, off.said, off.truth))
    spot = ws.measure(prices, exact, listed("seller", ["new"]), "", "")
    assert spot is not None
    assert spot.elsewhere == 0
    assert ws.weak_test(prices, exact)(spot)


def test_the_words_of_a_group_stand_on_one_line() -> None:
    rows = fx.frame(1200).rename(columns={"plan": "the\nplan"})
    rows["the\nplan"] = rows["the\nplan"].map({"year": "one\r\nyear", "month": "month"})
    data = dataset_from_frames(rows, rows.copy(), "y")
    year = (data.train_features["the\nplan"] == "one\r\nyear").to_numpy()
    first = _asked(data, _dealt(np.where(year & _is(data), 0.7, 0.05)))
    found = ws.find(data, first)[0]
    typed = ws.measure(data, first, found.rule, "yes", "the\nplan is  one\r\nyear")
    assert typed is not None
    assert found.words == typed.words == "the plan is one year"


def test_the_shuffles_run_once_for_the_groups_somebody_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    look, ran = fx.churn_look(), []
    assert look.first is not None
    spot, other = look.spots[:2]

    def luck(looks: Sequence[ws._Look]) -> float:
        ran.append([one.label for one in looks])
        return min(spot.clear, other.clear)

    monkeypatch.setattr(ws, "_luck", luck)
    is_weak = ws.weak_test(look.dataset, look.first)
    assert not is_weak(replace(spot, holdout=0))
    assert ran == []
    assert is_weak(spot)
    assert is_weak(other)
    # What luck finds anywhere in the table is the bar, whatever label the group is of.
    assert [sorted(labels) for labels in ran] == [["0", "1"]]

    monkeypatch.setattr(ws, "_luck", lambda looks: spot.clear + 0.01)
    assert not ws.weak_test(look.dataset, look.first)(spot)


# ─── the worst part of a group ───────────────────────────────────────────────


def _parted(rows: int = 1600, north: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A year or a month, in the north or not, and a number that says nothing."""

    def side(seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        return pd.DataFrame(
            {
                "plan": rng.choice(["year", "month"], rows, p=[0.4, 0.6]),
                "area": rng.choice(["north", "south", "west"], rows, p=[north, 0.4, 0.6 - north]),
                "z": rng.normal(size=rows),
            }
        )

    return side(0), side(1)


def _worst(
    data: TabularDataset, year: float, north: float, elsewhere: float = 0.1
) -> tuple[ws.Spot, ws.Spot | None, np.ndarray]:
    """The group of a year and its worst part, where a base misses these shares of the "yes"."""
    x, yes = data.train_features, _is(data)
    a_year = (x["plan"] == "year").to_numpy()
    there = a_year & (x["area"] == "north").to_numpy()
    first = _asked(data, _dealt(np.select([~yes, there, a_year], [0, north, year], elsewhere)))
    spot = ws.measure(data, first, listed("plan", ["year"]), "yes", "plan is year")
    assert spot is not None
    return spot, ws.worst_part(data, first, spot), there & yes


def test_the_worst_part_of_a_group_is_told_by_another_column() -> None:
    data = _mostly_yes(*_parted())
    spot, part, there = _worst(data, 0.4, 0.8)
    assert part is not None
    assert (part.label, part.words) == ("yes", "plan is year and area is north")
    assert np.array_equal(part.rule.mask(data.train_features) & _is(data), there)
    assert read(part.words, data.train_features) == part.rule
    assert part.records == there.sum() < spot.records
    held = data.test_features[data.test_target == "yes"]
    assert part.holdout == ((held["plan"] == "year") & (held["area"] == "north")).sum()
    # Beside every other row of the label, as the group itself is.
    assert part.here == pytest.approx(0.8, abs=0.01)
    assert part.elsewhere < spot.here


@pytest.mark.parametrize(
    ("year", "north", "share"),
    [(0.4, 0.4, 0.3), (0.4, 0.48, 0.3), (0.2, 0.8, 0.03)],
    ids=["as weak all over", "less than 10 points", "too few rows"],
)
def test_a_group_with_no_worse_part_has_none(year: float, north: float, share: float) -> None:
    _, part, _ = _worst(_mostly_yes(*_parted(north=share)), year, north)
    assert part is None


def test_the_worst_part_has_to_be_measured_on_the_holdout() -> None:
    train, held = _parted()
    there = (held["plan"] == "year") & (held["area"] == "north")
    for left, named in ((30, True), (29, False)):
        kept = held[~there | (there.cumsum() <= left)]
        # The last 20 rows are the other label's.
        _, part, _ = _worst(_mostly_yes(train, pd.concat([kept, held[~there].head(20)])), 0.4, 0.8)
        assert (part is not None) is named


def test_the_worst_part_of_a_number_is_compared_on_its_own_level() -> None:
    """``brand`` is dear where the price is high, and so is the miss. ``seller`` is what tells."""
    data, first = _prices(1.6)
    everywhere = data.train_features.assign(land=np.resize(["nl", "de"], len(first.said)))
    data = replace(
        data, train_features=everywhere, test_features=everywhere, test_target=data.train_target
    )
    nl = ws.measure(data, first, listed("land", ["nl"]), "", "land is nl")
    assert nl is not None
    part = ws.worst_part(data, first, nl)
    assert part is not None
    assert (part.label, part.words) == ("", "land is nl and seller is new")


# ─── why a group is weak ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("cause", "parts"),
    [
        ("seldom", [("year", 600, 4, 11), ("month", 700, 75, 90), ("month", 700, 10, 25)]),
        ("blind", [("year", 600, 10, 50), ("month", 700, 90, 90), ("month", 700, 10, 10)]),
        (
            "less",
            [
                ("year", 300, 80, 80),
                ("year", 300, 20, 20),
                ("month", 1330, 80, 80),
                ("month", 70, 20, 20),
            ],
        ),
        (
            "",
            [
                ("year", 180, 55, 55),
                ("year", 420, 20, 20),
                ("month", 380, 90, 90),
                ("month", 1020, 8, 8),
            ],
        ),
    ],
    ids=["hardly ever said there", "blind to it there", "rarer there", "none of these"],
)
def test_why_a_group_is_weak(cause: str, parts: list[tuple[str, int, int, int]]) -> None:
    """``parts``: the plan, how many rows, the base's odds of a "yes" and how many of 100 are.
    In the first the odds are too low everywhere alike, and that is no blind spot."""
    rows = [
        (plan, odds / 100, "yes" if i < share * many / 100 else "no")
        for plan, many, odds, share in parts
        for i in range(many)
    ]
    frame = pd.DataFrame(rows, columns=["plan", "odds", "y"])
    data = dataset_from_frames(frame[["plan", "y"]], frame[["plan", "y"]].copy(), "y")
    odds, yes = frame["odds"].to_numpy()[data.train_features.index], _is(data)
    said = np.where(odds > 0.5, "yes", "no").astype(object)
    both = pd.DataFrame({"no": 1 - odds, "yes": odds})
    first = ws.First(said, data.train_target.to_numpy(dtype=object), both, np.arange(len(odds)))
    (spot,) = (s for s in ws.find(data, first) if s.label == "yes")
    year = (data.train_features["plan"] == "year").to_numpy()
    assert (spot.words, spot.cause) == ("plan is year", cause)
    assert (spot.there, spot.overall) == pytest.approx((yes[year].mean(), yes.mean()))


# ─── the answers of the base, on rows it never saw ───────────────────────────


@pytest.fixture
def folds(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """A base that knows every answer, and what it is given each time it is asked."""
    seen: list[dict[str, Any]] = []

    def answer(
        self: ModelTarget, spec: dict[str, Any], *, least: int = 1
    ) -> tuple[np.ndarray, np.ndarray, list[Any]]:
        data, truth = self._dataset, self._dataset.test_target.to_numpy()
        learned, held = list(data.train_features["id"]), list(data.test_features["id"])
        seen.append({"model": spec.get("model"), "least": least, "learned": learned, "held": held})
        labels = sorted(data.train_target.unique())
        return truth, np.array([truth == label for label in labels], dtype=float).T, labels

    monkeypatch.setattr(ModelTarget, "answer", answer)
    return seen


def _numbered(labels: Sequence[str]) -> TabularDataset:
    frame = pd.DataFrame({"id": range(len(labels)), "y": labels})
    return dataset_from_frames(frame, frame.copy(), "y")


@pytest.mark.parametrize("alone", [False, True], ids=["common labels", "a label on one row"])
def test_every_row_is_answered_by_a_base_that_never_saw_it(
    folds: list[dict[str, Any]], alone: bool
) -> None:
    data = _numbered(["a"] * (1 if alone else 50) + ["b"] * 120 + ["c"] * 80)
    first = ws.first_answers(data)
    ids = set(data.train_features["id"])
    assert len(folds) == 5
    for fold in folds:
        assert set(fold["learned"]) == ids - set(fold["held"])
        assert len(fold["held"]) == pytest.approx(len(ids) / 5, abs=1)
    assert sorted(row for fold in folds for row in fold["held"]) == sorted(ids)

    truth = data.train_target.to_numpy()
    assert np.array_equal(first.truth, truth)
    assert np.array_equal(first.said, truth)
    assert not first.missed().any()
    assert first.odds is not None
    known = {label: (truth == label) & (label != "a" or not alone) for label in "abc"}
    pd.testing.assert_frame_equal(first.odds, pd.DataFrame(known).astype(float))


@pytest.mark.parametrize(
    ("labels", "model"), [(10, None), (11, "sklearn.ensemble.RandomForestClassifier")]
)
def test_past_ten_labels_a_forest_answers(
    folds: list[dict[str, Any]], labels: int, model: str | None
) -> None:
    ws.first_answers(_numbered([f"k{i % labels}" for i in range(110)]))
    assert {(fold["model"], fold["least"]) for fold in folds} == {(model, 20)}


def test_of_a_big_table_a_random_part_is_asked(
    folds: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ws, "MOST_CELLS", 1200)
    data = _numbered(["no", "yes"] * 1000)
    plan = np.random.default_rng(0).choice(["month", "year"], 2000, p=[0.7, 0.3])
    data = replace(data, train_features=data.train_features.assign(plan=plan))
    first = ws.first_answers(data)
    assert len(first.rows) == len(set(first.rows)) == 600
    assert first.rows.max() > 1900
    assert {row for fold in folds for row in fold["held"]} == set(
        data.train_features["id"].iloc[first.rows]
    )
    assert np.array_equal(first.truth, data.train_target.to_numpy()[first.rows])

    data = replace(data, test_features=data.train_features, test_target=data.train_target)
    weak = (plan == "year")[first.rows] & (first.truth == "yes")
    said = np.where(_dealt(np.where(weak, 0.6, 0.1)), "neither", first.truth)
    (spot,) = ws.find(data, replace(first, said=said))
    assert (spot.label, spot.words, spot.records) == ("yes", "plan is year", weak.sum())


# ─── where the split holds whole patients back ───────────────────────────────


@pytest.mark.parametrize("most", [None, 600], ids=["every row", "a part of a big table"])
def test_no_patient_is_known_to_the_base_that_is_asked_about_them(
    folds: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, most: int | None
) -> None:
    if most:
        monkeypatch.setattr(ws, "MOST_CELLS", 2 * most)
    who = np.repeat(np.arange(200), 6)
    y = np.random.default_rng(0).choice(["no", "yes"], len(who), p=[0.7, 0.3])
    frame = pd.DataFrame({"id": range(len(who)), "patient_id": who, "y": y})
    data = split_frame(frame, "y", split_by="patient_id")
    first = ws.first_answers(data)
    assert len(folds) == 5
    for fold in folds:
        assert not {*who[fold["learned"]]} & {*who[fold["held"]]}
        assert (y[fold["held"]] == "yes").mean() == pytest.approx(0.3, abs=0.06)
    asked = data.train_features["id"].to_numpy()[first.rows]
    assert sorted(row for fold in folds for row in fold["held"]) == sorted(asked)
    assert len(asked) == (most or data.n_train)
    assert np.array_equal(first.owners, who[asked])
    assert np.array_equal(first.said, y[asked])


def _in_a_ward(people: int, each: int) -> tuple[TabularDataset, np.ndarray]:
    """Patients who stay in one ward each, and whose each training row is."""
    rng = np.random.default_rng(0)
    who = np.repeat(np.arange(people), each)
    ward, shift = rng.choice(list("abcd"), people)[who], rng.choice(["day", "night"], len(who))
    x = pd.DataFrame({"ward": ward, "shift": shift})
    data = _mostly_yes(x, x)
    return data, who[data.train_features.index]


@pytest.mark.parametrize("number", [False, True], ids=["a label", "a number"])
def test_a_few_hard_patients_make_no_group_weak(number: bool) -> None:
    """As many rows of the ward are missed: all those of a few patients, or some of each."""
    data, whose = _in_a_ward(100, 20)
    ward = (data.train_features["ward"] == "b").to_numpy()
    few = np.isin(whose, np.unique(whose[ward])[:7]) & _is(data)
    some = np.zeros(len(whose), dtype=bool)
    some[np.random.default_rng(1).permutation(np.flatnonzero(ward & _is(data)))[: few.sum()]] = True
    for wrong, named in ((few, []), (some, ["ward is b"])):
        wrong = wrong | _dealt(np.where(ward, 0, 0.05), seed=2)
        first = _asked(data, wrong)
        if number:
            told = np.random.default_rng(3).normal(100, 10, len(whose))
            first = ws.First(told, told + np.where(wrong, 9, 3), None, first.rows)
        words = [
            [spot.words for spot in ws.find(data, replace(first, owners=owners))]
            for owners in (None, whose)
        ]
        assert words == [["ward is b"], named]


def test_a_few_hard_patients_are_no_worst_part() -> None:
    data, whose = _in_a_ward(200, 10)
    x = data.train_features
    ward, night = (x["ward"] == "b").to_numpy(), (x["shift"] == "night").to_numpy()
    # Two visits in three of these are missed at night, and none of them by day.
    few = np.isin(whose, np.unique(whose[ward])[:14]) & night
    first = _asked(data, _dealt(np.select([few, ward], [0.95, 0.15], 0.02)) & _is(data))
    parts = []
    for owners in (None, whose):
        asked = replace(first, owners=owners)
        spot = ws.measure(data, asked, listed("ward", ["b"]), "yes", "ward is b")
        assert spot is not None
        parts.append(ws.worst_part(data, asked, spot))
    assert parts[0] is not None
    assert parts[0].words == "ward is b and shift is night"
    assert parts[1] is None


@pytest.mark.parametrize("levels", [1, 4])
def test_where_no_two_rows_share_a_patient_both_counts_agree(levels: int) -> None:
    rng = np.random.default_rng(0)
    level = np.arange(4000) % levels
    missed = (rng.random(4000) < 0.2 + 0.15 * level).astype(float)
    held = np.array([rng.random(4000) < 0.8 - 0.15 * level for _ in range(6)])
    marks = ws._Marks(missed, level, False, rng.permutation(4000))
    assert marks._by_owner(held) == pytest.approx(marks.expected(held)[1], rel=0.1)


def test_luck_draws_a_patient_and_not_a_visit() -> None:
    alone = np.r_[np.ones(10), -np.ones(4), np.zeros(26)]
    assert ws.spread_by_luck(alone) == pytest.approx(math.sqrt(14 - 6**2 / 40))
    assert ws.spread_by_luck(alone, np.arange(40)) == ws.spread_by_luck(alone)
    # Ten patients with four visits each, and one with all of them.
    assert ws.spread_by_luck(np.ones(40), np.arange(40) % 10) == 4
    assert ws.spread_by_luck(np.ones(40), np.zeros(40)) == 40


def test_a_group_is_no_clearer_by_patients_than_by_visits() -> None:
    """Every patient misses the same six visits of ten at night and four of ten by day."""
    whose, night = np.repeat(np.arange(30), 20), np.tile(np.repeat([True, False], 10), 30)
    missed = np.tile([1.0] * 6 + [0.0] * 4 + [1.0] * 4 + [0.0] * 6, 30)
    level = np.zeros(600, dtype=int)
    by_rows, whole = (
        ws._Marks(missed, level, False, owners).weigh(night[None]).clear[0]
        for owners in (None, whose)
    )
    assert whole <= by_rows


def test_a_row_without_a_patient_counts_as_one_of_its_own() -> None:
    rng = np.random.default_rng(0)
    missed, held = (rng.random(400) < 0.3).astype(float), rng.random((3, 400)) < 0.4
    known, level = np.arange(300) % 30, np.zeros(400, dtype=int)
    nobodys, numbered = (
        ws._Marks(missed, level, False, np.r_[known, alone])._by_owner(held)
        for alone in (-1 - np.arange(300, 400), 30 + np.arange(100))
    )
    assert nobodys == pytest.approx(numbered)


def test_a_loss_on_two_patients_is_no_clear_loss() -> None:
    truth = np.array(["no"] * 200 + ["yes"] * 200, dtype=object)
    whose, frame = np.repeat(np.arange(40), 10), pd.DataFrame({"plan": ["month"] * 400})
    for lost, clear in ((slice(0, 20), False), (slice(0, 200, 10), True)):
        after = truth.copy()
        after[:200][lost] = "yes"
        by_rows, whole = (
            ws.paid_lines(ws.who_paid(frame, truth, truth, after, owners=owners), "y")
            for owners in (None, whose)
        )
        assert by_rows == ["Worse: 20 fewer of the 200 with y = no."]
        assert whole == (by_rows if clear else [])


# ─── what a new best gives and takes ─────────────────────────────────────────


def _swapped(lost_there: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """A holdout with the answers before and after a new best. It loses 98 of the "no" records
    that were right, 90 of them on a year. In the north more was wrong before, and hardly more
    is lost. ``seats`` is many on ``lost_there`` of the lost ones, and on others."""
    kinds = [
        ("no", "year", "north", 100, 50, 20),
        ("no", "year", "south", 100, 100, 40),
        ("no", "month", "north", 200, 100, 96),
        ("no", "month", "south", 200, 200, 196),
        ("yes", "month", "south", 200, 100, 160),
    ]
    frame = pd.DataFrame(
        [
            (label, plan, area, i < before, i < after)
            for label, plan, area, many, before, after in kinds
            for i in range(many)
        ],
        columns=["y", "plan", "area", "before", "after"],
    )
    no = frame["y"] == "no"
    lost = np.flatnonzero(no & frame["before"] & ~frame["after"])
    kept = np.flatnonzero(no & frame["after"])
    many = [*lost[:lost_there], *kept[::2]]
    seats = np.where(np.isin(np.arange(len(frame)), many), "many", "few")
    truth, other = frame["y"].to_numpy(dtype=object), np.where(no, "yes", "no").astype(object)
    before, after = (np.where(frame[side], truth, other) for side in ("before", "after"))
    mixed = np.random.default_rng(0).permutation(len(frame))
    rows = frame[["plan", "area"]].assign(seats=seats).iloc[mixed]
    return rows, truth[mixed], before[mixed], after[mixed]


@pytest.mark.parametrize(
    ("lost_there", "words", "number", "group"),
    [
        (81, "seats is many", 4, (257, 257, 176)),
        (80, "plan is year", 0, (200, 150, 60)),
    ],
    ids=["nine tenths of the loss", "less than that"],
)
def test_who_paid_names_where_a_right_record_is_lost_most(
    lost_there: int, words: str, number: int, group: tuple[int, int, int]
) -> None:
    frame, truth, before, after = _swapped(lost_there)
    (no, yes) = ws.who_paid(frame, truth, before, after)
    assert (no.label, no.records, no.before, no.after) == ("no", 600, 450, 352)
    assert (yes.label, yes.records, yes.before, yes.after) == ("yes", 200, 100, 160)
    its = truth == "no"
    moved = (after == truth)[its].astype(int) - (before == truth)[its]
    assert no.clear == pytest.approx(moved.sum() / (moved.std() * np.sqrt(600)))
    assert (no.fell, no.rose, yes.fell, yes.rose) == (True, False, False, True)
    assert (no.words, no.number, no.group, no.lost) == ("plan is year", 0, (200, 150, 60), 90)
    assert no.rule is not None
    assert np.array_equal(no.rule.mask(frame), frame["plan"] == "year")
    assert (yes.words, yes.rule) == ("", None)
    assert ws.who_paid(frame[["seats", "plan", "area"]], truth, before, after) == [no, yes]
    (no, _) = ws.who_paid(frame[["area"]], truth, before, after)
    assert (no.fell, no.words) == (True, "")

    # The pause lists a group of the same label, and the very rows of the loss for the other.
    watched = [
        ws.Watched(1, listed("plan", ["year"]), "yes", "plan is year"),
        ws.Watched(4, listed("seats", ["many"]), "no", "seats is many"),
    ]
    (no, _) = ws.who_paid(frame, truth, before, after, watched)
    assert (no.words, no.number, no.group) == (words, number, group)
    assert no.lost == group[1] - group[2]


@pytest.mark.parametrize(("inside", "words"), [(200, "plan is year"), (201, "")])
def test_who_paid_names_no_group_that_is_most_of_its_label(inside: int, words: str) -> None:
    """ "114 of them are among nearly all of them" tells nobody where to look."""
    frame = pd.DataFrame({"plan": ["year"] * inside + ["month"] * (400 - inside)})
    truth = np.array(["no"] * 400, dtype=object)
    after = np.where((np.arange(400) < 100), "yes", truth)
    (paid,) = ws.who_paid(frame, truth, truth, after)
    assert (paid.fell, paid.words) == (True, words)


def test_who_paid_finds_the_rows_of_a_group_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not once a label: on a big holdout with many labels that takes minutes."""
    asked: list[Rule] = []
    mask = Rule.mask
    monkeypatch.setattr(Rule, "mask", lambda rule, rows: asked.append(rule) or mask(rule, rows))
    each, labels = 200, [f"k{at}" for at in range(5)]
    truth = np.repeat(np.array(labels, dtype=object), each)
    kind = np.tile(np.arange(each) % 5, 5)
    frame = pd.DataFrame({"kind": [f"n{at}" for at in kind]})
    # Each label but the last loses the records of one kind, and each another.
    lost = (np.char.replace(truth.astype(str), "k", "").astype(int) == kind) & (truth != "k4")
    paid = ws.who_paid(frame, truth, truth, np.where(lost, "k4", truth))
    assert [(line.label, line.words, line.lost) for line in paid] == [
        *((f"k{at}", f"kind is n{at}", 40) for at in range(4)),
        ("k4", "", 0),
    ]
    assert len(asked) == len({str(rule) for rule in asked}) == 5


def test_who_paid_goes_by_the_common_values_of_the_training_rows() -> None:
    """Shop r0 is common in the holdout only, and a third of the loss is there."""
    shops = [*_SHOPS * 10, *["r0"] * 40, *[f"r{at}" for at in range(1, 21)] * 4]
    frame = pd.DataFrame({"shop": shops})
    truth = np.array(["no"] * len(shops), dtype=object)
    after = np.where([shop[0] == "r" for shop in shops], "yes", truth)
    train = pd.DataFrame({"shop": [*_SHOPS * 40, *[f"r{at}" for at in range(21)] * 5]})
    (paid,) = ws.who_paid(frame, truth, truth, after, whole=train)
    assert paid.words == "shop is not one of its 12 most common values"
    assert (paid.group, paid.lost) == ((120, 120, 0), 120)


@pytest.mark.parametrize(("labels", "tables"), [(2, 1000), (10, 300)], ids=["two", "ten"])
def test_a_loss_by_chance_names_nobody(labels: int, tables: int) -> None:
    """A try that is as good as the best before it: as many records are won as lost, but for
    chance."""
    rng, each = np.random.default_rng(4), 200
    names = np.array([f"k{i}" for i in range(labels)], dtype=object)
    truth, other = np.repeat(names, each), np.repeat(np.roll(names, 1), each)
    frame = pd.DataFrame({"plan": rng.choice(["month", "year"], len(truth))})
    fell = named = 0
    for _ in range(tables):
        right = rng.random(len(truth)) < 0.7
        still = right ^ (rng.random(len(truth)) < np.where(right, 0.09, 0.21))
        paid = ws.who_paid(
            frame, truth, np.where(right, truth, other), np.where(still, truth, other)
        )
        fell += any(line.startswith("Worse") for line in ws.paid_lines(paid, "y"))
        named += any(line.words != "" for line in paid)
    assert 0 < fell <= 0.06 * tables
    assert named <= 1


@pytest.mark.parametrize(("records", "lines"), [(30, 1), (29, 0)])
def test_under_30_records_no_loss_is_called_clear(records: int, lines: int) -> None:
    truth = np.array(["no"] * 200 + ["yes"] * records, dtype=object)
    lost = truth.copy()
    lost[200:220] = "no"
    frame = pd.DataFrame({"plan": ["month"] * len(truth)})
    worse, better = (ws.who_paid(frame, truth, *sides) for sides in ((truth, lost), (lost, truth)))
    assert [p.few for p in worse] == [False, records < 30]
    said = [f"Worse: 20 fewer of the {records} with y = yes."]
    assert ws.paid_lines(worse, "y") == said[:lines]
    said = [f"Better: 20 more of the {records} with y = yes."]
    assert ws.paid_lines(better, "y") == said[:lines]


def test_the_lines_say_what_got_better_and_what_got_worse() -> None:
    month = "Contract is Month-to-month"
    stay = ws.Paid("0", 1035, 927, 796, -9.0, month, lost=114, number=4)
    leave = ws.Paid("1", 374, 191, 271, 7.0)
    assert ws.paid_lines([stay, leave], "Churn") == [
        "Better: 80 more of the 374 with Churn = 1.",
        "Worse: 131 fewer of the 1,035 with Churn = 0. 114 of them are in group 4.",
    ]
    assert ws.paid_lines([stay, leave], "Churn", " than try 2", spelled=True) == [
        "Better than try 2: 80 more of the 374 with Churn = 1.",
        "Worse than try 2: 131 fewer of the 1,035 with Churn = 0."
        " 114 of them are in group 4 (Contract is Month-to-month).",
    ]
    for changed, where in (
        ({"number": 0}, " 114 of them are in the group Contract is Month-to-month."),
        ({"lost": 135}, " All of them are in group 4."),
        ({"words": "", "number": 0}, ""),
    ):
        assert ws.paid_lines([replace(stay, **changed)], "Churn") == [
            f"Worse: 131 fewer of the 1,035 with Churn = 0.{where}"
        ]
    assert ws.paid_lines([replace(stay, clear=-1.9), replace(leave, clear=1.9)], "Churn") == []


# ─── the columns the base is given ───────────────────────────────────────────


def _columns(data: TabularDataset, metric: str, spec: dict[str, Any] | None = None) -> list[str]:
    columns = ModelTarget(data, metric=metric)._pipeline(spec or {})[:-1].fit(data.train_features)
    return [name.split("__")[1] for name in columns.get_feature_names_out()]


def _kinds(metric: str) -> TabularDataset:
    """High where ``kind`` is on 20 rows or on 19 of them, and mostly where ``side`` is left."""
    rng = np.random.default_rng(0)
    kind = np.array(["on 19"] * 19 + ["on 20"] * 20 + ["plain"] * 261, dtype=object)
    side = rng.choice(["left", "right"], 300)
    high = (kind != "plain") | ((side == "left") & (rng.random(300) < 0.9))
    train = pd.DataFrame({"kind": kind, "side": side, "note": [f"note {i}" for i in range(300)]})
    held = pd.MultiIndex.from_product(
        [["on 19", "on 20", "plain", "new"], ["left", "right", "new"]], names=["kind", "side"]
    ).to_frame(index=False)
    y = high + rng.normal(0, 0.1, 300) if metric == "rmse" else np.where(high, "high", "low")
    answers = [0.5] * 12 if metric == "rmse" else ["high", "low"] * 6
    return dataset_from_frames(train.assign(y=y), held.assign(note="note 1", y=answers), "y")


@pytest.mark.parametrize("metric", ["f1_macro", "rmse"])
def test_a_rare_text_value_gets_no_column_and_changes_no_answer(
    metric: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _kinds(metric)
    target = ModelTarget(data, metric=metric)
    said, chances, _ = target.answer({})
    with monkeypatch.context() as patch:
        patch.setattr(base_model, "_least_rows", lambda *args: 1)
        assert len(_columns(data, metric)) == 3 + 2 + 300
        every, all_chances, _ = target.answer({})
    assert np.array_equal(said, every)
    assert np.array_equal(chances, all_chances)
    assert _columns(data, metric) == ["kind_on 20", "kind_plain", "side_left", "side_right"]


@pytest.mark.parametrize(
    "spec",
    [
        {"params": {"min_samples_leaf": 19}},
        {"model": "sklearn.ensemble.RandomForestClassifier"},
        {"params": {"max_features": 0.5}},
        {"params": {"interaction_cst": "no_interactions"}},
        {"params": {"monotonic_cst": None}},
        {"params": {"categorical_features": None}},
    ],
    ids=[
        *("a smaller leaf", "another model", "columns drawn at random"),
        *("columns that go together", "columns that only rise", "columns of labels"),
    ],
)
def test_a_model_that_can_split_on_a_rare_value_keeps_its_column(spec: dict[str, Any]) -> None:
    assert "kind_on 19" in _columns(_kinds("f1_macro"), "f1_macro", spec)


@pytest.mark.filterwarnings("ignore:Skipping features")
@pytest.mark.parametrize("beside", [{}, {"gone": np.nan}], ids=["alone", "beside an empty number"])
def test_a_table_of_rare_values_alone_still_fits(beside: dict[str, float]) -> None:
    frame = pd.DataFrame({"note": [f"note {i}" for i in range(100)], **beside})
    frame["y"] = ["a", "a", "b", "a"] * 25
    data = dataset_from_frames(frame, frame.copy(), "y")
    result = ModelTarget(data, metric="accuracy").baseline()
    assert result.metrics is not None
    assert result.metrics.primary_value == 0.75
    assert set(ws.first_answers(data).said) == {"a"}


@pytest.mark.parametrize("empty", [False, True], ids=["every id filled", "one empty"])
def test_an_id_past_ten_labels_does_not_make_a_column_a_row(
    empty: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: list[int] = []
    build = base_model.build_estimator

    def small(task: Any, spec: dict[str, Any], *, seed: int) -> Any:
        forest = build(task, spec, seed=seed).set_params(n_estimators=2, n_jobs=1)
        fit = forest.fit
        forest.fit = lambda x, y: given.append(x.shape[1]) or fit(x, y)
        return forest

    monkeypatch.setattr(base_model, "build_estimator", small)
    labels = [f"k{i % 11:02}" for i in range(660)]
    ids = [None if empty and i == 5 else f"id {i}" for i in range(660)]
    frame = pd.DataFrame({"id": ids, "x": range(660), "y": labels})
    frame["city"] = ["a", "b", "c"] * 220
    ws.first_answers(dataset_from_frames(frame, frame.copy(), "y"))
    assert given == [4] * 5


def test_an_empty_cell_takes_the_most_common_value() -> None:
    """``basic`` stands on 12 rows, fewer than a leaf holds, and on 72 with the empty cells."""
    others = [f"plan {i}" for i in range(28)]
    train = pd.DataFrame({"plan": ["basic"] * 12 + [None] * 60 + others * 5})
    train["y"] = ["yes"] * 72 + ["no"] * 140
    held = pd.DataFrame({"plan": [None, "basic", *others], "y": ["yes"] * 2 + ["no"] * 28})
    data = dataset_from_frames(train, held, "y")
    assert _columns(data, "accuracy") == ["plan_basic"]
    said, _, _ = ModelTarget(data, metric="accuracy").answer({})
    assert said.tolist() == data.test_target.tolist()


@pytest.mark.parametrize(("empty", "kept"), [(13, []), (14, ["plan_basic"]), (40, ["plan_basic"])])
def test_an_empty_cell_counts_for_the_value_it_gets(empty: int, kept: list[str]) -> None:
    """A leaf holds 20 rows. ``basic`` stands on 6 of its own and every other plan on 5."""
    plans = ["basic"] * 6 + [None] * empty + [f"plan {i}" for i in range(28)] * 5
    frame = pd.DataFrame({"plan": plans, "side": ["a", "b"] * 73 + ["a"] * empty})
    data = dataset_from_frames(frame.assign(y=frame["side"]), frame.assign(y=frame["side"]), "y")
    assert _columns(data, "accuracy") == [*kept, "side_a", "side_b"]


def test_of_two_values_as_common_only_one_gets_the_empty_cells() -> None:
    """``basic`` sorts first, so it stands on 20 rows with them and ``extra`` on its own 6."""
    rare = [f"plan {i}" for i in range(28)] * 5
    plans = ["extra"] * 6 + ["basic"] * 6 + [None] * 14 + rare
    frame = pd.DataFrame({"plan": plans, "side": ["a", "b"] * 83, "y": ["a", "b"] * 83})
    data = dataset_from_frames(frame, frame.copy(), "y")
    assert _columns(data, "accuracy") == ["plan_basic", "side_a", "side_b"]


@pytest.mark.parametrize("empty", [0, 1, 5])
def test_an_id_with_an_empty_cell_gets_no_column_either(empty: int) -> None:
    """Each id stands on one row, so an empty cell can get any of them."""
    ids = [None] * empty + [f"id {i:03}" for i in range(200 - empty)]
    frame = pd.DataFrame({"id": ids, "side": ["a", "b"] * 100, "y": ["a", "b"] * 100})
    data = dataset_from_frames(frame, frame.copy(), "y")
    assert _columns(data, "accuracy") == ["side_a", "side_b"]


@pytest.mark.filterwarnings("ignore:Skipping features")
def test_a_text_that_no_training_row_has_still_fits() -> None:
    """An empty column of a table in memory is one of words where it is typed as one."""
    train = pd.DataFrame({"note": pd.Series([None] * 60, dtype=object), "side": ["a", "b"] * 30})
    held = pd.DataFrame({"note": ["late", None] * 6, "side": ["a", "b"] * 6})
    data = dataset_from_frames(train.assign(y=train["side"]), held.assign(y=held["side"]), "y")
    said, _, _ = ModelTarget(data, metric="accuracy").answer({}, least=20)
    assert said.tolist() == data.test_target.tolist()


@pytest.mark.parametrize("metric", ["log_loss", "rmse"])
def test_answer_says_what_the_baseline_says(metric: str) -> None:
    data = _prices(1.6)[0] if metric == "rmse" else fx.table()
    target = ModelTarget(data, metric=metric)
    result = target.baseline()
    said, chances, labels = target.answer({})
    assert said.tolist() == json.loads(result.artifacts[codegen.ANSWERS_JSON])
    if metric == "rmse":
        assert (chances, labels) == (None, [])
        return
    assert labels == ["no", "yes"]
    assert result.metrics is not None
    assert log_loss(data.test_target, chances) == pytest.approx(result.metrics.primary_value)


def test_a_warning_past_a_lost_filter_is_not_shown(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    """The threads of a forest put back one another's filters, and none can be left."""
    build = base_model.build_estimator

    def threads(task: Any, spec: dict[str, Any], *, seed: int) -> Any:
        estimator = build(task, spec, seed=seed)
        fit = estimator.fit

        def lose_it(x: Any, y: Any) -> Any:
            warnings.resetwarnings()
            warnings.warn("use delayed with Parallel", stacklevel=1)
            return fit(x, y)

        estimator.fit = lose_it
        return estimator

    monkeypatch.setattr(base_model, "build_estimator", threads)
    before = list(warnings.filters)
    ModelTarget(_kinds("f1_macro"), metric="f1_macro").answer({})
    assert [str(each.message) for each in recwarn] == []
    assert list(warnings.filters) == before


def test_a_line_said_while_the_base_is_asked_is_not_lost(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    build = base_model.build_estimator

    def slow(task: Any, spec: dict[str, Any], *, seed: int) -> Any:
        estimator = build(task, spec, seed=seed)
        fit = estimator.fit
        estimator.fit = lambda x, y: os.write(1, b"still looking\n") and fit(x, y)
        return estimator

    monkeypatch.setattr(base_model, "build_estimator", slow)
    ModelTarget(_kinds("f1_macro"), metric="f1_macro").answer({})
    assert capfd.readouterr().out == "still looking\n"
