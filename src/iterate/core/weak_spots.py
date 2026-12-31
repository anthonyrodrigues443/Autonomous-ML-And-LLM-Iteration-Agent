"""Where a first model goes wrong on the training rows, what a photo network gets wrong, and
who paid for a new best.

The first model is the run's own baseline, fitted on four fifths of the training rows and
asked the fifth, five times, so every training row has an answer from a model that never
saw it. The holdout is only counted here: is a group big enough to be measured there?"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_numeric_dtype

from iterate.core.groups import (
    Rule,
    Test,
    as_numbers,
    by_count,
    in_words,
    listed,
    on_one_line,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from iterate.adapters.data.tabular import TabularDataset

FOLDS = 5
SEED = 0
# The baseline fits a set of trees for each label; past this many labels a forest answers
# as well in a fraction of the time.
MOST_BOOSTED = 10
FOREST = {
    "model": "sklearn.ensemble.RandomForestClassifier",
    "params": {"n_estimators": 200, "min_samples_leaf": 3, "n_jobs": -1, "random_state": SEED},
}
# A text value on fewer rows gets no column of its own, as in the baseline.
LEAST_ROWS = 20
# First answers past this many rows times labels come from a sample of the training rows.
MOST_CELLS = 600_000

# A weak group is all of this: enough records in training and in the holdout, not most of
# them, clearly worse than the rest, and better than the best group of shuffled marks.
FEWEST = 30
SMALLEST, LARGEST = 0.01, 0.50
GAP = 0.10
RATIO = 0.20
CLEAR = 3.0
SHUFFLES, LUCK = 200, 0.05
MOST_VALUES = 12
MOST_JOINED, JOINED_FEWEST, JOINED_CLEAR = 3, 20, 2.0
LINES = 5
LEVELS = 10
# The ends of a number are looked at where its quarters show nothing: 1 diamond in 20 is over
# 1.7 carats, and no quarter says so.
ENDS = (0.05, 0.1, 0.9, 0.95)
# A second column has to be this clear, since no shuffle says what luck finds there.
CLEAR_INSIDE = 4.0
_BLOCK = 256

# A photo class is looked at from this many validation photos on, and it is weak where it is
# this far under the others. A pair is a mix-up where this part of a class is called the other.
LEAST_PHOTOS, UNDER, MIXED_UP = 10, 0.05, 0.05
# Of either, the lines name this many at most.
MOST_NAMED = 3


@dataclass(frozen=True)
class First:
    """What the first model says of each training row. ``odds``: a column a label. ``unusable``:
    how many of its numbers stand in for an answer that was none."""

    said: np.ndarray
    truth: np.ndarray
    odds: pd.DataFrame | None
    rows: np.ndarray
    unusable: int = 0
    # Whose each row is, where the split holds whole owners back.
    owners: np.ndarray | None = None

    def missed(self) -> np.ndarray:
        """1 a wrong answer, or how far off a number is."""
        if self.odds is None:
            return np.asarray(np.abs(self.said.astype(float) - self.truth.astype(float)))
        return np.asarray(self.said != self.truth, dtype=float)


Cause = Literal["", "blind", "seldom", "less"]


@dataclass(frozen=True)
class Spot:
    """One group on the training rows. ``here`` and ``elsewhere``: the share of its records
    the first model misses, and of the label's other records. For a number, how far off it
    is there, and on the other rows of the same predicted level."""

    rule: Rule
    label: str
    words: str
    records: int
    holdout: int
    here: float
    elsewhere: float
    clear: float
    cause: Cause = ""
    # How common the label is there and overall, or how far off as a share of the value.
    there: float = 0.0
    overall: float = 0.0


def first_answers(dataset: TabularDataset) -> First:
    """The baseline model's answer for each training row, from the fold it was left out of. A
    fold holds whole owners back where the split does."""
    from sklearn.model_selection import KFold, StratifiedKFold

    x, y = dataset.train_features, dataset.train_target
    labels = dataset.task == "classification"
    rows = np.arange(len(x))
    most = MOST_CELLS // (max(1, y.nunique()) if labels else 1)
    if len(rows) > most:
        rows = np.sort(np.random.default_rng(SEED).choice(rows, most, replace=False))
        x, y = x.iloc[rows], y.iloc[rows]
        dataset = replace(dataset, train_features=x, train_target=y)
    if (owners := dataset.owners_of(x)) is not None:
        first = answers_from(whole_folds(owners, y, labels), dataset)
        return replace(first, rows=rows, owners=owners)
    folds: Any = KFold
    if labels and y.value_counts().min() >= FOLDS:
        folds = StratifiedKFold
    deal = folds(FOLDS, shuffle=True, random_state=SEED).split(x, y if labels else None)
    return replace(answers_from(deal, dataset), rows=rows)


def whole_folds(
    owners: np.ndarray, target: pd.Series, labels: bool
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The rows to learn from and to ask about, five times, with no owner in both."""
    from iterate.core import together

    part = together.dealt(owners, target, labels, parts=FOLDS, seed=SEED)
    return [(np.flatnonzero(part != one), np.flatnonzero(part == one)) for one in range(FOLDS)]


def answers_from(folds: Iterable[tuple[np.ndarray, np.ndarray]], dataset: TabularDataset) -> First:
    """The baseline model's answer for each training row, from these folds."""
    from iterate.targets.model import ModelTarget

    x, y = dataset.train_features, dataset.train_target
    labels = dataset.task == "classification"
    classes = sorted(y.unique().tolist()) if labels else []
    said = np.empty(len(x), dtype=object)
    odds = np.zeros((len(x), len(classes)))
    for fit, held in folds:
        fold = replace(
            dataset,
            train_features=x.iloc[fit],
            train_target=y.iloc[fit],
            test_features=x.iloc[held],
            test_target=y.iloc[held],
        )
        target = ModelTarget(fold, metric="accuracy" if labels else "rmse")
        model = FOREST if len(classes) > MOST_BOOSTED else {}
        answers, chances, seen = target.answer(model, least=LEAST_ROWS)
        said[held] = answers
        for column, label in enumerate(seen):
            odds[held, classes.index(label)] = chances[:, column]
    truth, rows = y.to_numpy(), np.arange(len(x))
    if not labels:
        return First(said.astype(float), truth.astype(float), None, rows)
    names = [str(c) for c in classes]
    texts = np.array([str(v) for v in said], dtype=object)
    return First(
        texts,
        np.array([str(v) for v in truth], dtype=object),
        pd.DataFrame(odds, columns=names),
        rows,
    )


def spread_by_luck(each: np.ndarray, owners: np.ndarray | None = None) -> float:
    """How far luck alone moves the sum of what each record gains or loses. ``owners``: whose
    each record is, for ten visits of one patient go one way and are one draw. One draw is no
    more than luck, however many records it is."""
    if owners is not None:
        each = np.bincount(pd.factorize(owners)[0], each)
    squares = each**2
    return math.sqrt(max(1.0, squares.max(), squares.sum() - each.sum() ** 2 / len(each)))


# ─── Every group one column can name ───────────────────────────────────────


@dataclass(frozen=True)
class _Column:
    """What a column is, by the whole table: one label's rows alone can make a number look
    like an id, and have other common values."""

    name: Any
    # Its different values, the most common first; none for an id, a free text and a number
    # that is looked at by its quarters.
    values: tuple[Any, ...]
    quarters: bool
    years: bool


def _columns(whole: pd.DataFrame) -> list[_Column]:
    out = []
    for name in whole.columns:
        cells = whole[name]
        if cells.map(type).isin([list, dict, set, tuple]).any():
            continue
        number = is_numeric_dtype(cells) and not is_bool_dtype(cells)
        filled, an_id = cells.dropna(), _names_a_row(cells)
        if number:
            filled = filled[np.isfinite(filled)]
        quarters = number and not an_id and filled.nunique() > 10
        years = number and _years(filled)
        values = [] if an_id or quarters else by_count(cells)
        if len(values) > 0.5 * len(cells):
            values = []
        out.append(_Column(name, tuple(values), quarters, years))
    return out


def _years(filled: pd.Series) -> bool:
    return bool((filled.between(1800, 2100) & (filled % 1 == 0)).all())


def said(rule: Rule, frame: pd.DataFrame) -> str:
    """The rule as a screen says it, for a rule that was not found here."""
    years = set()
    for column in {test.column for way in rule.ways for test in way}:
        cells = frame[column].dropna()
        if is_numeric_dtype(cells) and not is_bool_dtype(cells) and _years(cells):
            years.add(column)
    return in_words(rule, years)


def every_group(frame: pd.DataFrame, whole: pd.DataFrame | None = None) -> list[tuple[Rule, str]]:
    """Each value of a column, the rest of a column with many, each quarter of a number and
    both sides of it, the empty cells: the rule and how a person reads it. ``whole``: the
    table that says what a column is and which values are common, where ``frame`` is a part."""
    return _groups_in(frame, _columns(frame if whole is None else whole))


def _groups_in(frame: pd.DataFrame, columns: Sequence[_Column]) -> list[tuple[Rule, str]]:
    out: list[tuple[Rule, str]] = []
    for one in columns:
        cells, column = frame[one.name], str(one.name)
        rules = []
        if cells.isna().any() and cells.notna().any():
            rules.append(_all_of(Test(column, "is empty")))
        top = one.values[:MOST_VALUES]
        if cells.nunique(dropna=False) > 1:
            if one.quarters:
                rules += _quarters(column, as_numbers(cells))
            rules += [listed(column, [value]) for value in top]
        out += [(rule, in_words(rule, {column} if one.years else ())) for rule in rules]
        if cells.nunique(dropna=False) > 1 and len(one.values) > MOST_VALUES:
            words = f"{column} is not one of its {MOST_VALUES} most common values"
            out.append((listed(column, top, out=True), words))
    return out


def _names_a_row(cells: pd.Series) -> bool:
    return cells.nunique(dropna=False) == len(cells) and not is_float_dtype(cells)


def _all_of(*tests: Test) -> Rule:
    return Rule((tests,))


def _cuts(cells: pd.Series, parts: Sequence[float]) -> list[float]:
    """Where these parts of a number end, in the figures a person reads."""
    finite = cells[np.isfinite(cells)]
    if finite.empty:
        return []
    cuts = np.unique(np.quantile(finite, parts))
    return [float(f"{cut:.6g}") for cut in cuts if cut < cells.max()]


def _quarters(column: str, cells: pd.Series) -> list[Rule]:
    at = _cuts(cells, [0.25, 0.5, 0.75])
    out = [_all_of(Test(column, op, (cut,))) for cut in at for op in ("<=", ">")]
    for low, high in itertools.pairwise(at):
        out.append(_all_of(Test(column, ">", (low,)), Test(column, "<=", (high,))))
    return out


def _ends_in(frame: pd.DataFrame, columns: Sequence[_Column]) -> list[tuple[Rule, str]]:
    """The lowest and the highest twentieth and tenth of each number."""
    out = []
    for one in columns:
        cells, column = frame[one.name], str(one.name)
        if not one.quarters or cells.nunique(dropna=False) < 2:
            continue
        numbers = as_numbers(cells)
        for op, parts in (("<=", ENDS[:2]), (">", ENDS[2:])):
            for cut in _cuts(numbers, parts):
                rule = _all_of(Test(column, op, (cut,)))
                out.append((rule, in_words(rule, {column} if one.years else ())))
    return out


# ─── Which of them the first model is clearly worse on ─────────────────────


@dataclass(frozen=True)
class _Weighed:
    records: np.ndarray
    here: np.ndarray
    level: np.ndarray
    gap: np.ndarray
    clear: np.ndarray


@dataclass
class _Marks:
    """The misses of the records looked at. ``level``: what a fair comparison holds fixed,
    the tenth a number's PREDICTED value falls in; all the same for a label."""

    missed: np.ndarray
    level: np.ndarray
    number: bool
    owners: np.ndarray | None = None
    _by_level: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._by_level = [np.flatnonzero(self.level == k) for k in np.unique(self.level)]

    def of(self, rows: np.ndarray) -> _Marks:
        owners = None if self.owners is None else self.owners[rows]
        return _Marks(self.missed[rows], self.level[rows], self.number, owners)

    @property
    def lift(self) -> float:
        return RATIO if self.number else GAP

    def expected(self, held: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What each group would miss if its rows were like their level, and how much that
        varies when the misses are shuffled inside the levels."""
        total, spread = np.zeros(len(held)), np.zeros(len(held))
        for rows in self._by_level:
            many, inside = len(rows), held[:, rows].sum(1).astype(float)
            total += inside * self.missed[rows].mean()
            if many > 1:
                spread += inside * (many - inside) / many * self.missed[rows].var(ddof=1)
        return total, spread

    def weigh(self, held: np.ndarray) -> _Weighed:
        everyone = held.shape[1]
        records = held.sum(1).astype(float)
        got = np.concatenate(
            [held[i : i + _BLOCK].astype(float) @ self.missed for i in range(0, len(held), _BLOCK)]
            or [np.zeros(0)]
        )
        total, spread = self.expected(held)
        with np.errstate(divide="ignore", invalid="ignore"):
            rest = everyone / (everyone - records)
            gap = got / total - 1 if self.number else (got - total) / records * rest
            clear = np.where(spread > 0, (got - total) / np.sqrt(spread), 0.0)
            if self.owners is not None:
                clear = np.minimum(clear, (got - total) / np.sqrt(self._by_owner(held)))
            return _Weighed(
                records,
                got / records,
                total / records,
                np.nan_to_num(gap, nan=-1.0, posinf=-1.0, neginf=-1.0),
                clear,
            )

    def _by_owner(self, held: np.ndarray) -> np.ndarray:
        """How much the misses of each group vary when luck draws owners: one hard patient with
        ten visits makes any group look weak."""
        from scipy.sparse import csr_array

        assert self.owners is not None
        over = self.missed.astype(float)
        for rows in self._by_level:
            over[rows] -= over[rows].mean()
        its = csr_array((over, (pd.factorize(self.owners)[0], np.arange(len(over)))))
        # What a group takes of a level it would miss by luck too.
        usual = np.stack([its[:, rows].sum(axis=1) for rows in self._by_level])
        out = [np.zeros(0)]
        for i in range(0, len(held), _BLOCK):
            part = held[i : i + _BLOCK]
            share = np.stack([part[:, rows].mean(axis=1) for rows in self._by_level], axis=1)
            each = (its @ part.T.astype(float)).T - share @ usual
            out.append((each**2).sum(axis=1))
        return np.concatenate(out)

    def elsewhere(self, inside: np.ndarray) -> float:
        """What the records outside a group miss, at the group's own mix of levels."""
        missed = records = 0.0
        for rows in self._by_level:
            its = inside[rows]
            if its.any() and not its.all():
                missed += its.sum() * self.missed[rows[~its]].mean()
                records += its.sum()
        return float(missed / records if records else self.missed[~inside].mean())

    def by_luck(self, groups: list[tuple[Rule, str]], held: np.ndarray, seed: int) -> np.ndarray:
        """How clear the best group looks in each shuffle of the misses, when none is weak."""
        everyone, whole = held.shape[1], held
        records = held.sum(1)
        fair = (records >= max(FEWEST, SMALLEST * everyone)) & (records <= LARGEST * everyone)
        held, records = held[fair], records[fair].astype(float)
        values = [
            [whole[np.ix_(at, rows)].astype(np.float32) for rows in self._by_level]
            for at in _to_join(groups, whole).values()
        ]
        if not len(held) and not values:
            return np.zeros(SHUFFLES)
        total, spread = self.expected(held)
        # A gap is the same in any unit, and in this one the squares of a number fit float32.
        unit = (float(self.missed.mean()) or 1.0) if self.number else 1.0
        total, spread = total / unit, spread / unit**2
        missed = (self.missed / unit).astype(np.float32)
        rng = np.random.default_rng([SEED, seed])
        best: list[float] = []
        shuffled = np.empty((everyone, 25), np.float32)
        for _ in range(0, SHUFFLES, 25):
            for column in range(25):
                for rows in self._by_level:
                    shuffled[rows, column] = missed[rng.permutation(rows)]
            top = np.zeros(25)
            for i in range(0, len(held), _BLOCK):
                part = slice(i, i + _BLOCK)
                got = held[part].astype(np.float32) @ shuffled
                over = got - total[part, None]
                clear = over / np.sqrt(np.maximum(spread[part], 1e-12))[:, None]
                rest = everyone / (everyone - records[part])
                gap = (
                    got / np.maximum(total[part], 1e-12)[:, None] - 1
                    if self.number
                    else over / records[part, None] * rest[:, None]
                )
                top = np.maximum(top, np.where(gap >= self.lift, clear, 0.0).max(0))
            # Joined values were picked by their misses, so luck gets to pick them too.
            if values:
                by_level = [shuffled[rows] for rows in self._by_level]
                top = np.maximum(top, _joined_by_luck(values, by_level, self))
            best += top.tolist()
        return np.array(best)


def _to_join(groups: list[tuple[Rule, str]], held: np.ndarray) -> dict[str, list[int]]:
    """The groups that are one value of a column, by column, where there are three or more."""
    values: dict[str, list[int]] = {}
    for i, (rule, _) in enumerate(groups):
        ((test, *more), *ways) = rule.ways
        if test.op == "==" and not more and not ways and held[i].sum() >= JOINED_FEWEST:
            values.setdefault(test.column, []).append(i)
    return {column: at for column, at in values.items() if len(at) > 2}


def _joined_by_luck(
    values: list[list[np.ndarray]], shuffled: list[np.ndarray], marks: _Marks
) -> np.ndarray:
    """What ``_joined`` finds in each shuffle, at its clearest. ``shuffled``: the misses of each
    level; ``values``: for each column and level, the records of each value. Two values never
    share a record, so their sums are enough and no rows are read again."""
    top = np.zeros(shuffled[0].shape[1])
    everyone, number, lift = sum(map(len, shuffled)), marks.number, marks.lift
    squares = [missed**2 for missed in shuffled] if number else shuffled
    all_of_it = [np.ones((1, len(missed)), missed.dtype) for missed in shuffled]
    whole = _sums(all_of_it, shuffled, squares)
    for held in values:
        sums = _sums(held, shuffled, squares)
        order = np.argsort(-_weigh_sums(sums, whole, number)[0], axis=0, kind="stable")
        sums = np.take_along_axis(sums, order[None, None, :MOST_JOINED], axis=2)
        for many in range(2, min(MOST_JOINED, len(order) - 1) + 1):
            each, together = sums[:, :, :many], sums[:, :, :many].sum(2, keepdims=True)
            gap, clear = _weigh_sums(each, each + whole - together, number)
            alone = ((gap >= lift) & (clear >= JOINED_CLEAR)).all(0)
            (gap,), (clear,) = _weigh_sums(together, whole, number)
            records = together[0].sum(0)[0]
            fair = (records >= max(FEWEST, SMALLEST * everyone)) & (records <= LARGEST * everyone)
            fair &= (everyone - records >= FEWEST) & alone & (gap >= lift)
            top = np.maximum(top, np.where(fair, clear, 0.0))
    return top


def _sums(
    held: list[np.ndarray], shuffled: list[np.ndarray], squares: list[np.ndarray]
) -> np.ndarray:
    """How many records, their misses and the squares of those: by level, value and shuffle.
    The square of a miss that is 0 or 1 is the miss."""
    got = [part @ missed for part, missed in zip(held, shuffled, strict=True)]
    more = got
    if squares is not shuffled:
        more = [part @ square for part, square in zip(held, squares, strict=True)]
    records = [np.broadcast_to(part.sum(1)[:, None], got[0].shape) for part in held]
    return np.array([records, got, more], float)


def _weigh_sums(
    inside: np.ndarray, everyone: np.ndarray, number: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The gap of each group and how clear it is, as ``weigh`` has them, from such sums."""
    (records, got, _), (many, missed, squares) = inside, everyone
    mean = missed / np.maximum(many, 1)
    noise = (squares - missed * mean) / np.maximum(many - 1, 1)
    total = (records * mean).sum(0)
    spread = (records * (many - records) / np.maximum(many, 1) * noise).sum(0)
    records, got, many = records.sum(0), got.sum(0), many.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = got / total - 1 if number else (got - total) / records * many / (many - records)
        clear = np.where(spread > 0, (got - total) / np.sqrt(spread), 0.0)
    return np.nan_to_num(gap, nan=-1.0, posinf=-1.0, neginf=-1.0), clear


def _joined(
    groups: list[tuple[Rule, str]], held: np.ndarray, marks: _Marks
) -> list[tuple[tuple[Rule, str], np.ndarray]]:
    """The two or three weakest values of one column as one group, where each is weak by
    itself against what stays outside."""
    out = []
    for column, at in _to_join(groups, held).items():
        order = [at[k] for k in np.argsort(-marks.weigh(held[at]).gap, kind="stable")]
        for many in range(2, min(MOST_JOINED, len(at) - 1) + 1):
            together = np.any(held[order[:many]], axis=0)
            if (~together).sum() < FEWEST:
                break
            alone = []
            for i in order[:many]:
                rows = np.flatnonzero(held[i] | ~together)
                one = marks.of(rows).weigh(held[i][None, rows])
                alone.append(one.gap[0] >= marks.lift and one.clear[0] >= JOINED_CLEAR)
            if all(alone):
                named = [groups[i][0].ways[0][0].values[0] for i in order[:many]]
                said = [groups[i][1].removeprefix(f"{column} is ") for i in order[:many]]
                words = f"{column} is {' or '.join(said)}"
                out.append(((listed(column, named), words), together))
    return out


@dataclass
class _Look:
    """The records of one label, or all rows of a number, and every group they fall in."""

    label: str | None
    frame: pd.DataFrame
    marks: _Marks
    holdout: pd.DataFrame
    columns: Sequence[_Column]
    groups: list[tuple[Rule, str]] = field(default_factory=list)
    held: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    # How many of the groups, the last ones, are the end of a number.
    ends: int = 0

    def __post_init__(self) -> None:
        if len(self.frame) >= 2 * FEWEST:
            ends = _ends_in(self.frame, self.columns)
            self.groups = [*_groups_in(self.frame, self.columns), *ends]
            self.ends = len(ends)
        if self.groups:
            self.held = np.array([rule.mask(self.frame) for rule, _ in self.groups])


def _luck(looks: Sequence[_Look]) -> float:
    """How clear a group has to be: past the best group of the whole table, all labels at
    once, in 95 of 100 shuffles of the misses."""
    best = [look.marks.by_luck(look.groups, look.held, at) for at, look in enumerate(looks)]
    return max(CLEAR, float(np.quantile(np.max(best, axis=0), 1 - LUCK))) if best else CLEAR


def _worse(marks: _Marks, got: _Weighed, measured: np.ndarray, bar: float) -> np.ndarray:
    """Which groups are weak as a whole: enough records in training and in the holdout, not
    most of them, and worse than the rest by enough and clearly. ``bar``: how clearly."""
    everyone = len(marks.missed)
    return np.asarray(
        (got.records >= max(FEWEST, SMALLEST * everyone))
        & (got.records <= LARGEST * everyone)
        & (measured >= FEWEST)
        & (got.gap >= marks.lift)
        & (got.clear >= bar)
    )


def _weak(look: _Look, bar: float) -> list[tuple[Rule, str, int, int, float, float, float, float]]:
    """The weak groups, each looked for only among the records no earlier one holds."""
    marks, holdout, groups, held = look.marks, look.holdout, look.groups, look.held
    everyone = len(look.frame)
    an_end = np.arange(len(groups)) >= len(groups) - look.ends
    if joined := _joined(groups, held, marks):
        groups = [*groups, *(group for group, _ in joined)]
        held = np.vstack([held, *(rows[None] for _, rows in joined)])
        an_end = np.append(an_end, np.zeros(len(joined), dtype=bool))
    shortest: dict[bytes, tuple[bool, int, int]] = {}
    for i, (_, words) in enumerate(groups):
        same, one = held[i].tobytes(), (bool(an_end[i]), len(words), i)
        shortest[same] = min(shortest.get(same, one), one)
    keep = sorted(i for *_, i in shortest.values())
    groups, held, an_end = [groups[i] for i in keep], held[keep], an_end[keep]
    measured = np.array([int(rule.mask(holdout).sum()) for rule, _ in groups])
    whole = marks.weigh(held)
    fair = _worse(marks, whole, measured, bar)
    left = np.ones(everyone, dtype=bool)
    picks: list[int] = []
    columns = [rule.ways[0][0].column for rule, _ in groups]
    while len(picks) < LINES and left.sum() >= 2 * FEWEST:
        now = marks.of(np.flatnonzero(left)).weigh(held[:, left])
        used = {columns[i] for i in picks}
        ok = (
            fair
            & (now.records >= FEWEST)
            & (left.sum() - now.records >= FEWEST)
            & (now.gap >= marks.lift)
            & (now.clear >= CLEAR)
            & (now.records >= 0.5 * whole.records)
            & np.array([column not in used for column in columns])
        )
        if not ok.any():
            break
        # An end taken before a quarter leaves most of what is weak around it in no group.
        if not an_end[ok].all():
            ok &= ~an_end
        # The gap that is left after two standard errors, so a sure one goes first.
        sure = now.gap * (1 - 2.0 / np.where(now.clear > 0, now.clear, 1.0))
        i = int(np.argmax(np.where(ok, sure, -np.inf)))
        picks.append(i)
        left &= ~held[i]
    return [
        (
            groups[i][0],
            groups[i][1],
            int(whole.records[i]),
            int(measured[i]),
            float(whole.here[i]),
            marks.elsewhere(held[i]),
            float(whole.gap[i]),
            float(whole.clear[i]),
        )
        for i in picks
    ]


def _looks(dataset: TabularDataset, first: First) -> list[_Look]:
    """The records of each label, or all rows of a number, where a group can be named there."""
    frame = dataset.train_features.iloc[first.rows].reset_index(drop=True)
    columns = _columns(dataset.train_features)
    if first.odds is None:
        looks = [_Look(None, frame, _marks(first), dataset.test_features, columns)]
    else:
        truth = dataset.test_target.astype(str).to_numpy()
        looks = []
        for label in first.odds.columns:
            rows = np.flatnonzero(first.truth == label)
            if len(rows) < 2 * FEWEST:
                continue
            held = dataset.test_features[truth == label]
            its = frame.iloc[rows].reset_index(drop=True)
            looks.append(_Look(label, its, _marks(first, rows), held, columns))
    return [look for look in looks if look.groups]


def find(dataset: TabularDataset, first: First) -> list[Spot]:
    """The groups the first model is clearly worse on, the surest gap first. On labels the
    records of each label are looked at by themselves, so a group is a rule and one true
    label: leavers on a yearly contract and stayers on a monthly one are different groups."""
    frame = dataset.train_features.iloc[first.rows].reset_index(drop=True)
    looks = _looks(dataset, first)
    bar = _luck(looks)
    spots = []
    for look in looks:
        label = look.label
        why = _Causes(first, label)
        for rule, words, records, holdout, here, elsewhere, gap, clear in _weak(look, bar):
            cause, there, overall = why.of(rule.mask(frame))
            spot = Spot(
                rule,
                label or "",
                on_one_line(words),
                records,
                holdout,
                here,
                elsewhere,
                clear,
                cause,
                there,
                overall,
            )
            spots.append((gap * (1 - 2 / max(clear, 2.01)), spot))
    return [spot for _, spot in sorted(spots, key=lambda pair: -pair[0])]


def _marks(first: First, rows: np.ndarray | None = None) -> _Marks:
    """The misses of a number on all rows, or of one label on its own ``rows``."""
    missed = first.missed()
    if rows is not None:
        its = None if first.owners is None else first.owners[rows]
        return _Marks(missed[rows], np.zeros(len(rows), dtype=int), False, its)
    # A base that says one number for every row has no tenths: they are all of one level.
    level = pd.qcut(pd.Series(first.said), LEVELS, labels=False, duplicates="drop").fillna(0)
    return _Marks(missed, level.to_numpy(), True, first.owners)


def measure(
    dataset: TabularDataset, first: First, rule: Rule, label: str, words: str
) -> Spot | None:
    """One group by its rule, weighed as ``find`` weighs them; None where it holds none of the
    training records looked at, or all of them."""
    inside = rule.mask(dataset.train_features.iloc[first.rows])
    held = rule.mask(dataset.test_features)
    rows = None
    if first.odds is not None:
        rows = np.flatnonzero(first.truth == label)
        inside = inside[rows]
        held = held & (dataset.test_target.astype(str).to_numpy() == label)
    if not inside.any() or inside.all():
        return None
    marks = _marks(first, rows)
    got, elsewhere = marks.weigh(inside[None]), marks.elsewhere(inside)
    many, here, clear = int(inside.sum()), float(got.here[0]), float(got.clear[0])
    words = on_one_line(words)
    return Spot(rule, label, words, many, int(held.sum()), here, elsewhere, clear)


def weak_test(dataset: TabularDataset, first: First) -> Callable[[Spot], bool]:
    """Tells of a measured group whether it is weak, by the rules ``find`` goes by. How much
    worse it is comes from the two numbers of the group itself: for a number ``find`` leaves a
    group's own rows in what it compares with, which hides how weak a big one is. The shuffles
    that show what luck alone finds run once, for the first group that passes all the rest."""
    luck = functools.cache(lambda: _luck(_looks(dataset, first)))

    def is_weak(spot: Spot) -> bool:
        inside, rows = spot.rule.mask(dataset.train_features.iloc[first.rows]), None
        if first.odds is not None:
            rows = np.flatnonzero(first.truth == spot.label)
            inside = inside[rows]
        marks = _marks(first, rows)
        got, measured = marks.weigh(inside[None]), np.array([spot.holdout])
        if marks.number:
            gap = spot.here / spot.elsewhere - 1 if spot.elsewhere > 0 else math.inf
            got = replace(got, gap=np.array([gap]))
        return bool(_worse(marks, got, measured, CLEAR)[0]) and spot.clear >= luck()

    return is_weak


def worst_part(dataset: TabularDataset, first: First, spot: Spot) -> Spot | None:
    """The part of a weak group, by a value or a quarter of another column, that the first
    model is clearly worse on than on the rest of the group. None where no part is."""
    frame = dataset.train_features.iloc[first.rows].reset_index(drop=True)
    inside, held, rows = spot.rule.mask(frame), spot.rule.mask(dataset.test_features), None
    if first.odds is not None:
        rows = np.flatnonzero(first.truth == spot.label)
        frame, inside = frame.iloc[rows], inside[rows]
        held &= dataset.test_target.astype(str).to_numpy() == spot.label
    its = np.flatnonzero(inside)
    part, holdout = frame.iloc[its].reset_index(drop=True), dataset.test_features[held]
    used = {test.column for way in spot.rule.ways for test in way}
    parts = [
        (rule, words)
        for rule, words in every_group(part, dataset.train_features)
        if rule.ways[0][0].column not in used
    ]
    if not parts:
        return None
    marks = _marks(first, rows).of(its)
    got = marks.weigh(np.array([rule.mask(part) for rule, _ in parts]))
    measured = np.array([rule.mask(holdout).sum() for rule, _ in parts])
    ok = (
        (got.records >= FEWEST)
        & (len(its) - got.records >= FEWEST)
        & (measured >= FEWEST)
        & (got.gap >= marks.lift)
        & (got.clear >= CLEAR_INSIDE)
    )
    if not ok.any():
        return None
    sure = got.gap * (1 - 2.0 / np.where(got.clear > 0, got.clear, 1.0))
    rule, words = parts[int(np.argmax(np.where(ok, sure, -np.inf)))]
    both = Rule(tuple(a + b for a in spot.rule.ways for b in rule.ways))
    return measure(dataset, first, both, spot.label, f"{spot.words} and {words}")


# ─── Why a group is weak ───────────────────────────────────────────────────


class _Causes:
    """Code works out why, so no model has to guess. The odds are corrected as a whole
    first, or half of the groups would look like a blind spot."""

    def __init__(self, first: First, label: str | None) -> None:
        self._first, self._label = first, label
        self._odds = _corrected(first, label) if label is not None else None

    def of(self, inside: np.ndarray) -> tuple[Cause, float, float]:
        first, label = self._first, self._label
        if self._odds is None:
            share = first.missed() / np.maximum(np.abs(first.truth.astype(float)), 1e-9)
            return "", float(share[inside].mean()), float(share[~inside].mean())
        is_it, said = first.truth == label, first.said == label
        there, overall = float(is_it[inside].mean()), float(is_it.mean())
        quiet = inside & ~said
        missed, odds = float((is_it & quiet).sum()), self._odds[quiet]
        spread = math.sqrt(max(float((odds * (1 - odds)).sum()), 1e-9))
        if (missed - float(odds.sum())) / spread > CLEAR:
            return "blind", there, overall
        if said[inside].mean() < said.mean() / 2:
            return "seldom", there, overall
        return ("less" if there < 0.85 * overall else ""), there, overall


def _corrected(first: First, label: str) -> np.ndarray:
    """The first model's odds of the label, put right by one curve fitted in five folds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    assert first.odds is not None
    is_it = (first.truth == label).astype(int)
    odds: np.ndarray = np.clip(first.odds[label].to_numpy(), 1e-6, 1 - 1e-6)
    if min(is_it.sum(), len(is_it) - is_it.sum()) < FOLDS:
        return odds
    x, out = np.log(odds / (1 - odds)).reshape(-1, 1), np.zeros(len(odds))
    for fit, held in StratifiedKFold(FOLDS, shuffle=True, random_state=1).split(x, is_it):
        out[held] = LogisticRegression(C=1e6).fit(x[fit], is_it[fit]).predict_proba(x[held])[:, 1]
    return out


# ─── What a photo network gets wrong ───────────────────────────────────────


@dataclass(frozen=True)
class WeakClass:
    """A class a network gets wrong more often than the others."""

    label: str
    photos: int
    right: int
    # The share of the other classes' photos that it gets right.
    others: float


@dataclass(frozen=True)
class MixUp:
    """Two classes a network takes for each other. ``there``: how many photos of the one it
    calls the other, ``back``: the other way round, which is no more often."""

    one: str
    other: str
    there: int
    photos: int
    back: int
    back_photos: int


@dataclass(frozen=True)
class Wrong:
    """What a network gets wrong on photos it did not learn from: ``missed`` of them all, the
    classes clearly under the others and the pairs taken for each other, the most mistakes
    first."""

    photos: int
    missed: int
    classes: int
    # How many of the classes have too few photos to tell.
    few: int
    weak: tuple[WeakClass, ...]
    mixed: tuple[MixUp, ...]


def gets_wrong(called: Mapping[str, Mapping[str, int]]) -> Wrong:
    """``called``: for each true class, how many of its photos the network called which class."""
    from scipy.stats import binom, hypergeom

    photos = {label: sum(said.values()) for label, said in called.items()}
    wrong = {label: many - called[label].get(label, 0) for label, many in photos.items()}
    every, missed, classes = sum(photos.values()), sum(wrong.values()), len(photos)
    enough = [
        label
        for label, many in photos.items()
        if many >= LEAST_PHOTOS and every - many >= LEAST_PHOTOS
    ]
    weak = []
    for label in enough:
        many, bad = photos[label], wrong[label]
        others = (missed - bad) / (every - many)
        # Luck is shared out among all the classes looked at, and below among all the pairs.
        luck = hypergeom.sf(bad - 1, every, missed, many) * len(enough)
        if bad / many - others > UNDER - 1e-9 and luck < LUCK:
            weak.append(WeakClass(label, many, many - bad, 1 - others))
    pairs = {(a, b): n for a, said in called.items() for b, n in said.items() if a != b and n}
    looked_at = sum(many >= FEWEST for many in photos.values()) * (classes - 1)

    def taken_for(one: str, other: str) -> bool:
        """Whether more photos of the one are called the other than an even spread of all the
        mistakes would put there."""
        many, of = pairs.get((one, other), 0), photos.get(one, 0)
        if of < FEWEST or many / of < MIXED_UP - 1e-9:
            return False
        even = max(missed / every, wrong[one] / of) / (classes - 1)
        return bool(binom.sf(many - 1, of, even) * looked_at < LUCK)

    mixed = []
    # Of two classes every mistake calls one the other, which the class itself says already.
    for one, other in pairs if classes > 2 else ():
        there, back = pairs[one, other], pairs.get((other, one), 0)
        if back > there or (back == there and other < one):
            continue
        if taken_for(one, other) or taken_for(other, one):
            mixed.append(MixUp(one, other, there, photos[one], back, photos.get(other, 0)))
    return Wrong(
        every,
        missed,
        classes,
        classes - len(enough),
        tuple(sorted(weak, key=lambda x: x.right - x.photos)[:MOST_NAMED]),
        tuple(sorted(mixed, key=lambda x: -x.there - x.back)[:MOST_NAMED]),
    )


def wrong_lines(wrong: Wrong, target: str, *, own: bool = False) -> list[str]:
    """What a network gets wrong, in words for the user. No share here is one of the holdout's,
    so none is offered as a number for a bar. ``own``: the agent's code trained it, and only its
    word says on which photos."""
    these = f"{wrong.photos:,} training photos"
    unseen = "its code was told not to learn from" if own else "it did not learn from"

    def who(label: str) -> str:
        return on_one_line(f"{target} = {label}")

    if wrong.weak or wrong.mixed:
        others = f"the other class{'es' * (wrong.classes > 2)}"
        out = [f"What this network gets wrong, counted on {these} {unseen}, not on the holdout:"]
        for weak in wrong.weak:
            rest = wrong.photos - weak.photos
            right = f"{weak.right:,} of {weak.photos:,} right"
            out.append(
                f"{who(weak.label)}: {right}, {others} {round(weak.others * rest):,} of {rest:,}"
            )
        for x in wrong.mixed:
            ways = [(x.one, x.other, x.there, x.photos), (x.other, x.one, x.back, x.back_photos)]
            each = [
                f"{who(true)}, {many:,} of {of:,} called {on_one_line(said)}"
                for true, said, many, of in ways
                if many
            ]
            out.append(f"Mixed up: {'; '.join(each)}")
        return [*out, "The table at the end counts these on the holdout, for every try."]
    if wrong.few == wrong.classes:
        return [
            "Too few photos to tell which classes this network gets wrong most: that takes"
            f" {LEAST_PHOTOS} of a class among the training photos {unseen}."
        ]
    line = f"No class stands out: of {these} {unseen}, this network gets"
    if not wrong.missed:
        return [f"{line} none wrong."]
    line += f" {wrong.missed:,} wrong, and no class clearly more often than the others."
    if wrong.few:
        have = "has" if wrong.few == 1 else "have"
        line += f" {wrong.few:,} of the {wrong.classes:,} classes {have} too few photos to tell."
    return [line]


# ─── Who paid for a new best ───────────────────────────────────────────────


@dataclass(frozen=True)
class Paid:
    """One label's records before and after, and the group that holds most of a loss."""

    label: str
    records: int
    before: int
    after: int
    clear: float
    words: str = ""
    rule: Rule | None = None
    group: tuple[int, int, int] = (0, 0, 0)
    lost: int = 0
    # The group's number on the pause's screen, 0 for one it does not list.
    number: int = 0
    # How many standard errors make a change clear in this table.
    sure: float = 2.0

    @property
    def few(self) -> bool:
        """Whether there are too few records to call any change clear."""
        return self.records < FEWEST

    @property
    def fell(self) -> bool:
        return not self.few and self.after < self.before and self.clear < -self.sure

    @property
    def rose(self) -> bool:
        return not self.few and self.after > self.before and self.clear > self.sure


@dataclass(frozen=True)
class Watched:
    """A group the pause listed, as the person knows it."""

    number: int
    rule: Rule
    label: str
    words: str


def sure_of(labels: int) -> float:
    """The standard errors a label's change needs, so that a table of many labels blames one
    by luck no more often than a table of two."""
    return NormalDist().inv_cdf(1 - 0.0455 / max(2, labels))


# A listed group that holds this part of the loss any group can hold is the one named.
NEARLY = 0.9


def who_paid(
    frame: pd.DataFrame,
    truth: np.ndarray,
    before: Sequence[Any],
    after: Sequence[Any],
    watched: Sequence[Watched] = (),
    whole: pd.DataFrame | None = None,
    owners: np.ndarray | None = None,
) -> list[Paid]:
    """What a new best found of each label beside the best it replaces. ``whole``: the training
    rows, whose common values the pause's groups go by. ``owners``: as in ``spread_by_luck``."""
    frame = frame.reset_index(drop=True)
    old, new = np.array(before, dtype=object), np.array(after, dtype=object)
    out: list[Paid] = []
    # Each label that fell: its place in ``out``, its rows, and which were right before and after.
    fell: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    labels = sorted(set(truth))
    sure = sure_of(len(labels))
    for label in labels:
        its = np.flatnonzero(truth == label)
        had, has = old[its] == label, new[its] == label
        lost, won, records = int((had & ~has).sum()), int((~had & has).sum()), len(its)
        luck = spread_by_luck(has.astype(float) - had, None if owners is None else owners[its])
        line = Paid(
            str(label),
            records,
            int(had.sum()),
            int(has.sum()),
            (won - lost) / luck,
            sure=sure,
        )
        if won - lost <= -FEWEST / 6 and line.fell:
            fell.append((len(out), its, had, has))
        out.append(line)
    best = [0.0] * len(out)
    # The slow part is finding a group's rows, so it is done once for all labels.
    for rule, words in every_group(frame, whole) if fell else ():
        rows = rule.mask(frame)
        for at, its, had, has in fell:
            inside = rows[its]
            many = int(inside.sum())
            # Only a record that was right can be lost, so the shares are of those.
            right, rest = int((had & inside).sum()), int((had & ~inside).sum())
            if many > LARGEST * len(its) or min(right, rest) < FEWEST:
                continue
            left = int((had & ~has & inside).sum())
            here, there = left / right, (int((had & ~has).sum()) - left) / rest
            error = math.sqrt(
                max(here * (1 - here), 0.01) / right + max(there * (1 - there), 0.01) / rest
            )
            gone = left - int((~had & has & inside).sum())
            if (here - there) / error < CLEAR or here - there < 0.05 or gone <= 0:
                continue
            if gone * (here - there) > best[at]:
                best[at] = gone * (here - there)
                out[at] = replace(
                    out[at],
                    words=words,
                    rule=rule,
                    group=(many, right, int((has & inside).sum())),
                    lost=gone,
                )
    for at, its, had, has in fell:
        if out[at].lost:
            out[at] = _by_number(out[at], frame, its, had, has, watched)
    return out


def _by_number(
    line: Paid,
    frame: pd.DataFrame,
    its: np.ndarray,
    had: np.ndarray,
    has: np.ndarray,
    watched: Sequence[Watched],
) -> Paid:
    """The same loss under a group the pause listed, when one holds nearly all of it."""
    enough = NEARLY * line.lost
    for one in watched:
        if one.label != line.label:
            continue
        inside = one.rule.mask(frame)[its]
        before, after = int((had & inside).sum()), int((has & inside).sum())
        if before - after < enough:
            continue
        enough = before - after
        line = replace(
            line,
            words=one.words,
            rule=one.rule,
            group=(int(inside.sum()), before, after),
            lost=before - after,
            number=one.number,
        )
    return line


def paid_lines(
    paid: list[Paid], target: str, than: str = "", *, spelled: bool = False
) -> list[str]:
    """What clearly got better and what clearly got worse, a line each. ``than``: " than try 2".
    ``spelled``: a listed group in words too, where the table that lists it is not at hand."""
    out = []
    if better := [p for p in paid if p.rose]:
        more = "; ".join(
            f"{p.after - p.before:,} more of the {p.records:,} with {target} = {p.label}"
            for p in better
        )
        out.append(f"Better{than}: {more}.")
    for p in (p for p in paid if p.fell):
        fewer = p.before - p.after
        line = f"Worse{than}: {fewer:,} fewer of the {p.records:,} with {target} = {p.label}."
        if p.words:
            where = f"the group {p.words}"
            if p.number:
                where = f"group {p.number}" + (f" ({p.words})" if spelled else "")
            line += f" {'All' if p.lost >= fewer else f'{p.lost:,}'} of them are in {where}."
        out.append(line)
    return out
