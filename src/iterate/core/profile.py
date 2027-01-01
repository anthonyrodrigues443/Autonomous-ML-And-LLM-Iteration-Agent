"""What the training rows hold, worked out by code before any try: what is predicted, which
columns tell the most about it, near copies, empty cells, repeated rows. The holdout is
never read."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_numeric_dtype

from iterate.core.setup import is_free_text

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iterate.adapters.data.tabular import TabularDataset

SEED = 0
FOLDS = 5
# Rows a column's strength is measured on; past them it no longer moves.
MOST_ROWS = 50_000
MOST_VALUES = 12
BINS = 10
# How much more than nothing a column has to tell to be named, and how alike two numbers
# have to be to be called copies.
TELLS = 0.05
ALIKE = 0.8
# Of tables where no column tells anything, the part that may name one by a normal curve. By
# luck a strength has a longer tail than that, so it is about 1 in 15.
LUCK = 0.02
# How many columns and how many odd things the screen names.
STRONGEST, ODD = 3, 2


@dataclass(frozen=True)
class Study:
    rows: int
    target: str
    columns: int
    # Each label and its share, the most common first; empty for a number and for free text.
    labels: tuple[tuple[str, float], ...]
    # A number's median, what 95 in 100 stay under, and its top.
    spread: tuple[float, float, float] | None
    # Each column and how well it tells the target by itself, 0 nothing and 1 everything.
    tells: tuple[tuple[str, float], ...]
    copies: tuple[tuple[str, str], ...]
    empty: tuple[tuple[str, int], ...]
    twice: int
    # Columns that can tell nothing: one value on every row, or another on every row.
    single: tuple[str, ...]
    names: tuple[str, ...]
    # How many different answers a column of free text has, else 0. No line may name one.
    free_text: int = 0


def study(dataset: TabularDataset) -> Study:
    x = dataset.train_features.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    y = dataset.train_target.reset_index(drop=True)
    labels = dataset.task == "classification"
    free_text = labels and is_free_text(dataset)
    named = labels and not free_text
    shares = y.astype(str).value_counts(normalize=True) if named else pd.Series(dtype=float)
    columns = [c for c in x.columns if not x[c].map(type).isin([list, dict, set, tuple]).any()]
    # An empty cell is a value too: a column of "Y" or nothing can tell everything.
    single = [c for c in columns if x[c].nunique() + x[c].isna().any() < 2]
    names = [
        c
        for c in columns
        if x[c].nunique(dropna=False) == len(x) and not is_float_dtype(x[c]) and c not in single
    ]
    asked = [c for c in columns if c not in single and c not in names]
    # A number that is missing orders no row. A missing label is one of the labels.
    rows = np.arange(len(x)) if labels else np.flatnonzero(y.notna())
    if len(rows) > MOST_ROWS:
        rows = np.sort(np.random.default_rng(SEED).choice(rows, MOST_ROWS, replace=False))
    told, whose = {}, dataset.owners_of(dataset.train_features)
    if whose is not None:
        whose = pd.factorize(whose[rows])[0]
    if not free_text:
        told = {
            c: _strength(x[c].iloc[rows], y.iloc[rows], labels, len(asked), whose) for c in asked
        }
    tells = sorted(told.items(), key=lambda pair: -pair[1])
    empty = dataset.train_features.isna().sum().sort_values(ascending=False)
    return Study(
        rows=len(x),
        target=str(dataset.target),
        columns=x.shape[1],
        labels=tuple((str(k), float(v)) for k, v in shares.items()),
        spread=None if labels else tuple(float(y.quantile(q)) for q in (0.5, 0.95, 1.0)),  # type: ignore[arg-type]
        tells=tuple((str(c), v) for c, v in tells if v >= TELLS),
        copies=tuple(_copies(x[asked].iloc[rows])),
        empty=tuple((str(c), int(n)) for c, n in empty.items() if n),
        twice=int(pd.concat([x.astype(str), y.astype(str)], axis=1).duplicated().sum()),
        single=tuple(str(c) for c in single if x[c].notna().any()),
        names=tuple(map(str, names)),
        free_text=int(y.nunique()) if free_text else 0,
    )


def _binned(cells: pd.Series) -> pd.Series:
    """The cells as groups: a value each, or bins of a number with many, and the empty ones. A
    value on more rows than a bin holds, such as an amount of 0, is a group of its own."""
    if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells.nunique() > MOST_VALUES:
        groups = pd.qcut(cells, BINS, duplicates="drop").astype(str)
        often = cells.map(cells.value_counts(normalize=True)) > 1 / BINS
        groups = groups.mask(often, cells.astype(str))
    else:
        groups = cells.astype(str).str.strip()
    return groups.where(cells.notna(), "")


def _strength(
    cells: pd.Series, y: pd.Series, labels: bool, asked: int, whose: np.ndarray | None = None
) -> float:
    """How well the column alone puts the rows in order, by the usual target of its groups
    in the other folds: 0 as good as chance, 1 perfect. The best label's, on many labels.
    What luck gives the best of the ``asked`` columns, on any label, counts as nothing.
    ``whose``: a number for the owner of each row, where the split holds whole ones back."""
    from scipy.stats import rankdata

    groups = _binned(cells)
    fold = np.random.default_rng(SEED).integers(0, FOLDS, len(groups))
    if whose is not None:
        fold = fold[whose]
    texts = y.astype(str) if labels else y
    wanted = texts.value_counts().index[:MOST_VALUES] if labels else [None]
    if labels and len(wanted) == 2:
        wanted = wanted[1:]
    sure = NormalDist().inv_cdf(1 - LUCK / (asked * len(wanted)))
    best = 0.0
    for label in wanted:
        truth = (texts == label).astype(float) if labels else y.astype(float)
        guess = np.zeros(len(groups))
        for k in range(FOLDS):
            out, held = fold != k, fold == k
            known = truth[out].groupby(groups[out]).mean()
            guess[held] = groups[held].map(known).fillna(truth[out].mean()).to_numpy()
        if labels:
            many = truth.sum()
            rest = len(truth) - many
            if not many or not rest:
                continue
            area = (rankdata(guess)[truth == 1].sum() - many * (many + 1) / 2) / (many * rest)
            told, error = 2 * float(area) - 1, 2 * math.sqrt((len(truth) + 1) / (12 * many * rest))
        elif len(truth) > 2 and guess.std() and truth.std():
            told = float(np.corrcoef(rankdata(guess), rankdata(truth))[0, 1])
            error = 1 / math.sqrt(len(truth) - 1)
        else:
            continue
        if whose is not None:
            # Of the rows in order, what those of each owner add. Luck draws an owner.
            place, size = rankdata(guess), truth if labels else rankdata(truth)
            each = np.bincount(whose, (place - place.mean()) * (size - size.mean()))
            error = max(error, told * math.sqrt((each**2).sum()) / each.sum()) if told > 0 else 1
        if told > sure * error:
            best = max(best, told)
    return best


def _copies(x: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs of columns that say nearly the same, the closest first. Numbers are compared on
    the rows that have both, at least half of all, and words with their empty cells."""
    numbers = [c for c in x if is_numeric_dtype(x[c]) and not is_bool_dtype(x[c])]
    half = math.ceil(len(x) / 2)
    pairs = []
    if len(numbers) > 1:
        # Spearman's, with each column ranked once: ranked again for every pair, a wide table
        # with empty cells takes minutes. Rounded, for a last digit must not order the pairs.
        alike = x[numbers].rank().corr(min_periods=half).abs().round(9).to_numpy()
        for a, b in np.argwhere(np.triu(alike >= ALIKE, 1)):
            pairs.append((float(alike[a, b]), str(numbers[a]), str(numbers[b])))
    # A value counts by when it first shows up, so words that go one to one read the same. The
    # pairs themselves are too many to compare on a wide table.
    said: dict[bytes, list[str]] = {}
    known = set(numbers)
    for c in x:
        if c not in known and x[c].nunique() <= MOST_VALUES:
            codes, values = pd.factorize(_binned(x[c]))
            if len(values) > 1:
                said.setdefault(codes.astype(np.int8).tobytes(), []).append(str(c))
    for same in said.values():
        pairs += [(1.0, a, b) for a, b in itertools.combinations(same, 2)]
    return [(a, b) for _, a, b in sorted(pairs, key=lambda pair: -pair[0])]


# ─── In words ──────────────────────────────────────────────────────────────


def lines(found: Study) -> list[str]:
    """The study in two lines: what is predicted and which columns tell the most about it,
    then at most two things to know about the rows."""
    target = found.target
    if found.free_text:
        said = f"{target} reads as free text: {found.free_text:,} different answers in "
        said += f"{found.rows:,} rows."
    elif len(found.labels) == 1:
        said = f"Every row has {target} = {found.labels[0][0]}."
    elif len(found.labels) == 2:
        rare, least = found.labels[-1]
        said = f"{of_100(least).capitalize()} rows have {target} = {rare}."
    elif found.labels:
        (often, share), (rare, least) = found.labels[0], found.labels[-1]
        said = f"{target} has {len(found.labels)} labels"
        said += (
            ", each about as common."
            if least > 0.8 * share
            else f", from {often} ({of_100(share)} rows) to {rare} ({of_100(least)})."
        )
    else:
        assert found.spread is not None
        years = found.spread[0] >= 1800 and found.spread[-1] <= 2100
        middle, high, top = (f"{v:.0f}" if years else _number(v) for v in found.spread)
        said = (
            f"{target} is a number: half are at most {middle}, 95 of 100 at most {high}, the"
            f" largest is {top}."
        )
    if most := [column for column, _ in found.tells[:STRONGEST]]:
        said += f" {_and(most)} {'tells' if len(most) == 1 else 'tell'} the most about it."
    elif not found.free_text:
        said += " No column tells much about it by itself."
    odd = _odd(found)[:ODD]
    return [said, f"{', and '.join(odd)}."] if odd else [said]


def _odd(found: Study) -> list[str]:
    out = []
    if found.empty:
        column, many = found.empty[0]
        cells = f"{many:,} cell{'s' * (many > 1)} of {column} {'are' if many > 1 else 'is'} empty"
        rest = len(found.empty) - 1
        some = f", as are some of {rest} more column{'s' * (rest > 1)}" if rest else ""
        out.append(cells + some)
    if found.twice:
        rows = f"{found.twice:,} row{'s repeat' if found.twice > 1 else ' repeats'}"
        out.append(f"{rows} an earlier one")
    if found.names:
        out.append(f"{_and(found.names)} {_is(found.names)} different on every row")
    if found.single:
        have = "has" if len(found.single) == 1 else "have"
        out.append(f"{_and(found.single)} {have} one value only")
    if found.copies:
        out.append(f"{found.copies[0][0]} and {found.copies[0][1]} say nearly the same")
    return out


def _and(names: Sequence[str]) -> str:
    """Up to three names as a person lists them."""
    if len(names) > STRONGEST:
        return f"{names[0]}, {names[1]} and {len(names) - 2} more columns"
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def _is(names: Sequence[str]) -> str:
    return "is" if len(names) == 1 else "are"


def of_100(share: float) -> str:
    """A share as a person says it. None and all are said of none and all only."""
    many = 100 * share
    if 0 < many <= 0.5:
        return "under 1 of 100"
    return "over 99 of 100" if 99.5 <= many < 100 else f"{many:.0f} of 100"


def rounded(numbers: Sequence[float]) -> list[float]:
    """The numbers in two digits, or in as many as keep them apart: 2008 to 2018, not 2000 to
    2000."""
    spread = max(numbers) - min(numbers)
    out = []
    for number in numbers:
        size = min((x for x in (abs(number), spread) if x > 0), default=1.0)
        out.append(round(number, 1 - math.floor(math.log10(size))))
    return out


def _number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value + 0.0:.4g}"
