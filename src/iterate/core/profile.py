"""What the training rows hold, worked out by code before any try: what is predicted, which
columns tell the most about it, near copies, empty cells, repeated rows. The holdout is
never read."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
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
    # Columns that can tell nothing: one value only, or another on every row.
    single: tuple[str, ...]
    names: tuple[str, ...]
    # Almost every row has an answer of its own, so no line may name one.
    free_text: bool = False


def study(dataset: TabularDataset) -> Study:
    x = dataset.train_features.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    y = dataset.train_target.reset_index(drop=True)
    labels = dataset.task == "classification"
    free_text = labels and is_free_text(dataset)
    named = labels and not free_text
    shares = y.astype(str).value_counts(normalize=True) if named else pd.Series(dtype=float)
    columns = [c for c in x.columns if not x[c].map(type).isin([list, dict, set, tuple]).any()]
    single = [c for c in columns if x[c].nunique() < 2]
    names = [
        c
        for c in columns
        if x[c].nunique(dropna=False) == len(x) and not is_float_dtype(x[c]) and c not in single
    ]
    asked = [c for c in columns if c not in single and c not in names]
    rows = np.arange(len(x))
    if len(rows) > MOST_ROWS:
        rows = np.sort(np.random.default_rng(SEED).choice(rows, MOST_ROWS, replace=False))
    told = {} if free_text else {c: _strength(x[c].iloc[rows], y.iloc[rows], labels) for c in asked}
    tells = sorted(told.items(), key=lambda pair: -pair[1])
    filled = x.isna().sum()
    return Study(
        rows=len(x),
        target=str(dataset.target),
        columns=x.shape[1],
        labels=tuple((str(k), float(v)) for k, v in shares.items()),
        spread=None if labels else tuple(float(y.quantile(q)) for q in (0.5, 0.95, 1.0)),  # type: ignore[arg-type]
        tells=tuple((str(c), v) for c, v in tells if v >= TELLS),
        copies=tuple(_copies(x[asked].iloc[rows])),
        empty=tuple((str(c), int(n)) for c, n in filled.sort_values(ascending=False).items() if n),
        twice=int(pd.concat([x[columns].astype(str), y.astype(str)], axis=1).duplicated().sum()),
        single=tuple(map(str, single)),
        names=tuple(map(str, names)),
        free_text=free_text,
    )


def _binned(cells: pd.Series) -> pd.Series:
    """The cells as groups: a value each, or bins of a number with many."""
    if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells.nunique() > MOST_VALUES:
        return pd.qcut(cells, BINS, duplicates="drop").astype(str)
    return cells.astype(str).str.strip()


def _strength(cells: pd.Series, y: pd.Series, labels: bool) -> float:
    """How well the column alone puts the rows in order, by the usual target of its groups
    in the other folds: 0 as good as chance, 1 perfect. The best label's, on many labels."""
    from scipy.stats import rankdata

    groups = _binned(cells)
    fold = np.random.default_rng(SEED).integers(0, FOLDS, len(groups))
    texts = y.astype(str) if labels else y
    wanted = texts.value_counts().index[:MOST_VALUES] if labels else [None]
    if labels and len(wanted) == 2:
        wanted = wanted[1:]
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
            best = max(best, 2 * float(area) - 1)
        elif guess.std() and truth.std():
            best = max(best, float(np.corrcoef(rankdata(guess), rankdata(truth))[0, 1]))
    return best


def _copies(x: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs of columns that say nearly the same, the closest first."""
    numbers = [c for c in x if is_numeric_dtype(x[c]) and not is_bool_dtype(x[c])]
    alike = x[numbers].corr(method="spearman").abs() if len(numbers) > 1 else pd.DataFrame()
    pairs = [
        (float(alike.loc[a, b]), str(a), str(b)) for a, b in itertools.combinations(numbers, 2)
    ]
    words = [c for c in x if c not in numbers and 1 < x[c].nunique() <= MOST_VALUES]
    for a, b in itertools.combinations(words, 2):
        table = pd.crosstab(x[a].astype(str), x[b].astype(str)).to_numpy()
        if table.shape[0] == table.shape[1] and (table > 0).sum() == table.shape[0]:
            pairs.append((1.0, str(a), str(b)))
    return [(a, b) for v, a, b in sorted(pairs, key=lambda p: -p[0]) if v >= ALIKE]


# ─── In words ──────────────────────────────────────────────────────────────


def lines(found: Study) -> list[str]:
    """The study in two lines: what is predicted and which columns tell the most about it,
    then at most two things to know about the rows."""
    target = found.target
    if found.free_text:
        said = f"Almost every row of {target} has an answer of its own."
    elif len(found.labels) == 2:
        rare, least = found.labels[-1]
        said = f"{_of_100(least)} rows have {target} = {rare}."
    elif found.labels:
        (often, share), (rare, least) = found.labels[0], found.labels[-1]
        said = f"{target} has {len(found.labels)} label{'s' * (len(found.labels) > 1)}"
        said += (
            ", each about as common."
            if least > 0.8 * share
            else f", from {often} ({_of_100(share)} rows) to {rare} ({_of_100(least)})."
        )
    else:
        assert found.spread is not None
        middle, high, top = map(_number, found.spread)
        said = (
            f"{target} is a number: half are under {middle}, 95 of 100 under {high}, the largest"
            f" is {top}."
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
        out.append(f"{found.twice:,} row{'s are' if found.twice > 1 else ' is'} there twice")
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


def _of_100(share: float) -> str:
    many = 100 * share
    return "Under 1 of 100" if 0 < many < 0.5 else f"{many:.0f} of 100"


def _number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
