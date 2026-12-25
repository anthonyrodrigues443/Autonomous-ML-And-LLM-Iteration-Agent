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


@dataclass(frozen=True)
class Study:
    rows: int
    target: str
    columns: int
    # Each label and its share, the most common first; empty for a number.
    labels: tuple[tuple[str, float], ...]
    # A number's median, what 95 in 100 stay under, and its top.
    spread: tuple[float, float, float] | None
    # Each column and how well it tells the target by itself, 0 nothing and 1 everything.
    tells: tuple[tuple[str, float], ...]
    # The strongest column's values, with the share of the rarest label or the usual number.
    by_strongest: tuple[tuple[str, float], ...]
    copies: tuple[tuple[str, str], ...]
    empty: tuple[tuple[str, int], ...]
    twice: int
    # Columns that can tell nothing: one value only, or another on every row.
    single: tuple[str, ...]
    names: tuple[str, ...]


def study(dataset: TabularDataset) -> Study:
    x = dataset.train_features.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    y = dataset.train_target.reset_index(drop=True)
    labels = dataset.task == "classification"
    shares = y.astype(str).value_counts(normalize=True) if labels else pd.Series(dtype=float)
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
    told = {c: _strength(x[c].iloc[rows], y.iloc[rows], labels) for c in asked}
    tells = sorted(told.items(), key=lambda pair: -pair[1])
    filled = x.isna().sum()
    return Study(
        rows=len(x),
        target=str(dataset.target),
        columns=x.shape[1],
        labels=tuple((str(k), float(v)) for k, v in shares.items()),
        spread=None if labels else tuple(float(y.quantile(q)) for q in (0.5, 0.95, 1.0)),  # type: ignore[arg-type]
        tells=tuple((str(c), v) for c, v in tells if v >= TELLS),
        by_strongest=_by(x[tells[0][0]], y, labels) if tells and tells[0][1] >= TELLS else (),
        copies=tuple(_copies(x[asked].iloc[rows])),
        empty=tuple((str(c), int(n)) for c, n in filled.sort_values(ascending=False).items() if n),
        twice=int(pd.concat([x[columns].astype(str), y.astype(str)], axis=1).duplicated().sum()),
        single=tuple(map(str, single)),
        names=tuple(map(str, names)),
    )


def _binned(cells: pd.Series, bins: int = BINS) -> pd.Series:
    """The cells as groups: a value each, or bins of a number with many."""
    if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells.nunique() > MOST_VALUES:
        return pd.qcut(cells, bins, duplicates="drop").astype(str)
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


def _by(cells: pd.Series, y: pd.Series, labels: bool) -> tuple[tuple[str, float], ...]:
    """The rarest label's share, or the usual number, in each group of the column that
    holds one in fifty rows, the highest first."""
    groups = _binned(cells, 4)
    if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells.nunique() > MOST_VALUES:
        cuts = np.unique(np.nanquantile(cells.astype(float), [0.25, 0.75]))
        said = {0: f"at most {cuts[0]:,.6g}", 1: f"over {cuts[-1]:,.6g}"}
        groups = pd.Series(
            np.where(cells <= cuts[0], said[0], np.where(cells > cuts[-1], said[1], "")),
            index=cells.index,
        )
    texts = y.astype(str)
    truth = (texts == texts.value_counts().index[-1]).astype(float) if labels else y.astype(float)
    counts = groups[groups != ""].value_counts()
    big = counts.index[counts >= max(30, len(groups) / 50)]
    usual = truth.groupby(groups).agg("mean" if labels else "median")
    return tuple(sorted(((str(g), float(usual[g])) for g in big), key=lambda pair: -pair[1]))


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


def lines(found: Study, most: int = 5) -> list[str]:
    """The study as a person reads it: what is predicted, what tells the most, and what is
    odd about the rows."""
    said = f"{found.rows:,} training rows, {found.columns} columns to learn from."
    if len(found.labels) == 2:
        (often, share), (rare, least) = found.labels
        said += (
            f" {_in_100(least)} have {found.target} = {rare}, so always saying {often} is"
            f" right {_in_100(share)} times."
        )
    elif found.labels:
        (often, share), (rare, least) = found.labels[0], found.labels[-1]
        said += f" {found.target} has {len(found.labels)} labels"
        said += (
            f", each about as common ({_in_100(least)})."
            if least > 0.8 * share
            else f", from {often} ({_in_100(share)}) to {rare} ({_in_100(least)})."
        )
    elif found.spread is not None:
        middle, high, top = map(_number, found.spread)
        said += (
            f" {found.target} is a number: half are under {middle}, 95 of 100 under {high}, the"
            f" largest is {top}."
        )
    out = [said]
    if found.tells:
        said = f"What tells the most about {found.target}: "
        said += ", ".join(column for column, _ in found.tells[:most]) + "."
        if len(found.by_strongest) > 1 and len(found.labels) in (0, 2):
            (high_at, first), (low_at, last) = found.by_strongest[0], found.by_strongest[-1]
            column = found.tells[0][0]
            if found.labels:
                is_it = f"have {found.target} = {found.labels[-1][0]}"
                said += (
                    f" {_in_100(first)} {is_it} where {column} is {high_at},"
                    f" {_in_100(last)} where it is {low_at}."
                )
            else:
                said += (
                    f" Half are under {_number(first)} where {column} is {high_at}, under"
                    f" {_number(last)} where it is {low_at}."
                )
        out.append(said)
    odd = [f"{a} and {b} say nearly the same" for a, b in found.copies[:2]]
    if found.empty:
        odd.append("empty cells: " + ", ".join(f"{n:,} in {c}" for c, n in found.empty[:3]))
    if found.twice:
        odd.append(f"{found.twice:,} row{'s are' if found.twice > 1 else ' is'} there twice")
    odd += [f"{c} has one value only" for c in found.single[:2]]
    odd += [f"{c} is different on every row" for c in found.names[:2]]
    if odd:
        out.append(f"To know: {'; '.join(odd)}.")
    return out


def _in_100(share: float) -> str:
    many = 100 * share
    return "under 1 of 100" if 0 < many < 0.5 else f"{many:.0f} of 100"


def _number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def strongest(found: Study, most: int = 5) -> Sequence[str]:
    return [column for column, _ in found.tells[:most]]
