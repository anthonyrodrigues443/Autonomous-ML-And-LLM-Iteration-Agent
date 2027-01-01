"""Which columns give the answer away, by code and from the training rows alone.

``find`` names the ones to leave out, each with why. A person decides: a column can hold the
answer honestly, as feathers do for birds. That none is found says nothing of the others, so no
screen may say that nothing gives the answer away."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from iterate.adapters.data.tabular import mostly_unique
from iterate.core import profile, together, weak_spots
from iterate.core.columns import as_number
from iterate.core.groups import on_one_line
from iterate.utils.shell import for_a_shell

if TYPE_CHECKING:
    from collections.abc import Collection

    from iterate.adapters.data.tabular import TabularDataset

log = logging.getLogger(__name__)

SEED = 0
# Fewer rows than this say nothing of a column or a label.
FEWEST = 30
# The answer written another way finds each label with this f1 in the mean.
SAME = 0.99
# On this part of the rows a copy of a number is off by this part of the target's spread at most.
# A price that is mostly the one of last month is no copy.
ON_THE_LINE, CLOSE = 0.99, 0.005
# A target with fewer different numbers than this is compared as labels are.
FEW_NUMBERS = 10
# Where a column is filled, this part of the rows have one label. A label that nearly every row
# has is no news there.
ONE_LABEL, USUAL = 0.98, 0.90
# How many times its own spread by luck that share has to stand over the label's usual one.
CLEAR = 5.0
# The first model is right about everything, and without what it goes by it is far from it.
PERFECT, FAR_FROM_IT = 0.99, 0.90
# So much a column tells by itself, by ``profile.Study.tells``, to be one that holds the answer
# with others, and so much to get a line, where it is this far ahead of the next one.
HOLDS, STRONG, AHEAD = 0.97, 0.90, 0.30
# More columns of the first kind than this are a plain question, not a few that hold the answer.
MOST = 10
# The first model is asked about a third of so many rows, with at least so many of each label. Of
# fewer rows than ``SMALL`` it is asked about every one.
ROWS, EACH, SMALL = 2_000, 100, 1_000


@dataclass(frozen=True)
class Told:
    """One column to propose. ``why`` is for the user's own screen: it can hold a label."""

    column: str
    kind: Literal["copy", "later", "answer"]
    why: str


def find(dataset: TabularDataset, first: weak_spots.First | None = None) -> tuple[Told, ...]:
    """The columns that give the target away, which can be all there are. ``first``: the first
    model's answers where the caller has them, else it is asked here. A look that fails is left
    out."""
    found: list[Told] = []
    try:
        known = dataset.train_target.notna().to_numpy()
        x, y = dataset.train_features[known], dataset.train_target[known]
        # Where most rows have an answer of their own, a row number goes one to one with it.
        if len(y) < FEWEST or (dataset.task == "classification" and mostly_unique(y)):
            return ()
        dataset = replace(dataset, train_features=x, train_target=y)
        found += _one_by_one(dataset)
        found += _together(dataset, first, {told.column for told in found})
    except Exception:
        log.debug("columns that give the answer away", exc_info=True)
    return tuple(found)


def strong(
    dataset: TabularDataset,
    study: profile.Study | None,
    *,
    asks: bool = True,
    told: Collection[str] = (),
) -> str:
    """One line on a column that tells nearly everything by itself, "" for none. It can be an
    honest one, so it is no proposal. ``asks``: a question follows, so what to type stands there.
    ``told``: the columns that ``find`` named, which need no second line."""
    tells = [] if study is None else [pair for pair in study.tells if pair[0] not in told]
    if not tells or len(dataset.features) < 2:
        return ""
    (column, most), after = tells[0], tells[1][1] if len(tells) > 1 else 0.0
    if most < STRONG or most - after < AHEAD:
        return ""
    name = on_one_line(column)
    way = f"type: leave out {name}" if asks else f"add: --drop {for_a_shell(column)}"
    return (
        f"{name} alone tells nearly everything about {on_one_line(str(dataset.target))}. If you "
        f"only know it afterwards, {way}"
    )


# ─── A column by itself ────────────────────────────────────────────────────


def _one_by_one(dataset: TabularDataset) -> list[Told]:
    y, target = dataset.train_target, on_one_line(str(dataset.target))
    labels = dataset.task == "classification"
    by_label = labels or y.nunique() < FEW_NUMBERS
    owners = dataset.owners_of(dataset.train_features)
    found = []
    for column in dataset.features:
        cells = dataset.train_features[column]
        if _a_value_a_label(cells, y) if by_label else _on_one_line(cells, y):
            found.append(Told(str(column), "copy", f"it is {target} written another way"))
        elif labels and (where := _filled_for_one(cells, y, owners)) is not None:
            label, share, many = where
            of_them = "all" if share == 1 else profile.of_100(share)
            why = f"it is filled on {many:,} training rows, and {of_them} of them have {target}"
            found.append(Told(str(column), "later", f"{why} = {on_one_line(label)[:30]}"))
        elif by_label and _no_value_of_two(cells, y, owners):
            found.append(Told(str(column), "answer", f"it gives {target} away"))
    return found


def _a_value_a_label(cells: pd.Series, y: pd.Series) -> bool:
    """Whether each label has a value of its own in this column, the rare labels too."""
    texts, labels = cells if is_numeric_dtype(cells) else _texts(cells), y.nunique()
    # A value more than there are labels is a row or more that does not fit.
    if labels < 2 or not 2 <= texts.nunique(dropna=False) <= labels + (1 - SAME) * len(y):
        return False
    pairs = pd.DataFrame({"value": _texts(cells), "label": y.astype(str)})
    own = pairs.value_counts().reset_index().drop_duplicates("value").drop_duplicates("label")
    values, truth = pairs["value"].value_counts(), pairs["label"].value_counts()
    each = 2 * own["count"] / (own["value"].map(values) + own["label"].map(truth))
    return bool(each.sum() >= SAME * labels)


def _records(rows: np.ndarray, owners: np.ndarray | None) -> int:
    """How many of these rows count: where whole patients are held back, the fifty visits of one
    share an age and a label and say it once."""
    return int(rows.sum()) if owners is None else len(np.unique(owners[rows]))


def _no_value_of_two(cells: pd.Series, y: pd.Series, owners: np.ndarray | None = None) -> bool:
    """Whether no value of this column is ever beside two labels, as the kinds of a tumour are.
    With few rows behind a value that is luck."""
    values = cells if is_numeric_dtype(cells) else _texts(cells)
    many = int(values.nunique(dropna=False))
    if not 1 < y.nunique() <= many <= _records(np.ones(len(y), dtype=bool), owners) / FEWEST:
        return False
    return len(pd.DataFrame({"value": values, "label": y}).drop_duplicates()) == many


def _on_one_line(cells: pd.Series, y: pd.Series) -> bool:
    """Whether this number is the target on another scale."""
    read = as_number(cells)
    x = cells if read is None else read[0]
    if not is_numeric_dtype(x) or is_bool_dtype(x):
        return False
    both = pd.DataFrame({"x": x.to_numpy(float), "y": y.to_numpy(float)})
    both = both.replace([np.inf, -np.inf], np.nan).dropna()
    if both.empty:
        return False
    # Two columns that are 0 on most rows lie on a line there. The other rows decide.
    common = both.value_counts().index[0]
    both = both[(both != common).any(axis=1)].sort_values("x", kind="stable")
    if len(both) < FEWEST or both["x"].nunique() < FEW_NUMBERS:
        return False
    a, b = both["x"].to_numpy(), both["y"].to_numpy()
    half = len(a) // 2
    apart, rise = a[half : 2 * half] - a[:half], b[half : 2 * half] - b[:half]
    slope = np.median(rise[apart > 0] / apart[apart > 0])
    off, (low, high) = b - slope * a, np.quantile(b, [0.05, 0.95])
    near = np.abs(off - np.median(off)) <= CLOSE * (high - low)
    return bool(slope and high > low and near.mean() >= ON_THE_LINE)


def _filled_for_one(
    cells: pd.Series, y: pd.Series, owners: np.ndarray | None = None
) -> tuple[str, float, int] | None:
    """The label that nearly every row has where this column is filled, with its share of these
    rows and their number. None where there is no such label or luck can give it."""
    there = cells.notna() if is_numeric_dtype(cells) else _texts(cells) != ""
    many, records = int(there.sum()), _records(there.to_numpy(), owners)
    if records < FEWEST:
        return None
    truth = y.astype(str)
    shares = truth[there].value_counts(normalize=True)
    label, share = str(shares.index[0]), float(shares.iloc[0])
    usual = float((truth == label).mean())
    spread = math.sqrt(usual * (1 - usual) / records)
    if share < ONE_LABEL or usual > USUAL or share - usual < CLEAR * spread:
        return None
    return label, share, many


def _texts(cells: pd.Series) -> pd.Series:
    return cells.astype(str).str.strip().where(cells.notna(), "")


# ─── Columns that hold the answer together ─────────────────────────────────


def _together(
    dataset: TabularDataset, first: weak_spots.First | None, gone: Collection[str]
) -> list[Told]:
    """The columns that leave the first model right about everything, with them alone, and far
    from it without them. Where it does well without them too, the question is a plain one."""
    if dataset.task != "classification":
        return []
    if first is not None and _right(first.said, first.truth) < PERFECT:
        return []
    part = _some_rows(dataset)
    # On more cells than this the first model takes minutes.
    if len(part.train_target) * part.train_target.nunique() > weak_spots.MOST_CELLS:
        return []
    left = [column for column in dataset.features if column not in gone]
    tells = profile.study(_only(part, left)).tells
    its = [column for column, share in tells if share >= HOLDS]
    others = [column for column in left if column not in its]
    if not 0 < len(its) <= MOST or not others:
        return []
    if _asked(_only(part, its)) < PERFECT or _asked(_only(part, others)) >= FAR_FROM_IT:
        return []
    target = on_one_line(str(dataset.target))
    why = f"together they give {target} away" if len(its) > 1 else f"it gives {target} away"
    return [Told(column, "answer", why) for column in its]


def _right(said: np.ndarray, truth: np.ndarray) -> float:
    """The mean f1 over the labels with rows enough. 0 where only one has them: to be right on
    998 of 1,000 rows is no news where 996 have one label."""
    each = [
        2 * ((said == label) & (truth == label)).sum() / (many + (said == label).sum())
        for label, many in pd.Series(truth).value_counts().items()
        if many >= FEWEST
    ]
    return float(np.mean(each)) if len(each) > 1 else 0.0


def _asked(dataset: TabularDataset) -> float:
    """How right the first model is about training rows that it did not see."""
    from iterate.targets.model import ModelTarget

    x, y = dataset.train_features, dataset.train_target
    spec = weak_spots.FOREST if y.nunique() > weak_spots.MOST_BOOSTED else {}
    third = y.groupby(y).cumcount().to_numpy() % 3
    if (owners := dataset.owners_of(x)) is not None:
        third = together.dealt(owners, y, True, parts=3, seed=SEED)
    said, truth = list[str](), list[str]()
    for held in range(1 if len(y) > SMALL else 3):
        fit, its = third != held, third == held
        fold = replace(
            dataset,
            train_features=x[fit],
            train_target=y[fit],
            test_features=x[its],
            test_target=y[its],
        )
        target = ModelTarget(fold, metric="accuracy")
        said += map(str, target.answer(spec, least=weak_spots.LEAST_ROWS)[0])
        truth += map(str, y[its])
    return _right(np.array(said, dtype=object), np.array(truth, dtype=object))


def _only(dataset: TabularDataset, columns: list[str]) -> TabularDataset:
    x, held = dataset.train_features[columns], dataset.test_features[columns]
    return replace(dataset, train_features=x, test_features=held, features=columns)


def _some_rows(dataset: TabularDataset) -> TabularDataset:
    """The training rows, or a draw of them that keeps the rare labels."""
    x, y = dataset.train_features, dataset.train_target
    if len(y) <= ROWS:
        return dataset
    mixed = y.reset_index(drop=True).sample(frac=1, random_state=SEED)
    most = (mixed.map(mixed.value_counts()) * ROWS / len(y)).clip(lower=EACH)
    drawn = np.sort(mixed.index[mixed.groupby(mixed).cumcount() < most])
    return replace(dataset, train_features=x.iloc[drawn], train_target=y.iloc[drawn])
