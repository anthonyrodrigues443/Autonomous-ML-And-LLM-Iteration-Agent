"""Rows that share an owner, and rows in the order of time.

Ten visits of one patient stand on both sides of a split by single rows, so a score says how well
a model knows the patients it has seen. Code finds whose a row is by a column's name and by its
repeats. Whether a model will be asked about new ones only the user knows, and only their word
holds whole owners back."""

from __future__ import annotations

import functools
import logging
import re
import warnings
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple, ParamSpec, TypeVar

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from iterate.adapters.data.tabular import looks_like_classification
from iterate.core import columns, weak_spots

if TYPE_CHECKING:
    from collections.abc import Callable

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.adapters.models.registry import Task
    from iterate.core.weak_spots import First

log = logging.getLogger(__name__)

# Fewer owners than this cannot be dealt into folds as whole ones.
FEWEST = 10
# More owners than this are dealt in so many bundles of whole ones, for each takes its time.
MOST_DEALT = 2_000
# Of the rows, the part that has to share a value, and the most that one value may hold.
SHARED, LARGEST = 0.2, 0.2
# The first model is asked for its two scores on so many rows at most, and a date is read on so
# many.
MOST_ROWS = 10_000
# So many times at least the date has to change, and this part of the times in one direction. One
# store's weeks below another's go back once a store.
CHANGES, ONE_WAY = 10, 0.9

# Those a model can be asked about for the first time. Stores, machines and artists come back.
_WHO = (
    "patient|subj|participant|respondent|person|user|customer|cust|client|member|subscriber"
    "|household|student|employee|passenger|visitor|borrower|applicant|donor|speaker|child|mouse"
    "|storm|lesion"
)
# These say whose a row is behind a number, and what kind it is behind a name or alone.
_OR_A_KIND = "subject|family|animal|account"
_PART = "image|img|photo|picture|frame|scan|slide|recording|clip"
_BEFORE = r"(?:.*(?:[\W_]|(?-i:(?<=[a-z])(?=[A-Z]))))?"
_A_NUMBER = r"[\W_]*(?:unique|ids?|no|nr|nbr|num|number|key|uid|uuid)"
_AN_ID = rf"(?:{_A_NUMBER}|[\W_]*(?:name|code))"
# patient_nbr, customerID, userid and id_client say whose a row is. patient_age does not, nor do
# months_as_customer and Customers, which are counts.
_SAYS_WHOSE = re.compile(
    rf"(?:{_BEFORE}(?:(?:{_WHO}){_AN_ID}+|(?:{_OR_A_KIND})(?:{_A_NUMBER})+)"
    rf"|(?:u?u?id[\W_]*)?(?:{_WHO}|(?P<or_a_kind>{_OR_A_KIND})))[\W\d_]*",
    re.I,
)
_IS_ID = re.compile(rf"{_A_NUMBER}[\W\d_]*$", re.I)
# The third child of its family, or the second person of a household.
_IS_COUNTED = re.compile(r"(?:child|person|member)[\W_]*(?:no|nr|nbr|num|number)[\W_]*$", re.I)
# One of a series, whose rows are nearly alike.
_SAYS_PART = re.compile(rf"{_BEFORE}(?:{_PART}){_AN_ID}*", re.I)
_A_DAY = re.compile(r"(?:19|20)\d\d(?:\W?\d\d){0,2}")

P = ParamSpec("P")
R = TypeVar("R")
D = TypeVar("D")


def _or_else(instead: D) -> Callable[[Callable[P, R]], Callable[P, R | D]]:
    """A look that fails costs its line, never the run."""

    def guard(look: Callable[P, R]) -> Callable[P, R | D]:
        @functools.wraps(look)
        def guarded(*args: P.args, **kwargs: P.kwargs) -> R | D:
            try:
                return look(*args, **kwargs)
            except Exception:
                log.debug("together: %s failed", look.__name__, exc_info=True)
                return instead

        return guarded

    return guard


# ─── Whose a row is ────────────────────────────────────────────────────────


@_or_else("")
def owner(frame: pd.DataFrame, target: str) -> str:
    """The column that says whose a row is, "" where none surely does. ``frame``: the file with
    its ids still in, for one can hold the owner, as hig_168 holds the storm hig."""
    others = {str(name): cells for name, cells in frame.items() if name != target}
    says = {name: cells for name, cells in others.items() if _says_whose(name, cells)}
    named = [name for name, cells in says.items() if _shares(cells)]
    # A few patients, where nothing else says whose: each household can number its persons from 1.
    few = (n for n in says if _IS_ID.search(n) and not _IS_COUNTED.search(n))
    named = named or [name for name in few if _are_few(says[name])]
    if named:
        # Of a household and its persons the household: a new one has only new persons.
        return min(named, key=lambda name: others[name].nunique())
    # Files are often named by their label: rose_01, rose_02.
    labels = frame[target].nunique() if looks_like_classification(frame[target]) else 0
    for name, cells in others.items():
        if (series := _series(name, cells)) is not None and series.nunique() > labels:
            return name
    return ""


def owners(frame: pd.DataFrame, column: str) -> pd.Series:
    """Whose each row is, as a number under the index of the row. An empty cell is nobody's, so
    each stands alone, with a number below 0. The name of the series is what a screen calls it.
    ``frame``: as for ``owner``. Where the user split the rows it is both files in one, the
    training rows first and the rows numbered on, as the dataset has them."""
    cells = frame[column]
    series = _series(column, cells)
    if series is None and not is_numeric_dtype(cells):
        texts = cells.astype(str).str.strip()
        cells = texts.where(cells.notna() & (texts != ""))
    codes = pd.factorize(cells if series is None else series)[0]
    whose = np.where(codes < 0, -1 - np.arange(len(codes)), codes)
    name = column if series is None else f"the start of {column}"
    return pd.Series(whose, frame.index, name=name)


class Shared(NamedTuple):
    """Counts for the user's own screen. The holdout is in all three, so no agent reads them."""

    owners: int
    rows: int
    # The holdout rows whose owner a training row has too.
    on_both_sides: int


@_or_else(None)
def shared(dataset: TabularDataset, owners: pd.Series) -> Shared:
    train, held = (owners.loc[x.index] for x in (dataset.train_features, dataset.test_features))
    every = pd.concat([train, held])
    every = every[every >= 0]
    return Shared(int(every.nunique()), len(every), int(held.isin(train).sum()))


# ─── Whole owners on one side ──────────────────────────────────────────────


def dealt(
    owners: np.ndarray, target: pd.Series, labels: bool, *, parts: int, seed: int
) -> np.ndarray:
    """The part each row is in, where the rows are dealt into parts of like size and like labels
    and all rows of an owner are in one."""
    from sklearn.model_selection import StratifiedGroupKFold

    kinds = _kinds(target, labels)
    if np.bincount(kinds).max() < parts:
        kinds = np.zeros(len(kinds), dtype=int)
    codes = pd.factorize(owners)[0]
    # The shuffle of scikit-learn before 1.8 loses the labels, so the owners are mixed here.
    mixed = np.random.default_rng(seed).permutation(codes.max() + 1) % MOST_DEALT
    out = np.empty(len(codes), dtype=int)
    with warnings.catch_warnings():
        # A label on fewer rows than there are parts.
        warnings.simplefilter("ignore")
        folds = StratifiedGroupKFold(parts).split(kinds, kinds, mixed[codes])
        for number, (_, rows) in enumerate(folds):
            out[rows] = number
    return out


def held_back(
    owners: np.ndarray, target: pd.Series, labels: bool, *, share: float = 0.2, seed: int
) -> np.ndarray:
    """Which rows to hold back: whole owners with about this share of the rows and of each
    label. An owner more goes with them for a label that none of them has."""
    part = dealt(owners, target, labels, parts=max(2, round(1 / share)), seed=seed)
    kinds, codes = _kinds(target, labels), pd.factorize(owners)[0]
    there = pd.crosstab(part, kinds, normalize="columns")
    held = np.zeros(codes.max() + 1, dtype=bool)
    held[codes[part == (there - share).abs().mean(axis=1).idxmin()]] = True
    has, rows = np.zeros((len(held), kinds.max() + 1), dtype=bool), np.bincount(codes)
    has[codes, kinds] = True
    for kind in np.flatnonzero(~has[held].any(axis=0)):
        # Not one who is the last to have a label among those that stay.
        others = has[~held].sum(axis=0) > 1
        can = np.flatnonzero(~held & has[:, kind] & (others | ~has).all(axis=1))
        if len(can):
            held[can[np.argmin(rows[can])]] = True
    return np.asarray(held[codes])


def to_validate(dataset: TabularDataset) -> np.ndarray | None:
    """The training rows that a session holds back to compare its models on, held back as the
    holdout was. None where the split goes by single rows."""
    if (whose := dataset.owners_of(dataset.train_features)) is None:
        return None
    return held_back(
        whose, dataset.train_target, dataset.task == "classification", seed=dataset.seed
    )


def of_some(owners: np.ndarray, most: int) -> np.ndarray:
    """Which rows are of some owners, drawn by luck, each with all its rows: as many owners as
    come to ``most`` rows together, and one at least."""
    many = pd.Series(owners).value_counts()
    order = np.random.default_rng(weak_spots.SEED).permutation(pd.unique(owners))
    drawn = many.loc[order].cumsum()
    return np.isin(owners, order[: max(1, int((drawn <= most).sum()))])


def _kinds(target: pd.Series, labels: bool) -> np.ndarray:
    """A code for each label, or for each fifth of a number. An empty one is a kind too."""
    if not labels:
        place = pd.to_numeric(target, errors="coerce").rank(method="first")
        target = (place - 1) * 5 // max(1, place.count())
    codes: np.ndarray = pd.factorize(target, use_na_sentinel=False)[0]
    return codes


# ─── By name and by repeats ────────────────────────────────────────────────


def _says_whose(name: str, cells: pd.Series) -> bool:
    if (said := _SAYS_WHOSE.fullmatch(name.strip())) is None:
        return False
    # subject is 1 to 30 in one file and Math or History in another.
    numbered = cells.dropna().astype(str).str.contains(r"\d").mean() >= columns.OWN
    return said["or_a_kind"] is None or bool(numbered)


def _shares(cells: pd.Series) -> bool:
    """Whether enough rows share its values, and none holds too many. A number with a fraction is
    a measurement, also where it is written as text."""
    numbers = pd.to_numeric(cells, errors="coerce")
    if (numbers.dropna() % 1 != 0).mean() > 0.01:
        return False
    many = cells.value_counts()
    many = many[many > 1]
    return bool(
        len(many) >= FEWEST
        and many.max() <= LARGEST * len(cells)
        and many.sum() >= SHARED * len(cells)
    )


def _are_few(cells: pd.Series) -> bool:
    """Whether nearly every row is about one of a few, each with about as many rows. Two values
    are a flag."""
    many = cells.value_counts()
    return bool(
        2 < len(many) < FEWEST
        and many.max() <= 2 * len(cells) / len(many)
        and many.sum() >= columns.OWN * len(cells)
    )


def _series(name: str, cells: pd.Series) -> pd.Series | None:
    """What stands in front of the last number of an id such as hig_168, None where that is not
    surely what the row is one of: each has to count its own rows, from 0 or 1 on."""
    if is_numeric_dtype(cells) or _SAYS_PART.fullmatch(name.strip()) is None:
        return None
    parts = cells.astype(str).str.strip().str.extract(r"^(.*[^\W_])[\W_]+(\d+)$")
    series, number = parts[0], pd.to_numeric(parts[1])
    if series.notna().mean() < columns.OWN or not _shares(series):
        return None
    if series.str.fullmatch(_A_DAY).mean() > 0.5:
        return None
    each = number.groupby(series).agg(["size", "min"])
    return series if (each["min"][each["size"] > 1] <= 1).mean() >= 0.5 else None


# ─── What a new owner costs the first model ────────────────────────────────


@_or_else(None)
def two_scores(
    dataset: TabularDataset, owners: pd.Series, metric: str = "", *, first: First | None = None
) -> tuple[str, float, float] | None:
    """The first model's score on training rows whose owner it has seen other rows of, and on the
    same rows with their owner held back whole, behind the name of the score. ``metric``: the main
    score of the question, else the one code mostly picks. ``first``: its answers where the caller
    has them. None where whole owners cannot be dealt so that each fold has every label."""
    from sklearn.model_selection import KFold, StratifiedKFold

    from iterate.core.scoring import requires_proba, score

    labels, many = dataset.task == "classification", dataset.train_target.nunique()
    metric = metric or ("f1_macro" if labels else "mae")
    most = min(MOST_ROWS, weak_spots.MOST_CELLS // many) if labels else MOST_ROWS
    if len(dataset.train_target) > most:
        dataset, first = _some(dataset, owners, most), None
    x, y = dataset.train_features, dataset.train_target
    whose = owners.loc[x.index].to_numpy()
    kinds = pd.factorize(y)[0] if labels else np.zeros(len(y), dtype=int)
    if len(np.unique(whose)) < FEWEST or min(np.bincount(kinds)) < weak_spots.FOLDS:
        return None
    how = {"n_splits": weak_spots.FOLDS, "shuffle": True, "random_state": weak_spots.SEED}
    whole = weak_spots.whole_folds(whose, y, labels)
    if any(len(np.unique(kinds[held])) < (many if labels else 1) for _, held in whole):
        return None
    # In the folds of ``first`` an owner whose rows were all in one of them was new there too.
    known = np.zeros(len(x), dtype=bool)
    for fit, held in (StratifiedKFold if labels else KFold)(**how).split(x, y):
        known[held] = np.isin(whose[held], whose[fit])
    if known.sum() < weak_spots.FEWEST:
        return None

    def of(asked: First) -> float:
        truth, odds = asked.truth[known], None
        if asked.odds is not None and requires_proba(metric):
            odds = asked.odds[np.unique(truth)].to_numpy()[known]
        task: Task = "classification" if labels else "regression"
        return score(task, truth, asked.said[known], y_proba=odds, include=(metric,))[metric]

    first = weak_spots.first_answers(dataset) if first is None else first
    return metric, of(first), of(weak_spots.answers_from(whole, dataset))


def _some(dataset: TabularDataset, owners: pd.Series, most: int) -> TabularDataset:
    """The training rows of some owners, all that each of them has."""
    kept = of_some(owners.loc[dataset.train_features.index].to_numpy(), most)
    x, y = dataset.train_features[kept], dataset.train_target[kept]
    return replace(dataset, train_features=x, train_target=y)


# ─── Rows in the order of time ─────────────────────────────────────────────


@_or_else("")
def in_time_order(frame: pd.DataFrame, target: str) -> str:
    """The column of dates that the rows of a file follow, from the oldest on or back from the
    newest, "" where they follow none. A split by single rows then has later rows to learn from
    for each row it asks about."""
    others = frame.drop(columns=target, errors="ignore").select_dtypes(exclude=["number", "bool"])
    dates = [column.name for column in columns.look(others) if column.kind == "dates"]
    return next((name for name in dates if _follows(others[name])), "")


def _follows(cells: pd.Series) -> bool:
    # A day that few rows have is that of an event, not of the row.
    if cells.notna().mean() < 0.5:
        return False
    cells = cells.dropna()
    cells = cells[cells != cells.shift()].head(MOST_ROWS)
    # 03/04 is in March or in April. Read the wrong way no rows follow it by luck.
    for day_first in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            when = pd.to_datetime(cells, errors="coerce", dayfirst=day_first, utc=True).dropna()
        steps = np.sign(np.diff(when.astype("int64")))
        ways = np.array([(steps > 0).sum(), (steps < 0).sum()])
        enough = len(when) >= 0.9 * len(cells) and ways.sum() >= CHANGES
        if enough and ways.max() >= ONE_WAY * ways.sum():
            return True
    return False
