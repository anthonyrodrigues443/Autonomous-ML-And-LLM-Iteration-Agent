"""What code notices on the rows and tells beside the question, a line each: a column that tells
nearly everything alone, rows that share a patient, rows in the order of time, numbers stored as
text. None of it changes the run, and a look that fails costs its line."""

from __future__ import annotations

import functools
import logging
import math
from typing import TYPE_CHECKING

import pandas as pd

from iterate.adapters.data.tabular import read_table
from iterate.core import columns, giveaway, together
from iterate.core.groups import on_one_line

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.evals import Look

log = logging.getLogger(__name__)


def lines(
    look: Look, files: Sequence[Path], metric: str, *, asks: bool, told: Collection[str] | None
) -> list[str]:
    """What to say beside the question. ``files``: the user's own, for one of the columns that
    are left out can say whose a row is. ``metric``: the main score. ``asks``: a question
    follows. ``told``: the columns the user knows to give the answer away, None where they
    settled every column before."""
    looks: list[Callable[[], str]] = []
    if told is not None and look.photos is None:
        looks.append(lambda: giveaway.strong(look.dataset, look.study, asks=asks, told=told))
    # A prompt learns from no row, so none of these makes its score too good.
    if look.asked is None:
        rows = functools.cache(lambda: _rows(files))
        looks += [lambda: _whose(look, rows(), metric), lambda: _when(look, rows())]
    if not look.by_names:
        looks.append(lambda: _numbers(look.dataset))
    return [said for one in looks if (said := _or_nothing(one))]


def fact(dataset: TabularDataset) -> str:
    """What every agent is told of the numbers stored as text, "" for none. The Supervisor finds
    other lines of the same text by how they start, so this is one line and starts like none."""
    each = _or_nothing(lambda: columns.numbers_in_words(dataset.train_features, most=20))
    if not each:
        return ""
    return (
        f"Numbers stored as text: {each}. Make each of them a number first, in the training and "
        "the holdout rows, before any column is sorted into numbers and categories: take off a "
        "unit and what stands between thousands, make a comma before a fraction a point, then "
        "pd.to_numeric(..., errors='coerce'). As text it would be one-hot encoded into a column "
        "for every value, and float() or astype(float) fails on it, for instance on ' '. A "
        "holdout cell can be blank too."
    )


def first_cell(dataset: TabularDataset) -> str:
    """The cell that a session on this table starts with, "" where it needs none."""
    return _or_nothing(lambda: columns.numbers_cell(dataset.train_features))


def _or_nothing(look: Callable[[], str]) -> str:
    try:
        return look()
    except Exception:
        log.debug("a look beside the question", exc_info=True)
        return ""


def _numbers(dataset: TabularDataset) -> str:
    each = columns.numbers_in_words(dataset.train_features)
    if not each:
        return ""
    return f"Numbers stored as text: {each}. Nothing is changed, and the agents are told."


def _rows(files: Sequence[Path]) -> pd.DataFrame:
    """The rows as the user's files have them, under the index they have in the dataset: a file
    can name its rows, and those of a holdout file are numbered on. Fails where a name repeats."""
    first, *held = [read_table(one) for one in files]
    for rows in held:
        rows.index = pd.RangeIndex(len(first), len(first) + len(rows))
    return pd.concat([first, *held], verify_integrity=True)


def _in_file_order(look: Look, rows: pd.DataFrame) -> pd.DataFrame:
    """The training rows alone, in the order of the file."""
    return rows[rows.index.isin(look.dataset.train_features.index)]


def _whose(look: Look, rows: pd.DataFrame, metric: str) -> str:
    """The column that says whose a row is, with what the first model gets on one it knows and
    on a new one."""
    dataset = look.dataset
    if not (column := together.owner(_in_file_order(look, rows), look.target)):
        return ""
    owners = together.owners(rows, column)
    many = together.shared(dataset, owners)
    if many is None or not many.on_both_sides:
        return ""
    said = f"{many.rows:,} {look.rows} are about {many.owners:,} of them"
    if dataset.user_split:
        said = (
            f"{many.on_both_sides:,} of your {dataset.n_test:,} holdout {look.rows} share theirs "
            f"with a training {look.row}"
        )
    name = on_one_line(str(owners.name)).replace("the start of ", "The start of ", 1)
    said = f"{name} repeats: {said}"
    scores = None
    if look.first is not None:
        scores = together.two_scores(dataset, owners, metric, first=look.first)
    if scores is None:
        return f"{said}, so every score can be too good for a new one."
    metric, *each = scores
    seen, new = _figures(*each)
    return (
        f"{said}. The first model gets {on_one_line(metric)} {seen} on one it has seen other rows "
        f"of, and {new} on a new one."
    )


def _figures(*scores: float) -> list[str]:
    """The scores with two decimals, or with more where the smallest would read as 0."""
    least = min((abs(one) for one in scores if one), default=1.0)
    places = max(2, 1 - math.floor(math.log10(least)))
    return [f"{one:.{places}f}" if abs(one) < 10 else f"{one:,.0f}" for one in scores]


def _when(look: Look, rows: pd.DataFrame) -> str:
    """The date that the rows follow. Of a split of the user's own the holdout can be the last
    ones already."""
    if look.dataset.user_split:
        return ""
    date = together.in_time_order(_in_file_order(look, rows), look.target)
    if not date:
        return ""
    return (
        f"The rows follow {on_one_line(date)}, and the holdout is drawn from all of them, so every "
        "score is likely too good for what comes next. To test on the latest ones, put the rows "
        f"with the latest {on_one_line(date)} in a file of their own and start with --train and "
        "--holdout."
    )
