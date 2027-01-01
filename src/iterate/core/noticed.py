"""What code notices on the rows and tells beside the question, a line each: a column that tells
nearly everything alone, rows that share a patient or are split by one, rows in the order of time,
numbers stored as text. None of it changes the run, and a look that fails costs its line."""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from iterate.adapters.data.tabular import read_table
from iterate.core import columns, giveaway, together
from iterate.core.groups import on_one_line
from iterate.utils.shell import for_a_shell

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.evals import Look

log = logging.getLogger(__name__)


def lines(
    look: Look,
    files: Sequence[Path],
    metric: str,
    *,
    asks: bool,
    told: Collection[str] | None,
    can_split: Callable[[str], bool] = lambda _: False,
) -> list[str]:
    """What to say beside the question. ``files``: the user's own, for one of the columns that
    are left out can say whose a row is. ``metric``: the main score. ``asks``: a question
    follows. ``told``: the columns the user knows to give the answer away, None where they
    settled every column before. ``can_split``: whether the run can be split by a column."""
    looks: list[Callable[[], str]] = []
    if told is not None and look.photos is None:
        looks.append(lambda: giveaway.strong(look.dataset, look.study, asks=asks, told=told))
    # A prompt learns from no row, so none of these makes its score too good.
    if look.asked is None:
        rows = functools.cache(lambda: _rows(files))
        if look.dataset.owners is None:
            looks.append(lambda: _whose(look, rows(), metric, can_split, asks=asks))
        else:
            looks.append(lambda: _held_whole(look, metric, asks=asks))
        looks.append(lambda: _when(look, rows()))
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
        f"Numbers stored as text: {each}. Give no encoder and no imputer such a column as it is: "
        "one-hot encoding makes a column of every value, and float(), astype(float) and a median "
        "fail on a cell such as ' '. In a frame of your own take off a unit, the blanks and what "
        "stands between thousands, make a comma before a fraction a point, then "
        "pd.to_numeric(..., errors='coerce'). A holdout cell can be blank too."
    )


def of_the_split(dataset: TabularDataset, *, sessions: bool) -> str:
    """What every agent is told where whole owners are held back, "" for a split by single rows.
    One line that starts like none of the others, as in ``fact``. ``sessions``: whether the tries
    are code that a session writes."""
    if not dataset.owner:
        return ""
    name = on_one_line(dataset.owner)
    validates = " In a session VAL marks whole ones to validate on, so ask for no other split."
    return (
        f"Rows that share {name} belong together, and there is no column for it. The holdout has "
        "only ones that no training row is about, so what a model remembers of one is worth "
        f"nothing there.{validates if sessions else ''}"
    )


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
    first, *held = [read_table(one, at_once=True) for one in files]
    for rows in held:
        rows.index = pd.RangeIndex(len(first), len(first) + len(rows))
    return pd.concat([first, *held], verify_integrity=True)


def _in_file_order(look: Look, rows: pd.DataFrame) -> pd.DataFrame:
    """The training rows alone, in the order of the file."""
    return rows[rows.index.isin(look.dataset.train_features.index)]


def _whose(
    look: Look, rows: pd.DataFrame, metric: str, can_split: Callable[[str], bool], *, asks: bool
) -> str:
    """The column that says whose a row is, with what the first model gets on one it knows and
    on a new one, and what holds whole ones back."""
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
    name = on_one_line(str(owners.name))
    said = f"{name.replace('the start of ', 'The start of ', 1)} repeats: {said}"
    way = ""
    if can_split(column):
        way = f" Will you ask about new ones? Type: split by {name}"
        if not asks:
            way = f" If you will ask about new ones, add: --split-by {for_a_shell(column)}"
    scores = None
    if look.first is not None:
        scores = together.two_scores(dataset, owners, metric, first=look.first)
    if scores is None:
        return f"{said}, so every score can be too good for a new one.{way}"
    metric, *each = scores
    seen, new = _figures(*each)
    return (
        f"{said}. The first model gets {on_one_line(metric)} {seen} on one it has seen other rows "
        f"of, and {new} on a new one.{way}"
    )


def _held_whole(look: Look, metric: str, *, asks: bool) -> str:
    """What is so where whole owners are held back, and how to go back."""
    dataset = look.dataset
    owners, held = dataset.owners, dataset.owners_of(dataset.test_features)
    assert owners is not None
    assert held is not None
    said = (
        f"The rows are split by {on_one_line(dataset.owner)}: {len(np.unique(held[held >= 0])):,} "
        f"of its {owners[owners >= 0].nunique():,} are held back whole, and no training row is "
        "about them."
    )
    if nobodys := int((owners < 0).sum()):
        said += f" Rows that name none: {nobodys:,}. Each can be about one on the other side."
    # The first model of this run was asked on whole ones alone.
    single = replace(dataset, owner="", owners=None)
    if look.first is not None and (scores := together.two_scores(single, owners, metric)):
        metric, *each = scores
        seen, new = _figures(*each)
        said += (
            f" The first model gets {on_one_line(metric)} {new} on a new one, and {seen} on one it "
            "has seen other rows of."
        )
    way = "Type: split by rows" if asks else "Leave --split-by out"
    return f"{said} Will you ask about the same ones again? {way}"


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
