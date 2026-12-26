"""Tables, looks and tries for the tests of how every try is judged."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from iterate.adapters.data.tabular import dataset_from_frames, load_csv
from iterate.core import codegen, evals
from iterate.schemas.experiment import Candidate, Experiment
from iterate.targets.model import ModelTarget

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.schemas.experiment import ExperimentResult

CHURN = Path(__file__).parents[2] / "examples/churn_tabular/data.clean.csv"


@functools.cache
def churn() -> TabularDataset:
    return load_csv(CHURN, "Churn")


@functools.cache
def churn_look() -> evals.Look:
    """What code sees on churn, the table of the README's screens. Two seconds, once."""
    return evals.look_at(churn())


def frame(rows: int, *, share: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """Rows whose ``y`` is "yes" on about ``share`` of them. ``x`` tells it where ``plan`` is
    month and tells nothing where it is year, so a base misses the "yes" there. ``colour`` and
    ``z`` tell nothing anywhere."""
    rng = np.random.default_rng(seed)
    yes = rng.random(rows) < share
    year = rng.random(rows) < 0.4
    high = np.where(year, rng.random(rows) < 0.5, yes)
    return pd.DataFrame(
        {
            "x": 3.0 * high + rng.normal(0, 0.8, rows),
            "plan": np.where(year, "year", "month"),
            "colour": rng.choice(["red", "green", "blue"], rows),
            "z": rng.normal(0, 1, rows),
            "y": np.where(yes, "yes", "no"),
        }
    )


def table(rows: int = 1200, held: int = 600, *, share: float = 0.3) -> TabularDataset:
    """``frame`` as a user's own two files, with a holdout big enough to measure its groups."""
    return dataset_from_frames(frame(rows, share=share), frame(held, share=share, seed=1), "y")


@functools.cache
def look() -> evals.Look:
    """What code sees on ``table()``: "yes" is rare, and the base misses it where plan is year."""
    return evals.look_at(table())


def sides(train: Sequence[Any], holdout: Sequence[Any], **columns: Any) -> TabularDataset:
    """The user's own two files with these labels in them. ``columns``: a function of how many
    rows there are, for each column beside ``a``, which counts them."""
    frames = [
        pd.DataFrame(
            {"a": range(len(y)), **{name: make(len(y)) for name, make in columns.items()}, "y": y}
        )
        for y in (train, holdout)
    ]
    return dataset_from_frames(*frames, "y")


def base(dataset: TabularDataset, metric: str) -> ExperimentResult:
    """The run's own baseline, its answers kept as the loop keeps them."""
    return ModelTarget(dataset, metric=metric).baseline()


def tried(
    dataset: TabularDataset,
    answers: Sequence[Any],
    metric: str,
    *,
    iteration: int = 1,
    title: str = "a try",
    **changes: Any,
) -> Experiment:
    """A finished try with these answers, scored and kept as the loop does it."""
    result = codegen.score_predictions(
        dataset, "\n".join(map(str, answers)).encode(), metric=metric, experiment_id=title
    )
    assert result.error is None, result.error
    return Experiment(
        candidate=Candidate(description=title, changes={"code": "...", **changes}, rationale="r"),
        target="t",
        hypothesis="h",
        iteration=iteration,
        status="completed",
        result=result,
    )


def moved(
    answers: Sequence[Any],
    truth: Sequence[Any],
    label: str,
    *,
    won: int = 0,
    lost: int = 0,
    where: Sequence[bool] | None = None,
) -> np.ndarray:
    """``answers`` with ``won`` more records of ``label`` found and ``lost`` of those found
    given away, the first ones that can be, ``where`` that holds."""
    said = np.array([str(a) for a in answers], dtype=object)
    true = np.array([str(t) for t in truth], dtype=object)
    inside = (true == label) & (np.ones(len(true), dtype=bool) if where is None else where)
    other = next(t for t in true if t != label)
    missed = np.flatnonzero(inside & (said != label))
    found = np.flatnonzero(inside & (said == label))
    assert len(missed) >= won
    assert len(found) >= lost
    said[missed[:won]], said[found[:lost]] = label, other
    return said


def judged(evals_: evals.Evals, seen: evals.Look, start: ExperimentResult) -> evals.Judge:
    """A judge that has taken the start's answers, as the loop's first step does."""
    judge = evals.Judge(evals_, seen)
    judge.start(start)
    return judge
