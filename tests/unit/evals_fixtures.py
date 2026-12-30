"""Tables, looks and tries for the tests of how every try is judged."""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import dataset_from_frames, load_csv
from iterate.core import codegen, evals, weak_spots
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.targets.model import ModelTarget

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from iterate.adapters.data.tabular import TabularDataset

CHURN = Path(__file__).parents[2] / "examples/churn_tabular/data.clean.csv"


@functools.cache
def churn() -> TabularDataset:
    return load_csv(CHURN, "Churn")


@functools.cache
def churn_look() -> evals.Look:
    """What code sees on churn, the table of the README's screens. Two seconds, once."""
    return evals.look_at(churn())


def beside(dataset: TabularDataset, says: np.ndarray) -> evals.Look:
    """What code sees beside a base that gives the rarer label this often on each training row."""
    # The real base gives other answers with another version of scikit-learn.
    truth = dataset.train_target.astype(str).to_numpy(dtype=object)
    common, rare = pd.Series(truth).value_counts().index
    draws = np.random.default_rng(0).random(len(truth))
    said = np.where(draws < says, rare, common).astype(object)
    odds = pd.DataFrame({common: 1 - says, rare: says})
    first = weak_spots.First(said, truth, odds, np.arange(len(truth)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weak_spots, "first_answers", lambda dataset: first)
        return evals.look_at(dataset)


@functools.cache
def leavers(held: int | None = None) -> evals.Look:
    """Churn, beside a base that misses most who leave a long contract, and some of the others.
    ``held``: with so many rows of its holdout alone."""
    data = churn()
    data = dataclasses.replace(
        data, test_features=data.test_features[:held], test_target=data.test_target[:held]
    )
    rows, leaves = data.train_features, data.train_target.astype(str) == "1"
    monthly = rows["Contract"] == "Month-to-month"
    secure, old = rows["OnlineSecurity"] != "No", rows["tenure"] > 10
    finds = np.select([~monthly, secure, old], [0.01, 0.3, 0.5], 0.8)
    return beside(data, np.where(leaves, finds, np.where(monthly, 0.24, 0.01)))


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


# Where the photos of a made-up run lie. No line, message or file may show any of it.
PRIVATE = "/Users/ann/private/2026"


def _of_one_column(
    count: Mapping[Any, int], column: str, target: str, cell: Callable[[int], str]
) -> pd.DataFrame:
    answers = [label for label, many in count.items() for _ in range(many)]
    return pd.DataFrame({column: [cell(n) for n in range(len(answers))], target: answers})


def texts_of(train: Mapping[Any, int], held: Mapping[Any, int]) -> TabularDataset:
    """The user's own two files of a prompt run: tweets with these labels, so many of each."""
    each = (
        _of_one_column(count, "tweet", "verdict", lambda n, side=side: f"{side} tweet {n}")
        for side, count in (("a", train), ("another", held))
    )
    return dataset_from_frames(*each, "verdict")


def photos_of(train: Mapping[Any, int], held: Mapping[Any, int]) -> TabularDataset:
    """The two sides of a photo run, one path a row, with these classes and so many of each."""
    each = (
        _of_one_column(count, "image", "label", lambda n, side=side: f"{PRIVATE}/{side}/{n}.png")
        for side, count in (("fit", train), ("held", held))
    )
    return dataset_from_frames(*each, "label")


def asked(task: str, train: Mapping[Any, int], held: Mapping[Any, int] | None = None) -> evals.Look:
    """What code sees of a prompt run before any model has answered. ``held``: half of the
    training rows of each label where it is not given."""
    held = {label: many // 2 for label, many in train.items()} if held is None else held
    return evals.look_by_names(texts_of(train, held), asked=task)


def album(
    folder: str, train: Mapping[Any, int], held: Mapping[Any, int] | None = None
) -> evals.Look:
    """What code sees of a photo run before any network has seen a photo. ``held``: as there."""
    held = {label: many // 2 for label, many in train.items()} if held is None else held
    return evals.look_by_names(photos_of(train, held), photos=folder)


def passed(
    answers: Sequence[Any], score: float = 0.5, *, iteration: int = 1, metric: str = "f1_macro"
) -> Experiment:
    """A finished try with these answers kept as they are, some of them no answer at all."""
    metrics = Metrics(values={metric: score}, primary=metric, direction="maximize")
    kept = {codegen.ANSWERS_JSON: json.dumps([str(answer) for answer in answers])}
    return Experiment(
        candidate=Candidate(description="a try", changes={"code": "..."}, rationale="r"),
        target="t",
        hypothesis="h",
        iteration=iteration,
        status="completed",
        result=ExperimentResult(experiment_id="a try", metrics=metrics, artifacts=kept),
    )


def with_no_evals(patched: pytest.MonkeyPatch) -> None:
    """Prompt runs and photo runs whose evals cannot be worked out. They pick their score as
    they did before they had any."""

    def broken(*_: Any, **__: Any) -> evals.Look:
        raise MemoryError("too many records")

    patched.setattr(evals, "look_by_names", broken)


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
