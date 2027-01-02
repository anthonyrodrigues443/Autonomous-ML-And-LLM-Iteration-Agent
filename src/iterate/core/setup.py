"""Resolving how a run will be measured, when the user did not say.

An explicit `--metric` always wins. Otherwise the Researcher proposes a metric and
a starting model, both validated against the registry and the target column, and
anything that fails validation falls back to the deterministic default. The result
is FIXED for the run.
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from iterate.core.scoring import (
    AVERAGES,
    CLASSIFICATION_METRICS,
    ONE_LABEL,
    PROBA_METRICS,
    REGISTRY,
    REGRESSION_METRICS,
    Inputs,
    full_name,
    resolve_average,
    split_name,
    task_for_metric,
)
from iterate.utils.shell import for_a_shell

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.researcher import Setup

# What v0.3 did, kept as the floor every failure path lands on.
_BINARY_DEFAULT = "f1"
_MULTICLASS_DEFAULT = "f1_macro"
_REGRESSION_DEFAULT = "rmse"
_CLASSIFIER = "sklearn.ensemble.HistGradientBoostingClassifier"
_REGRESSOR = "sklearn.ensemble.HistGradientBoostingRegressor"


@dataclass(frozen=True)
class RunSetup:
    """The frozen answer to "how is this run measured, and from what"."""

    metric: str
    starting_model: str
    why: str = ""
    chosen_by_agent: bool = False

    def render(self) -> str:
        """The line printed before the first experiment. A tool that silently picks
        your evaluation metric is worse than one that asks, so when the agent chose
        it says so and says why."""
        if not self.chosen_by_agent:
            return ""
        line = f"metric: {self.metric}"
        if self.why:
            line += f" — {self.why}"
        return line


def target_task(dataset: TabularDataset) -> str:
    """classification or regression, as the loader decided it. One definition only."""
    return dataset.task


def _n_classes(target: Any) -> int:
    try:
        return int(target.nunique())
    except Exception:
        return len(set(target))


def default_setup(dataset: TabularDataset) -> RunSetup:
    """What v0.3 would have run. Every failure path lands here."""
    task = target_task(dataset)
    if task == "regression":
        return RunSetup(metric=_REGRESSION_DEFAULT, starting_model=_REGRESSOR)
    binary = _n_classes(dataset.train_target) <= 2
    return RunSetup(
        metric=_BINARY_DEFAULT if binary else _MULTICLASS_DEFAULT,
        starting_model=_CLASSIFIER,
    )


def validate(metric: str, dataset: TabularDataset) -> str | None:
    """Why this metric cannot be used for this dataset, or None if it can."""
    if metric not in REGISTRY:
        return f"{metric!r} is not a known metric"
    wanted = task_for_metric(metric)
    actual = target_task(dataset)
    if wanted != actual:
        return f"{metric!r} is a {wanted} metric but the target looks like {actual}"
    if metric in PROBA_METRICS and (why := _sides_differ(dataset)):
        return f"{metric!r} {why}"
    return None


# The labels scikit-learn 1.8.0 lets each of these score at all.
_LABEL_RANGE: dict[str, Callable[[float], bool]] = {
    "mean_gamma_deviance": lambda low: low > 0,
    "mean_poisson_deviance": lambda low: low >= 0,
    "mean_squared_log_error": lambda low: low > -1,
    "root_mean_squared_log_error": lambda low: low > -1,
}
# One name per ruler: these score the same number as mae, mse and rmse.
_LONG_NAMES = frozenset({"mean_absolute_error", "mean_squared_error", "root_mean_squared_error"})


@functools.cache
def _scores_classes(binary: bool) -> frozenset[str]:
    """The class metrics that score a 2- or 3-class fixture through their own compute.
    The answer depends on two classes against more, and on nothing else in the data."""
    k = 2 if binary else 3
    y = np.repeat(np.arange(k), 3)
    proba = np.random.default_rng(0).dirichlet(np.ones(k), len(y))
    inputs = Inputs(
        y_true=y,
        y_pred=proba.argmax(1),
        y_proba=proba,
        classes=np.arange(k),
        average=resolve_average(None, binary=binary),
    )
    kept = set()
    for name in CLASSIFICATION_METRICS:
        spec = REGISTRY[name]
        if spec.binary_only and not binary:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = spec.compute(inputs)
        except (ValueError, TypeError):
            continue
        if np.isfinite(value):
            kept.add(name)
    return frozenset(kept)


def _classes(target: Any) -> set[Any]:
    return set(target.dropna())


def _texts(target: pd.Series) -> set[str]:
    return {str(v) for v in target.unique().tolist()}


def is_free_text(dataset: TabularDataset) -> bool:
    """Whether text has more than half as many different answers as rows. A label is then a
    holdout answer, word for word, so no message, name or file may hold one."""
    from iterate.targets.prompt import target_kind

    return target_kind(dataset) == "free_text"


def no_label_to_pick(dataset: TabularDataset) -> str:
    """Why a score can name no label of a column that reads as free text."""
    rows = dataset.train_target
    return (
        f"{str(dataset.target)!r} has {rows.nunique():,} different answers in {len(rows):,} "
        "training rows and reads as free text, so there is no label to pick"
    )


def no_probabilities(metric: str) -> str:
    """Why a prompt run takes no score that reads probabilities: a text model returns a label,
    not a calibrated probability."""
    return (
        f"{metric!r} needs probabilities, which a prompt run cannot produce. "
        "Pick a label metric such as f1, accuracy or f1_macro."
    )


def to_pick(dataset: TabularDataset) -> list[str]:
    """The labels a message may offer, in the order they sort: both sides hold them, so
    they can be learned and scored."""
    if is_free_text(dataset):
        return []
    return sorted(_texts(dataset.train_target) & _texts(dataset.test_target))


def _sides_differ(dataset: TabularDataset) -> str:
    """Why no score can be read from probabilities here, or "" where one can."""
    apart = sorted(_texts(dataset.train_target) ^ _texts(dataset.test_target))
    if not apart:
        return ""
    which = "" if is_free_text(dataset) else f", and only one of them has {apart[0]!r}"
    return (
        "reads a probability for each label, so the training rows and the holdout have to hold "
        f"the same ones{which}"
    )


def to_type(metric: str) -> str:
    """The flag that picks this score, as a shell reads it back: between double quotes it
    changes a "$5" and stops at a quote."""
    plain = metric.isprintable() and not set(metric) & set('"$`\\!')
    return f'--metric "{metric}"' if plain else f"--metric {for_a_shell(metric)}"


def check_average(average: str | None, dataset: TabularDataset) -> None:
    """A ValueError where --average binary meets more than two labels."""
    here = dataset.test_target.nunique()
    if average != "binary" or dataset.task != "classification" or here <= 2:
        return
    both = to_pick(dataset)
    one = f", or score one label, as in {to_type(f'f1 of {both[-1]}')}" if both else ""
    raise ValueError(f"binary needs two labels and the holdout holds {here}; leave it out{one}")


def with_label(metric: str, dataset: TabularDataset) -> str:
    """The metric with its label written as the column has it, or a ValueError that lists
    the labels. A number matches by value and true/false in any capitals; any other label
    must be typed as the file has it, spaces at either end aside."""
    name, typed = split_name(metric)
    if typed is None:
        return metric
    rows = pd.concat([dataset.train_target, dataset.test_target])

    def same(label: Any) -> bool:
        if str(label).strip() == typed.strip():
            return True
        if isinstance(label, bool | np.bool_):
            return str(label).lower() == typed.strip().lower()
        try:
            return isinstance(label, int | float | np.number) and float(typed) == label
        except ValueError:
            return False

    counts = rows.value_counts().sort_index()
    label = min(filter(same, counts.index), key=lambda v: str(v) != typed, default=None)
    if label is None:
        known = [f"{v} ({n:,})" for v, n in counts.items()]
        more = f" and {len(known) - 10} more" if len(known) > 10 else ""
        raise ValueError(
            f"no row of {rows.name!r} is labelled {typed!r}; its labels are "
            f"{', '.join(known[:10])}{more}"
        )
    return f"{name} of {label}"


def check_labels(dataset: TabularDataset) -> None:
    """A ValueError where a table can be learned or scored on no score at all: one side holds
    one label only, or the holdout holds none that the training rows have."""
    if dataset.task != "classification":
        return
    _refuse_one_holdout_label(dataset)
    _refuse_one_training_label(dataset)
    _refuse_nothing_shared(dataset)


def _refuse_nothing_shared(dataset: TabularDataset) -> None:
    """A try may answer labels of the training rows only."""
    if not _texts(dataset.train_target) & _texts(dataset.test_target):
        raise ValueError(
            "no training row has a label the holdout has, so nothing learned from them can be "
            "scored"
        )


def _only(dataset: TabularDataset, one: set[str]) -> str:
    return "of one label" if is_free_text(dataset) else repr(next(iter(one)))


def _refuse_one_holdout_label(dataset: TabularDataset) -> None:
    held = _texts(dataset.test_target)
    if len(held) > 1:
        return
    so = (
        "so no score can tell a good model from one that always says it; the holdout needs "
        "rows of another label too"
    )
    if not held & _texts(dataset.train_target):
        so = "which no training row has, so it cannot be learned"
    raise ValueError(f"every holdout row is {_only(dataset, held)}, {so}")


def _refuse_one_training_label(dataset: TabularDataset) -> None:
    seen = _texts(dataset.train_target)
    if len(seen) == 1:
        raise ValueError(
            f"every training row is {_only(dataset, seen)}, so there is nothing to learn; the "
            "training rows need another label too"
        )


def check_label(
    metric: str | None,
    dataset: TabularDataset,
    *,
    average: str | None = None,
    rows: int = 0,
    table: bool = False,
    prompt: bool = False,
) -> None:
    """A ValueError where the label the main score is about, typed or the one taken when
    none is, cannot be learned or scored. ``rows``: how many holdout rows the loop scores,
    0 for all of them. ``table``: a model fitted on columns, which can answer a label the
    holdout has no row of. ``prompt``: a run that compares labels as text, where 5 sorts
    after 10."""
    if table and metric is not None and (beyond := _beyond(metric, dataset)):
        raise ValueError(f"{metric} cannot score {beyond}")
    if dataset.task != "classification":
        return
    metric = metric or default_setup(dataset).metric
    name, picked = split_name(metric)
    both = to_pick(dataset)
    truth = dataset.test_target.astype(str) if prompt else dataset.test_target
    seen = _texts(dataset.train_target)
    if table and (picked is None or picked in _texts(truth)):
        _refuse_one_holdout_label(dataset)
    if table:
        _refuse_one_training_label(dataset)
    if table and picked is None:
        _refuse_nothing_shared(dataset)
    label = split_name(full_name(metric, truth, average, free_text=is_free_text(dataset)))[1]
    # An average or a score about no label reads every answer, so it needs no third label.
    as_two = label is not None or name in PROBA_METRICS
    if table and picked is None and as_two and truth.nunique() <= 2 < len(seen):
        one = f", or score one label, as in {to_type(f'f1 of {both[-1]}')}" if both else ""
        raise ValueError(
            f"the holdout holds {len(seen & _texts(truth))} of the {len(seen)} training labels, "
            f"so it would be scored as two; add holdout rows of the missing ones{one}"
        )
    if table and name in PROBA_METRICS and (why := _sides_differ(dataset)):
        raise ValueError(f"{name} {why}")
    if label is None:
        return
    whose = pick = ""
    if picked is None:
        whose = f", the label {name} scores when none is picked"
        pick = f". Pick one: {to_type(f'{name} of {both[0]}')}" if both else ""
    if label not in seen:
        raise ValueError(f"no training rows hold {label!r}{whose}, so it cannot be learned{pick}")
    if label not in _texts(truth):
        raise ValueError(f"the holdout holds no {label!r}, so it cannot be scored")
    if label not in _texts(truth.head(rows or dataset.n_test)):
        raise ValueError(
            f"none of the {rows:,} holdout rows the loop scores is {label!r}{whose}; raise "
            "--loop-holdout or leave it out"
        )


def whose_number(metric: str, dataset: TabularDataset, *, picked: bool, rows: int = 0) -> str:
    """One line on whose number the main score is, or "" where it is about no label.
    A label it names as another choice is one both sides hold."""
    name, label = split_name(metric)
    seen = _texts(dataset.train_target)
    labels = dataset.test_target.head(rows or dataset.n_test)
    sizes = {str(v): n for v, n in labels.value_counts().items()}
    others = [v for v in sizes if v != label and v in seen]
    loops = " the loop scores" if len(labels) < dataset.n_test else ""

    def as_typed(value: str) -> str:
        return value if pd.api.types.is_numeric_dtype(labels) else repr(value)

    if len(sizes) == 1 and {*sizes} <= seen:
        said = as_typed(next(iter(sizes)))
        return (
            f"{metric}: every holdout row{loops} has {dataset.target} = {said}, so it cannot tell "
            f"a good try from one that always says {said}"
        )
    if label is not None:
        line = (
            f"{metric}: {sizes.get(label, 0):,} of the {len(labels):,} holdout rows{loops} have "
            f"{dataset.target} = {as_typed(label)}"
        )
        if picked:
            return f"{line}, from --metric"
        say = f". For the other label: {to_type(f'{name} of {others[0]}')}" if others else ""
        return f"{line}, the label that sorts last{say}"
    base, _, how = metric.rpartition("_")
    if base in ONE_LABEL and how in AVERAGES:
        n = labels.nunique()
        about = f"{n} label{'s' * (n != 1)}"
        if n < dataset.test_target.nunique():
            about += f" of the {len(labels):,} holdout rows the loop scores"
        say = f". For one label: {to_type(f'{base} of {others[-1]}')}" if others else ""
        return f"{metric}: the {how} average over the {about}{say}"
    return ""


def _lowest_label(dataset: TabularDataset) -> float | None:
    """The smallest label on either side, or None when the labels are not numbers."""
    both = pd.concat([dataset.train_target, dataset.test_target])
    numbers = pd.to_numeric(both, errors="coerce").to_numpy(dtype=float)
    if not numbers.size or not bool(np.isfinite(numbers).any()):
        return None
    low = float(np.nanmin(numbers))
    return low if math.isfinite(low) else None


def offered_for_images(dataset: TabularDataset) -> list[str]:
    """What the image setup pass may choose from: the metrics that score these labels on
    every experiment the run can produce."""
    if dataset.task == "regression":
        # A regressor can predict outside these ranges, so the agent is never offered them.
        return sorted(REGRESSION_METRICS - set(_LABEL_RANGE) - _LONG_NAMES)
    train, holdout = _classes(dataset.train_target), _classes(dataset.test_target)
    names = set(_scores_classes(len(train) <= 2))
    if len(train) <= 2:
        # On two classes a top-3 score is 1.000 for a perfect model and for an always-wrong one.
        names.discard("top_k_accuracy")
    if train != holdout:
        names -= PROBA_METRICS
    return sorted(names)


def _beyond(metric: str, dataset: TabularDataset) -> str:
    """The labels no answer at all can get this score on, or "" where one can."""
    if dataset.task == "regression":
        low = _lowest_label(dataset)
        inside = _LABEL_RANGE.get(metric)
        out = low is not None and inside is not None and not inside(low)
        return f"labels as low as {low:g}" if out else ""
    many = len(_classes(dataset.train_target))
    # Each of ONE_LABEL scores any labels: past two of them jaccard is jaccard_macro.
    if split_name(metric)[0] in ONE_LABEL or metric in _scores_classes(many <= 2):
        return ""
    return f"a {many}-class label"


def refuse_labels(
    dataset: TabularDataset, *, metric: str | None, average: str | None
) -> str | None:
    """Why these labels cannot be scored as asked, or None. Every check is on the labels
    themselves, so it answers before an image is copied or a model is built."""
    if dataset.task == "regression":
        beyond = _beyond(metric or "", dataset)
        return f"--metric {metric} cannot score {beyond}" if beyond else None
    train, holdout = _classes(dataset.train_target), _classes(dataset.test_target)
    if len(holdout) <= 2 < len(train):
        return (
            f"the holdout holds {len(holdout)} of the {len(train)} training classes, so every "
            "metric would score it as two classes; add holdout images of the missing classes"
        )
    try:
        check_average(average, dataset)
    except ValueError as exc:
        return f"--average: {exc}"
    if metric is None:
        return None
    if beyond := _beyond(metric, dataset):
        offered = ", ".join(offered_for_images(dataset))
        return f"--metric {metric} cannot score {beyond}; choose one of {offered}"
    if split_name(metric)[0] in PROBA_METRICS and train != holdout:
        apart = (
            f"the holdout has no image of {len(train - holdout)} training class(es)"
            if train - holdout
            else f"no training image is of {len(holdout - train)} holdout class(es)"
        )
        return (
            f"--metric {metric} needs a probability for every class, and {apart}; choose a "
            "metric that reads labels, such as accuracy"
        )
    return None


def resolve(
    dataset: TabularDataset,
    *,
    explicit: str | None = None,
    proposed: Setup | None = None,
    offered: Sequence[str] | None = None,
) -> RunSetup:
    """The single place a run's ruler is decided. Never raises."""
    fallback = default_setup(dataset)

    if explicit:
        # The user's choice is not second-guessed. It was already validated at the
        # CLI boundary, where a bad name gets a proper error rather than a silent
        # substitution.
        return RunSetup(metric=explicit, starting_model=fallback.starting_model)

    if proposed is None or not proposed.metric:
        return fallback

    reason = validate(proposed.metric, dataset)
    # `offered` is the image and prompt lanes' closed list. Tables pass nothing and keep
    # the proposals they always took.
    if reason is None and offered is not None and proposed.metric not in offered:
        reason = f"{proposed.metric!r} cannot score these labels on every experiment"
    if reason is not None:
        # Rejected proposals are logged by the caller and the run continues on the
        # default — an agent that picks badly costs nothing.
        return RunSetup(
            metric=fallback.metric,
            starting_model=fallback.starting_model,
            why=f"agent proposed {proposed.metric!r} but {reason}; using the default",
            chosen_by_agent=False,
        )

    return RunSetup(
        metric=proposed.metric,
        starting_model=_valid_model(proposed.starting_model, fallback.starting_model),
        why=proposed.why,
        chosen_by_agent=True,
    )


def starting_from(dataset: TabularDataset, metric: str, proposed: Setup | None) -> RunSetup:
    """A metric already settled, with the model the agent proposed to start from."""
    settled = resolve(dataset, explicit=metric)
    if proposed is None:
        return settled
    model = _valid_model(proposed.starting_model, settled.starting_model)
    return replace(settled, starting_model=model)


def _valid_model(proposed: str, fallback: str) -> str:
    """A starting model is a weaker claim than a metric — the agent rewrites the
    model every iteration anyway, so a bad one costs one experiment rather than the
    whole run's ruler. Accepted if it looks like an estimator name at all."""
    name = (proposed or "").strip()
    if not name or not name.replace(".", "").replace("_", "").isalnum():
        return fallback
    return name


__all__ = [
    "RunSetup",
    "check_average",
    "check_label",
    "check_labels",
    "default_setup",
    "is_free_text",
    "no_label_to_pick",
    "no_probabilities",
    "offered_for_images",
    "refuse_labels",
    "resolve",
    "target_task",
    "to_pick",
    "to_type",
    "validate",
    "whose_number",
    "with_label",
]
