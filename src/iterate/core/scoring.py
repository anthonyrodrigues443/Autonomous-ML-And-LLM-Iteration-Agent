"""Metric scoring: the single ruler every execution path is judged by.

Every metric is one row in `REGISTRY`; the exported frozensets, `direction()`,
`task_for_metric()` and `requires_proba()` are derived from it. Label metrics are
always computed; pass `y_proba` (one column for binary, one per class for
multiclass) to add the probability panel. Malformed probabilities raise here, and
whether that sinks an experiment is the caller's decision.
"""

from __future__ import annotations

import inspect
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from iterate.adapters.models.registry import Task

Direction = Literal["maximize", "minimize"]

# The scores that can be about one label. Its name says which: "f1 of ironic".
ONE_LABEL = ("f1", "precision", "recall", "jaccard", "average_precision")

# Averaging applies to f1 / precision / recall / jaccard only. ROC-AUC keeps macro
# averaging on multiclass: sklearn's supported set for `multi_class="ovr"` is narrower
# and varies by version, and this package's floor is scikit-learn>=1.5.
AVERAGES = ("binary", "micro", "macro", "weighted")


@dataclass(frozen=True)
class Inputs:
    """Everything a metric needs, resolved once per `score()` call."""

    y_true: Any
    y_pred: Any
    y_proba: Any
    classes: Any
    average: str
    # A prompt run, where a reply that names no label is left out of a micro average.
    open_vocabulary: bool = False
    # The one label a named score is about, against all the rest.
    label: Any = None

    @property
    def binary(self) -> bool:
        return len(self.classes) <= 2

    @property
    def positive(self) -> Any:
        """The positive class: the greater label, stated explicitly rather than
        left to sklearn's `pos_label=1` default, which raises on a string target
        ("yes"/"no" has no label 1). Naming it here also keeps the label panel and
        the probability panel pointed at the SAME class — f1 and Brier disagreeing
        about which class is positive would make the panel incoherent."""
        return self.classes[-1]

    @property
    def label_kwargs(self) -> dict[str, Any]:
        if self.label is not None:
            return {"average": None, "labels": [self.label], "zero_division": 0}
        if self.average == "binary":
            # sklearn decides binary-vs-multiclass from y_true UNION y_pred, so ONE
            # answer outside the two labels makes average="binary" raise: an unusable
            # reply (measured live: 2 unparseable rows out of 300 killed a whole run at
            # scoring time), or a training label the holdout has no row of. Scoring the
            # positive class directly is the identical number on clean predictions.
            return {"average": None, "labels": [self.positive], "zero_division": 0}
        kwargs: dict[str, Any] = {"average": self.average, "zero_division": 0}
        if self.over_the_truth(self.average):
            # Averaging over the TRUE classes only. Without this such an answer
            # becomes a class of its own with an f1 of zero and drags the macro
            # average down, which would penalise the run twice for one bad answer.
            kwargs["labels"] = list(self.classes)
        return kwargs

    def over_the_truth(self, average: str | None) -> bool:
        """Whether an average names the truth's labels. A micro average counts answers and not
        labels, so there an answer with a label the truth lacks would drop out, not be wrong."""
        return average != "micro" or self.open_vocabulary

    def positive_column(self) -> Any:
        """Binary probabilities as a 1-D positive-class column."""
        proba = np.asarray(self.y_proba, dtype=float)
        if proba.ndim > 2:
            raise ValueError(f"probabilities must be 1-D or 2-D, got {proba.ndim}-D")
        if proba.ndim == 2:
            if proba.shape[1] != 2:
                raise ValueError(f"binary probabilities need 1 or 2 columns, got {proba.shape[1]}")
            return proba[:, 1]
        return proba

    def class_matrix(self) -> Any:
        """Multiclass probabilities as an (n_samples, n_classes) matrix."""
        proba = np.asarray(self.y_proba, dtype=float)
        if proba.ndim != 2 or proba.shape[1] != len(self.classes):
            raise ValueError(
                f"multiclass probabilities need one column per class "
                f"({len(self.classes)}), got shape {proba.shape}"
            )
        return proba


@dataclass(frozen=True)
class MetricSpec:
    task: Task
    direction: Direction
    needs_proba: bool
    compute: Callable[[Inputs], float]
    # The importable sklearn function behind this metric, when there is one. The
    # metric NAME is a scorer name and is NOT importable: sklearn.metrics has
    # `average_precision_score`, not `average_precision`. Telling the coder to
    # optimize "average_precision" and leaving it to guess the import cost 16
    # failed cells across the v0.4 certification runs.
    sklearn_func: str = ""
    # Where `sklearn_func` can be imported from. Defaults to sklearn.metrics because
    # almost everything is there; the correlations are not in sklearn at all, and an
    # agent told to compute "pearson" needs to know it comes from scipy.
    module: str = "sklearn.metrics"
    # Binary-only metrics are skipped on a multiclass target rather than raising:
    # multiclass Brier landed after the scikit-learn>=1.5 floor this package ships.
    binary_only: bool = False


def _roc_auc(i: Inputs) -> float:
    if i.binary:
        return float(roc_auc_score(i.y_true, i.positive_column()))
    return float(roc_auc_score(i.y_true, i.class_matrix(), multi_class="ovr", average="macro"))


def _average_precision(i: Inputs) -> float:
    if i.label is not None:
        one = np.asarray(i.y_proba, dtype=float)
        if one.ndim != 1:
            one = i.class_matrix()[:, list(i.classes).index(i.label)]
        return float(average_precision_score(np.asarray(i.y_true) == i.label, one))
    if i.binary:
        return float(average_precision_score(i.y_true, i.positive_column(), pos_label=i.positive))
    # Binarized explicitly rather than handed a multiclass y_true: sklearn only
    # grew multiclass support for this metric well after the >=1.5 floor, and it
    # raises "multiclass format is not supported" below that.
    binarized = label_binarize(i.y_true, classes=list(i.classes))
    return float(average_precision_score(binarized, i.class_matrix(), average="macro"))


def _log_loss(i: Inputs) -> float:
    proba = i.positive_column() if i.binary else i.class_matrix()
    return float(log_loss(i.y_true, proba, labels=i.classes))


def _brier(i: Inputs) -> float:
    return float(brier_score_loss(i.y_true, i.positive_column(), pos_label=i.positive))


def _scalar(value: Any) -> float:
    """One number out of a metric that may have been asked for a per-class array.

    `label_kwargs` uses `average=None, labels=[positive]` on an open-vocabulary
    binary target, which returns a one-element array rather than a float.
    """
    array = np.asarray(value, dtype=float).ravel()
    return float(array[0]) if array.size else 0.0


def _mse(i: Inputs) -> float:
    return float(mean_squared_error(i.y_true, i.y_pred))


def _correlation(name: str) -> Callable[[Inputs], float]:
    """A rank/linear agreement metric from scipy, guarded for the constant case.

    Not in sklearn's scorer catalogue at all — these are curated the same way
    `rmse` and `brier` are. They matter for rating tasks in a way error metrics do
    not: a prompt that ranks every item correctly but rates everyone three points
    high scores pearson 1.000 and rmse 3.000, and for a rating that first verdict is
    usually the useful one, because an offset can be calibrated away.

    A CONSTANT prediction returns 0.0 rather than nan. Answering "5" to everything
    is the likeliest failure of a rating prompt, and scipy calls the correlation
    undefined there — which would either crash the run or, worse, propagate a nan
    that compares falsely against every real score.
    """

    def compute(i: Inputs) -> float:
        from scipy import stats

        y_true = np.asarray(i.y_true, dtype=float)
        y_pred = np.asarray(i.y_pred, dtype=float)
        # Not std(), which is often about 1e-15 on a repeated decimal.
        if np.ptp(y_pred) == 0 or np.ptp(y_true) == 0:
            return 0.0
        func = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[
            name
        ]
        value = float(func(y_true, y_pred)[0])
        return 0.0 if math.isnan(value) else value

    return compute


PANEL: dict[str, MetricSpec] = {
    "accuracy": MetricSpec(
        "classification", "maximize", False, lambda i: float(accuracy_score(i.y_true, i.y_pred))
    ),
    "f1": MetricSpec(
        "classification",
        "maximize",
        False,
        lambda i: _scalar(f1_score(i.y_true, i.y_pred, **i.label_kwargs)),
    ),
    "precision": MetricSpec(
        "classification",
        "maximize",
        False,
        lambda i: _scalar(precision_score(i.y_true, i.y_pred, **i.label_kwargs)),
    ),
    "recall": MetricSpec(
        "classification",
        "maximize",
        False,
        lambda i: _scalar(recall_score(i.y_true, i.y_pred, **i.label_kwargs)),
    ),
    "roc_auc": MetricSpec("classification", "maximize", True, _roc_auc),
    "average_precision": MetricSpec("classification", "maximize", True, _average_precision),
    "log_loss": MetricSpec("classification", "minimize", True, _log_loss),
    "brier": MetricSpec("classification", "minimize", True, _brier, binary_only=True),
    "rmse": MetricSpec("regression", "minimize", False, lambda i: math.sqrt(_mse(i))),
    "mae": MetricSpec(
        "regression", "minimize", False, lambda i: float(mean_absolute_error(i.y_true, i.y_pred))
    ),
    "mse": MetricSpec("regression", "minimize", False, _mse),
    "r2": MetricSpec(
        "regression", "maximize", False, lambda i: float(r2_score(i.y_true, i.y_pred))
    ),
}

# PANEL is what every run computes; REGISTRY is what a run may select as primary,
# derived from sklearn's scorer registry. Direction is derived too, from the sign
# sklearn gives loss scorers, so a proposed metric can never invert the loop.
_CLASSIFICATION_MODULES = frozenset({"_classification", "_ranking", "_scorer"})
_REGRESSION_MODULES = frozenset({"_regression"})


def _sklearn_compute(
    func: Callable[..., Any], kwargs: dict[str, Any], *, needs_proba: bool
) -> Callable[[Inputs], float]:
    # Checked once at derivation, not per call. Note that most binary scorers do
    # NOT carry pos_label in their kwargs at all (jaccard, f1, precision, recall
    # ship only average="binary"), so sklearn's own pos_label=1 default applies —
    # the exact default that made string targets unscorable. Reading the signature
    # is what catches those; inspecting kwargs alone would miss every one of them.
    accepts_pos_label = "pos_label" in inspect.signature(func).parameters
    accepts_labels = "labels" in inspect.signature(func).parameters
    # Left out, scikit-learn scores the same 0 and prints a warning with a file path.
    quiet = {"zero_division": 0} if "zero_division" in inspect.signature(func).parameters else {}

    def compute(i: Inputs) -> float:
        if i.label is not None:
            return _scalar(func(i.y_true, i.y_pred, **i.label_kwargs))
        call = {**quiet, **kwargs}
        binary_average = call.get("average", "binary") in (None, "binary")
        if accepts_pos_label and i.binary and binary_average:
            call["pos_label"] = i.positive
        if accepts_labels and not needs_proba and i.over_the_truth(call.get("average")):
            # A prediction outside the target's vocabulary must count as wrong, not
            # redefine the problem. Naming the labels keeps a binary target binary
            # and keeps such an answer out of a macro average. Metrics that take no
            # `labels` (accuracy) already treat it as a plain mismatch.
            if i.binary and binary_average:
                call.pop("pos_label", None)
                call["average"] = None
                call["labels"] = [i.positive]
            else:
                call["labels"] = list(i.classes)
        if needs_proba:
            proba = i.positive_column() if i.binary else i.class_matrix()
            return float(func(i.y_true, proba, **call))
        return _scalar(func(i.y_true, i.y_pred, **call))

    return compute


def _derive_from_sklearn() -> dict[str, MetricSpec]:
    """Every sklearn scorer that applies to a supervised tabular target.

    Reads private scorer attributes (`_sign`, `_score_func`, `_kwargs`,
    `_response_method`). They have been stable for years, but they are private, so
    every step is guarded and a failure degrades to the curated PANEL rather than
    breaking scoring. `test_scoring` asserts the derivation still works on the
    installed version, so a sklearn upgrade that changes this fails CI instead of a
    user's run.
    """
    try:
        import sklearn.metrics as _skm
        from sklearn.metrics import get_scorer, get_scorer_names

        names = list(get_scorer_names())
    except Exception:  # pragma: no cover - sklearn API moved
        return {}

    out: dict[str, MetricSpec] = {}
    for name in names:
        try:
            scorer = get_scorer(name)
            func = scorer._score_func
            sign = int(scorer._sign)
            kwargs = dict(scorer._kwargs)
            response = scorer._response_method
        except Exception:  # pragma: no cover - one bad scorer must not sink the rest
            continue
        module = func.__module__.rsplit(".", 1)[-1]
        if module in _CLASSIFICATION_MODULES:
            task: Task = "classification"
        elif module in _REGRESSION_MODULES:
            task = "regression"
        else:
            # sklearn also registers clustering scores (rand, v-measure, mutual
            # info). They take two label assignments, not a prediction against a
            # target, so they are meaningless here and offering them would invite
            # the agent to pick one.
            continue
        if not hasattr(_skm, func.__name__):
            # The scorer wraps a private helper (the two likelihood ratios do),
            # so an agent told to optimize it could never compute it itself.
            # A metric we cannot hand an importable function for is not offerable.
            continue
        needs_proba = response != "predict"
        # Registered without the "neg_" prefix: the raw quantity is reported with
        # direction="minimize" rather than a negated value under a negative name.
        out[name.removeprefix("neg_")] = MetricSpec(
            task,
            "maximize" if sign > 0 else "minimize",
            needs_proba,
            _sklearn_compute(func, kwargs, needs_proba=needs_proba),
            sklearn_func=func.__name__,
        )
    return out


# What a picture run on a number also stores, for its baseline and for every try.
PICTURE_NUMBER_EXTRAS = ("pearson", "spearman")

# Curated entries win over the derived ones. Rank and linear agreement come from
# scipy, selectable as primary but kept OUT of PANEL: adding to the panel would
# change the recorded metric set of every regression run ever made.
CURATED_EXTRAS: dict[str, MetricSpec] = {
    "pearson": MetricSpec(
        "regression", "maximize", False, _correlation("pearson"), sklearn_func="pearsonr",
        module="scipy.stats"
    ),
    "spearman": MetricSpec(
        "regression", "maximize", False, _correlation("spearman"), sklearn_func="spearmanr",
        module="scipy.stats"
    ),
    "kendall": MetricSpec(
        "regression", "maximize", False, _correlation("kendall"), sklearn_func="kendalltau",
        module="scipy.stats"
    ),
}

REGISTRY: dict[str, MetricSpec] = {**_derive_from_sklearn(), **PANEL, **CURATED_EXTRAS}

CLASSIFICATION_METRICS = frozenset(
    name for name, spec in REGISTRY.items() if spec.task == "classification"
)
REGRESSION_METRICS = frozenset(name for name, spec in REGISTRY.items() if spec.task == "regression")
PROBA_METRICS = frozenset(name for name, spec in REGISTRY.items() if spec.needs_proba)
# Panel-scoped, unlike the three above: those answer "may this be selected", this
# answers "what does score() always return for a classification run".
LABEL_METRICS = frozenset(
    name for name, spec in PANEL.items() if spec.task == "classification" and not spec.needs_proba
)
PANEL_METRICS = frozenset(PANEL)


# Kaggle's words for a score, where they are not the name that scikit-learn's function has here.
_ON_KAGGLE = {
    "area_under_receiver_operating_characteristic_curve": "roc_auc",
    "categorization_accuracy": "accuracy",
    "f1": "",  # it does not say of which labels
    "f_score_macro": "f1_macro",
    "f_score_micro": "f1_micro",
    "jaccard": "",  # of the words in a text
    "matthews_correlation_coefficient": "matthews_corrcoef",
    "mean_absolute_error": "mae",
    # Most pages of such competitions say the root of it, and that puts models in the same order.
    "mean_squared_error": "rmse",
    "mean_squared_log_error": "root_mean_squared_log_error",
    "mse": "rmse",
    "multiclass_loss": "log_loss",
    "pearsoncorrelationcoefficient": "pearson",
    "r_2_score_coefficient_of_determination": "r2",
    "root_mean_squared_error": "rmse",
    "root_mean_squared_logarithmic_error": "root_mean_squared_log_error",
    "spearmanr": "spearman",
}


def known_as(words: str) -> str:
    """The name here of a score that a competition on Kaggle is judged by, "" where it has none."""
    name = re.sub(r"[^a-z0-9]+", "_", words.lower()).strip("_")
    name = _ON_KAGGLE.get(name, name.removeprefix("sklearn_").removesuffix("_score"))
    name = _ON_KAGGLE.get(name, name)
    return name if name in REGISTRY else ""


def split_name(metric: str) -> tuple[str, str | None]:
    """("f1", "ironic") of "f1 of ironic"; None on a score that names no label."""
    name, of, label = metric.partition(" of ")
    return (name, label) if of and name in ONE_LABEL else (metric, None)


def full_name(
    metric: str, y_true: Any, average: str | None = None, *, free_text: bool = False
) -> str:
    """What a score is called once the labels are known: "f1 of ironic" on two labels,
    "f1_macro" for an average, the name it has where it is about no label. On free text a
    label is a holdout answer, so no name holds one."""
    if metric not in ONE_LABEL:
        return metric
    return _full_name(metric, np.unique(np.asarray(y_true)), average, free_text)


def _full_name(metric: str, classes: np.ndarray, average: str | None, free_text: bool) -> str:
    two = len(classes) <= 2
    how = (
        "binary" if two and metric == "average_precision" else resolve_average(average, binary=two)
    )
    if how == "binary":
        return metric if free_text else f"{metric} of {classes[-1]}"
    return f"{metric}_{how}" if f"{metric}_{how}" in REGISTRY else metric


def named(
    values: dict[str, float],
    metric: str,
    y_true: Any,
    average: str | None = None,
    *,
    free_text: bool = False,
) -> dict[str, float]:
    """The values as a run stores them, each under its full name. A caller that asked for
    a bare "f1" gets bare names back."""
    if values.keys().isdisjoint(ONE_LABEL):
        return values
    classes = np.unique(np.asarray(y_true))
    full = {k: _full_name(k, classes, average, free_text) for k in ONE_LABEL}
    # average_precision keeps its short name past two labels, so there it is the full one.
    if full.get(metric, metric) != metric:
        return values
    return {full.get(k, k): v for k, v in values.items()}


def pass_average(average: str | None, metric: str, holdout: Any) -> str | None:
    """The averaging for one prompt pass over this holdout. The provider can leave out
    every record of a label, and three labels with two left are still averaged, as the
    run's other passes are."""
    if average is None and split_name(metric)[1] is None and holdout.nunique() > 2:
        return "macro"
    return average


def equals(metric: str, value: float, sep: str = "=") -> str:
    """A score and its number as a line prints them: rmse=310.6881, f1 of 1 = 0.6169. A
    name with a label gets the spaces, or it reads as 1=0.6169."""
    return f"{metric} = {value:.4f}" if " " in metric else f"{metric}{sep}{value:.4f}"


def task_for_metric(metric: str) -> Task:
    try:
        return REGISTRY[split_name(metric)[0]].task
    except KeyError:
        raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(REGISTRY)}") from None


def direction(metric: str) -> Direction:
    try:
        return REGISTRY[split_name(metric)[0]].direction
    except KeyError:
        raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(REGISTRY)}") from None


def requires_proba(metric: str) -> bool:
    """Whether this metric can only be computed from predicted probabilities.

    The coder's `probabilities.csv` is optional in general but mandatory when the
    run's primary metric answers True here.
    """
    return split_name(metric)[0] in PROBA_METRICS


def threshold_free(metric: str) -> bool:
    """Whether this metric is computed from ranked probabilities, so no decision
    threshold is applied and threshold-style levers cannot move it.

    Identical to `requires_proba` by construction — a metric scored from
    probabilities has no threshold — but named for the question callers actually
    ask. Measured across five datasets: tuning the decision threshold moves f1 by
    0.02 on average and moves average_precision and roc_auc by EXACTLY 0.0000,
    every time. Class weighting is the same story about ten times weaker.
    """
    return requires_proba(metric)


def metric_module(metric: str) -> str:
    """Where a metric's function can be imported from."""
    spec = REGISTRY.get(split_name(metric)[0])
    return spec.module if spec is not None else "sklearn.metrics"


def sklearn_function(metric: str) -> str:
    """`sklearn.metrics.<name>` the agent can actually import for this metric, or "".

    Derived where possible, hand-mapped for the curated panel whose names are our
    own shorthand (`rmse`, `brier`) rather than sklearn scorer names.
    """
    metric = split_name(metric)[0]
    spec = REGISTRY.get(metric)
    if spec is not None and spec.sklearn_func:
        return spec.sklearn_func
    return _CURATED_FUNCS.get(metric, "")


_CURATED_FUNCS = {
    "accuracy": "accuracy_score",
    "f1": "f1_score",
    "precision": "precision_score",
    "recall": "recall_score",
    "roc_auc": "roc_auc_score",
    "average_precision": "average_precision_score",
    "log_loss": "log_loss",
    "brier": "brier_score_loss",
    "rmse": "root_mean_squared_error",
    "mae": "mean_absolute_error",
    "mse": "mean_squared_error",
    "r2": "r2_score",
}


def own_call(metric: str, labels: Sequence[Any]) -> tuple[str, str]:
    """The function to import and the call that gives this run's own number on a
    validation split, for the coder's worked cell."""
    name, label = split_name(metric)
    func = sklearn_function(name)
    if label is not None:
        value = repr(next((v for v in labels if str(v) == label), label))
        if name == "average_precision":
            column = f"[:, list(model.classes_).index({value})]"
            return func, f"{func}(yb == {value}, model.predict_proba(Xb){column})"
        if len(labels) == 2:
            # Of the forms that work, the one that raises on labels turned into numbers.
            return func, f"{func}(yb, model.predict(Xb), pos_label={value})"
        return func, f"{func}(yb == {value}, model.predict(Xb) == {value})"
    base, _, how = metric.rpartition("_")
    if base in ONE_LABEL and how in AVERAGES:
        return func, f"{func}(yb, model.predict(Xb), average={how!r})"
    if name in CLASSIFICATION_METRICS and func:
        if not requires_proba(name):
            return func, f"{func}(yb, model.predict(Xb))"
        two, more = len(labels) <= 2, ""
        if not two and name.startswith("roc_auc"):
            more = f", multi_class={'ovo' if '_ovo' in name else 'ovr'!r}"
            more += ", average='weighted'" if name.endswith("_weighted") else ""
        elif two and "brier" in name:
            more = f", pos_label={np.unique(np.asarray(labels)).tolist()[-1]!r}"
        return func, f"{func}(yb, model.predict_proba(Xb){'[:, 1]' if two else ''}{more})"
    # scipy's give the number and its p-value.
    first = "[0]" if metric_module(name) == "scipy.stats" else ""
    return func, f"{func}(yb, model.predict(Xb)){first}"


def metric_guidance(metric: str) -> str:
    """One line telling an agent what kind of ruler it is optimizing, or "".

    The v0.4 metric dial made this necessary: the agent now picks its own metric,
    and the lever playbook was written when the metric was always supplied and in
    practice was f1. Both certification runs picked average_precision and then
    spent their second iteration on class weighting — the right lever for f1, worth
    nothing on a ranking metric. Registry owns the semantics; the model gets told.
    """
    func = sklearn_function(metric)
    importable = (
        f"To compute it yourself use `from {metric_module(metric)} import {func}` — the "
        f"metric NAME '{metric}' is not importable. "
        if func
        else ""
    )
    if (label := split_name(metric)[1]) is not None:
        importable += (
            f"It is about ONE label, '{label}', against all the rest: a score that does not "
            "name that label is another number. "
        )
    if not threshold_free(metric):
        return importable
    return (
        importable + f"'{metric}' is computed from RANKED PROBABILITIES, not from labels at a "
        "decision threshold. Tuning a threshold cannot change it at all, and class "
        "weighting barely does. Improve the RANKING itself: better features, a "
        "different model family, better-calibrated probabilities."
    )


def resolve_average(average: str | None, *, binary: bool) -> str:
    """The averaging strategy for f1 / precision / recall / jaccard.

    None means auto, which preserves the pre-v0.4 behaviour exactly: binary on a
    two-class target, macro otherwise. An explicit choice is honoured, except that
    "binary" on a multiclass target is a contradiction and raises.
    """
    if average is None:
        return "binary" if binary else "macro"
    if average not in AVERAGES:
        raise ValueError(f"unknown average {average!r}; expected one of {list(AVERAGES)}")
    if average == "binary" and not binary:
        raise ValueError("average='binary' needs a two-class target")
    return average


def score(
    task: Task,
    y_true: Any,
    y_pred: Any,
    *,
    y_proba: Any = None,
    average: str | None = None,
    include: Sequence[str] = (),
    open_vocabulary: bool = False,
) -> dict[str, float]:
    """Score predictions against the truth.

    An answer the truth has no row of, a prompt's unusable reply or a label that only
    the training rows hold, counts as WRONG and is no label of its own, which would pull
    an average down twice for one bad answer. `open_vocabulary` is a prompt run, whose
    micro average leaves an unusable reply out.
    """
    classes = np.unique(np.asarray(y_true))
    inputs = Inputs(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        classes=classes,
        average=resolve_average(average, binary=len(classes) <= 2 or task == "regression"),
        open_vocabulary=open_vocabulary,
    )
    by_name = {str(c): c for c in classes}
    about = [(name, label) for name, label in map(split_name, include) if label is not None]
    asked = about[0][1] if about else None
    if y_proba is not None and asked in by_name and len(classes) == 2:
        one = np.asarray(y_proba, dtype=float)
        if one.ndim == 1:
            # One column is the last label's, except where the score asked for reads
            # probabilities itself: there the coder was told to write the named label's.
            told = any(requires_proba(name) for name, _ in about)
            first = told and by_name[asked] == classes[0]
            pair = [one, 1 - one] if first else [1 - one, one]
            inputs = replace(inputs, y_proba=np.column_stack(pair))

    def of_label(spec: MetricSpec, label: str) -> float:
        # Rows that hold none of the label score 0 for every try.
        if label not in by_name:
            return 0.0
        return spec.compute(replace(inputs, label=by_name[label]))

    values: dict[str, float] = {}
    for name, spec in PANEL.items():
        if spec.task != task:
            continue
        if spec.needs_proba and y_proba is None:
            continue
        if spec.binary_only and not inputs.binary:
            continue
        # On two labels average_precision names one nobody picked, so --average still
        # decides the scores beside it.
        labelled = name == "average_precision" or average in (None, "binary")
        if asked is not None and name in ONE_LABEL and labelled:
            values[f"{name} of {asked}"] = of_label(spec, asked)
        else:
            values[name] = spec.compute(inputs)
    # The panel stays small so history is comparable and cheap across every run.
    # A primary metric from the wider vocabulary is computed ON TOP, on request —
    # scoring all 49 every iteration would be slow and would bury the comparison.
    for name in include:
        if name in values:
            continue
        base, label = split_name(name)
        extra = REGISTRY.get(base)
        if extra is None or extra.task != task:
            continue
        if extra.needs_proba and y_proba is None:
            continue
        values[name] = extra.compute(inputs) if label is None else of_label(extra, label)
    return values


def label_scores(y_true: Sequence[Any], answers: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Per label: the records that hold it, how many answers said it, how many of those
    were right, and its three scores. An answer that is no label counts against the
    record's own label only."""
    truth = np.asarray(y_true).tolist()
    holds, says = Counter(truth), Counter(answers)
    right = Counter(t for t, a in zip(truth, answers, strict=True) if t == a)
    out: dict[str, dict[str, Any]] = {}
    for label in sorted(holds):
        records, said, found = holds[label], says[label], right[label]
        out[str(label)] = {
            "records": records,
            "said": said,
            "found": found,
            "precision": found / said if said else 0.0,
            "recall": found / records,
            "f1": 2 * found / (records + said),
        }
    return out


__all__ = [
    "AVERAGES",
    "CLASSIFICATION_METRICS",
    "CURATED_EXTRAS",
    "LABEL_METRICS",
    "ONE_LABEL",
    "PANEL",
    "PANEL_METRICS",
    "PICTURE_NUMBER_EXTRAS",
    "PROBA_METRICS",
    "REGISTRY",
    "REGRESSION_METRICS",
    "Inputs",
    "MetricSpec",
    "direction",
    "equals",
    "full_name",
    "label_scores",
    "metric_guidance",
    "metric_module",
    "named",
    "own_call",
    "pass_average",
    "requires_proba",
    "resolve_average",
    "score",
    "sklearn_function",
    "split_name",
    "task_for_metric",
    "threshold_free",
]
