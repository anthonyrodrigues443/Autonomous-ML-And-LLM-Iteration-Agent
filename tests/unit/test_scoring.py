"""The single-ruler contract: what `core.scoring` computes and when it refuses."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

from iterate.core.scoring import (
    AVERAGES,
    CLASSIFICATION_METRICS,
    LABEL_METRICS,
    ONE_LABEL,
    PANEL,
    PROBA_METRICS,
    REGISTRY,
    REGRESSION_METRICS,
    Inputs,
    direction,
    equals,
    full_name,
    label_scores,
    metric_guidance,
    metric_module,
    named,
    own_call,
    pass_average,
    requires_proba,
    resolve_average,
    score,
    sklearn_function,
    split_name,
    task_for_metric,
    threshold_free,
)

BINARY_TRUE = [0, 1, 0, 1, 1, 0]
BINARY_PRED = [0, 1, 0, 1, 0, 0]
BINARY_PROBA = [0.1, 0.9, 0.2, 0.8, 0.4, 0.3]

MULTI_TRUE = [0, 1, 2, 1, 0, 2]
MULTI_PRED = [0, 1, 2, 1, 0, 1]
MULTI_PROBA = [
    [0.8, 0.1, 0.1],
    [0.1, 0.8, 0.1],
    [0.1, 0.1, 0.8],
    [0.2, 0.7, 0.1],
    [0.6, 0.3, 0.1],
    [0.2, 0.5, 0.3],
]


def test_proba_metrics_are_classification_metrics() -> None:
    assert PROBA_METRICS <= CLASSIFICATION_METRICS
    assert LABEL_METRICS <= CLASSIFICATION_METRICS
    for metric in PROBA_METRICS:
        assert task_for_metric(metric) == "classification"


def test_log_loss_and_brier_minimize_roc_auc_maximizes() -> None:
    assert direction("log_loss") == "minimize"
    assert direction("brier") == "minimize"
    assert direction("roc_auc") == "maximize"


def test_requires_proba_only_for_the_probability_panel() -> None:
    assert all(requires_proba(m) for m in PROBA_METRICS)
    assert not any(requires_proba(m) for m in LABEL_METRICS | REGRESSION_METRICS)


def test_label_panel_unchanged_when_no_probabilities_given() -> None:
    values = score("classification", BINARY_TRUE, BINARY_PRED)
    assert set(values) == LABEL_METRICS


def test_binary_probabilities_add_the_full_panel() -> None:
    values = score("classification", BINARY_TRUE, BINARY_PRED, y_proba=BINARY_PROBA)
    assert set(values) == {n for n, s in PANEL.items() if s.task == "classification"}
    # Label metrics are still computed, so history stays comparable across
    # iterations that did and didn't emit probabilities.
    labels_only = score("classification", BINARY_TRUE, BINARY_PRED)
    for name, value in labels_only.items():
        assert values[name] == value


def test_binary_accepts_a_two_column_probability_matrix() -> None:
    matrix = [[1 - p, p] for p in BINARY_PROBA]
    from_matrix = score("classification", BINARY_TRUE, BINARY_PRED, y_proba=matrix)
    from_column = score("classification", BINARY_TRUE, BINARY_PRED, y_proba=BINARY_PROBA)
    assert from_matrix == pytest.approx(from_column)


def test_multiclass_panel_omits_brier() -> None:
    values = score("classification", MULTI_TRUE, MULTI_PRED, y_proba=MULTI_PROBA)
    assert "roc_auc" in values
    assert "log_loss" in values
    # Multiclass Brier landed after the scikit-learn>=1.5 floor this package ships.
    assert "brier" not in values


def test_confidently_wrong_probabilities_stay_finite() -> None:
    """`Metrics` rejects non-finite values, so an unclipped inf here would sink
    an otherwise-valid experiment. sklearn clips log-loss; assert it stays true."""
    values = score("classification", [0, 1], [0, 1], y_proba=[1.0, 0.0])
    assert math.isfinite(values["log_loss"])
    assert values["log_loss"] > 0


def test_regression_ignores_probabilities() -> None:
    y_true = [1.0, 2.0, 3.0, 4.0]
    y_pred = [1.1, 1.9, 3.2, 3.8]
    assert score("regression", y_true, y_pred, y_proba=[0.5] * 4) == score(
        "regression", y_true, y_pred
    )


def test_regression_panel_is_the_four_known_metrics() -> None:
    values = score("regression", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert set(values) == {n for n, s in PANEL.items() if s.task == "regression"}
    assert values["rmse"] == pytest.approx(math.sqrt(values["mse"]))


@pytest.mark.parametrize(
    "proba",
    [
        [[0.1, 0.2, 0.7]] * 6,  # three columns for a binary target
        np.zeros((6, 3, 2)).tolist(),  # 3-D
    ],
)
def test_malformed_binary_probabilities_raise(proba: object) -> None:
    with pytest.raises(ValueError, match="probabilities"):
        score("classification", BINARY_TRUE, BINARY_PRED, y_proba=proba)


def test_multiclass_probabilities_need_one_column_per_class() -> None:
    with pytest.raises(ValueError, match="one column per class"):
        score("classification", MULTI_TRUE, MULTI_PRED, y_proba=[[0.5, 0.5]] * 6)
    with pytest.raises(ValueError, match="one column per class"):
        score("classification", MULTI_TRUE, MULTI_PRED, y_proba=[0.5] * 6)


def test_binary_string_labels_score_without_probabilities() -> None:
    """Regression: the label panel used to inherit sklearn's pos_label=1 default,
    so any binary string target (the common Yes/No churn encoding) raised."""
    values = score("classification", ["no", "yes", "no", "yes"], ["no", "yes", "no", "no"])
    assert set(values) == LABEL_METRICS
    assert values["recall"] == pytest.approx(0.5)


def test_string_labels_score_against_the_greater_class_as_positive() -> None:
    y_true = ["no", "yes", "no", "yes"]
    y_pred = ["no", "yes", "no", "no"]
    values = score("classification", y_true, y_pred, y_proba=[0.1, 0.9, 0.2, 0.4])
    assert values["roc_auc"] == pytest.approx(1.0)
    assert math.isfinite(values["brier"])


def test_unknown_metric_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match="roc_auc"):
        task_for_metric("nonsense")
    with pytest.raises(ValueError, match="roc_auc"):
        direction("nonsense")


# ─── The registry is the single source of truth ──────────────────────────────


def test_every_exported_set_is_derived_from_the_registry() -> None:
    """The bug this guards: the panel, the direction table and the CLI's metric
    names used to be independent lists, and they drifted."""
    assert set(REGISTRY) == CLASSIFICATION_METRICS | REGRESSION_METRICS
    assert not CLASSIFICATION_METRICS & REGRESSION_METRICS
    for name, spec in REGISTRY.items():
        assert task_for_metric(name) == spec.task
        assert direction(name) == spec.direction
        assert requires_proba(name) is spec.needs_proba


def test_every_panel_metric_is_scorable() -> None:
    """A panel row without a working compute would otherwise only surface live."""
    binary = score("classification", BINARY_TRUE, BINARY_PRED, y_proba=BINARY_PROBA)
    regression = score("regression", [1.0, 2.0, 3.0], [1.1, 1.9, 3.2])
    assert set(binary) | set(regression) == set(PANEL)


def test_every_exported_set_is_derived_from_the_right_table() -> None:
    """Vocabulary sets answer "may this be selected"; LABEL_METRICS answers "what
    does the panel always contain". Conflating them silently changes what a run
    computes, so pin which table each reads."""
    assert set(REGISTRY) == CLASSIFICATION_METRICS | REGRESSION_METRICS
    assert set(PANEL) >= LABEL_METRICS
    assert len(REGISTRY) > len(PANEL)  # the vocabulary is genuinely wider


def test_pr_auc_is_registered_and_maximizes() -> None:
    assert requires_proba("average_precision")
    assert direction("average_precision") == "maximize"
    assert task_for_metric("average_precision") == "classification"


def test_pr_auc_scores_on_both_binary_and_multiclass() -> None:
    """PR-AUC is the metric that matters on an imbalanced target, so it has to
    survive the multiclass path too — where sklearn needs a binarized y_true."""
    binary = score("classification", BINARY_TRUE, BINARY_PRED, y_proba=BINARY_PROBA)
    multi = score("classification", MULTI_TRUE, MULTI_PRED, y_proba=MULTI_PROBA)
    assert 0.0 <= binary["average_precision"] <= 1.0
    assert 0.0 <= multi["average_precision"] <= 1.0


# ─── Configurable averaging ──────────────────────────────────────────────────


def test_average_defaults_preserve_pre_v04_behaviour() -> None:
    assert resolve_average(None, binary=True) == "binary"
    assert resolve_average(None, binary=False) == "macro"


@pytest.mark.parametrize("average", AVERAGES)
def test_every_advertised_average_resolves(average: str) -> None:
    assert resolve_average(average, binary=average == "binary") == average


def test_micro_averaging_changes_the_label_metrics() -> None:
    macro = score("classification", MULTI_TRUE, MULTI_PRED, average="macro")
    micro = score("classification", MULTI_TRUE, MULTI_PRED, average="micro")
    assert macro["f1"] != micro["f1"]


def test_binary_averaging_on_a_multiclass_target_is_refused() -> None:
    with pytest.raises(ValueError, match="two-class"):
        score("classification", MULTI_TRUE, MULTI_PRED, average="binary")


@pytest.mark.parametrize("average", AVERAGES)
def test_an_average_changes_no_score_of_a_number(average: str) -> None:
    truth, said = [1.0, 2.0, 4.0], [1.0, 2.5, 3.0]
    assert score("regression", truth, said, average=average) == score("regression", truth, said)


def test_unknown_average_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match="weighted"):
        score("classification", BINARY_TRUE, BINARY_PRED, average="nonsense")


def test_averaging_does_not_touch_the_probability_panel() -> None:
    macro = score("classification", MULTI_TRUE, MULTI_PRED, y_proba=MULTI_PROBA, average="macro")
    micro = score("classification", MULTI_TRUE, MULTI_PRED, y_proba=MULTI_PROBA, average="micro")
    for name in PROBA_METRICS & set(macro):
        assert macro[name] == micro[name]


# ─── the derived vocabulary ──────────────────────────────────────────────────


def test_the_vocabulary_is_derived_from_sklearn_not_hand_written() -> None:
    """CANARY. The derivation reads private scorer attributes (_sign, _score_func,
    _kwargs, _response_method). They have been stable for years, but if a sklearn
    upgrade moves them this must fail HERE, in CI, rather than silently shrinking
    a user's metric vocabulary back to the 12 curated ones."""
    from sklearn.metrics import get_scorer_names

    assert len(REGISTRY) > 40, "derivation produced almost nothing — sklearn API moved?"
    for name in ("matthews_corrcoef", "balanced_accuracy", "f1_weighted", "jaccard"):
        assert name in get_scorer_names()
        assert name in REGISTRY


def test_direction_for_derived_metrics_comes_from_sklearns_sign() -> None:
    """The point of deriving: an agent may propose any of these and still cannot
    invert the loop, because it never supplies the direction."""
    assert direction("matthews_corrcoef") == "maximize"
    assert direction("balanced_accuracy") == "maximize"
    # Registered without sklearn's "neg_" prefix: we report the raw quantity and
    # say minimize, rather than printing a positive number under a negative name.
    assert direction("log_loss") == "minimize"
    assert direction("root_mean_squared_error") == "minimize"
    assert direction("mean_absolute_error") == "minimize"
    assert not [n for n in REGISTRY if n.startswith("neg_")]


def test_clustering_scorers_are_excluded_from_the_vocabulary() -> None:
    """sklearn also registers clustering scores. They compare two label
    assignments rather than a prediction against a target, so offering them would
    invite the agent to select something meaningless here."""
    for name in ("rand_score", "v_measure_score", "adjusted_mutual_info_score"):
        assert name not in REGISTRY


def test_a_selected_metric_outside_the_panel_is_computed_on_top() -> None:
    values = score(
        "classification", BINARY_TRUE, BINARY_PRED, include=("matthews_corrcoef",)
    )
    assert "matthews_corrcoef" in values
    assert set(values) >= LABEL_METRICS  # the panel is still there


def test_include_is_ignored_for_the_wrong_task_or_missing_probabilities() -> None:
    regression = score("regression", [1.0, 2.0], [1.1, 1.9], include=("matthews_corrcoef",))
    assert "matthews_corrcoef" not in regression
    no_proba = score("classification", BINARY_TRUE, BINARY_PRED, include=("log_loss",))
    assert "log_loss" not in no_proba


def test_derived_binary_metrics_honour_the_datasets_own_positive_label() -> None:
    """sklearn bakes pos_label=1 into its binary scorers — the exact default that
    made string targets unscorable. The derived compute re-points it."""
    values = score(
        "classification",
        ["no", "yes", "no", "yes"],
        ["no", "yes", "no", "no"],
        include=("jaccard",),
    )
    assert "jaccard" in values


def test_a_derived_probability_metric_scores_from_probabilities() -> None:
    values = score(
        "classification",
        BINARY_TRUE,
        BINARY_PRED,
        y_proba=BINARY_PROBA,
        include=("log_loss",),
    )
    assert values["log_loss"] > 0  # the raw loss, with direction saying minimize


# ─── threshold-free metrics (v0.4 certification finding) ─────────────────────


def test_threshold_free_is_exactly_the_probability_panel() -> None:
    """A metric scored from probabilities has no decision threshold by
    construction, so the predicate needs no new data — only a name."""
    from iterate.core.scoring import requires_proba, threshold_free

    for name in REGISTRY:
        assert threshold_free(name) is requires_proba(name)
    assert threshold_free("average_precision")
    assert threshold_free("roc_auc")
    assert not threshold_free("f1")
    assert not threshold_free("accuracy")


def test_guidance_is_given_only_where_it_changes_the_playbook() -> None:
    """Both v0.4 certification runs picked average_precision and then spent
    iteration 2 on class weighting — the right lever for f1, worth nothing on a
    ranking metric. An f1 run must not carry the note; every line competes for a
    weak model's attention."""
    from iterate.core.scoring import metric_guidance

    ranking = metric_guidance("average_precision")
    assert "RANKED PROBABILITIES" in ranking
    assert "threshold" in ranking.lower()
    # Threshold metrics get the importable-name hint but NOT the ranking advice,
    # which would be wrong for them and is another line competing for attention.
    assert "RANKED PROBABILITIES" not in metric_guidance("f1")
    assert "RANKED PROBABILITIES" not in metric_guidance("rmse")


def test_every_metric_names_an_importable_function() -> None:
    """The v0.4 runs burned 16 cells on `from sklearn.metrics import
    average_precision`, which does not exist — the metric NAME is a scorer name,
    the importable symbol is `average_precision_score`. Every name we hand an agent
    must resolve to something it can actually import."""
    import importlib

    from iterate.core.scoring import metric_module, sklearn_function

    # sklearn is where almost everything lives, but it is not the constraint — the
    # constraint is that the agent can import and compute whatever we name. The
    # correlations come from scipy and satisfy that just as well.
    missing = []
    for name in REGISTRY:
        func = sklearn_function(name)
        if not func:
            missing.append(name)
            continue
        module = importlib.import_module(metric_module(name))
        if not hasattr(module, func):
            missing.append(f"{name} ({metric_module(name)}.{func})")
    assert not missing, f"no importable function for: {sorted(missing)}"


def test_the_importable_name_reaches_the_guidance() -> None:
    from iterate.core.scoring import metric_guidance

    assert "average_precision_score" in metric_guidance("average_precision")
    assert "f1_score" in metric_guidance("f1")  # threshold metrics get it too


def test_the_import_the_guidance_names_works_for_every_metric() -> None:
    for name in REGISTRY:
        exec(metric_guidance(name).split("`")[1])


# ─── a score about one label ─────────────────────────────────────────────────


def _answered(labels: list[Any], n: int = 90) -> tuple[Any, Any, Any]:
    """(truth, answers, a probability for each label in sorted order). The labels are
    uneven and some answers wrong, so no two labels and no two averages share a number."""
    rng = np.random.default_rng(4)
    order = np.array(sorted(labels))
    share = np.arange(1, len(order) + 1)
    at = rng.choice(len(order), n, p=share / share.sum())
    proba = rng.dirichlet(np.ones(len(order)), n)
    proba[np.arange(n), at] += 0.4
    proba /= proba.sum(axis=1, keepdims=True)
    return order[at], order[proba.argmax(axis=1)], proba


def _cell(labels: list[Any], *, encoded: bool = False) -> dict[str, Any]:
    """The names the worked cell has: a fitted model and the validation rows. ``encoded``
    turns the labels into 0, 1, ... first, as a coder may."""
    from sklearn.linear_model import LogisticRegression

    at = np.repeat(np.arange(len(labels)), [40, 26, 18, 12][: len(labels)])
    x = np.random.default_rng(0).normal(scale=1.2, size=(len(at), 2)) + np.c_[at, at % 2]
    y = pd.Series(at if encoded else [labels[i] for i in at])
    half = np.arange(len(at)) % 2 == 0
    model = LogisticRegression().fit(x[half], y[half])
    return {"model": model, "Xb": x[~half], "yb": y[~half]}


def _printed(call: tuple[str, str], cell: dict[str, Any]) -> float:
    """What the worked cell prints, from its own import line and its own call."""
    names = dict(cell)
    exec(f"from sklearn.metrics import {call[0]}", names)
    return float(eval(call[1], names))


@pytest.mark.parametrize(
    ("metric", "labels", "average", "name"),
    [
        ("f1", ["not ironic", "ironic"], None, "f1 of not ironic"),
        ("precision", [1, 0], None, "precision of 1"),
        ("recall", [True, False], None, "recall of True"),
        ("jaccard", [1.0, 2.0], None, "jaccard of 2.0"),
        ("average_precision", ["b", "a"], None, "average_precision of b"),
        ("f1", ["b", "a"], "binary", "f1 of b"),
        ("f1", ["b", "a"], "macro", "f1_macro"),
        ("jaccard", ["b", "a"], "macro", "jaccard_macro"),
        ("average_precision", ["b", "a"], "macro", "average_precision of b"),
        ("f1", ["b", "a", "c"], None, "f1_macro"),
        ("recall", ["b", "a", "c"], "weighted", "recall_weighted"),
        ("jaccard", ["b", "a", "c"], None, "jaccard_macro"),
        ("average_precision", ["b", "a", "c"], None, "average_precision"),
        ("f1 of a", ["b", "a"], None, "f1 of a"),
        ("f1 of a", ["b", "a", "c"], None, "f1 of a"),
        ("accuracy", ["b", "a"], None, "accuracy"),
        ("roc_auc", ["b", "a"], None, "roc_auc"),
        ("log_loss", ["b", "a"], None, "log_loss"),
        ("brier", ["b", "a"], None, "brier"),
        ("f1_macro", ["b", "a"], None, "f1_macro"),
        ("rmse", [1.0, 2.0], None, "rmse"),
    ],
)
def test_a_score_about_one_label_says_which(
    metric: str, labels: list[Any], average: str | None, name: str
) -> None:
    assert full_name(metric, labels, average) == name


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize(
    "labels",
    [["ironic", "not ironic"], [0, 1], [1.0, 2.0], [False, True]],
    ids=["text", "whole", "decimal", "bool"],
)
def test_the_default_label_scores_what_0_7_scored(labels: list[Any], columns: int) -> None:
    y, p, proba = _answered(labels)
    last, one = labels[-1], proba[:, 1]
    of_last = {
        "f1": skm.f1_score(y, p, pos_label=last),
        "precision": skm.precision_score(y, p, pos_label=last),
        "recall": skm.recall_score(y, p, pos_label=last),
        "jaccard": skm.jaccard_score(y, p, pos_label=last),
        "average_precision": skm.average_precision_score(y, one, pos_label=last),
    }
    others = {
        "accuracy": skm.accuracy_score(y, p),
        "roc_auc": skm.roc_auc_score(y, one),
        "log_loss": skm.log_loss(y, one),
        "brier": skm.brier_score_loss(y, one, pos_label=last),
    }
    given = one if columns == 1 else proba
    names = [full_name(metric, y) for metric in of_last]
    assert score("classification", y, p, y_proba=given, include=names) == pytest.approx(
        {f"{metric} of {last}": value for metric, value in of_last.items()} | others
    )
    bare = score("classification", y, p, y_proba=given, include=("jaccard",))
    assert bare == pytest.approx(of_last | others)


@pytest.mark.parametrize(
    ("labels", "unusable"),
    [
        (["ironic", "not ironic"], False),
        ([0, 1], False),
        ([False, True], False),
        (["a", "b", "c"], False),
        ([1, 2, 3, 4], False),
        (["ironic", "not ironic"], True),
        (["a", "b", "c"], True),
    ],
    ids=["text", "numbers", "bool", "three", "four", "prompt", "prompt-three"],
)
def test_a_picked_label_scores_what_sklearn_scores_for_it(
    labels: list[Any], unusable: bool
) -> None:
    y, p, proba = _answered(labels)
    if unusable:
        # What a prompt's answer is when the model said no label.
        p = p.astype(object)
        p[::9] = "<unparseable>"
    for i, label in enumerate(labels):
        mine, said = y == label, p == label
        expected = {
            "f1": skm.f1_score(mine, said),
            "precision": skm.precision_score(mine, said),
            "recall": skm.recall_score(mine, said),
            "jaccard": skm.jaccard_score(mine, said),
            "average_precision": skm.average_precision_score(mine, proba[:, i]),
        }
        got = score(
            "classification",
            y,
            p,
            y_proba=proba,
            include=[f"{metric} of {label}" for metric in ONE_LABEL],
            open_vocabulary=unusable,
        )
        about = {name: value for name, value in got.items() if split_name(name)[1] is not None}
        assert about == pytest.approx({f"{k} of {label}": v for k, v in expected.items()})
        assert got["accuracy"] == pytest.approx(skm.accuracy_score(y, p))


@pytest.mark.parametrize(
    "labels", [["c", "a", "b"], [0, 1], [True, False]], ids=["text", "numbers", "bool"]
)
@pytest.mark.parametrize("answers", ["as given", "one label never said", "some are no label"])
def test_each_labels_counts_and_scores_match_sklearn(labels: list[Any], answers: str) -> None:
    y, p, _ = _answered(labels)
    order = sorted(labels)
    said = p.tolist()
    if answers == "one label never said":
        said = [order[-1] if value == order[0] else value for value in said]
    elif answers == "some are no label":
        said = ["<unparseable>" if i % 7 == 0 else value for i, value in enumerate(said)]
    got = label_scores(y, said)
    assert list(got) == [str(label) for label in order]
    for label in order:
        mine, claimed = y == label, np.array([value == label for value in said])
        assert got[str(label)] == pytest.approx(
            {
                "records": int(mine.sum()),
                "said": int(claimed.sum()),
                "found": int((mine & claimed).sum()),
                "precision": skm.precision_score(mine, claimed, zero_division=0),
                "recall": skm.recall_score(mine, claimed),
                "f1": skm.f1_score(mine, claimed),
            }
        )


@pytest.mark.parametrize("answers", [["d", "b"], ["a", "d"], ["d", "d"]])
@pytest.mark.parametrize("name", ["f1", "precision", "recall", "jaccard"])
def test_an_average_is_over_the_labels_the_holdout_has(name: str, answers: list[str]) -> None:
    """A label only the training rows hold is a wrong answer, and not a fourth label at 0."""
    y = ["a", "b", "c"] * 20
    p = [*answers, *y[2:]]
    one = {
        "f1": skm.f1_score,
        "precision": skm.precision_score,
        "recall": skm.recall_score,
        "jaccard": skm.jaccard_score,
    }[name]
    each = [one([v == label for v in y], [v == label for v in p]) for label in "abc"]

    got = score("classification", y, p, include=(f"{name}_macro", f"{name}_weighted"))

    assert got[f"{name}_macro"] == pytest.approx(sum(each) / 3)
    assert got[f"{name}_weighted"] == pytest.approx(sum(each) / 3)


def test_a_micro_average_counts_every_wrong_answer() -> None:
    """One with a label that only the training rows hold is as wrong as any other. A prompt's
    unusable reply is no answer, and its micro average has always left it out."""
    y = ["a", "b", "c"] * 20
    p = ["d", "d", "a", "b", *y[4:]]
    whole = {"f1": 56 / 60, "precision": 56 / 60, "recall": 56 / 60, "jaccard": 56 / 64}
    prompt = {"f1": 112 / 118, "precision": 56 / 58, "recall": 56 / 60, "jaccard": 56 / 62}
    for right, is_prompt in ((whole, False), (prompt, True)):
        got = score(
            "classification",
            y,
            p,
            average="micro",
            include=[f"{name}_micro" for name in right],
            open_vocabulary=is_prompt,
        )
        assert {name: got[f"{name}_micro"] for name in right} == pytest.approx(right)
        assert got["f1"] == pytest.approx(right["f1"])
        assert (got["precision"], got["recall"]) == pytest.approx(
            (right["precision"], right["recall"])
        )
        alone = score("classification", y, p, include=["f1_micro"], open_vocabulary=is_prompt)
        assert alone["f1_micro"] == pytest.approx(right["f1"])


@pytest.mark.parametrize(
    ("rows", "answers"),
    [
        (["clean"] * 5, ["clean", "clean", "toxic", "clean", "clean"]),
        (["clean"] * 5, ["clean"] * 5),
        (["clean", "mild"] * 2, ["clean", "mild", "toxic", "clean"]),
    ],
    ids=["one label left", "nor any answer", "two of three left"],
)
def test_a_slice_without_the_label_scores_zero(rows: list[str], answers: list[str]) -> None:
    from iterate.core.prompt_runtime import scorer_for

    names = [f"{metric} of toxic" for metric in ("f1", "precision", "recall", "jaccard")]
    got = score("classification", rows, answers, include=names, open_vocabulary=True)
    assert {name: got[name] for name in names} == dict.fromkeys(names, 0.0)
    assert set(got) == {"accuracy", *names}
    # What a prompt session ranks its prompts by, on the same rows.
    assert [scorer_for(name, "classification")(rows, answers) for name in names] == [0.0] * 4


@pytest.mark.parametrize("labels", [["a", "b"], [0, 1, 2]], ids=["two", "three"])
def test_average_precision_of_the_first_label_reads_its_own_column(labels: list[Any]) -> None:
    y, p, proba = _answered(labels)
    name = f"average_precision of {labels[0]}"
    by_column = [skm.average_precision_score(y == labels[0], column) for column in proba.T]
    got = score("classification", y, p, y_proba=proba, include=(name,))[name]
    assert got == pytest.approx(by_column[0])
    assert got > max(by_column[1:])


@pytest.mark.parametrize(
    ("labels", "columns"), [(["a", "b"], 3), (["a", "b", "c"], 2), (["a", "b", "c"], 4)]
)
def test_a_wrong_number_of_columns_raises_where_a_label_is_picked(
    labels: list[str], columns: int
) -> None:
    y, p, _ = _answered(labels)
    proba = np.random.default_rng(0).dirichlet(np.ones(columns), len(y))
    with pytest.raises(ValueError, match="probabilities need"):
        score("classification", y, p, y_proba=proba, include=("average_precision of b",))
    # The score alone too, not only the panel around it.
    inputs = Inputs(y, p, proba, classes=np.array(labels), average="macro", label="b")
    with pytest.raises(ValueError, match="one column per class"):
        REGISTRY["average_precision"].compute(inputs)


def test_one_probability_column_is_read_as_the_coder_was_told() -> None:
    """One column is the last label's. Only a score that reads probabilities itself, and
    is about the first label, has the coder write the first label's."""
    y, p, proba = _answered([0, 1])
    of_0, of_1 = proba[:, 0], proba[:, 1]
    whole_run = {
        "roc_auc": skm.roc_auc_score(y, of_1),
        "log_loss": skm.log_loss(y, of_1),
        "brier": skm.brier_score_loss(y, of_1),
    }
    for metric, column in (
        ("f1 of 0", of_1),
        ("f1 of 1", of_1),
        ("average_precision of 0", of_0),
        ("average_precision of 1", of_1),
    ):
        got = score("classification", y, p, y_proba=column, include=(metric,))
        assert {name: got[name] for name in whole_run} == pytest.approx(whole_run), metric
        label = int(metric[-1])
        assert got[f"average_precision of {label}"] == pytest.approx(
            skm.average_precision_score(y == label, proba[:, label])
        ), metric


@pytest.mark.parametrize(
    "labels",
    [
        ["not ironic", "ironic"],
        [1, 0],
        [True, False],
        ["c", "a", "b"],
        [3, 1, 2],
        ["sold", "out of stock", "in stock", "gone"],
        [2, 0, 3, 1],
    ],
    ids=["two", "two-numbers", "two-bool", "three", "three-numbers", "four", "four-numbers"],
)
@pytest.mark.filterwarnings("ignore:'k' ")
def test_the_worked_call_gives_the_harness_number(labels: list[Any]) -> None:
    """Every class score a run can ask for, and every label for the scores that take one."""
    cell = _cell(labels)
    model, xb, yb = cell["model"], cell["Xb"], cell["yb"]
    # A _samples score reads rows that hold several labels each, and brier two labels only.
    asked = {name for name in CLASSIFICATION_METRICS if not name.endswith("_samples")}
    if len(labels) > 2:
        asked.discard("brier")
    names = {full_name(name, yb) for name in asked}
    names |= {f"{name} of {label}" for name in ONE_LABEL for label in labels}
    for name in sorted(names):
        harness = score(
            "classification",
            yb,
            model.predict(xb),
            y_proba=model.predict_proba(xb),
            include=(name,),
        )
        call = own_call(name, labels)
        assert _printed(call, cell) == pytest.approx(harness[name]), (name, call)


@pytest.mark.parametrize("metric", sorted(REGRESSION_METRICS))
def test_the_worked_call_on_a_number_gives_the_harness_number(metric: str) -> None:
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    truth = pd.Series(rng.uniform(100, 900, 60))
    said = truth.to_numpy() * rng.uniform(0.8, 1.2, 60)
    func, call = own_call(metric, truth.tolist())
    names = {"model": SimpleNamespace(predict=lambda rows: said), "Xb": None, "yb": truth}
    exec(f"from {metric_module(metric)} import {func}", names)

    harness = score("regression", truth, said, include=(metric,))[metric]
    assert float(eval(call, names)) == pytest.approx(harness)


@pytest.mark.parametrize("metric", ONE_LABEL)
def test_the_worked_call_raises_on_labels_turned_into_numbers(metric: str) -> None:
    labels = ["ironic", "not ironic"]
    cell = _cell(labels, encoded=True)
    for label in labels:
        call = own_call(f"{metric} of {label}", labels)
        with pytest.raises(ValueError, match=r"not a valid label|not in list"):
            _printed(call, cell)


@pytest.mark.parametrize(
    "include", [("recall of 1", "recall of 0"), ("recall of 0", "recall of 1")]
)
def test_two_labels_in_one_call_each_get_their_own_number(include: tuple[str, str]) -> None:
    y = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    p = [1, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    got = score("classification", y, p, include=include)
    assert got["recall of 1"] == pytest.approx(2 / 3)
    assert got["recall of 0"] == pytest.approx(6 / 7)


def test_a_label_with_of_in_it_reads_back() -> None:
    y = ["out of stock"] * 3 + ["in stock"] * 2
    p = ["out of stock", "out of stock", "in stock", "in stock", "out of stock"]
    name = full_name("recall", y)
    assert name == "recall of out of stock"
    assert split_name(name) == ("recall", "out of stock")
    assert score("classification", y, p, include=(name,))[name] == pytest.approx(2 / 3)
    assert "pos_label='out of stock'" in own_call(name, ["out of stock", "in stock"])[1]
    assert "'out of stock'" in metric_guidance(name)


@pytest.mark.parametrize(
    ("metric", "function"),
    [
        ("f1", "f1_score"),
        ("precision", "precision_score"),
        ("recall", "recall_score"),
        ("jaccard", "jaccard_score"),
        ("average_precision", "average_precision_score"),
    ],
)
def test_every_lookup_takes_a_full_name(metric: str, function: str) -> None:
    from iterate.core.settings_search import spread
    from iterate.deliver.int8 import judged_as_itself

    name = f"{metric} of out of stock"
    from_proba = metric == "average_precision"
    assert task_for_metric(name) == "classification"
    assert direction(name) == "maximize"
    assert requires_proba(name) is from_proba
    assert threshold_free(name) is from_proba
    assert ("RANKED PROBABILITIES" in metric_guidance(name)) is from_proba
    assert sklearn_function(name) == function
    assert metric_module(name) == "sklearn.metrics"
    # Two outside the scorer: the int8 step's own, and the spread that is recorded in f1.
    assert judged_as_itself(name)
    assert (spread("ollama", name) is not None) is (metric == "f1")


def test_a_label_on_a_score_that_takes_none_is_no_score() -> None:
    assert split_name("accuracy of 1") == ("accuracy of 1", None)
    with pytest.raises(ValueError, match="unknown metric 'accuracy of 1'"):
        task_for_metric("accuracy of 1")


@pytest.mark.parametrize(
    ("metric", "labels", "average", "names"),
    [
        (
            "accuracy",
            ["a", "b"],
            None,
            "f1 of b, precision of b, recall of b, average_precision of b",
        ),
        (
            "accuracy",
            ["a", "b", "c"],
            None,
            "f1_macro, precision_macro, recall_macro, average_precision",
        ),
        (
            "average_precision",
            ["a", "b", "c"],
            None,
            "f1_macro, precision_macro, recall_macro, average_precision",
        ),
        (
            "average_precision",
            ["a", "b", "c"],
            "micro",
            "f1_micro, precision_micro, recall_micro, average_precision",
        ),
        (
            "f1_macro",
            ["a", "b"],
            "macro",
            "f1_macro, precision_macro, recall_macro, average_precision of b",
        ),
        ("f1", ["a", "b"], None, "f1, precision, recall, average_precision"),
        ("f1", ["a", "b", "c"], None, "f1, precision, recall, average_precision"),
        ("average_precision", ["a", "b"], None, "f1, precision, recall, average_precision"),
    ],
)
def test_stored_scores_have_full_names_and_a_bare_call_gets_bare_ones(
    metric: str, labels: list[str], average: str | None, names: str
) -> None:
    y, p, proba = _answered(labels)
    values = score("classification", y, p, y_proba=proba, average=average, include=(metric,))
    how = average or ("binary" if len(labels) == 2 else "macro")
    pos = {"pos_label": labels[-1]} if how == "binary" else {}
    expected = [
        skm.f1_score(y, p, average=how, **pos),
        skm.precision_score(y, p, average=how, **pos),
        skm.recall_score(y, p, average=how, **pos),
        values["average_precision"],
    ]
    others = {
        name: values[name]
        for name in ("accuracy", "roc_auc", "log_loss", "brier")
        if name in values
    }
    assert named(values, metric, y, average) == pytest.approx(
        dict(zip(names.split(", "), expected, strict=True)) | others
    )


@pytest.mark.parametrize("label", ["a", "b"])
def test_a_typed_average_stands_beside_average_precision_of_one_label(label: str) -> None:
    """average_precision takes no average, so it names the label and the others keep theirs."""
    y, p, proba = _answered(["a", "b"])
    metric = f"average_precision of {label}"
    values = score("classification", y, p, y_proba=proba, average="macro", include=(metric,))
    stored = named(values, metric, y, "macro")
    by_hand = skm.average_precision_score(y == label, proba[:, "ab".index(label)])
    assert stored[metric] == pytest.approx(by_hand)
    assert [name for name in stored if name.startswith("average_precision")] == [metric]
    for name, function in (
        ("f1", skm.f1_score),
        ("precision", skm.precision_score),
        ("recall", skm.recall_score),
    ):
        assert stored[f"{name}_macro"] == pytest.approx(function(y, p, average="macro"))
        assert f"{name} of {label}" not in stored


@pytest.mark.parametrize(
    ("average", "metric", "labels", "used"),
    [
        (None, "f1_macro", ["a", "b", "c"], "macro"),
        (None, "accuracy", ["a", "b", "c"], "macro"),
        (None, "f1 of b", ["a", "b"], None),
        (None, "f1", ["a", "b"], None),
        # One label's score is no average, whatever the records left hold.
        (None, "f1 of b", ["a", "b", "c"], None),
        ("weighted", "f1_weighted", ["a", "b", "c"], "weighted"),
    ],
)
def test_a_prompt_pass_is_averaged_by_the_labels_the_holdout_has(
    average: str | None, metric: str, labels: list[str], used: str | None
) -> None:
    assert pass_average(average, metric, pd.Series(labels * 2)) == used


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("metric", ["pearson", "spearman", "kendall"])
def test_one_answer_for_every_row_has_no_correlation_and_no_warning(metric: str) -> None:
    """The spread of a repeated number is often about 1e-15 and not 0."""
    truth = np.linspace(0.0, 9.0, 36)
    for constant in np.random.default_rng(0).normal(300, 90, 60):
        for y, p in ((truth, [constant] * 36), ([constant] * 36, truth)):
            assert score("regression", y, p, include=(metric,))[metric] == 0.0


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("average", ["macro", "weighted", "micro"])
def test_a_label_never_answered_scores_zero_without_a_warning(average: str) -> None:
    truth, said = ["a", "b", "c"] * 4, ["a", "b", "a"] * 4
    names = [name for name in REGISTRY if name.endswith(f"_{average}")]
    assert f"precision_{average}" in names
    got = score("classification", truth, said, include=names)
    scorer = skm.precision_score(truth, said, average=average, zero_division=0)
    assert got[f"precision_{average}"] == pytest.approx(scorer)


def test_a_number_keeps_its_spaces_from_a_name_with_a_label() -> None:
    assert equals("rmse", 310.68812) == "rmse=310.6881"
    assert equals("f1 of 1", 0.61692) == "f1 of 1 = 0.6169"
    assert equals("accuracy", 0.9848, " ") == "accuracy 0.9848"
    assert equals("f1 of 1", 0.61692, " ") == "f1 of 1 = 0.6169"
