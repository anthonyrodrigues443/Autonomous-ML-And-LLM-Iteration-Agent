"""Tests for the tabular ModelTarget — baseline + run, leakage-safe, metric panel."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from iterate.adapters.data.tabular import load_csv, load_split
from iterate.core import codegen
from iterate.core import setup as run_setup
from iterate.core.scoring import PROBA_METRICS, full_name, split_name
from iterate.schemas.experiment import Candidate, ExperimentResult
from iterate.targets.base import BenchmarkTarget
from iterate.targets.model import ModelTarget

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset


def _classification_csv(tmp_path: Path) -> Path:
    # Learnable signal (target depends on `num`) + a categorical column to exercise preprocessing.
    n = 120
    frame = pd.DataFrame(
        {
            "num": [i % 10 for i in range(n)],
            "cat": (["a", "b", "c"] * (n // 3 + 1))[:n],
            "churn": [1 if (i % 10) >= 6 else 0 for i in range(n)],
        }
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "clf.csv"
    frame.to_csv(path, index=False)
    return path


def _regression_csv(tmp_path: Path) -> Path:
    n = 120
    frame = pd.DataFrame({"x": range(n), "price": [i * 2.0 + 3 for i in range(n)]})
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "reg.csv"
    frame.to_csv(path, index=False)
    return path


def test_model_target_satisfies_the_protocol(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    assert isinstance(ModelTarget(ds, metric="f1"), BenchmarkTarget)


def test_baseline_returns_a_metrics_panel(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    result = ModelTarget(ds, metric="f1").baseline()
    assert isinstance(result, ExperimentResult)
    assert result.metrics is not None
    assert result.metrics.primary == "f1"
    assert result.metrics.direction == "maximize"
    # Label metrics are always present; the probability panel rides along as a bonus
    # because the default classifier has predict_proba and the fitted pipeline is
    # already in hand, so it costs nothing to report.
    assert {"accuracy", "f1", "precision", "recall"} <= set(result.metrics.values)
    assert {"roc_auc", "average_precision", "log_loss", "brier"} <= set(result.metrics.values)
    assert result.metrics.n_samples == ds.n_test


def test_baseline_handles_categorical_features(tmp_path: Path) -> None:
    # The string 'cat' column must be preprocessed (not crash).
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    result = ModelTarget(ds, metric="accuracy").baseline()
    assert result.metrics is not None
    assert 0.0 <= result.metrics.primary_value <= 1.0


def test_run_applies_candidate_params(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    candidate = Candidate(
        description="shallower trees",
        changes={"params": {"max_depth": 2}},
        rationale="reduce overfitting",
    )
    result = ModelTarget(ds, metric="f1").run(candidate)
    assert isinstance(result, ExperimentResult)
    assert result.metrics is not None
    assert result.experiment_id == candidate.id


def test_run_switches_model_family(tmp_path: Path) -> None:
    # A candidate can name a different estimator entirely, not just tune params.
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    candidate = Candidate(
        description="try a random forest",
        changes={
            "model": "sklearn.ensemble.RandomForestClassifier",
            "params": {"n_estimators": 25},
        },
        rationale="ensemble of shallow trees may generalise better",
    )
    result = ModelTarget(ds, metric="f1").run(candidate)
    assert result.metrics is not None
    assert 0.0 <= result.metrics.primary_value <= 1.0


def test_regression_metric_direction_and_panel(tmp_path: Path) -> None:
    ds = load_csv(_regression_csv(tmp_path), target="price")
    result = ModelTarget(ds, metric="rmse").baseline()
    assert result.metrics is not None
    assert result.metrics.direction == "minimize"
    assert set(result.metrics.values) == {"rmse", "mae", "mse", "r2"}


def test_unknown_metric_raises(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    with pytest.raises(ValueError, match="unknown metric"):
        ModelTarget(ds, metric="bleu")


def test_a_table_of_texts_that_stand_on_one_row_each_stays_narrow(tmp_path: Path) -> None:
    """No tree can split on them, so the baseline says one label, and at once."""
    csv = tmp_path / "texts.csv"
    said = [f"text {n} and {n * 7}" for n in range(500)]
    y = ["yes", "no", "no"] * 166 + ["no"] * 2
    pd.DataFrame({"empty": None, "text": said, "y": y}).to_csv(csv, index=False)
    target = ModelTarget(load_csv(csv, target="y"), metric="accuracy")

    fitted = target._build_and_fit({})

    rows = target._dataset.train_features.head(3)
    assert fitted.named_steps["preprocess"].transform(rows).shape == (3, 1)
    result = target.baseline()
    assert result.metrics is not None
    assert result.metrics.primary_value == pytest.approx(0.67, abs=0.02)


def test_early_stopping_param_triggers_internal_eval_set(tmp_path: Path) -> None:
    """When a candidate asks for early stopping, we carve a 90/10 eval slice off
    the training set so XGBoost/LightGBM can monitor it. The sealed holdout is
    not touched. This used to fail-fast — now it just works."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    candidate = Candidate(
        description="XGBoost with early stopping",
        changes={
            "model": "xgboost.XGBClassifier",
            "params": {"n_estimators": 50, "early_stopping_rounds": 5},
        },
        rationale="bound training when validation stops improving",
    )
    result = ModelTarget(ds, metric="f1").run(candidate)
    assert result.metrics is not None
    assert 0.0 <= result.metrics.primary_value <= 1.0
    # Holdout size unchanged — internal eval slice came out of train, not test.
    assert result.metrics.n_samples == ds.n_test


def test_lightgbm_with_bare_early_stopping_alias_works(tmp_path: Path) -> None:
    """LightGBM also accepts ``early_stopping=<int>`` (alias for
    ``early_stopping_round``). Detection must catch it AND we must supply
    ``eval_metric`` since LightGBM raises without one."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    candidate = Candidate(
        description="LightGBM with bare early_stopping",
        changes={
            "model": "lightgbm.LGBMClassifier",
            "params": {"n_estimators": 50, "early_stopping": 5, "verbose": -1},
        },
        rationale="bound training; LightGBM accepts bare early_stopping as an int",
    )
    result = ModelTarget(ds, metric="f1").run(candidate)
    assert result.metrics is not None
    assert 0.0 <= result.metrics.primary_value <= 1.0


def test_lightgbm_training_noise_is_silenced(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """LightGBM's native [LightGBM] [Info] chatter must not leak to the terminal —
    it's suppressed at the fd level + via register_logger so demo output stays clean."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    candidate = Candidate(
        description="lgbm",
        changes={"model": "lightgbm.LGBMClassifier", "params": {"n_estimators": 30}},
        rationale="x",
    )
    ModelTarget(ds, metric="f1").run(candidate)
    captured = capfd.readouterr()
    assert "[LightGBM]" not in captured.out
    assert "[LightGBM]" not in captured.err


def test_save_model_writes_a_loadable_pipeline(tmp_path: Path) -> None:
    """The winning model must be persisted as a usable artifact — load it and predict."""
    import joblib

    ds = load_csv(_classification_csv(tmp_path), target="churn")
    target = ModelTarget(ds, metric="f1")
    out = tmp_path / "models" / "best_model.joblib"

    returned = target.save_model(
        {"model": "xgboost.XGBClassifier", "params": {"n_estimators": 10}}, out
    )

    assert returned == out
    assert out.exists()
    pipeline = joblib.load(out)
    preds = pipeline.predict(ds.test_features)
    assert len(preds) == ds.n_test


def test_early_stopping_true_for_histgb_does_not_trigger_eval_set(tmp_path: Path) -> None:
    """sklearn HistGB's ``early_stopping=True`` is internal CV, not eval_set
    territory. Detection must NOT trigger (otherwise we'd pass an unsupported
    fit kwarg to HistGB)."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    candidate = Candidate(
        description="HistGB with internal early stopping",
        changes={"params": {"max_iter": 30, "early_stopping": True}},
        rationale="HistGB does its own validation split internally",
    )
    result = ModelTarget(ds, metric="f1").run(candidate)
    assert result.metrics is not None
    assert 0.0 <= result.metrics.primary_value <= 1.0


def test_a_boolean_column_does_not_abort_the_baseline(tmp_path: Path) -> None:
    """Found on a real 9000-row dataset: SimpleImputer rejects bool dtype, and a
    frame mixing bool with string columns makes it take the numeric path and die on
    the first string. The baseline failed, so the whole run aborted before
    iteration 1. Any yes/no column stored as a real boolean hit this."""
    frame = pd.DataFrame(
        {
            "age": [40 + i % 20 for i in range(60)],
            "sex": ["Male", "Female"] * 30,
            "family_history": [True, False] * 30,
            "wearable_owner": [False, True] * 30,
            "churn": [0, 1] * 30,
        }
    )
    path = tmp_path / "bools.csv"
    frame.to_csv(path, index=False)
    ds = load_csv(path, target="churn")
    assert any(ds.train_features[c].dtype == bool for c in ds.features)

    result = ModelTarget(ds, metric="f1").baseline()
    assert result.succeeded, result.error
    assert result.metrics is not None


# ─── the code-gen path (SupportsCodeGen) ──────────────────────────────────────
# Nothing exercised these two methods, which is how a probability-primary metric
# came to be unscoreable on the sandbox path for two releases: the script wrote
# `probabilities.csv` correctly, `build_code_job` never asked for it back, and
# every average_precision / roc_auc / log_loss candidate under `--sandbox e2b`
# scored as a hard failure.

_PROBA_CODE = """
def train_and_predict(X_train, y_train, X_holdout):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import OrdinalEncoder
    cat = X_train.select_dtypes(exclude="number").columns.tolist()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    tr, ho = X_train.copy(), X_holdout.copy()
    if cat:
        tr[cat] = enc.fit_transform(tr[cat])
        ho[cat] = enc.transform(ho[cat])
    model = HistGradientBoostingClassifier(random_state=0).fit(tr, y_train)
    return model.predict(ho), model.predict_proba(ho)
"""

_LABELS_ONLY_CODE = """
def train_and_predict(X_train, y_train, X_holdout):
    return [0] * len(X_holdout)
"""


def _run_code(target: ModelTarget, code: str) -> ExperimentResult:
    from iterate.adapters.compute.runner import LocalCodeRunner

    job = target.build_code_job(Candidate(description="c", changes={"code": code}, rationale="r"))
    run = LocalCodeRunner().run(
        job.script, inputs=job.inputs, outputs=job.outputs, timeout=300
    )
    assert run.succeeded, run.stderr
    return target.score_code_job(run, "exp")


def test_a_probability_metric_is_scoreable_on_the_code_path(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    target = ModelTarget(ds, metric="average_precision", name="clf")

    result = _run_code(target, _PROBA_CODE)

    assert result.error is None, result.error
    assert result.metrics is not None
    assert 0.0 <= result.metrics.primary_value <= 1.0


def test_labels_only_code_still_scores_a_label_metric(tmp_path: Path) -> None:
    """Probabilities are asked for unconditionally, so the file being absent must
    stay ordinary rather than becoming a missing-output failure."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    target = ModelTarget(ds, metric="accuracy", name="clf")

    result = _run_code(target, _LABELS_ONLY_CODE)

    assert result.error is None, result.error
    assert result.metrics is not None


# ─── a split the user made, and the labels on its two sides ─────────────────


def _split(tmp_path: Path, train: list[str], holdout: list[str]) -> TabularDataset:
    """Two files that hold their labels in turn. `num` tells the label, but for every
    seventh row, which has the next one's."""
    paths = []
    for name, labels in (("train.csv", train), ("holdout.csv", holdout)):
        lines = ["row,num,y"]
        for i in range(60):
            place = i % len(labels)
            lines.append(f"{i},{(place + (i % 7 == 0)) % len(labels)},{labels[place]}")
        paths.append(tmp_path / name)
        paths[-1].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_split(*paths, target="y")


def _baseline_as_the_run_starts_it(ds: TabularDataset, metric: str | None) -> ExperimentResult:
    """The label checks, the score's full name and the baseline, in the run's own order."""
    if metric is not None:
        metric = run_setup.with_label(metric, ds)
    run_setup.check_label(metric, ds, table=True)
    metric = run_setup.resolve(ds, explicit=metric).metric
    return ModelTarget(ds, metric=full_name(metric, ds.test_target)).baseline()


@pytest.mark.parametrize("metric", ["f1", "recall", "average_precision", "f1 of {first}", None])
@pytest.mark.parametrize(
    ("train", "holdout"),
    [
        (["0", "1"], ["0.0", "1.0"]),
        (["0.0", "1.0"], ["0", "1"]),
        (["0", "1"], ["False", "True"]),
        (["False", "True"], ["0", "1"]),
    ],
    ids=lambda labels: "/".join(labels),
)
def test_labels_written_in_two_types_still_run(
    tmp_path: Path, train: list[str], holdout: list[str], metric: str | None
) -> None:
    """The run scores what it scores where both files write a label the same way."""
    typed = None if metric is None else metric.format(first=train[0])
    two_ways = _baseline_as_the_run_starts_it(_split(tmp_path, train, holdout), typed)
    one_way = _baseline_as_the_run_starts_it(_split(tmp_path, train, train), typed)
    assert two_ways.metrics is not None
    assert one_way.metrics is not None
    assert two_ways.metrics.values == one_way.metrics.values
    assert two_ways.artifacts == one_way.artifacts

    ds = _split(tmp_path, train, holdout)
    truth = [row % 2 for row in ds.test_features["row"]]
    said = [int(answer) for answer in json.loads(two_ways.artifacts[codegen.ANSWERS_JSON])]
    label = train[0] if metric == "f1 of {first}" else train[1]
    assert two_ways.metrics.values[f"f1 of {label}"] == pytest.approx(
        f1_score(truth, said, pos_label=train.index(label))
    )


@pytest.mark.parametrize(
    ("train", "holdout", "metric"),
    [
        pytest.param(["a", "b", "c"], ["a", "b", "c", "d"], None, id="one more"),
        pytest.param(["a", "b"], ["a", "b", "c"], "accuracy", id="one more than two"),
        pytest.param(["a", "b", "c", "d"], ["a", "b", "c"], None, id="one fewer"),
        pytest.param(["a", "b", "c"], ["a", "b"], "f1 of b", id="two of three, one picked"),
        pytest.param(["0", "1"], ["0", "1", "unknown"], None, id="a word in the holdout"),
        pytest.param(["0", "1", "x"], ["0", "1"], "f1 of 1", id="a word in the training rows"),
        pytest.param(["a", "b", "c"], ["a", "b", "d"], None, id="another in its place"),
        pytest.param(["no", "yes"], ["No", "yes"], "accuracy", id="another of two in its place"),
    ],
)
def test_a_holdout_with_other_labels_than_the_training_rows_still_runs(
    tmp_path: Path, train: list[str], holdout: list[str], metric: str | None
) -> None:
    """The baseline and a coded try are scored without the probabilities, which have no
    column for the odd label."""
    ds = _split(tmp_path, train, holdout)
    result = _baseline_as_the_run_starts_it(ds, metric)
    assert result.metrics is not None
    truth = [holdout[row % len(holdout)] for row in ds.test_features["row"]]
    said = json.loads(result.artifacts[codegen.ANSWERS_JSON])
    expected = {"accuracy": accuracy_score(truth, said)}
    for score in (f1_score, precision_score, recall_score):
        name = score.__name__.removesuffix("_score")
        if len(holdout) == 2:
            one = holdout[1]
            expected[f"{name} of {one}"] = score(
                [t == one for t in truth], [a == one for a in said]
            )
        else:
            expected[f"{name}_macro"] = score(
                truth, said, labels=holdout, average="macro", zero_division=0
            )
    assert result.metrics.values == pytest.approx(expected)

    main = result.metrics.primary
    model = joblib.load(ModelTarget(ds, metric=main).save_model({}, tmp_path / "model.joblib"))
    probabilities = pd.DataFrame(model.predict_proba(ds.test_features))
    coded = codegen.score_predictions(
        ds,
        "\n".join(said).encode(),
        metric=main,
        experiment_id="e",
        probabilities_csv=probabilities.to_csv(index=False, header=False).encode(),
    )
    assert coded.metrics is not None, coded.error
    assert coded.metrics.values == pytest.approx(expected)


@pytest.mark.parametrize("average", [None, "macro", "weighted"])
def test_a_script_is_scored_under_the_names_the_baseline_has(
    tmp_path: Path, average: str | None
) -> None:
    """The same answers get the same scores under the same names, so the run's table has one
    column for each."""
    ds = _split(tmp_path, ["no", "yes"], ["no", "yes"])
    metric = full_name("f1", ds.test_target, average)
    target = ModelTarget(ds, metric=metric, average=average)
    base = target.baseline()
    assert base.metrics is not None
    said = json.loads(base.artifacts[codegen.ANSWERS_JSON])
    code = f"def train_and_predict(X_train, y_train, X_holdout):\n    return {said}\n"

    coded = _run_code(target, code)

    assert coded.metrics is not None, coded.error
    # The script writes no probabilities, so it has none of the scores that need them.
    of_labels = {
        name: value
        for name, value in base.metrics.values.items()
        if split_name(name)[0] not in PROBA_METRICS
    }
    assert len(of_labels) == 4
    assert (coded.metrics.primary, coded.metrics.values) == (metric, of_labels)


@pytest.mark.parametrize(
    ("labels", "metric"),
    [
        (["0", "1"], "f1 of 1"),
        (["False", "True"], "accuracy"),
        (["ironic", "not ironic"], "f1 of ironic"),
        (["1.5", "2.25", "7.0"], "rmse"),
    ],
)
def test_the_baseline_keeps_its_answers(tmp_path: Path, labels: list[str], metric: str) -> None:
    """And a try that names a model does: one for each holdout row, in their order."""
    ds = _split(tmp_path, labels, labels)
    target = ModelTarget(ds, metric=metric)
    shallow = {"params": {"max_depth": 2, "max_iter": 3}}
    tried = target.run(Candidate(description="d", changes=shallow, rationale="r"))
    for result, spec in ((target.baseline(), {}), (tried, shallow)):
        model = joblib.load(target.save_model(spec, tmp_path / "model.joblib"))
        answers = model.predict(ds.test_features).tolist()
        assert result.artifacts == {codegen.ANSWERS_JSON: json.dumps(answers)}
