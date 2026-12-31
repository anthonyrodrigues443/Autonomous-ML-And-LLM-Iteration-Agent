"""Tabular `ModelTarget` — the first concrete `BenchmarkTarget`.

Wraps a `TabularDataset` + a metric + an estimator in a leakage-safe sklearn
`Pipeline` (preprocessing fit on train only), trains, and scores on the sealed
holdout. `baseline()` measures the default model; `run(candidate)` builds whatever
model the candidate names (any allow-listed estimator) with its params.

The estimator itself comes from the model factory (`adapters.models.registry`):
a candidate's `changes` is a `{"model", "params"}` spec, so model-family switching
and hyperparameters flow through the same path. Failure handling and the execution
venue live in the executor (`adapters.compute.local`), which catches a bad
candidate rather than letting it raise; arbitrary or uninstalled models come with
the sandboxed code-gen path (v0.2).
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from threadpoolctl import threadpool_limits

from iterate.adapters.compute.base import CodeJob
from iterate.adapters.models.registry import Task, build_estimator
from iterate.core import codegen
from iterate.core.scoring import direction, named, score, task_for_metric
from iterate.schemas.experiment import ExperimentResult, Metrics

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from iterate.adapters.compute.runner import RunResult
    from iterate.adapters.data.tabular import TabularDataset
    from iterate.schemas.experiment import Candidate

# How much of a code run's stdout/stderr we keep on the result (and feed back to
# the next proposal). Bounded so iteration output never blows the context window.
_OUTPUT_TAIL_CHARS = 2000

# Param names that mean "I need an eval set for early stopping." XGBoost uses
# ``early_stopping_rounds`` (plural); LightGBM uses ``early_stopping_round``
# (singular) and aliases bare ``early_stopping=<int>``. sklearn's HistGB also has
# ``early_stopping`` but as a bool/"auto" (internal CV — doesn't need eval_set),
# so we exclude the bool case below.
_EARLY_STOPPING_PARAM_NAMES = frozenset(
    {"early_stopping_rounds", "early_stopping_round", "early_stopping"}
)


_lightgbm_silenced = False


def _silence_lightgbm() -> None:
    """Route LightGBM's logger to a null sink (once). Its C++ logs bypass C stdio
    buffering, so the fd redirect alone doesn't catch them; this stops them at the
    source. No-op if LightGBM isn't installed."""
    global _lightgbm_silenced
    if _lightgbm_silenced:
        return
    _lightgbm_silenced = True
    try:
        import logging

        import lightgbm as lgb

        sink = logging.getLogger("iterate.lightgbm")
        sink.addHandler(logging.NullHandler())
        sink.setLevel(logging.CRITICAL)
        lgb.register_logger(sink)
    except Exception:  # pragma: no cover - lightgbm optional / API drift
        pass


def _flush_c_stdio() -> None:
    """Flush libc's stdio buffers so buffered native output goes to the *current*
    fd 1/2 (devnull, mid-suppression) rather than leaking after we restore them.

    LightGBM/XGBoost write through buffered C `stdout`; without this flush the
    buffer drains onto the real terminal once the fds are restored.
    """
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        libc.fflush(None)  # NULL flushes all open streams
    except (OSError, AttributeError):  # pragma: no cover - platform-dependent
        pass


@contextmanager
def _silence_native_stdio() -> Iterator[None]:
    """Redirect C-level stdout+stderr to devnull for the duration of the block.

    XGBoost and especially LightGBM print training chatter (`[LightGBM] [Info] …`,
    row-wise/bin notices, per-round eval) from native code that Python-level
    `verbose`/`verbosity` flags don't fully suppress — it's written straight to file
    descriptors 1/2. We redirect those fds during the fit so the loop's own output
    stays clean. Python exceptions still propagate (they're not stdout text), so
    nothing actionable is lost. Only wraps fit, not the agent's logging.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        _flush_c_stdio()  # drain buffered native output to devnull before restoring
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(devnull)
        os.close(saved_out)
        os.close(saved_err)


def _wants_eval_set(params: dict[str, Any]) -> bool:
    """True iff the candidate's params describe XGBoost/LightGBM-style early stopping.

    Excludes sklearn's ``early_stopping=True|"auto"|False`` (HistGB does its own
    internal CV; passing it `eval_set` would just error at fit time).
    """
    for key in _EARLY_STOPPING_PARAM_NAMES & set(params):
        value = params[key]
        if key in {"early_stopping_rounds", "early_stopping_round"}:
            return True
        # ``early_stopping`` as a positive int → LightGBM rounds count.
        if isinstance(value, bool):
            continue  # bool first, since bool is a subclass of int
        if isinstance(value, int):
            return True
    return False


def _as_object(frame: Any) -> Any:
    """Cast a categorical frame to object dtype before imputation.

    A module-level function, not a lambda: the winning pipeline is persisted with
    joblib and a lambda cannot be pickled, so `save_model` would hand the user a
    model file they could never load back.
    """
    return frame.astype(object)


class ModelTarget:
    """A tabular ML target: leakage-safe preprocessing + estimator, trained and scored."""

    def __init__(
        self,
        dataset: TabularDataset,
        *,
        metric: str,
        average: str | None = None,
        name: str = "tabular-model",
        max_threads: int = 1,
    ) -> None:
        self.name = name
        self._dataset = dataset
        self._metric = metric
        self._average = average
        self._task: Task = task_for_metric(metric)
        self._max_threads = max_threads

    def baseline(self) -> ExperimentResult:
        # Empty spec -> the factory's default model for the task, no params.
        return self._evaluate({}, experiment_id="baseline")

    def run(self, candidate: Candidate) -> ExperimentResult:
        # candidate.changes is a {"model", "params"} spec: which estimator + its params.
        return self._evaluate(candidate.changes, experiment_id=candidate.id)

    # ─── code-gen path (SupportsCodeGen) ───────────────────────────────────
    # The executor runs the script in its chosen venue; this target only shapes
    # the data (it owns the sealed holdout) and scores the predictions, so both
    # paths are judged by the same ruler (`core.scoring`).

    def build_code_job(self, candidate: Candidate) -> CodeJob:
        code = str(candidate.changes["code"])
        return CodeJob(
            script=codegen.assemble_script(code),
            inputs=codegen.build_inputs(self._dataset),
            # Probabilities are asked for unconditionally and are OPTIONAL on
            # arrival: the script only writes them when the function returns the
            # 2-tuple, and both runners skip a file that is not there. Asking only
            # when the metric needs them would still be wrong for the panel, which
            # scores probability metrics as bonuses next to a label primary.
            outputs=[codegen.PREDICTIONS_CSV, codegen.PROBABILITIES_CSV],
            packages=codegen.required_imports(code),
        )

    def score_code_job(self, run_result: RunResult, experiment_id: str) -> ExperimentResult:
        stdout_tail = _tail(run_result.stdout) or None
        if not run_result.succeeded:
            reason = "timed out" if run_result.timed_out else "script failed"
            detail = _tail(run_result.stderr) or "(no stderr)"
            return ExperimentResult(
                experiment_id=experiment_id, error=f"code {reason}:\n{detail}", logs=stdout_tail
            )
        result = codegen.score_predictions(
            self._dataset,
            run_result.outputs.get(codegen.PREDICTIONS_CSV),
            probabilities_csv=run_result.outputs.get(codegen.PROBABILITIES_CSV),
            metric=self._metric,
            experiment_id=experiment_id,
            average=self._average,
        )
        return result.model_copy(update={"logs": stdout_tail})

    def answer(self, spec: dict[str, Any], *, least: int = 1) -> tuple[Any, Any, list[Any]]:
        """The spec's answers on the held rows, unscored, with its chances and the labels
        they stand for. A text value on fewer rows than ``least`` gets no column. For
        sklearn's own estimators, which write nothing to the terminal, so nothing is silenced
        here: a line another thread says meanwhile would be lost."""
        data = self._dataset
        # Recorded, for the threads of a forest can lose the filter to one another.
        with threadpool_limits(limits=self._max_threads), warnings.catch_warnings(record=True):
            warnings.simplefilter("ignore")
            pipeline = self._pipeline(spec, least).fit(data.train_features, data.train_target)
            said = pipeline.predict(data.test_features)
            if not hasattr(pipeline, "predict_proba"):
                return said, None, []
            return said, pipeline.predict_proba(data.test_features), list(pipeline.classes_)

    def _evaluate(self, spec: dict[str, Any], *, experiment_id: str) -> ExperimentResult:
        with threadpool_limits(limits=self._max_threads):
            pipeline = self._build_and_fit(spec)
            # predict can also emit native chatter / a benign sklearn feature-names
            # warning — keep it quiet too so the loop's output stays clean.
            with _silence_native_stdio():
                predictions = pipeline.predict(self._dataset.test_features)
                # Offered whenever the estimator can produce them. Without
                # predict_proba a probability primary fails scoring with a reason.
                probabilities = (
                    pipeline.predict_proba(self._dataset.test_features)
                    if hasattr(pipeline, "predict_proba") and self._dataset.same_labels
                    else None
                )
        truth = self._dataset.test_target
        values = score(
            self._task,
            truth,
            predictions,
            y_proba=probabilities,
            average=self._average,
            include=(self._metric,),
        )
        metrics = Metrics(
            values=named(values, self._metric, truth, self._average),
            primary=self._metric,
            direction=direction(self._metric),
            n_samples=self._dataset.n_test,
        )
        answers = {codegen.ANSWERS_JSON: json.dumps(np.asarray(predictions).tolist())}
        return ExperimentResult(experiment_id=experiment_id, metrics=metrics, artifacts=answers)

    def save_model(self, spec: dict[str, Any], path: Path) -> Path:
        """Fit ``spec`` on the training data and persist the fitted pipeline to ``path``.

        Same fit the score was measured from (train-only, same seed) → the saved
        artifact is exactly the model that achieved the reported holdout score.
        Returns the path written. The caller (CLI) uses this to hand the user the
        winning model so they don't have to reconstruct it themselves.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=self._max_threads):
            pipeline = self._build_and_fit(spec)
        joblib.dump(pipeline, path)
        return path

    def _pipeline(self, spec: dict[str, Any], least: int = 1) -> Pipeline:
        estimator = build_estimator(self._task, spec, seed=self._dataset.seed)
        columns = self._preprocessor(max(least, _least_rows(estimator, spec.get("params") or {})))
        return Pipeline([("preprocess", columns), ("model", estimator)])

    def _build_and_fit(self, spec: dict[str, Any]) -> Pipeline:
        """Build the preprocess+estimator pipeline and fit it on the training split."""
        pipeline = self._pipeline(spec)
        estimator = pipeline.named_steps["model"]
        params = spec.get("params") or {}
        _silence_lightgbm()
        with _silence_native_stdio():
            if _wants_eval_set(params):
                # The candidate asked for early stopping → carve a 90/10 fit/eval
                # slice off the training set; the sealed holdout stays untouched.
                fit_params = self._fit_with_internal_eval_set(estimator, params, pipeline)
                pipeline.fit(*fit_params["xy"], **fit_params["fit_kwargs"])
            else:
                pipeline.fit(self._dataset.train_features, self._dataset.train_target)
        return pipeline

    def _fit_with_internal_eval_set(
        self, estimator: Any, params: dict[str, Any], pipeline: Pipeline
    ) -> dict[str, Any]:
        """Split train into 90% fit / 10% eval and prepare an ``eval_set`` fit_param.

        The preprocess step is fit on the 90% (no leakage from eval into the
        transforms) and the 10% eval features are transformed through it so the
        estimator sees an apples-to-apples eval_set. LightGBM additionally needs
        ``eval_metric`` for early stopping; we supply a sensible default if the
        candidate didn't.
        """
        stratify = self._dataset.train_target if self._task == "classification" else None
        x_fit, x_eval, y_fit, y_eval = train_test_split(
            self._dataset.train_features,
            self._dataset.train_target,
            test_size=0.1,
            random_state=self._dataset.seed,
            stratify=stratify,
        )
        preproc = pipeline.named_steps["preprocess"]
        preproc.fit(x_fit)
        x_eval_t = preproc.transform(x_eval)

        fit_kwargs: dict[str, Any] = {"model__eval_set": [(x_eval_t, y_eval)]}
        # LightGBM raises if eval_metric isn't set. Supply a task-appropriate
        # default unless the candidate already specified one in params.
        if type(estimator).__name__.startswith("LGBM") and "eval_metric" not in params:
            fit_kwargs["model__eval_metric"] = (
                "binary_logloss" if self._task == "classification" else "rmse"
            )
        return {"xy": (x_fit, y_fit), "fit_kwargs": fit_kwargs}

    def _preprocessor(self, least: int = 1) -> Any:
        """``least``: how many rows a text value needs to get a column of its own."""
        cells = self._dataset.train_features
        numeric = cells.select_dtypes(include="number").columns.tolist()
        categorical = [col for col in self._dataset.features if col not in numeric]
        values: Any = "auto"
        if least > 1:
            common = {col: _common(cells[col], least) for col in categorical}
            kept = [col for col in categorical if common[col]]
            if kept or cells[numeric].notna().any(axis=None):
                categorical, values = kept, [common[col] for col in kept]
            elif some := [col for col in categorical if cells[col].notna().any()]:
                # No estimator fits without a column, and no tree can split on a value this rare,
                # so one value stands for all.
                categorical, values = some[:1], [[_as_object(cells[some[0]]).dropna().iloc[0]]]
        transformers: list[Any] = []
        if numeric:
            transformers.append(("num", SimpleImputer(strategy="median"), numeric))
        if categorical:
            encode = Pipeline(
                [
                    # Cast to object BEFORE imputing: SimpleImputer rejects bool, and
                    # bool mixed with strings sends it down the numeric path.
                    ("as_object", FunctionTransformer(_as_object, feature_names_out="one-to-one")),
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "ohe",
                        OneHotEncoder(
                            categories=values, handle_unknown="ignore", sparse_output=False
                        ),
                    ),
                ]
            )
            transformers.append(("cat", encode, categorical))
        return ColumnTransformer(transformers, remainder="drop")


# Settings that go by how many columns there are, or by their places.
_BY_COLUMN = {"max_features", "interaction_cst", "monotonic_cst", "categorical_features"}


def _least_rows(estimator: Any, params: dict[str, Any]) -> int:
    """How many rows a value needs before the default model's trees can split on it. A column
    for a rarer one changes no answer and costs time and memory: one id column makes a table of
    5,000 rows 5,000 columns wide."""
    boosted = type(estimator).__name__.startswith("HistGradientBoosting")
    return int(estimator.min_samples_leaf) if boosted and _BY_COLUMN.isdisjoint(params) else 1


def _common(cells: Any, least: int) -> list[Any]:
    """The values on this many rows or more, each empty cell counted as the value it gets, in
    the encoder's own order: of two equal splits a tree takes the first."""
    texts = _as_object(cells)
    counts, empty = texts.value_counts(), int(cells.isna().sum())
    if empty:
        filled = SimpleImputer(strategy="most_frequent").fit(texts.to_frame()).statistics_
        counts += empty * (counts.index == filled[0])
    return sorted(counts.index[counts >= least], key=str)


def _tail(text: str, limit: int = _OUTPUT_TAIL_CHARS) -> str:
    """The last ``limit`` chars of ``text`` (stripped), marked if truncated."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return "...(truncated)\n" + text[-limit:]


__all__ = ["ModelTarget"]
