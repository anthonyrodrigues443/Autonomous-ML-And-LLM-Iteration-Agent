"""Tests for the code-gen contract.

The headline test runs a hand-written `train_and_predict` end to end through the
real LocalCodeRunner (no LLM, no e2b) and scores it, proving the whole contract
path before the CodeProposer (Day 4) generates real functions.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, root_mean_squared_error

from iterate.adapters.compute.runner import LocalCodeRunner
from iterate.adapters.data.tabular import dataset_from_frames, load_csv, load_split
from iterate.core import codegen
from iterate.core.prompt_runtime import (
    NO_REPLY,
    TUNING_RUN_ENV,
    NoReplyError,
    PassTooBig,
    ProviderSpendLimit,
    TuningBudgetSpent,
)
from iterate.core.scoring import task_for_metric
from tests.unit.prompt_fixtures import (
    TargetUnderTest,
    comments,
    keep_import_hooks,
    open_ledger,
    prompt_folder,
    truth_of,
)

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset


def _classification_csv(tmp_path: Path) -> Path:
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


# A hand-written agent function: one-hot the categoricals, fit LogisticRegression.
_GOOD_FN = """
def train_and_predict(X_train, y_train, X_holdout):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    Xtr = pd.get_dummies(X_train)
    Xho = pd.get_dummies(X_holdout).reindex(columns=Xtr.columns, fill_value=0)
    model = LogisticRegression(max_iter=1000).fit(Xtr, y_train)
    return model.predict(Xho)
"""


def test_is_code_candidate() -> None:
    assert codegen.is_code_candidate({"code": "def train_and_predict(): ..."})
    assert not codegen.is_code_candidate({"model": "xgboost.XGBClassifier"})
    assert not codegen.is_code_candidate({"code": "   "})


def test_inputs_never_include_holdout_labels(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    inputs = codegen.build_inputs(ds)
    holdout = inputs[codegen.HOLDOUT_CSV].decode()
    assert "churn" not in holdout.splitlines()[0]  # target column absent from holdout
    # The train file DOES carry the target (the script trains on it).
    assert "churn" in inputs[codegen.TRAIN_CSV].decode().splitlines()[0]


def test_end_to_end_through_local_runner(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    script = codegen.assemble_script(_GOOD_FN)
    run = LocalCodeRunner().run(
        script,
        inputs=codegen.build_inputs(ds),
        outputs=[codegen.PREDICTIONS_CSV],
        timeout=60,
    )
    assert run.succeeded, run.stderr
    result = codegen.score_predictions(
        ds,
        run.outputs.get(codegen.PREDICTIONS_CSV),
        metric="f1",
        experiment_id="e1",
    )
    assert result.succeeded
    assert result.metrics is not None
    assert result.metrics.primary == "f1"
    assert 0.0 <= result.metrics.primary_value <= 1.0
    assert result.metrics.n_samples == ds.n_test


def test_wrong_length_predictions_is_a_captured_failure(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    result = codegen.score_predictions(ds, b"1\n0\n1\n", metric="f1", experiment_id="e2")
    assert not result.succeeded
    assert result.error is not None
    assert "expected" in result.error


def test_a_record_the_provider_never_answered_is_left_out_of_a_prompts_score(
    tmp_path: Path,
) -> None:
    """Only on the prompt path, and the answers are kept in order for a comparison."""
    import json

    ds = load_csv(_classification_csv(tmp_path), target="churn")
    truth = [str(t) for t in ds.test_target]
    preds = ["__no_reply__", *truth[1:]]
    result = codegen.score_predictions(
        ds,
        "\n".join(preds).encode(),
        metric="accuracy",
        experiment_id="e",
        open_vocabulary=True,
    )
    assert result.metrics is not None
    assert (result.metrics.n_samples, result.metrics.primary_value) == (ds.n_test - 1, 1.0)
    assert json.loads(result.artifacts[codegen.ANSWERS_JSON]) == preds

    table = codegen.score_predictions(
        ds, "\n".join(truth).encode(), metric="accuracy", experiment_id="e"
    )
    assert json.loads(table.artifacts[codegen.ANSWERS_JSON]) == ds.test_target.tolist()
    assert table.metrics is not None
    assert table.metrics.n_samples == ds.n_test


def test_a_prompts_kernel_pass_is_scored_as_the_host_scores_it(tmp_path: Path) -> None:
    """An unusable answer on an integer label is a wrong answer, as on the host, not a
    pass that cannot be scored; too many left out, or every one unusable, is no score."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    truth = [str(t) for t in ds.test_target]

    def scored(preds: list[str]) -> Any:
        return codegen.score_predictions(
            ds,
            "\n".join(preds).encode(),
            metric="accuracy",
            experiment_id="e",
            open_vocabulary=True,
        )

    one_unusable = scored(["__unparseable__", *truth[1:]])
    assert one_unusable.error is None
    assert one_unusable.metrics is not None
    assert one_unusable.metrics.primary_value == (ds.n_test - 1) / ds.n_test
    too_many = scored(["__no_reply__"] * (ds.n_test // 5 + 1) + truth[ds.n_test // 5 + 1 :])
    assert "more than one in five is too many to score" in str(too_many.error)
    assert "every record came back unusable" in str(scored(["__unparseable__"] * ds.n_test).error)


@pytest.mark.parametrize("line", [None, b"0.2,0.3,0.5\n"], ids=["answers", "a-third-label"])
def test_a_prompts_micro_average_leaves_an_unusable_reply_out(
    tmp_path: Path, line: bytes | None
) -> None:
    """As its baseline and its session have it, beside probabilities nothing can read too."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = ["__unparseable__", *(str(t) for t in ds.test_target[1:])]
    result = codegen.score_predictions(
        ds,
        "\n".join(preds).encode(),
        metric="precision_micro",
        experiment_id="e",
        probabilities_csv=line and line * ds.n_test,
        open_vocabulary=True,
    )
    assert result.metrics is not None
    assert result.metrics.primary_value == 1.0
    assert result.metrics.values["accuracy"] == (ds.n_test - 1) / ds.n_test


def test_a_prompts_probabilities_leave_out_the_record_its_answers_leave_out(
    tmp_path: Path,
) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    truth = [str(t) for t in ds.test_target]
    probabilities = [0.9 if t == "1" else 0.1 for t in truth]
    # Wrong on the record never answered, so it shows if it is scored.
    probabilities[0] = 1 - probabilities[0]
    result = codegen.score_predictions(
        ds,
        "\n".join(["__no_reply__", *truth[1:]]).encode(),
        metric="roc_auc",
        experiment_id="e",
        probabilities_csv="\n".join(str(p) for p in probabilities).encode(),
        open_vocabulary=True,
    )
    assert result.metrics is not None
    assert (result.metrics.n_samples, result.metrics.primary_value) == (ds.n_test - 1, 1.0)


def test_a_record_marked_never_answered_has_to_be_one_submit_reported() -> None:
    preds = b"yes\n__no_reply__\nno\n"
    assert codegen.unreported_no_reply(b'{"no_reply_rows": [1]}', preds) is None
    assert "1 records as never answered that submit() did not report" in str(
        codegen.unreported_no_reply(b'{"no_reply_rows": []}', preds)
    )
    assert codegen.unreported_no_reply(None, b"yes\nno\n") is None


def test_unscorable_predictions_are_a_captured_failure(tmp_path: Path) -> None:
    # Garbage predictions (non-numeric for an int target) must be a captured
    # failure, never an exception that escapes and crashes the run.
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = ("notanumber\n" * ds.n_test).encode()
    result = codegen.score_predictions(ds, preds, metric="f1", experiment_id="e")
    assert not result.succeeded
    assert "could not score" in (result.error or "")


def test_string_predictions_coerce_to_match_int_target(tmp_path: Path) -> None:
    # "0"/"1" strings vs an int 0/1 target used to raise "mix of types"; now they
    # coerce to the target's type and score cleanly.
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = "".join(f"{i % 2}\n" for i in range(ds.n_test)).encode()
    result = codegen.score_predictions(ds, preds, metric="f1", experiment_id="e")
    assert result.succeeded, result.error
    assert result.metrics is not None


def test_missing_predictions_is_a_captured_failure(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    result = codegen.score_predictions(ds, None, metric="f1", experiment_id="e3")
    assert not result.succeeded
    assert "no predictions" in (result.error or "")


def test_session_preamble_seeds_the_kernel_rng_reproducibly(tmp_path: Path) -> None:
    # The preamble seeds random + numpy so a rendered notebook re-executes to the
    # SAME score it reported. Run the real preamble in two fresh LocalKernels and
    # confirm numpy's global RNG draws are identical.
    from iterate.adapters.compute.kernel import LocalKernel

    ds = load_csv(_classification_csv(tmp_path), target="churn")
    inputs = codegen.build_inputs(ds)
    pre = codegen.session_preamble()

    def first_draw() -> str:
        k = LocalKernel()
        k.start(inputs)
        try:
            assert k.run_cell(pre, timeout=30).ok
            return k.run_cell("print(np.random.rand(3))", timeout=30).stdout.strip()
        finally:
            k.close()

    assert first_draw() == first_draw()  # seeded: deterministic across sessions


def test_required_imports_maps_and_filters_stdlib() -> None:
    code = (
        "def train_and_predict(a, b, c):\n"
        "    import json, os\n"  # stdlib — filtered out
        "    import numpy as np\n"  # name == package
        "    import sklearn.ensemble\n"  # dotted -> top level, mapped name
        "    from xgboost import XGBClassifier\n"  # from-import
        "    import cv2\n"  # aliased package name
        "    return []\n"
    )
    assert codegen.required_imports(code) == ["numpy", "opencv-python", "scikit-learn", "xgboost"]


def test_required_imports_ignores_relative_imports() -> None:
    code = "def train_and_predict(a, b, c):\n    from . import helpers\n    return []\n"
    assert codegen.required_imports(code) == []


def test_required_imports_of_unparseable_code_is_empty() -> None:
    assert codegen.required_imports("def train_and_predict(:\n") == []


def test_components_used_lists_instantiated_classes_in_order() -> None:
    code = (
        "def train_and_predict(a, b, c):\n"
        "    import pandas as pd\n"
        "    from sklearn.impute import SimpleImputer\n"
        "    from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
        "    from sklearn.pipeline import Pipeline\n"
        "    from sklearn.ensemble import HistGradientBoostingClassifier\n"
        "    pre = Pipeline([('i', SimpleImputer()), ('s', StandardScaler())])\n"
        "    enc = OneHotEncoder()\n"
        "    m = HistGradientBoostingClassifier(random_state=42)\n"
        "    return m.fit(a, b).predict(c)\n"
    )
    # Pipeline is plumbing (excluded); lowercase calls (fit/predict) ignored; order preserved.
    assert codegen.components_used(code) == [
        "SimpleImputer",
        "StandardScaler",
        "OneHotEncoder",
        "HistGradientBoostingClassifier",
    ]


def test_components_used_handles_unparseable() -> None:
    assert codegen.components_used("def f(:\n") == []


def test_fallback_baseline_matches_the_task_and_parses() -> None:
    import ast

    clf = codegen.fallback_baseline("classification")
    reg = codegen.fallback_baseline("regression")
    ast.parse(clf)
    ast.parse(reg)
    assert "LogisticRegression" in clf  # a fast linear floor: the net must never time out
    assert "Ridge" in reg
    assert codegen.PREDICTIONS_CSV in clf
    assert "random_state=42" in clf  # deterministic floor


def _fallback(
    monkeypatch: pytest.MonkeyPatch, folder: Path, train: pd.DataFrame, held: pd.DataFrame
) -> dict[str, Any]:
    """What the floor's cell leaves behind, on rows whose answer is column ``y``."""
    monkeypatch.chdir(folder)
    names = {
        "X_train": train.drop(columns="y"),
        "y_train": train["y"],
        "X_holdout": held.drop(columns="y"),
    }
    exec(codegen.fallback_baseline("classification", with_proba=True), names)
    names["said"] = pd.read_csv(codegen.PREDICTIONS_CSV, header=None)[0]
    return names


def _rows(rows: int, start: int = 0) -> pd.DataFrame:
    kind = ["a", "b", None, "a"] * (rows // 4)
    return pd.DataFrame(
        {
            "code": [f"C-{n:05}" for n in range(start, start + rows)],
            "kind": kind,
            "size": range(rows),
            "y": ["yes" if one == "a" else "no" for one in kind],
        }
    )


def test_the_fallback_gives_no_column_to_a_text_that_stands_on_one_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    left = _fallback(monkeypatch, tmp_path, _rows(400), _rows(40, start=390))
    wide = ["size", "kind_a", "kind_b"]
    assert list(left["_fb_Xt"].columns) == list(left["_fb_Xh"].columns) == wide
    assert left["said"].tolist() == _rows(40)["y"].tolist()
    # The next cell reads the rows as they came.
    assert left["X_train"].equals(_rows(400).drop(columns="y"))


def test_the_fallback_answers_where_every_text_stands_on_one_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    left = _fallback(monkeypatch, tmp_path, _rows(400)[["code", "y"]], _rows(40)[["code", "y"]])
    assert left["_fb_Xt"].shape == (400, 1)
    assert len(left["said"]) == 40


def test_validate_accepts_a_well_formed_function() -> None:
    assert codegen.validate_train_and_predict(_GOOD_FN) is None


def test_validate_rejects_syntax_error() -> None:
    assert "did not parse" in (codegen.validate_train_and_predict("def f(:\n") or "")


def test_validate_rejects_missing_entry_point() -> None:
    reason = codegen.validate_train_and_predict("def other(a, b, c):\n    return []\n")
    assert reason is not None
    assert codegen.ENTRY_POINT in reason


def test_validate_rejects_wrong_arity() -> None:
    reason = codegen.validate_train_and_predict("def train_and_predict(a, b):\n    return []\n")
    assert reason is not None
    assert "X_train" in reason


def test_validate_allows_varargs() -> None:
    code = "def train_and_predict(*args, **kwargs):\n    return []\n"
    assert codegen.validate_train_and_predict(code) is None


def test_raising_function_is_captured_by_the_runner(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    bad_fn = "def train_and_predict(X_train, y_train, X_holdout):\n    raise ValueError('boom')\n"
    run = LocalCodeRunner().run(
        codegen.assemble_script(bad_fn),
        inputs=codegen.build_inputs(ds),
        outputs=[codegen.PREDICTIONS_CSV],
        timeout=60,
    )
    assert not run.succeeded
    assert "boom" in run.stderr
    # And no predictions file means scoring also reports a failure.
    result = codegen.score_predictions(
        ds, run.outputs.get(codegen.PREDICTIONS_CSV), metric="f1", experiment_id="e4"
    )
    assert not result.succeeded


# ─── v0.3.1 timeout-class fixes ───────────────────────────────────────────────


def test_preamble_caps_threads_before_any_import() -> None:
    from iterate.core.codegen import session_preamble

    pre = session_preamble()
    assert "OMP_NUM_THREADS" in pre
    assert "OPENBLAS_NUM_THREADS" in pre
    # the caps must land before numpy/pandas load their BLAS runtime
    assert pre.index("OMP_NUM_THREADS") < pre.index("import json")


def test_fallback_baseline_is_a_fast_linear_model_with_imputation() -> None:
    from iterate.core.codegen import fallback_baseline

    clf = fallback_baseline("classification")
    assert "LogisticRegression" in clf
    assert "fillna" in clf  # linear models are not NaN-native
    assert "HistGradientBoosting" not in clf
    reg = fallback_baseline("regression")
    assert "Ridge" in reg
    assert "fillna" in reg


# ─── the probability contract (v0.4) ─────────────────────────────────────────


def _binary_probs(n: int) -> bytes:
    return "\n".join(f"{0.9 if i % 2 else 0.1:.3f}" for i in range(n)).encode()


def test_parse_probabilities_reads_one_column_and_many(tmp_path: Path) -> None:
    assert codegen.parse_probabilities(b"0.1\n0.9\n", expected=2) == [[0.1], [0.9]]
    assert codegen.parse_probabilities(b"0.1,0.9\n0.7,0.3\n", expected=2) == [
        [0.1, 0.9],
        [0.7, 0.3],
    ]


def test_parse_probabilities_rejects_the_actionable_mistakes() -> None:
    for blob, expected, needle in [
        (None, 3, "not found"),
        (b"", 3, "empty"),
        (b"0.1\n0.9\n", 3, "expected 3"),
        (b"yes\nno\n", 2, "not numeric"),
        (b"0.1,0.9\n0.5\n", 2, "inconsistent widths"),
    ]:
        with pytest.raises(ValueError, match=needle):
            codegen.parse_probabilities(blob, expected=expected)


def test_probability_metric_scores_from_the_probabilities_file(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = ("\n".join(["1", "0"] * (ds.n_test // 2)) + "\n").encode()
    result = codegen.score_predictions(
        ds,
        preds,
        metric="roc_auc",
        experiment_id="e",
        probabilities_csv=_binary_probs(ds.n_test),
    )
    assert result.metrics is not None
    assert result.metrics.primary == "roc_auc"
    assert "roc_auc" in result.metrics.values


def test_probability_metric_without_probabilities_is_a_captured_failure(tmp_path: Path) -> None:
    """The run must not crash and must not silently score something else — it fails
    with a reason the agent can act on."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = ("\n".join(["1", "0"] * (ds.n_test // 2)) + "\n").encode()
    result = codegen.score_predictions(ds, preds, metric="roc_auc", experiment_id="e")
    assert result.metrics is None
    assert result.error is not None
    assert "roc_auc needs probabilities" in result.error


@pytest.mark.parametrize("line", [b"garbage\n", b"0.2,0.3,0.5\n"], ids=["words", "a-third-label"])
def test_a_broken_probabilities_file_never_sinks_a_label_metric_run(
    tmp_path: Path, line: bytes
) -> None:
    """The bonus panel is best-effort. An f1 iteration is not lost because the agent
    also wrote a malformed probabilities.csv."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = ("\n".join(["1", "0"] * (ds.n_test // 2)) + "\n").encode()
    result = codegen.score_predictions(
        ds,
        preds,
        metric="f1",
        experiment_id="e",
        probabilities_csv=line * ds.n_test,
        also=("balanced_accuracy",),
    )
    assert result.metrics is not None
    assert result.metrics.primary == "f1"
    assert "roc_auc" not in result.metrics.values
    assert "balanced_accuracy" in result.metrics.values


@pytest.mark.parametrize(
    ("metric", "names"),
    [
        ("f1 of 0", {"f1 of 0", "precision of 0", "recall of 0", "accuracy"}),
        ("f1_macro", {"f1_macro", "precision_macro", "recall_macro", "accuracy"}),
    ],
)
def test_a_table_try_keeps_each_score_under_its_full_name(
    tmp_path: Path, metric: str, names: set[str]
) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = ("\n".join(["1", "0"] * (ds.n_test // 2)) + "\n").encode()
    average = metric.partition("_")[2] or None
    result = codegen.score_predictions(ds, preds, metric=metric, experiment_id="e", average=average)
    assert result.metrics is not None
    assert set(result.metrics.values) == names


def test_label_metric_gains_the_bonus_panel_when_probabilities_are_valid(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = ("\n".join(["1", "0"] * (ds.n_test // 2)) + "\n").encode()
    result = codegen.score_predictions(
        ds, preds, metric="f1", experiment_id="e", probabilities_csv=_binary_probs(ds.n_test)
    )
    assert result.metrics is not None
    assert "roc_auc" in result.metrics.values


def test_fallback_floor_writes_probabilities_only_when_asked() -> None:
    """A probability run whose session dies needs a SCOREABLE floor; without this the
    safety net banks labels that roc_auc cannot score, and the iteration is a total
    loss exactly when the net was meant to catch it."""
    plain = codegen.fallback_baseline("classification")
    with_proba = codegen.fallback_baseline("classification", with_proba=True)
    assert codegen.PROBABILITIES_CSV not in plain
    assert "predict_proba" in with_proba
    assert codegen.PROBABILITIES_CSV in with_proba
    # Probability metrics are classification-only, so a regression floor never needs it.
    assert codegen.PROBABILITIES_CSV not in codegen.fallback_baseline("regression", with_proba=True)


def _asked(*cells: str) -> tuple[list[str], list[str]]:
    """The calls a finished session is asked by, in their order: those that led to the write,
    and the rest."""
    head, tail = "_asked = __import__('pandas').DataFrame((_asked_of := ", ", dtype=float)"
    each: tuple[list[str], list[str]] = ([], [])
    for ask, on_the_way in codegen.asks_for_probabilities(cells):
        call = ask.splitlines()[0].removeprefix(head).removesuffix(tail).replace(")", "", 1)
        each[not on_the_way].append(call)
    return each


def test_the_call_that_made_the_answers_last_is_asked_first() -> None:
    cells = [
        "model = Model().fit(Xa, ya)\nprint(f1(yb, model.predict(Xb)))",
        "held = other.predict_proba(Xh)[:, 1]",
        "this is no Python",
        "%matplotlib inline\nsaid = model.predict(pd.concat([a, b], axis=1)) + m.predict(X=Xh)\n"
        "said.to_csv('predictions.csv')\nprint(f1(yc, model.predict(Xc)))",
        "print(later.predict(Xh))",
    ]
    calls = {
        "(_asked_of := m).predict_proba(X=Xh)": True,
        "(_asked_of := model).predict_proba(pd.concat([a, b], axis=1))": True,
        "(_asked_of := other).predict_proba(Xh)": False,
        "(_asked_of := model).predict_proba(Xb)": False,
    }
    asking = [
        f"_asked = __import__('pandas').DataFrame({call}, dtype=float)\n"
        "if (_asked.idxmax(axis=1).nunique() > _asked.shape[1] - 2\n"
        "        or list(_asked_of.classes_) == sorted(_pristine_inputs['y_train'].unique())):\n"
        "    _asked.div(_asked.sum(axis=1), axis=0)"
        ".to_csv('.iterate-probabilities.csv', index=False, header=False)"
        for call in calls
    ]
    assert codegen.asks_for_probabilities(cells) == list(zip(asking, calls.values(), strict=True))
    assert codegen.asks_for_probabilities(cells[:2]) == []


_PUTS_DOWN = "pd.Series({}).to_csv('predictions.csv', index=False, header=False)"


@pytest.mark.parametrize(
    ("cells", "led", "rest"),
    [
        (
            [
                "p = cal.predict_proba(m.predict_proba(B)[:, 1].reshape(-1, 1))[:, 1]",
                _PUTS_DOWN.format("(p > 0.3) * 1"),
            ],
            ["cal.predict_proba(m.predict_proba(B)[:, 1].reshape(-1, 1))", "m.predict_proba(B)"],
            [],
        ),
        (
            [_PUTS_DOWN.format("m.predict(\n    B\n)") + "; print(other.predict(A))"],
            ["m.predict_proba(B)"],
            [],
        ),
        (
            [
                "said = m.predict(B)",
                f"{_PUTS_DOWN.format('said')}\nprint(km.predict(A)[:5])\n"
                "print('predictions.csv is saved')",
            ],
            ["m.predict_proba(B)"],
            [],
        ),
        (
            [
                f"{_PUTS_DOWN.format('m.predict(B)')}\np = better.predict_proba(B)[:, 1]",
                _PUTS_DOWN.format("(p > 0.4) * 1"),
            ],
            ["better.predict_proba(B)"],
            ["m.predict_proba(B)"],
        ),
        (
            [
                "said = m.predict(B)\nsaid[said > 9] = 0\nprint(ridge.predict(B)[:5])",
                "groups = km.predict(B)\nother = Tree().fit(A, y).predict(B)",
                _PUTS_DOWN.format("said"),
            ],
            ["m.predict_proba(B)"],
            ["km.predict_proba(B)", "ridge.predict_proba(B)"],
        ),
        (
            [
                "def answer(model, rows):\n    return names[model.predict(rows)]",
                "print(other.predict(B))",
                _PUTS_DOWN.format("answer(model, B)"),
            ],
            ["model.predict_proba(rows)"],
            ["other.predict_proba(B)"],
        ),
        (
            ["print(m.predict(B)[:5])", "%%time\npd.Series(said).to_csv('predictions.csv')"],
            [],
            ["m.predict_proba(B)"],
        ),
        (
            [
                _PUTS_DOWN.format("m.predict(B)"),
                "print(ridge.predict(A)[:5])\nprint(pd.read_csv('predictions.csv').shape)",
            ],
            ["m.predict_proba(B)"],
            [],
        ),
        (
            [
                "file = 'predictions.csv'\npd.Series(m.predict(B)).to_csv(file)\n"
                "print(ridge.predict(A)[:5])"
            ],
            [],
            ["ridge.predict_proba(A)", "m.predict_proba(B)"],
        ),
        (
            [
                _PUTS_DOWN.format("m.predict(B)"),
                "pd.Series(better.predict(B)).to_csv('new.csv')",
                "if os.path.exists('new.csv'):\n    os.rename('new.csv', 'predictions.csv')",
            ],
            [],
            ["better.predict_proba(B)", "m.predict_proba(B)"],
        ),
    ],
    ids=[
        *("one inside another", "over three lines", "a look behind the write"),
        *("a write before it", "models in between", "a function of its own", "no way seen"),
        *("a look in a later cell", "no write seen", "a file put in its place"),
    ],
)
def test_what_led_to_the_write_is_asked_first_and_a_call_before_the_one_it_reads(
    cells: list[str], led: list[str], rest: list[str]
) -> None:
    assert _asked(*cells) == (led, rest)


@pytest.mark.parametrize(
    ("code", "sure"),
    [
        (_PUTS_DOWN.format("m.predict(B)"), True),
        (f"for m in some:\n    {_PUTS_DOWN.format('m.predict(B)')}", True),
        (f"if s > best:\n    {_PUTS_DOWN.format('m.predict(B)')}", False),
        (f"for m in some:\n    if s > best:\n        {_PUTS_DOWN.format('m.predict(B)')}", False),
        (f"def put(m):\n    {_PUTS_DOWN.format('m.predict(B)')}", False),
    ],
)
def test_a_write_under_an_if_is_not_a_sure_one(code: str, sure: bool) -> None:
    assert codegen.writes_the_answers(code) is sure


def test_the_cell_that_wrote_last_is_the_one_that_is_asked() -> None:
    """A later one could have, and did not."""
    wrote = f"m = One().fit(A, y)\n{_PUTS_DOWN.format('m.predict(B)')}"
    could = f"n = Two().fit(A, y)\nif s > best:\n    {_PUTS_DOWN.format('n.predict(B)')}"
    calls = [ask for ask, _ in codegen.asks_for_probabilities([wrote, could], 0)]
    assert ["n)" in call or "m)" in call for call in calls] == [True]
    assert "_asked_of := m)" in calls[0]
    assert "_asked_of := n)" in codegen.asks_for_probabilities([wrote, could], 1)[0][0]


def test_a_column_set_in_place_is_on_the_way_to_the_write() -> None:
    made = "out = pd.DataFrame()\nout['y'] = m.predict(B)\nout.note = one.predict(B)"
    cells = [made, "other = two.predict(B)", "out['y'].to_csv('predictions.csv', index=False)"]
    assert _asked(*cells) == (
        ["one.predict_proba(B)", "m.predict_proba(B)"],
        ["two.predict_proba(B)"],
    )


@pytest.mark.parametrize(
    ("said", "asked"),
    [
        ("search.fit(A, y).predict(B)", []),
        ("GridSearchCV(m, grid).fit(A, y).best_estimator_.predict(B)", []),
        ("lgb.train(params, rows).predict(B) > 0.5", []),
        ("made(3).predict(B)", []),
        ("meta.predict(np.c_[one.fit(A, y).predict_proba(B), two.predict_proba(B)])", []),
        ("Rounds(m).predict(B)", ["Rounds(m).predict_proba(B)", "old.predict_proba(B)"]),
        (
            "m.predict(StandardScaler().fit(A).transform(B))",
            ["m.predict_proba(StandardScaler().fit(A).transform(B))", "old.predict_proba(B)"],
        ),
        ("m.predict(ready(B))", ["m.predict_proba(ready(B))", "old.predict_proba(B)"]),
    ],
)
def test_a_model_that_is_trained_in_the_call_is_not_asked_and_nor_is_one_before_it(
    said: str, asked: list[str]
) -> None:
    """The one before it is another model, whose answers can be the same by chance. It made a
    column that every call here reads."""
    cells = [
        "def made(depth):\n    return Tree(depth).fit(A, y)\n"
        "def ready(rows):\n    return Imputer().fit(A).transform(rows)",
        "B['old'] = old.predict(B)",
    ]
    assert _asked(*cells, _PUTS_DOWN.format(said)) == (asked, [])
    no_write_seen = f"file = 'predictions.csv'\npd.Series({said}).to_csv(file)"
    assert _asked(*cells, no_write_seen) == ([], asked)


@pytest.mark.parametrize(
    "behind",
    [
        "m = Tree(9).fit(A, y)",
        "m.fit(A, y, sample_weight=w)",
        "m.set_params(depth=9)",
        "B = B[top]",
        "B['more'] = 1",
        "B.drop(columns=['a'], inplace=True)",
        "for m in others:\n    print(m.score(A, y))",
        "from kept import m",
    ],
)
def test_a_model_that_is_another_since_the_write_is_not_asked(behind: str) -> None:
    fits, writes = "m = Tree(3).fit(A, y)", _PUTS_DOWN.format("m.predict(B)")

    assert _asked(fits, writes, behind) == ([], [])
    assert _asked(fits, f"{writes}\n{behind}") == ([], [])
    assert _asked(fits, behind, writes) == (["m.predict_proba(B)"], [])
    assert _asked(fits, writes, "print([m for m in names], A.shape)") == (["m.predict_proba(B)"], [])


@pytest.mark.parametrize(
    ("code", "changed", "read"),
    [
        ("m = Tree(C=k).fit(A, y)", {"m"}, {"Tree", "k", "A", "y"}),
        ("m.fit(A, y)\nprint(m.score(A, y))", {"m"}, {"m", "A", "y", "print"}),
        ("steps['m'].fit(A, y)", {"steps"}, {"steps", "A", "y"}),
        ("n = n + 1", {"n"}, {"n"}),
        ("d.loc[rows, 'a'] = 1", {"d"}, {"d", "rows"}),
        ("d.drop(columns=drop, inplace=True)", {"d"}, {"d", "drop"}),
        ("d = X_train.copy()\nd['r'] = d['a'] / d['b']", {"d"}, {"X_train"}),
        ("X_train['r'] = 1", set(), {"X_train"}),
        ("import a.b\nfrom c import D as E", {"a", "E"}, set()),
        ("for c in cols:\n    print(c)", {"c"}, {"cols", "print"}),
        ("q = [c for c in cols if c in keep]", {"q"}, {"cols", "keep"}),
        ("def f(a):\n    b = a + k\n    return b\nz = f(2)", {"f", "z"}, {"k"}),
        ("rank(A)", {"best"}, {"rank", "A"}),
        ("submit(best())", set(), {"submit", "best"}),
        ("%matplotlib inline\nx = 1", {"x"}, {"get_ipython"}),
        ("this is no Python", set(), set()),
        ("return 3", set(), set()),
    ],
)
def test_what_a_cell_changes_and_what_it_reads(
    code: str, changed: set[str], read: set[str]
) -> None:
    assert (codegen.changes(code), codegen.reads(code)) == (changed, read)


def test_the_frames_every_cell_starts_with_are_those_the_prefix_sets() -> None:
    assert codegen.changes(codegen.RESET_INPUTS) == set()
    assert codegen._changed_by(codegen._statements(codegen.RESET_INPUTS)) == codegen._FRAMES


_SAFE = _PUTS_DOWN.format("m.predict(B)")


def test_how_far_a_cell_ran_is_told_in_whole_statements() -> None:
    code = "\n\na = 1\nb = dict(\n    x=1,\n    y=no,\n)\nfor c in d:\n    e = c\nprint(e)"
    assert [codegen.lines_that_ran(code, line) for line in range(3, 11)] == [
        (0, 3),
        *[(3, 7)] * 4,
        *[(7, 9)] * 2,
        (9, 10),
    ]
    assert codegen.lines_that_ran(code, 0) == (0, 0)
    assert codegen.lines_that_ran("this is no Python", 1) == (0, 0)


@pytest.mark.parametrize(
    ("code", "set_by_then", "trained"),
    [
        ("for c in grid:\n    m = Tree(c).fit(A, y)", {"c", "m"}, {"c", "m", "grid", "A", "y"}),
        ("m = Tree(9).fit(A, y)", set(), {"m", "A", "y"}),
        ("train(net, epochs=9)", set(), {"net"}),
        ("def f():\n    return g(1)", set(), {"f"}),
        ("", set(), set()),
    ],
)
def test_what_a_statement_that_did_not_end_can_have_changed(
    code: str, set_by_then: set[str], trained: set[str]
) -> None:
    assert codegen.half_done(code, training=False) == set_by_then
    assert codegen.half_done(code, training=True) == trained


@pytest.mark.parametrize(
    ("code", "stood", "lines"),
    [
        (f"m.fit(A, y)\n{_SAFE}\nsearch.fit(A, y)", 3, 2),
        (f"m.fit(A, y)\n{_SAFE}\nsearch.fit(A, y)", 0, 2),
        (f"\n\nm.fit(A, y)\n{_SAFE}\nsearch.fit(A, y)", 5, 4),
        ("m.fit(A, y)\npd.Series(\n    m.predict(B)\n).to_csv('predictions.csv')\nx = 1", 5, 4),
        # A better one that the search would have written, reached and not reached.
        (f"{_SAFE}\nsearch.fit(A, y)\nif search.best_score_ > s:\n    {_SAFE}\nq.fit(A)", 2, 1),
        (f"{_SAFE}\nsearch.fit(A, y)\nif search.best_score_ > s:\n    {_SAFE}\nq.fit(A)", 5, 4),
        (f"{_SAFE}\nsearch.fit(A, y)\nif search.best_score_ > s:\n    {_SAFE}\nq.fit(A)", 0, 1),
        (f"\n\n{_SAFE}\nsearch.fit(A, y)\n{_SAFE}", 4, 3),
        (f"{_SAFE}\nfor c in grid:\n    n = Tree(c).fit(A, y)\n    {_SAFE}\nprint(1)", 3, 4),
        (f"old = pd.read_csv('predictions.csv')\nm.fit(A, y)\n{_SAFE}\nq.fit(A)", 0, 3),
        ("m.fit(A, y)\nwith open('predictions.csv', 'w') as f:\n    f.write(said)\nq.fit(A)", 4, 3),
        ("print(open('predictions.csv').read())\nsubmit(f)\ng = fit(epochs=9)", 0, 2),
        (f"{_SAFE}\njobs = [pool.submit(score, c) for c in grid]", 2, 1),
        (f"def save(m):\n    {_SAFE}\nm.fit(A, y)\nsave(m)\nq.fit(A)", 5, 5),
        (
            "os.rename('predictions.csv', 'old.csv')\nm.fit(A, y)\n"
            "shutil.move('new.csv', 'predictions.csv')\nq.fit(A)",
            *(0, 3),
        ),
        ("%%time\nm.fit(A, y)\n" + _SAFE + "\nq.fit(A)", 4, 4),
        ("this is no Python", 0, 1),
    ],
    ids=[
        *("a search behind it", "nobody knows the line", "empty lines on top", "over three lines"),
        *("a second one not reached", "a second one reached", "nobody knows which of two"),
        *("a second one under empty lines", "a loop that writes"),
        *("a read before it", "an open file", "a photo's submit", "the submit of a pool"),
        "its own function",
        *("a file put in its place", "a magic", "no Python"),
    ],
)
def test_a_cell_counts_up_to_the_statement_that_wrote_the_answers(
    code: str, stood: int, lines: int
) -> None:
    """All of it does where nobody can see which statement that was."""
    assert codegen.lines_to_the_write(code, stood) == lines


@pytest.mark.parametrize(
    ("labels", "said", "rows", "gives"),
    [
        ([0, 1], [0, 1, 1, 0], [".9,.1", ".2,.8", ".4,.6", ".6,.4"], True),
        # One cut-off of its own, between .1 and .4.
        ([0, 1], [0, 1, 1, 1], [".9,.1", ".2,.8", ".4,.6", ".6,.4"], True),
        ([0, 1], [0, 1, 0, 1], [".9,.1", ".2,.8", ".4,.6", ".6,.4"], False),
        ([0, 1], [0, 1, 1, 0], [".9,.1", ".2,.8", ".6,.4", ".6,.4"], False),
        ([0, 1], [1, 0, 0, 1], [".9,.1", ".2,.8", ".4,.6", ".6,.4"], False),
        # No row of the other label tells where the cut-off was.
        ([0, 1], [0, 0, 0, 0], [".9,.1", ".8,.2", ".7,.3", ".6,.4"], True),
        ([0, 1], [0, 0, 0, 0], [".9,.1", ".2,.8", ".4,.6", ".6,.4"], False),
        (["yes", "no"], ["no", "yes", "yes", "no"], [".9,.1", ".2,.8", ".4,.6", ".6,.4"], True),
        ([0, 1], [0, 1, 1, 0], [".9,.1", ".2,.8", ".4,.6"], False),
        ([0, 1], [0, 1, 1, 0], [".1", ".8", ".6", ".4"], False),
        ([0, 1], [0, 1, 1, 0], ["a,b"] * 4, False),
        ([0, 1], [0, 0, 0, 0], ["nan,nan"] * 4, False),
        (["a", "b", "c"], ["a", "c", "b", "a"], [".5,.2,.3", "0,0,1", "0,1,0", "1,0,0"], True),
        (["a", "b", "c"], ["c", "c", "b", "a"], [".5,.2,.3", "0,0,1", "0,1,0", "1,0,0"], False),
        (["a", "b", "c"], ["a", "b", "b", "a"], ["1,0", "0,1", "0,1", "1,0"], False),
    ],
)
def test_probabilities_are_kept_only_where_they_say_the_very_answers(
    labels: list[Any], said: list[Any], rows: list[str], gives: bool
) -> None:
    train = pd.DataFrame({"a": range(20), "y": (labels * 20)[:20]})
    dataset = dataset_from_frames(train, train[:4], "y")
    probabilities, predictions = ("\n".join(map(str, x)).encode() for x in (rows, said))
    assert codegen.give_the_answers(probabilities, predictions, dataset) == gives
    assert not codegen.give_the_answers(None, predictions, dataset)
    assert not codegen.give_the_answers(probabilities, b"no\nlabel\nof\nit", dataset)


def test_a_file_the_coder_wrote_may_hold_the_last_of_two_labels_alone() -> None:
    train = pd.DataFrame({"a": range(20), "y": [0, 1] * 10})
    dataset, odds = dataset_from_frames(train, train[:4], "y"), b".1\n.8\n.6\n.4"
    assert codegen.give_the_answers(odds, b"0\n1\n1\n0", dataset, own=True)
    assert not codegen.give_the_answers(odds, b"1\n0\n0\n1", dataset, own=True)
    assert not codegen.give_the_answers(odds, b"0\n1\n1\n0", dataset)
    assert not codegen.give_the_answers(b"10\n80\n60\n40", b"0\n1\n1\n0", dataset, own=True)


def test_postamble_tuple_return_is_the_opt_in_proba_contract() -> None:
    script = codegen.assemble_script(_GOOD_FN)
    assert "isinstance(_out, tuple)" in script
    assert codegen.PROBABILITIES_CSV in script


# ─── coercion follows the metric's task ─────────────────────────────────────


def test_an_integer_regression_target_keeps_fractional_predictions(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": list(range(60)), "price": [100 + 7 * i for i in range(60)]})
    frame.to_csv(tmp_path / "prices.csv", index=False)
    ds = load_csv(tmp_path / "prices.csv", target="price", task="regression")
    assert ds.test_target.dtype.kind == "i"
    preds = "".join(f"{t + 0.9}\n" for t in ds.test_target.tolist()).encode()
    result = codegen.score_predictions(ds, preds, metric="rmse", experiment_id="e")
    assert result.metrics is not None
    assert result.metrics.primary_value == pytest.approx(0.9)
    truncated = "".join(f"{int(t + 0.9)}\n" for t in ds.test_target.tolist()).encode()
    floor = codegen.score_predictions(ds, truncated, metric="rmse", experiment_id="e")
    assert floor.metrics is not None
    assert floor.metrics.primary_value == 0.0


def test_integer_class_labels_still_coerce_to_the_class(tmp_path: Path) -> None:
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    preds = "".join(f"{float(t)}\n" for t in ds.test_target.tolist()).encode()
    result = codegen.score_predictions(ds, preds, metric="accuracy", experiment_id="e")
    assert result.metrics is not None
    assert result.metrics.primary_value == 1.0
    ints = pd.Series([1, 0], name="churn")
    assert codegen.read_predictions(["1.0", "0"], ints, task="classification") == [1, 0]
    with pytest.raises(codegen.PredictionsError, match=r"2 of 2 lines .* line 1 is '1\.7'"):
        codegen.read_predictions(["1.7", "0.2"], ints, task="classification")
    assert codegen.read_predictions(["1.7", "0.2"], ints, task="regression") == [1.7, 0.2]


# ─── a line of predictions.csv is an answer, or the file goes back ──────────


def _labelled(tmp_path: Path, labels: list[Any], metric: str) -> TabularDataset:
    """60 rows that hold `labels` in turn, 12 of them the holdout."""
    frame = pd.DataFrame({"x": range(60), "y": (labels * 60)[:60]})
    frame.to_csv(tmp_path / "data.csv", index=False)
    return load_csv(tmp_path / "data.csv", target="y", task=task_for_metric(metric))


@pytest.mark.parametrize("metric", ["f1 of 1", "average_precision of 1"])
def test_probabilities_in_predictions_csv_are_never_scored_as_labels(
    tmp_path: Path, metric: str
) -> None:
    """Average precision reads the other file, so a wrong f1 beside it went unseen."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    right = [0.97 if t else 0.03 for t in ds.test_target]
    both = "".join(f"{p}\n" for p in right).encode()
    result = codegen.score_predictions(
        ds, both, metric=metric, experiment_id="e", probabilities_csv=both
    )
    assert result.metrics is None
    assert result.artifacts == {}
    assert (
        f"predictions.csv holds probabilities, not labels: line 1 is {right[0]}. Write the "
        "label itself on every line, one of 0, 1, as model.predict gives it; probabilities "
        "go in probabilities.csv"
    ) in str(result.error)


@pytest.mark.parametrize(
    ("labels", "metric", "passes", "goes_back"),
    [
        pytest.param(
            [0, 1],
            "accuracy",
            {"1": 1, "1.0": 1, "True": 1, "true": 1, "0": 0, "0.0": 0, "False": 0},
            ["0.97", "0.5", "1.7", "2", "-1", "yes", "", "nan"],
            id="0/1",
        ),
        pytest.param(
            [False, True],
            "accuracy",
            {"True": True, "true": True, "False": False, "1": True, "0": False, "1.0": True},
            ["0.97", "2", "yes"],
            id="true/false",
        ),
        pytest.param(
            ["ironic", "not ironic"],
            "accuracy",
            {"ironic": "ironic", "not ironic": "not ironic"},
            ["not-ironic", "Ironic", "NOT IRONIC", "1", "0.97"],
            id="text",
        ),
        pytest.param(
            [1, 2, 3, 4, 5], "accuracy", {"3": 3, "3.0": 3}, ["3.7", "0", "6"], id="a rating 1 to 5"
        ),
        pytest.param(
            [0.5, 2.25, 100.0],
            "rmse",
            {"3.7": 3.7, "-12": -12.0, "0": 0.0, "1e3": 1000.0},
            ["nan", "inf", "-inf", "", "a lot"],
            id="a number",
        ),
    ],
)
def test_what_a_line_may_say_for_each_kind_of_target(
    tmp_path: Path, labels: list[Any], metric: str, passes: dict[str, Any], goes_back: list[str]
) -> None:
    ds = _labelled(tmp_path, labels, metric)
    lines = (list(passes) * ds.n_test)[: ds.n_test]

    def scored(lines: list[str]) -> Any:
        written = "\n".join(lines).encode()
        return codegen.score_predictions(ds, written, metric=metric, experiment_id="e")

    # repr, because 1 == 1.0 == True.
    read = json.loads(scored(lines).artifacts[codegen.ANSWERS_JSON])
    assert [repr(v) for v in read] == [repr(passes[line]) for line in lines]
    for line in goes_back:
        sent_back = scored([*lines[:2], line, *lines[3:]])
        assert sent_back.metrics is None, line
        assert "line 3 is" in str(sent_back.error), line


@pytest.mark.parametrize(
    ("labels", "task", "lines", "why"),
    [
        (
            [0, 1],
            "classification",
            ["0.04485973244276219", "0.9", "1", "0"],
            "predictions.csv holds probabilities, not labels: line 1 is 0.04485973244276219. "
            "Write the label itself on every line, one of 0, 1, as model.predict gives it; "
            "probabilities go in probabilities.csv",
        ),
        (
            [0, 1],
            "classification",
            ["1", "0", "2", "0"],
            "1 of 4 lines in predictions.csv are not a label of 'Churn': line 3 is '2'. "
            "Every line must be one of 0, 1",
        ),
        (
            [1.5, 2.5],
            "regression",
            ["1", "nan", "inf"],
            "2 of 3 lines in predictions.csv are not a number: line 2 is 'nan'. "
            "Every line must be one number",
        ),
        (
            [f"dish {i}" for i in range(10, 23)],
            "classification",
            ["dish 10", ""],
            "1 of 2 lines in predictions.csv are not a label of 'Churn': line 2 is empty. "
            "Every line must be one of dish 10, dish 11, dish 12, dish 13, dish 14, dish 15, "
            "dish 16, dish 17, dish 18, dish 19 and 3 more",
        ),
        (
            [" <=50K", " >50K"],
            "classification",
            [" >50K", "<=50K"],
            "1 of 2 lines in predictions.csv are not a label of 'Churn': line 2 is '<=50K'. "
            "Every line must be one of ' <=50K', ' >50K'",
        ),
        (
            ["leaves", "stays"],
            "classification",
            ["leaves ", "stays"],
            "1 of 2 lines in predictions.csv are not a label of 'Churn': line 1 is 'leaves '. "
            "Every line must be one of 'leaves', 'stays'",
        ),
        (
            ["leaves, now", "stays"],
            "classification",
            ["Leaves", "stays"],
            "1 of 2 lines in predictions.csv are not a label of 'Churn': line 1 is 'Leaves'. "
            "Every line must be one of 'leaves, now', 'stays'",
        ),
        (
            [0, 1],
            "classification",
            [" 0.9 ", "1"],
            "predictions.csv holds probabilities, not labels: line 1 is 0.9. Write the label "
            "itself on every line, one of 0, 1, as model.predict gives it; probabilities go in "
            "probabilities.csv",
        ),
        (
            ["leaves", "stays"],
            "classification",
            ["1", "0"],
            "2 of 2 lines in predictions.csv are not a label of 'Churn': line 1 is '1'. "
            "Every line must be one of leaves, stays",
        ),
    ],
    ids=[
        "probabilities",
        "no label",
        "no number",
        "past ten labels",
        "a label starts with a space",
        "a line ends with a space",
        "a label with a comma",
        "a probability between spaces",
        "a code for each word",
    ],
)
def test_a_file_that_goes_back_says_which_line_and_what_to_write(
    labels: list[Any], task: str, lines: list[str], why: str
) -> None:
    train = pd.Series(labels, name="Churn")
    with pytest.raises(codegen.PredictionsError) as refused:
        codegen.read_predictions(lines, train, task=task)
    assert str(refused.value) == why


@pytest.mark.parametrize(
    ("train", "held", "read"),
    [
        ([0, 1], ["0", "1", "unknown"], [0, 1]),
        ([True, False], ["True", "unknown"], [True, False]),
        (["no", "yes"], ["no", "yes"], ["no", "yes"]),
    ],
    ids=["numbers", "true/false", "words"],
)
def test_a_session_holds_the_labels_its_train_csv_reads_as(
    tmp_path: Path, train: list[Any], held: list[str], read: list[Any]
) -> None:
    """A word in the holdout makes the host hold both sides as text; the session reads
    train.csv alone."""
    for name, labels in (("fit", train), ("held", held)):
        rows = {"x": range(12), "y": [labels[i % len(labels)] for i in range(12)]}
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.csv", index=False)
    ds = load_split(tmp_path / "fit.csv", tmp_path / "held.csv", target="y")

    labels = codegen.session_labels(codegen._train_csv(ds), "y")

    # repr, because 1 == 1.0 == True.
    assert [repr(v) for v in labels] == [repr(v) for v in read]
    assert labels == codegen.kernel_train_frame(ds)["y"].unique().tolist()


def test_a_true_false_target_is_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The coder's file, and the one the floor writes when a session leaves none."""
    ds = _labelled(tmp_path, [False, True, False], "accuracy")
    assert ds.test_target.dtype == bool
    two_wrong = [not t if i < 2 else t for i, t in enumerate(ds.test_target)]
    monkeypatch.chdir(tmp_path)
    session = {"X_train": ds.train_features, "y_train": ds.train_target}
    exec(codegen.fallback_baseline("classification"), {**session, "X_holdout": ds.test_features})
    floor = (tmp_path / codegen.PREDICTIONS_CSV).read_text()

    for written in (pd.Series(two_wrong).to_csv(index=False, header=False), floor):
        result = codegen.score_predictions(
            ds, written.encode(), metric="accuracy", experiment_id="e"
        )
        assert result.metrics is not None, result.error
        said = [line == "True" for line in written.split()]
        assert result.metrics.primary_value == accuracy_score(ds.test_target, said)


def test_a_table_try_keeps_its_answers(tmp_path: Path) -> None:
    """Those and nothing else: never the holdout's own labels, and none from a failed try."""
    ds = load_csv(_classification_csv(tmp_path), target="churn")
    answers = [int(i % 3 == 0) for i in range(ds.n_test)]
    written = "".join(f"{a}\n" for a in answers).encode()
    result = codegen.score_predictions(ds, written, metric="f1 of 1", experiment_id="e")
    assert result.succeeded
    assert result.artifacts == {codegen.ANSWERS_JSON: json.dumps(answers)}

    short = codegen.score_predictions(ds, written[2:], metric="f1 of 1", experiment_id="e")
    unreadable = codegen.score_predictions(
        ds, b"9" + written[1:], metric="f1 of 1", experiment_id="e"
    )
    no_probabilities = codegen.score_predictions(ds, written, metric="roc_auc", experiment_id="e")
    for failed in (short, unreadable, no_probabilities):
        assert not failed.succeeded
        assert failed.artifacts == {}


@pytest.mark.parametrize(
    ("labels", "metric"),
    [
        ([0, 1], "f1 of 1"),
        ([1.0, 0.0], "f1 of 0.0"),
        ([True, False], "f1 of False"),
        (["yes, please", 'a "no"', " maybe"], "f1_macro"),
        ([1, 2, 3], "f1 of 2"),
        ([0.5, 2.25, 100.0], "rmse"),
    ],
    ids=["0/1", "0.0/1.0", "true/false", "text", "a rating", "a number"],
)
def test_kept_answers_score_again_to_the_same_number(
    tmp_path: Path, labels: list[Any], metric: str
) -> None:
    ds = _labelled(tmp_path, labels, metric)
    truth = ds.test_target.tolist()
    # Every fourth answer is the next label, so some are wrong and their places count.
    given = [labels[(labels.index(t) + (i % 4 == 0)) % len(labels)] for i, t in enumerate(truth)]
    written = pd.Series(given).to_csv(index=False, header=False).encode()
    result = codegen.score_predictions(ds, written, metric=metric, experiment_id="e")
    assert result.metrics is not None, result.error

    kept = json.loads(result.artifacts[codegen.ANSWERS_JSON])
    if metric == "rmse":
        again = root_mean_squared_error(truth, kept)
    elif metric == "f1_macro":
        again = f1_score(truth, kept, average="macro")
    else:
        label = next(v for v in labels if metric == f"f1 of {v}")
        again = f1_score(truth, kept, average=None, labels=[label])[0]
    assert result.metrics.primary_value == pytest.approx(again)
    assert [repr(v) for v in kept] == [repr(v) for v in given]


# ─── a cell never runs an installer (Sprint 4 Day 5) ─────────────────────────

_INSTALLER_CELLS = [
    "!pip install catboost",
    "%pip install -q catboost",
    "!uv pip install catboost",
    "%uv pip install catboost",
    "%conda install -y catboost",
    "%mamba install catboost",
    "%micromamba install catboost",
    "import sys\n!{sys.executable} -m pip install catboost",
    "out = !!pip install catboost",
    "%%bash\npip install catboost",
    "%%script bash\nconda install -y catboost",
    "%system pip install catboost",
    "for p in ['catboost']:\n    !pip install {p}",
    "import subprocess, sys\ncmd = [sys.executable, '-m', 'pip', 'install', 'catboost']\n"
    "subprocess.run(cmd, check=True)",
    "import subprocess, sys\nsubprocess.check_call(\n"
    "    [sys.executable, '-m', 'pip', 'install', 'catboost']\n)",
    'import subprocess, sys\nsubprocess.run(\n    ["uv", "pip", "install", "--python", '
    'sys.executable, "catboost"],\n    check=True,\n)',
    "from subprocess import run as r\nimport sys\nr([sys.executable, '-mpip', 'install', 'catboost'])",
    "import os\nos.system('conda install -y catboost')",
    "from os import system\nsystem('pip install catboost')",
    "import os, sys\nos.execv(sys.executable, [sys.executable, '-m', 'pip', 'install', 'x'])",
    "import pty\npty.spawn(['uv', 'pip', 'install', 'catboost'])",
    "import runpy, sys\nsys.argv = ['pip', 'install', 'catboost']\n"
    "runpy.run_module('pip', run_name='__main__')",
    "from pip._internal.cli.main import main\nmain(['install', 'catboost'])",
    "import importlib\nimportlib.import_module('pip._internal.cli.main').main(['install', 'x'])",
    "import ensurepip\nensurepip.bootstrap()",
    "ip = get_ipython()\nip.getoutput('uv pip install catboost')",
    "import asyncio\nawait asyncio.create_subprocess_exec('pip', 'install', 'catboost')",
    "import sys\nsys.modules['subprocess'].run(['uv', 'pip', 'install', 'x'])",
]

# Shapes a plain name check first let through, each of which really installed a package.
_EVASIONS = [
    "exec(\"import subprocess, sys\\nsubprocess.check_call([sys.executable, '-m', 'pip', "
    "'install', 'tabulate'])\")",
    'exec(\'from pip._internal.cli.main import main; main(["install", "tabulate"])\')',
    "from posix import system\nsystem('pip install tabulate')",
    "from IPython.utils.process import system\nsystem('pip install tabulate')",
    "from IPython.utils.process import getoutput\nprint(getoutput('uv pip install tabulate'))",
    "ip = get_ipython()\ngetattr(ip, 'system')('pip install tabulate')",
    "from asyncio import create_subprocess_exec\n"
    "proc = await create_subprocess_exec('pip', 'install', 'tabulate')\nawait proc.wait()",
    "!pipenv install tabulate",
    "!poetry add tabulate",
    "import platform\nplatform.os.system('pip install tabulate')",
    "from os import *\nsystem('pip install tabulate')",
    "!pdm add tabulate",
    "!rye add tabulate",
    "!pixi add tabulate",
    "%%capture\n!pip install tabulate",
    "%timeit -n1 __import__('os').system('pip install tabulate')",
    "cmd = 'pip install tabulate'\n!{cmd}",
]

_QUERY_CELLS = [
    "!pip list",
    "!pip show torch",
    "!pip freeze",
    "!conda list",
    "!pip --version",
    "!uv pip list",
    "import subprocess, sys\nprint(subprocess.run([sys.executable, '-m', 'pip', 'list'], "
    "capture_output=True, text=True).stdout)",
]

_HONEST_CELLS = [
    "from sklearn.pipeline import Pipeline\npipe = Pipeline([('m', None)])",
    "import os\nos.system('ls')",
    "!nvidia-smi",
    "X_train['uv'] = X_train['uv_index'] * 2",
    "import platform\nprint(platform.system(), X_train['uv'].mean())",
    "import subprocess\nprint(subprocess.run(['nproc'], capture_output=True).stdout)",
    "# do not pip install here\nprint(1)",
    "x = 'pip'\nprint(x)",
    "import shutil\nprint(shutil.which('uv'))",
    "import timm\nm = timm.create_model('resnet18', pretrained=True)",
    "%timeit sum(range(10))",
    "from platform import system\nprint(system(), X_train['uv'].mean())",
    "X_train['system'] = 1\nprint(X_train['uv'])",
    "fn = getattr(model, 'predict')\nprint(fn(X_holdout))",
    "exec('x = 1')",
    "print(eval(\"X_train['uv'].sum()\"))",
    "%%time\npreds = [ask(f'Is this text poetry or prose? {t}') for t in X_holdout['text']]",
    "%%capture\nlabels = ['black mamba', 'python', 'cobra']\nprint(labels)",
    "%matplotlib inline\nimport matplotlib.pyplot as plt\nplt.hist(X_train['uv'])",
    "%time m = X_train.groupby('conda').size()",
    "%timeit -n 3 X_train['uv'].sum()",
    "%load_ext autoreload\nprompt = 'Classify this poem vs poetry'",
    "!nvidia-smi\nprint(X_train['pip'].mean())",
    "print(X_train.system.value_counts(), X_train['uv'].mean())",
    "x = X_train.system\nprint(X_train['uv'].mean())",
]


@pytest.mark.parametrize("cell", _INSTALLER_CELLS + _EVASIONS)
def test_runs_installer_catches_every_installer_shape(cell: str) -> None:
    found = codegen.runs_installer(cell)
    assert found is not None
    assert not found.query


@pytest.mark.parametrize("cell", _QUERY_CELLS)
def test_a_cell_that_only_asks_what_is_installed_is_still_an_installer(cell: str) -> None:
    found = codegen.runs_installer(cell)
    assert found is not None
    assert found.query


@pytest.mark.parametrize("cell", _HONEST_CELLS)
def test_runs_installer_passes_near_misses(cell: str) -> None:
    assert codegen.runs_installer(cell) is None


def test_runs_installer_passes_every_harness_cell() -> None:
    harness = [
        codegen.session_preamble(),
        codegen.prompt_session_preamble(),
        codegen.RESET_INPUTS,
        codegen.prompt_cell_prefix(0.0),
        codegen.prompt_fallback_baseline(),
        *(
            codegen.fallback_baseline(t, with_proba=p)
            for t in ("classification", "regression")
            for p in (False, True)
        ),
    ]
    assert [codegen.runs_installer(c) for c in harness] == [None] * len(harness)


def test_an_import_name_that_is_another_project_on_pypi_maps_to_the_real_one() -> None:
    assert codegen.package_for_import("umap") == "umap-learn"
    assert codegen.package_for_import("imblearn.over_sampling") == "imbalanced-learn"
    assert codegen.package_for_import("tabulate") == "tabulate"


# ─── the image session's cells (sprint 4 Day 6) ───────────────────────────────


def test_the_image_preamble_is_valid_python_and_loads_torch_only_through_start() -> None:
    """The device variables are read at torch's static init, so `start()` must set them
    before the first import of torch, and nothing else may import it first."""
    import inspect

    from iterate.core import vision_session

    preamble = codegen.vision_session_preamble()
    compile(preamble, "<preamble>", "exec")
    assert "torch" not in preamble
    source = inspect.getsource(vision_session.start)
    assert source.index("set_device_env()") < source.index("import torch")


def test_the_image_cell_prefix_frees_the_device_before_it_resets_the_inputs() -> None:
    assert codegen.VISION_CELL_PREFIX.startswith("__import__('iterate.core.vision_session')")
    assert "begin_cell(globals())" in codegen.VISION_CELL_PREFIX.splitlines()[0]
    assert codegen.VISION_CELL_PREFIX.endswith(codegen.RESET_INPUTS)
    compile(codegen.VISION_CELL_PREFIX, "<prefix>", "exec")


def test_the_image_cell_prefix_is_a_no_op_before_the_preamble_has_run() -> None:
    """It is also the floor's prefix, and the floor can run after a `%reset -f`."""
    exec(compile(codegen.VISION_CELL_PREFIX, "<prefix>", "exec"), {})


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_the_image_floor_writes_a_submission_the_host_accepts(tmp_path: Path, task: str) -> None:
    """The floor fires when a session has lost the device or the clock, so it reads the
    three files and nothing else: no torch, no network, no fit."""
    import json

    from iterate.core.coder import _validate_predictions, _validate_probabilities

    labels = ["a", "a", "b"] * 4 if task == "classification" else [1.0, 2.0, 3.0] * 4
    pd.DataFrame({"image": [f"{i}.png" for i in range(12)], "label": labels}).to_csv(
        tmp_path / codegen.TRAIN_CSV, index=False
    )
    pd.DataFrame({"image": [f"h{i}.png" for i in range(5)]}).to_csv(
        tmp_path / codegen.HOLDOUT_CSV, index=False
    )
    meta = {
        "target": "label",
        "task": task,
        "classes": ["a", "b"] if task == "classification" else None,
    }
    (tmp_path / codegen.META_JSON).write_text(json.dumps(meta))

    import os

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        exec(compile(codegen.vision_fallback_baseline(), "<floor>", "exec"), {})
    finally:
        os.chdir(cwd)
    predictions = (tmp_path / codegen.PREDICTIONS_CSV).read_bytes()
    assert _validate_predictions(predictions, 5) is None
    if task == "classification":
        assert predictions.decode().split() == ["a"] * 5  # the most common training class
        probabilities = (tmp_path / codegen.PROBABILITIES_CSV).read_bytes()
        assert _validate_probabilities(probabilities, 5) is None
    else:
        assert [float(v) for v in predictions.decode().split()] == [2.0] * 5


def test_runs_installer_passes_every_image_harness_cell() -> None:
    harness = [
        codegen.vision_session_preamble(),
        codegen.VISION_CELL_PREFIX,
        codegen.vision_fallback_baseline(),
        codegen.IMPORT_WATCH,
    ]
    assert [codegen.runs_installer(c) for c in harness] == [None] * len(harness)


def test_the_notebook_setup_cell_writes_the_recipe_and_clears_the_last_run_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run All twice must behave the same both times: the session's own state file and
    the three submission files would otherwise carry the first pass into the second,
    where the keep-best guard reads them. The delivered model is not one of them."""
    import json

    from iterate.core.vision_session import SESSION_JSON

    stale = (
        SESSION_JSON,
        codegen.PREDICTIONS_CSV,
        codegen.PROBABILITIES_CSV,
        codegen.RECIPE_JSON,
        codegen.NETWORK_PT,
    )
    for name in stale:
        (tmp_path / name).write_text("left by an earlier Run All")
    (tmp_path / "best_model.pt").write_bytes(b"the delivered network")
    monkeypatch.chdir(tmp_path)

    cell = codegen.vision_notebook_setup({"backbone": "resnet18", "epochs": 3})
    assert codegen.runs_installer(cell) is None
    exec(compile(cell, "<setup>", "exec"), {})  # the cell a user runs

    assert [name for name in stale if (tmp_path / name).exists()] == []
    assert (tmp_path / "best_model.pt").read_bytes() == b"the delivered network"
    carried = json.loads((tmp_path / codegen.INCUMBENT_JSON).read_text())
    assert carried == {"backbone": "resnet18", "epochs": 3}
    # a second pass over a folder it already cleaned is a no-op, not an error
    exec(compile(cell, "<setup>", "exec"), {})


def test_the_notebook_setup_cell_without_a_recipe_still_clears_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / codegen.PREDICTIONS_CSV).write_text("a\n")
    monkeypatch.chdir(tmp_path)
    exec(compile(codegen.vision_notebook_setup(None), "<setup>", "exec"), {})
    assert not (tmp_path / codegen.PREDICTIONS_CSV).exists()
    assert not (tmp_path / codegen.INCUMBENT_JSON).exists()


# ─── the prompt session's helpers and the tuning spend (v0.7 Day 7) ──────────


class _UnpaidError(Exception):
    status_code = 402


def _prompt_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    run: str | None = None,
    **target: Any,
) -> tuple[dict[str, Any], TargetUnderTest, Path]:
    """The prompt preamble exec'd as a kernel runs it, in its own folder, with ``run``
    in the environment as the host puts it there."""
    dataset = comments(tmp_path)
    folder = prompt_folder(tmp_path / "kernel", dataset, tmp_path / "answers.db")
    under_test = TargetUnderTest(truth_of(dataset), **target)
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: under_test)
    if run is None:
        monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    else:
        monkeypatch.setenv(TUNING_RUN_ENV, run)
    monkeypatch.chdir(folder)
    keep_import_hooks(monkeypatch)
    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)
    return namespace, under_test, folder


def test_submit_prices_a_record_by_the_one_call_that_answered_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serving pays one call a record. A record asked again for an unusable reply was
    billed twice, and priced at that it would read as a dearer prompt."""
    dataset = comments(tmp_path / "data")
    first = str(dataset.test_features["text"].iloc[0])
    ns, under_test, folder = _prompt_session(
        tmp_path, monkeypatch, unusable={first: 1}, tokens=(100, 5)
    )

    ns["submit"](ns["BASE"])

    submitted = json.loads((folder / codegen.PROMPT_JSON).read_text())
    assert under_test.calls == dataset.n_test + 1
    assert submitted["records_measured"] == dataset.n_test
    assert submitted["tokens_in_per_record"] == 100.0
    assert submitted["tokens_out_per_record"] == 5.0
    assert submitted["tokens_paid_in"] == 100 * (dataset.n_test + 1)
    assert submitted["tokens_paid_out"] == 5 * dataset.n_test + 30
    # The try thrown away: what asking these records again pays beyond serving them.
    assert (submitted["tokens_retried_in"], submitted["tokens_retried_out"]) == (100, 30)


def test_a_resubmit_from_the_cache_measures_what_its_answers_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answers served from the cache kept their tokens, so the re-submit still has
    a price and pays nothing. The record that is never usable is cached too, at its
    last reply, so it is not billed a second time (call 4)."""
    dataset = comments(tmp_path / "data")
    never = str(dataset.test_features["text"].iloc[0])
    ns, under_test, folder = _prompt_session(
        tmp_path, monkeypatch, unusable={never: 1000}, tokens=(100, 5)
    )
    ns["submit"](ns["BASE"])
    before = under_test.calls

    ns["submit"](ns["BASE"])

    submitted = json.loads((folder / codegen.PROMPT_JSON).read_text())
    assert (before, under_test.calls - before) == (dataset.n_test + 2, 0)
    assert submitted["records_measured"] == dataset.n_test
    assert submitted["tokens_in_per_record"] == 100.0
    assert submitted["tokens_out_per_record"] == (5 * (dataset.n_test - 1) + 30) / dataset.n_test
    assert (submitted["tokens_paid_in"], submitted["tokens_paid_out"]) == (0, 0)
    assert (submitted["tokens_retried_in"], submitted["tokens_retried_out"]) == (0, 0)


def test_a_pass_whose_answers_came_with_no_token_count_measures_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reply that says nothing of what it cost is unknown, not free."""
    ns, _, folder = _prompt_session(tmp_path, monkeypatch, tokens=(0, 0))

    ns["submit"](ns["BASE"])

    submitted = json.loads((folder / codegen.PROMPT_JSON).read_text())
    assert submitted["records_measured"] == 0
    assert submitted["records_unmetered"] == 8
    assert submitted["tokens_in_per_record"] is None
    assert submitted["tokens_out_per_record"] is None


def test_a_session_counts_its_calls_into_the_run_the_host_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = open_ledger(tmp_path / "answers.db", cap=None)
    ns, _, _ = _prompt_session(tmp_path, monkeypatch, run=ledger.run)

    ns["ask"](ns["BASE"], ns["X_train"].head(3))
    ns["submit"](ns["BASE"])

    totals = ledger.totals()
    assert totals["requests"] == 3 + 8
    assert totals["usd"] == 11.0
    assert [(row["scope"], row["model"]) for row in totals["by_model"]] == [("ollama|", "fake-12b")]


def test_a_session_handed_no_run_counts_and_caps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delivered notebook run by hand: no run in its environment."""
    ledger = open_ledger(tmp_path / "answers.db", cap=0.5)
    ns, under_test, folder = _prompt_session(tmp_path, monkeypatch)

    ns["submit"](ns["BASE"])

    assert under_test.calls == 8
    assert ledger.totals()["requests"] == 0
    assert not (folder / codegen.TUNING_BUDGET_TXT).exists()


def test_a_pass_the_budget_stops_leaves_its_reason_and_tells_the_coder_to_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """$68 pays four $1 calls with the next one's $64 worst case and $1 in flight
    beside them; the fifth is never sent. Nothing is written as a submission, and the
    provider is not said to have missed anything."""
    ledger = open_ledger(tmp_path / "answers.db", cap=68.0)
    ns, under_test, folder = _prompt_session(tmp_path, monkeypatch, run=ledger.run)

    with pytest.raises(TuningBudgetSpent) as stopped:
        ns["submit"](ns["BASE"])

    why = "the tuning budget of $68 cannot pay for another call: $4.00 spent so far"
    assert under_test.calls == 4
    assert (folder / codegen.TUNING_BUDGET_TXT).read_text() == why
    assert type(stopped.value) is TuningBudgetSpent
    assert str(stopped.value) == (
        f"{why}; no more calls to the model can be made this session, so call the finish tool now"
    )
    for name in (codegen.NO_REPLY_TXT, codegen.PREDICTIONS_CSV, codegen.PROMPT_JSON):
        assert not (folder / name).exists(), name
    assert ledger.stopped() == ("tuning_budget", why)


@pytest.mark.parametrize(
    ("cap", "next_step"),
    [
        (5.0, "sample at most about 5 records, or submit now"),
        (0.5, "no sample fits what is left, so submit now or call the finish tool"),
    ],
)
def test_a_sample_too_big_for_what_is_left_is_refused_and_the_session_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: float, next_step: str
) -> None:
    """Refused before its first call, it stops nothing: a smaller sample, or the submit,
    may still be paid for, so no marker ends the session."""
    ledger = open_ledger(tmp_path / "answers.db", cap=cap)
    ns, under_test, folder = _prompt_session(tmp_path, monkeypatch, run=ledger.run)

    with pytest.raises(PassTooBig) as refused:
        ns["ask"](ns["BASE"], ns["X_train"].head(20))

    assert under_test.calls == 0
    assert "cannot pay for this pass: 20 calls at about $1.00 each" in str(refused.value)
    assert str(refused.value).endswith(f"; {next_step}")
    assert not (folder / codegen.TUNING_BUDGET_TXT).exists()
    assert ledger.stopped() is None


def test_a_submit_too_big_for_what_is_left_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A submit is the whole holdout, and cannot be made smaller."""
    ledger = open_ledger(tmp_path / "answers.db", cap=5.0)
    ns, under_test, folder = _prompt_session(tmp_path, monkeypatch, run=ledger.run)

    with pytest.raises(PassTooBig) as refused:
        ns["submit"](ns["BASE"])

    why = (
        "the tuning budget of $5 cannot pay for this pass: 8 calls at about $1.00 each; "
        "$5.00 is left"
    )
    assert under_test.calls == 0
    assert (folder / codegen.TUNING_BUDGET_TXT).read_text() == why
    assert str(refused.value) == (
        f"{why}; the tuning budget cannot pay for a submit of the holdout, so call the finish "
        "tool now"
    )


def test_a_providers_spend_limit_ends_the_pass_the_same_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no run to count against as well: the provider's own limit holds whether or
    not iterate counts."""
    ns, under_test, folder = _prompt_session(
        tmp_path, monkeypatch, fail=_UnpaidError("payment required")
    )

    with pytest.raises(ProviderSpendLimit) as stopped:
        ns["submit"](ns["BASE"])

    why = "the provider says this account's spend limit is reached (HTTP 402: payment required)"
    assert under_test.calls == 1
    assert (folder / codegen.TUNING_BUDGET_TXT).read_text() == why
    assert str(stopped.value) == (
        f"{why}; the provider takes no more calls from this account, so call the finish tool now"
    )
    assert not (folder / codegen.NO_REPLY_TXT).exists()


@pytest.mark.parametrize(("records", "note"), [(5, False), (4, True)])
def test_a_sample_leaves_the_note_only_past_one_record_in_five_unanswered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: int, note: bool
) -> None:
    """The note says the provider is why a session ended with no predictions, so it is
    left where a submit of the pass would be refused: 1 of 4 unanswered, not 1 of 5."""
    dataset = comments(tmp_path / "data")
    silent = {str(dataset.train_features["text"].iloc[0])}
    ns, _, folder = _prompt_session(tmp_path, monkeypatch, silent=silent)

    answers = ns["ask"](ns["BASE"], ns["X_train"].head(records))

    assert answers[0] == NO_REPLY
    assert (folder / codegen.NO_REPLY_TXT).exists() is note


@pytest.mark.parametrize(("silent", "refused"), [(1, False), (2, True)])
def test_a_submit_leaves_the_note_only_when_it_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: int, refused: bool
) -> None:
    """1 of the 8 held out records unanswered: the submit stands, records row 0 as never
    answered, and leaves no note. 2 of 8 is past one in five: the submit is refused, and
    the note is the refusal's own words."""
    dataset = comments(tmp_path / "data")
    held_out = [str(text) for text in dataset.test_features["text"]]
    ns, _, folder = _prompt_session(tmp_path, monkeypatch, silent=held_out[:silent])

    if refused:
        with pytest.raises(NoReplyError) as error:
            ns["submit"](ns["BASE"])
        assert (folder / codegen.NO_REPLY_TXT).read_text() == str(error.value)
        assert str(error.value).endswith("more than one in five is too many to score")
    else:
        ns["submit"](ns["BASE"])
        assert json.loads((folder / codegen.PROMPT_JSON).read_text())["no_reply_rows"] == [0]
    assert (folder / codegen.NO_REPLY_TXT).exists() is refused


def test_the_run_token_is_not_a_variable_the_coder_sees() -> None:
    """The namespace listing shows every plain value a cell defines."""
    preamble = codegen.prompt_session_preamble()
    assert "TUNING_RUN_ENV as _TUNING_RUN_ENV" in preamble
    assert "run=os.environ.get(_TUNING_RUN_ENV)" in preamble


# ─── the ranked sample (v0.7 Day 8) ───────────────────────────────────────────

_REVIEW_TASK = "Say whether the review is positive."
_REVIEW_LABELS = ["neg", "pos"]


def _review(i: int) -> str:
    # Zero-padded and closed by words, so no record's text sits inside another's.
    return f"review {i:04d} of the film"


def _review_truth(i: int) -> str:
    return "pos" if i % 2 == 0 else "neg"


def _flip(answer: str) -> str:
    return "neg" if answer == "pos" else "pos"


class _ByPrompt:
    """The model under test, answering by system message. BASE is right except on
    every fifth review; a system message in ``rules`` answers as its rule says. Each call
    moves ``ticks`` on by ``seconds``, a clock the session can be handed."""

    def __init__(self) -> None:
        self.rules: dict[str, Any] = {}
        self.asked: list[tuple[str, int]] = []
        self.sent: list[tuple[float | None, int | None]] = []
        self.seconds = 0.0
        self.ticks = 0.0

    @property
    def model(self) -> str:
        return "fake-12b"

    def chat(
        self,
        messages: list[Any],
        *,
        tools: list[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall, Usage

        system, text = str(messages[0].content), str(messages[-1].content)
        i = int(re.search(r"review (\d+)", text).group(1))  # type: ignore[union-attr]
        self.asked.append((system, i))
        self.sent.append((temperature, max_tokens))
        self.ticks += self.seconds
        rule = self.rules.get(system)
        if rule is not None:
            answer = rule(i)
        else:
            answer = _flip(_review_truth(i)) if i % 5 == 0 else _review_truth(i)
        if isinstance(answer, ChatResponse):
            return answer
        return ChatResponse(
            model="fake-12b",
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": answer})],
            usage=Usage(prompt_tokens=100, completion_tokens=1),
        )

    def asked_by(self, system: str) -> list[int]:
        return [i for s, i in self.asked if s == system]


def _rank_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int = 1000,
    settings: dict[str, Any] | None = None,
    cap: float | None = None,
    kernel: str = "kernel",
    truth: Any = _review_truth,
    metric: str = "accuracy",
    extra: dict[str, Any] | None = None,
    cell_seconds: float | None = None,
    session_seconds: float | None = None,
    holdout: int = 20,
) -> tuple[dict[str, Any], _ByPrompt, Path]:
    """A kernel folder of ``rows`` training reviews, half positive, and ``holdout`` held
    out, its answers cached beside the folder. ``extra`` adds columns, each a value of the
    row. ``cell_seconds`` and ``session_seconds`` are the limits, read on the model's own
    clock."""
    from iterate.core.prompting import baseline_prompt

    folder = tmp_path / kernel
    folder.mkdir()
    more = extra or {}

    def columns(ids: range) -> dict[str, list[Any]]:
        return {"text": [_review(i) for i in ids]} | {
            name: [value(i) for i in ids] for name, value in more.items()
        }

    pd.DataFrame({**columns(range(rows)), "label": [truth(i) for i in range(rows)]}).to_csv(
        folder / codegen.TRAIN_CSV, index=False
    )
    pd.DataFrame(columns(range(rows, rows + holdout))).to_csv(
        folder / codegen.HOLDOUT_CSV, index=False
    )
    meta: dict[str, Any] = {
        "target": "label",
        "task": _REVIEW_TASK,
        "features": ["text", *more],
        "labels": sorted({truth(i) for i in range(rows)}),
        "metric": metric,
        "family": "prompt",
        "task_kind": "classification",
        "numeric_range": None,
        "median": None,
        "target_backend": "ollama",
        "target_model": "fake-12b",
        "target_base_url": None,
        "cache_path": str(tmp_path / "answers.db"),
        "max_workers": 1,
        "baseline_prompt": baseline_prompt(_REVIEW_TASK, _REVIEW_LABELS).as_dict(),
    }
    if metric != "accuracy":
        values = [float(truth(i)) for i in range(rows)]
        meta.update(
            labels=None,
            task_kind="regression",
            numeric_range=[min(values), max(values)],
            median=sorted(values)[rows // 2],
        )
    if settings is not None:
        meta["target_settings"] = settings
    if cell_seconds is not None:
        meta["cell_timeout"] = cell_seconds
    if session_seconds is not None:
        meta["session_seconds"] = session_seconds
    (folder / codegen.META_JSON).write_text(json.dumps(meta))
    model = _ByPrompt()
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: model)
    if cap is None:
        monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    else:
        monkeypatch.setenv(TUNING_RUN_ENV, open_ledger(tmp_path / "answers.db", cap=cap).run)
    monkeypatch.chdir(folder)
    keep_import_hooks(monkeypatch)
    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)
    if cell_seconds is not None:
        namespace["_monotonic"] = lambda: model.ticks
    return namespace, model, folder


def _variant(ns: dict[str, Any], model: _ByPrompt, name: str, rule: Any) -> Any:
    from iterate.core.prompting import Prompt

    model.rules[name] = rule
    return Prompt(system=name, user_template=ns["BASE"].user_template)


def _sample_ids(ns: dict[str, Any], size: int) -> list[int]:
    return [int(str(t).split()[1]) for t in ns["X_train"].iloc[ns["_order"][:size]]["text"]]


def _board(folder: Path) -> list[dict[str, Any]]:
    lines = (folder / codegen.BOARD_JSONL).read_text().splitlines()
    return [json.loads(line) for line in lines]


def _base_right(ns: dict[str, Any], size: int) -> float:
    """BASE's accuracy on the first ``size`` rows of the order: wrong on every fifth."""
    ids = _sample_ids(ns, size)
    return sum(1 for i in ids if i % 5) / len(ids)


def _last(capsys: pytest.CaptureFixture[str], count: int = 1) -> list[str]:
    return capsys.readouterr().out.splitlines()[-count:]


def _silent_on(ids: set[int]) -> Any:
    """A rule that answers every review right but those in ``ids``, which get no reply on
    any try."""

    def rule(i: int) -> str:
        if i in ids:
            raise RuntimeError("503")
        return _review_truth(i)

    return rule


def _note(folder: Path) -> str | None:
    path = folder / codegen.NO_REPLY_TXT
    return path.read_text() if path.exists() else None


def test_the_sample_is_drawn_and_checked_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)

    out = capsys.readouterr().out
    assert (ns["_base_n"], ns["_check_n"]) == (100, 200)
    assert len(ns["SAMPLE"]) == len(ns["SAMPLE_TRUTH"]) == 100
    assert list(ns["SAMPLE_TRUTH"].value_counts()) == [50, 50]
    # The few-shot pool is every row past the check, never one that can be measured.
    assert len(ns["EXAMPLES"]) == len(ns["EXAMPLES_TRUTH"]) == 800
    assert set(ns["EXAMPLES"].index).isdisjoint(ns["X_train"].index[ns["_order"][:200]])
    assert "sample check: 100 of 1000 training rows; label shares within 0 points" in out
    assert "sample check warning" not in out
    assert (
        "SAMPLE: 100 training rows every prompt is ranked on; best() checks the top 2 on 200 "
        "rows; EXAMPLES: 800 rows for few-shot examples, never measured"
    ) in out
    assert model.asked == []


def test_rank_asks_the_base_sample_and_never_more_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A variant two records apart from BASE, the call that used to grow both prompts,
    is asked on the base sample alone, and BASE is asked nothing for it."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    base = ns["BASE"].system
    near = _variant(ns, model, "a near tie", _close_rule(ns))
    loser = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))

    assert ns["rank"](ns["BASE"]) == pytest.approx(0.81)
    assert ns["rank"](near) == pytest.approx(0.81)
    assert ns["rank"](loser) == pytest.approx(0.0)

    sample = sorted(_sample_ids(ns, 100))
    for system in (base, "a near tie", "always wrong"):
        assert sorted(model.asked_by(system)) == sample, system
    assert _last(capsys, 3) == [
        "sample score 0.8100 for BASE on 100 records; 1st of 1 ranked so far",
        "sample score 0.8100 for v1 on 100 records; 2nd of 2 ranked so far",
        "sample score 0.0000 for v2 on 100 records; 3rd of 3 ranked so far",
    ]


def _close_rule(ns: dict[str, Any]) -> Any:
    """BASE's answers, except one record BASE got right is answered wrong and one it got
    wrong is answered right: the same score, two records apart."""
    sample = _sample_ids(ns, 100)
    right = next(i for i in sample if i % 5)
    wrong = next(i for i in sample if not i % 5)

    def rule(i: int) -> str:
        base = _flip(_review_truth(i)) if i % 5 == 0 else _review_truth(i)
        return _flip(base) if i in (right, wrong) else base

    return rule


def test_a_variant_ranked_before_base_is_asked_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    winner = _variant(ns, model, "always right", _review_truth)

    assert ns["rank"](winner) == pytest.approx(1.0)

    assert model.asked_by(ns["BASE"].system) == []
    assert _last(capsys) == ["sample score 1.0000 for v1 on 100 records; 1st of 1 ranked so far"]


def test_a_prompt_ranked_again_keeps_its_name_and_costs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    asked = len(model.asked)

    assert ns["rank"](winner) == pytest.approx(1.0)
    assert ns["rank"](ns["BASE"]) == pytest.approx(0.81)

    assert len(model.asked) == asked
    assert _last(capsys, 2) == [
        "sample score 1.0000 for v1 on 100 records; 1st of 2 ranked so far",
        "sample score 0.8100 for BASE on 100 records; 2nd of 2 ranked so far",
    ]


def test_best_asks_only_the_top_2_and_only_the_rows_it_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    base = ns["BASE"].system
    first = _variant(ns, model, "always right", _review_truth)
    third = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))
    for prompt in (ns["BASE"], first, third):
        ns["rank"](prompt)
    asked = len(model.asked)

    assert ns["best"]() == first

    grown = sorted(set(_sample_ids(ns, 200)) - set(_sample_ids(ns, 100)))
    new = model.asked[asked:]
    assert sorted(i for s, i in new if s == base) == grown
    assert sorted(i for s, i in new if s == "always right") == grown
    assert [i for s, i in new if s == "always wrong"] == []
    assert _last(capsys) == [
        f"best: top 2 checked on 200 records: v1 1.0000, BASE {_base_right(ns, 200):.4f}; v1 wins"
    ]
    # Every answer it needs is held now: asked again, it makes no call.
    assert ns["best"]() == first
    assert len(model.asked) == asked + 200


def test_the_winner_on_the_cap_is_returned_when_it_was_2nd_on_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    sample = set(_sample_ids(ns, 100))
    misses = sorted(sample)[:10]
    early = _variant(
        ns,
        model,
        "right on the sample only",
        lambda i: _review_truth(i) if i in sample else _flip(_review_truth(i)),
    )
    steady = _variant(
        ns,
        model,
        "right past the sample",
        lambda i: _flip(_review_truth(i)) if i in misses else _review_truth(i),
    )
    for prompt in (ns["BASE"], early, steady):
        ns["rank"](prompt)
    assert _last(capsys) == ["sample score 0.9000 for v2 on 100 records; 2nd of 3 ranked so far"]

    assert ns["best"]() == steady

    assert _last(capsys) == ["best: top 2 checked on 200 records: v2 0.9500, v1 0.5000; v2 wins"]
    assert len(model.asked_by(ns["BASE"].system)) == 100


def test_a_tie_on_the_cap_keeps_base_even_ranked_after_its_twin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    twin = _variant(
        ns,
        model,
        "BASE in other words",
        lambda i: _flip(_review_truth(i)) if i % 5 == 0 else _review_truth(i),
    )
    ns["rank"](twin)
    ns["rank"](ns["BASE"])
    assert _last(capsys) == ["sample score 0.8100 for BASE on 100 records; 1st of 2 ranked so far"]

    assert ns["best"]() == ns["BASE"]

    score = f"{_base_right(ns, 200):.4f}"
    assert _last(capsys) == [
        f"best: top 2 checked on 200 records: BASE {score}, v1 {score}; a tie keeps BASE"
    ]


def test_a_tie_between_two_variants_keeps_the_one_ranked_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    first = _variant(ns, model, "right, said one way", _review_truth)
    second = _variant(ns, model, "right, said another way", _review_truth)
    for prompt in (ns["BASE"], first, second):
        ns["rank"](prompt)

    assert ns["best"]() == first

    assert _last(capsys) == [
        "best: top 2 checked on 200 records: v1 1.0000, v2 1.0000; a tie keeps v1"
    ]
    assert len(model.asked_by(ns["BASE"].system)) == 100


def test_with_one_variant_the_top_2_are_base_and_that_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    loser = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))
    ns["rank"](ns["BASE"])
    ns["rank"](loser)

    assert ns["best"]() == ns["BASE"]

    cap = sorted(_sample_ids(ns, 200))
    assert sorted(model.asked_by(ns["BASE"].system)) == cap
    assert sorted(model.asked_by("always wrong")) == cap
    assert _last(capsys) == [
        f"best: top 2 checked on 200 records: BASE {_base_right(ns, 200):.4f}, v1 0.0000; BASE wins"
    ]


def test_best_ranks_base_first_when_the_session_never_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](winner)
    capsys.readouterr()

    assert ns["best"]() == winner

    assert _last(capsys, 2) == [
        "sample score 0.8100 for BASE on 100 records; 2nd of 2 ranked so far",
        f"best: top 2 checked on 200 records: v1 1.0000, BASE {_base_right(ns, 200):.4f}; v1 wins",
    ]
    assert sorted(model.asked_by(ns["BASE"].system)) == sorted(_sample_ids(ns, 200))


def test_best_with_only_base_ranked_is_base_and_asks_nothing_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    ns["rank"](ns["BASE"])

    assert ns["best"]() == ns["BASE"]

    assert _last(capsys) == ["best: only BASE is ranked, so this is BASE"]
    assert len(model.asked) == 100


def test_best_before_any_rank_is_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch)

    assert ns["best"]() == ns["BASE"]
    assert "nothing is ranked yet" in capsys.readouterr().out
    assert model.asked == []


def test_bases_rows_up_to_the_cap_are_paid_once_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second session's check asks only its fresh variant past the sample: BASE's
    answers to the cap are in the answer cache from the first."""
    first, model, _ = _rank_session(tmp_path, monkeypatch, kernel="session-1")
    first["rank"](first["BASE"])
    first["rank"](_variant(first, model, "always right", _review_truth))
    first["best"]()
    second, again, _ = _rank_session(tmp_path, monkeypatch, kernel="session-2")
    loser = _variant(second, again, "always wrong", lambda i: _flip(_review_truth(i)))
    capsys.readouterr()

    assert second["rank"](second["BASE"]) == pytest.approx(0.81)
    second["rank"](loser)
    assert second["best"]() == second["BASE"]

    assert again.asked_by(second["BASE"].system) == []
    assert sorted(again.asked_by("always wrong")) == sorted(_sample_ids(second, 200))
    assert second["_order"] == first["_order"]


def test_cached_rows_take_no_room_in_a_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second session's BASE is cached to the check rows: only the loser's 100 new rows
    are weighed against the 115 calls a 150 s cell holds, so the check ends in one cell."""
    first, model, _ = _rank_session(tmp_path, monkeypatch, kernel="session-1")
    first["rank"](first["BASE"])
    first["rank"](_variant(first, model, "always right", _review_truth))
    first["best"]()
    second, again, _ = _rank_session(tmp_path, monkeypatch, kernel="session-2", cell_seconds=150.0)
    again.seconds = 1.0
    loser = _variant(second, again, "always wrong", lambda i: _flip(_review_truth(i)))
    second["rank"](second["BASE"])
    second["rank"](loser)
    second["_cell_began"] = again.ticks

    assert second["best"]() == second["BASE"]

    assert again.asked_by(second["BASE"].system) == []
    assert again.ticks - second["_cell_began"] == 100


def test_a_check_the_budget_cannot_pay_compares_the_top_2_on_the_rows_both_got(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """$280 pays BASE's 100 and the variant's 100 beside the room for the call in flight;
    the next rows are refused before a call, and the session goes on."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cap=280.0)
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)

    assert ns["best"]() == winner

    stopped, line = _last(capsys, 2)
    assert len(model.asked) == 200
    assert stopped.startswith(
        "best: the tuning budget stopped the check at 100 records, so the submit keeps what is "
        "left (the tuning budget of $280 cannot pay for this pass: 100 calls and 120 more after "
        "it at about $1.00 each"
    )
    assert line == "best: top 2 checked on 100 records: v1 1.0000, BASE 0.8100; v1 wins"
    assert not (folder / codegen.TUNING_BUDGET_TXT).exists()
    assert _board(folder)[-1]["stopped"] == "tuning budget"


def test_a_rank_the_budget_cannot_start_says_what_it_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cap=50.0)

    with pytest.raises(PassTooBig) as refused:
        ns["rank"](ns["BASE"])

    assert model.asked == []
    assert str(refused.value).endswith("; rank needs about 100 calls; submit what you have")
    assert "cannot pay for this pass: 100 calls at about $1.00 each" in str(refused.value)
    assert not (folder / codegen.TUNING_BUDGET_TXT).exists()


def test_best_stops_before_the_cells_time_limit_and_the_next_best_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each call takes a second on the model's clock. A 150 s cell runs 135 calls past its
    tenth spare, and the cell that ends the check keeps 20 s for submit's 20 holdout
    records, so it holds 115. This cell asks the other 85: 42 rows of each of the top 2
    and one more of the leader's. The next best() asks only the rows still missing."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    model.seconds = 1.0
    base = ns["BASE"].system
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    ns["_cell_began"] = model.ticks

    with pytest.raises(TimeoutError, match=r"stopped at 142 records, .*send the same cell again"):
        ns["best"]()

    (stopped,) = _last(capsys)
    assert stopped == (
        "best: time ran out at 142 records; send the same cell again to finish, the answers "
        "so far are cached"
    )
    assert codegen.GOES_ON in stopped
    assert model.ticks - ns["_cell_began"] == 85
    assert sorted(model.asked_by(base)) == sorted(_sample_ids(ns, 142))
    assert sorted(model.asked_by("always right")) == sorted(_sample_ids(ns, 143))
    assert [row["kind"] for row in _board(folder)] == ["rank", "rank"]

    ns["_cell_began"] = model.ticks
    assert ns["best"]() == winner

    assert model.ticks - ns["_cell_began"] == 115
    for system in (base, "always right"):
        assert sorted(model.asked_by(system)) == sorted(_sample_ids(ns, 200)), system
    assert _last(capsys)[0].startswith("best: top 2 checked on 200 records: v1 1.0000, BASE ")


def test_a_cell_the_harness_never_stamped_has_no_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delivered notebook run by hand: meta.json names the limit, and no cell began."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch, cell_seconds=1.0)
    model.seconds = 1.0
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)

    assert ns["best"]() == winner
    assert len(model.asked) == 400


def _restarted(model: _ByPrompt, *, clock: bool = False) -> dict[str, Any]:
    """The kernel replaced under the session: a fresh namespace, the same folder and cache."""
    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)
    if clock:
        namespace["_monotonic"] = lambda: model.ticks
    return namespace


@pytest.mark.parametrize(
    ("rows", "base", "check", "examples"),
    [(150, 100, 150, 0), (960, 100, 200, 760), (3000, 300, 600, 2400)],
)
def test_the_sample_is_10_percent_or_100_and_the_check_twice_that(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rows: int,
    base: int,
    check: int,
    examples: int,
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch, rows=rows)

    assert (ns["_base_n"], ns["_check_n"], len(ns["EXAMPLES"])) == (base, check, examples)
    assert len(ns["SAMPLE"]) == base
    assert set(ns["EXAMPLES"].index).isdisjoint(ns["X_train"].index[ns["_order"][:check]])
    assert f"best() checks the top 2 on {check} rows" in capsys.readouterr().out
    assert model.asked == []


def test_the_check_asks_the_top_2_on_a_second_chunk_the_size_of_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """3,000 training rows: every prompt on 300, the top 2 on the next 300 too."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch, rows=3000)
    winner = _variant(ns, model, "always right", _review_truth)
    loser = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))
    for prompt in (ns["BASE"], winner, loser):
        ns["rank"](prompt)

    assert ns["best"]() == winner

    for system in (ns["BASE"].system, "always right"):
        assert sorted(model.asked_by(system)) == sorted(_sample_ids(ns, 600)), system
    assert sorted(model.asked_by("always wrong")) == sorted(_sample_ids(ns, 300))
    assert _last(capsys)[0].startswith("best: top 2 checked on 600 records: v1 1.0000, BASE ")


def test_after_a_kernel_restart_best_checks_the_sessions_own_top_2_from_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ranks come back from board.jsonl and the answers from the cache, so a re-sent
    submit(best()) submits the winner, not BASE, and asks nothing again."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    winner = _variant(ns, model, "always right", _review_truth)
    loser = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))
    for prompt in (ns["BASE"], winner, loser):
        ns["rank"](prompt)
    ns["best"]()
    asked = len(model.asked)
    capsys.readouterr()

    again = _restarted(model)

    out = capsys.readouterr().out
    assert "ranked earlier this session, kept from board.jsonl: v1, BASE, v2" in out
    assert again["best"]() == winner
    assert len(model.asked) == asked
    assert _last(capsys)[0].startswith("best: top 2 checked on 200 records: v1 1.0000, BASE ")
    newer = _variant(again, model, "newer", _review_truth)
    again["rank"](newer)
    assert _last(capsys) == ["sample score 1.0000 for v3 on 100 records; 2nd of 4 ranked so far"]
    assert [row["name"] for row in _board(folder)] == ["BASE", "v1", "v2", "v1", "v1", "v3"]


def test_after_a_restart_a_check_the_cache_holds_needs_no_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The new kernel holds nothing, but the cache holds the top 2's check rows: with the
    cell all but spent, best() still answers from them rather than stopping for time."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    winner = _variant(ns, model, "always right", _review_truth)
    for prompt in (ns["BASE"], winner):
        ns["rank"](prompt)
    ns["best"]()
    again = _restarted(model, clock=True)
    model.seconds = 1.0
    again["rank"](_variant(again, model, "always wrong", lambda i: _flip(_review_truth(i))))
    asked = len(model.asked)
    again["_cell_began"] = model.ticks - 140

    assert again["best"]() == winner

    assert len(model.asked) == asked
    assert _last(capsys)[0].startswith("best: top 2 checked on 200 records: v1 1.0000, BASE ")


def test_rank_stops_before_the_cells_time_limit_and_goes_on_after_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second a call in a 60 s cell: 2 calls to measure the rate, then 52 more fit
    beside a tenth spare. The rank sent again in a new kernel asks only the other 46."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cell_seconds=60.0)
    model.seconds = 1.0
    ns["_cell_began"] = model.ticks

    with pytest.raises(TimeoutError, match=r"stopped at 54 of 100 records, .*same cell again"):
        ns["rank"](ns["BASE"])

    (stopped,) = _last(capsys)
    assert stopped == (
        "rank: time ran out at 54 of 100 records for BASE; send the same cell again to "
        "finish, the answers so far are cached"
    )
    assert codegen.GOES_ON in stopped
    assert not (folder / codegen.BOARD_JSONL).exists()

    again = _restarted(model, clock=True)
    again["_cell_began"] = model.ticks
    assert again["rank"](again["BASE"]) == pytest.approx(0.81)

    assert sorted(model.asked_by(ns["BASE"].system)) == sorted(_sample_ids(ns, 100))
    assert _last(capsys) == ["sample score 0.8100 for BASE on 100 records; 1st of 1 ranked so far"]


def test_near_the_sessions_end_rank_and_best_decide_on_the_rows_they_have(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 200 s session at a second a call keeps a tenth of the cell. The 20-record submit
    fits in the cell after it, so the session keeps nothing for it: BASE's 100 fit, the
    variant gets 40, and best() asks nothing more."""
    ns, model, folder = _rank_session(
        tmp_path, monkeypatch, cell_seconds=600.0, session_seconds=200.0
    )
    model.seconds = 1.0
    winner = _variant(ns, model, "always right", _review_truth)
    ns["_cell_began"] = model.ticks
    ns["rank"](ns["BASE"])

    assert ns["rank"](winner) == pytest.approx(1.0)
    assert _last(capsys) == [
        "sample score 1.0000 for v1 on 40 records, not all 100: the session's time is nearly "
        "out and the rest is kept for the submit; 1st of 2 ranked so far"
    ]
    asked = len(model.asked)

    assert ns["best"]() == winner

    assert len(model.asked) == asked
    assert _last(capsys, 2) == [
        "best: the session's time is nearly out and the rest is kept for the submit, so the "
        "top 2 are compared on the records both have",
        f"best: top 2 checked on 40 records: v1 1.0000, BASE {_base_right(ns, 40):.4f}; v1 wins",
    ]
    assert _board(folder)[-1]["stopped"] == "time"


def _sent_until_done(
    ns: dict[str, Any], model: _ByPrompt, cell: str, used: float = 0.0
) -> tuple[list[float], float]:
    """The coder's way with a cell that stops for time: sent again, each time stamped with
    when it began and the session's kernel seconds before it, until it ends. The seconds
    each send took on the model's clock, and the session's seconds after the last."""
    spent: list[float] = []
    while len(spent) < 50:
        ns["_cell_began"], ns["_session_used"] = model.ticks, used
        try:
            exec(cell, ns)
        except TimeoutError:
            spent.append(model.ticks - ns["_cell_began"])
            used += spent[-1]
            continue
        spent.append(model.ticks - ns["_cell_began"])
        return spent, used + spent[-1]
    raise AssertionError(f"still stopping for time after {len(spent)} cells")


def test_best_keeps_room_for_the_submit_only_in_the_cell_that_ends_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """6 s a call in a 150 s cell runs 22 calls, and the 20-record submit's 120 s leave the
    last cell 2 beside it: the check's 200 calls take 9 cells of 22 and then the last."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    model.seconds = 6.0
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    asked = len(model.asked)

    spent, _ = _sent_until_done(ns, model, "submit(best())")

    assert spent == [22 * 6.0] * 9 + [2 * 6.0 + 120.0]
    assert len(model.asked) == asked + 200 + 20
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == "always right"
    assert "submit after it" not in capsys.readouterr().out


def test_a_submit_that_nearly_fills_a_cell_takes_the_cells_the_work_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """960 training rows and 165 held out at 3.2 s a call: the submit's 528 s leave 3 calls
    beside it in a 600 s cell, so the check's 200 calls and the submit take 3 cells, not
    one cell for every call or two."""
    ns, model, folder = _rank_session(
        tmp_path,
        monkeypatch,
        rows=960,
        holdout=165,
        cell_seconds=codegen.PROMPT_CELL_SECONDS,
        session_seconds=codegen.PROMPT_SESSION_SECONDS,
    )
    model.seconds = 3.2
    ns["G"] = _variant(ns, model, "always right", _review_truth)
    _, used = _sent_until_done(ns, model, "rank(BASE)")
    _, used = _sent_until_done(ns, model, "rank(G)", used)

    spent, _ = _sent_until_done(ns, model, "submit(best())", used)

    assert len(spent) == 3
    assert max(spent) <= 0.9 * codegen.PROMPT_CELL_SECONDS
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == "always right"
    assert "best: top 2 checked on 200 records: v1 1.0000" in capsys.readouterr().out


def _big_holdout_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holdout: int
) -> tuple[dict[str, Any], _ByPrompt, Path]:
    """960 training rows at 3.2 s a call under the real limits, BASE's holdout answers
    cached free first, as the host's baseline leaves them."""
    ns, model, folder = _rank_session(
        tmp_path,
        monkeypatch,
        rows=960,
        holdout=holdout,
        cell_seconds=codegen.PROMPT_CELL_SECONDS,
        session_seconds=codegen.PROMPT_SESSION_SECONDS,
    )
    ns["_ask"](ns["BASE"], ns["X_holdout"].to_dict(orient="records"))
    model.seconds = 3.2
    ns["G"] = _variant(ns, model, "always right", _review_truth)
    return ns, model, folder


def test_the_session_keeps_only_the_submits_cells_before_its_last_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """450 held out: a 1,440 s submit takes 3 cells, and only the first 2 must end before
    the session's 1,800 s, since a cell that starts in time runs to its own limit. BASE's
    own submit is cached, so its rank keeps nothing: all 100 for BASE, 68 for the variant."""
    ns, model, _ = _big_holdout_session(tmp_path, monkeypatch, 450)

    _, used = _sent_until_done(ns, model, "rank(BASE)")
    _sent_until_done(ns, model, "rank(G)", used)

    assert _last(capsys, 2) == [
        f"sample score {_base_right(ns, 100):.4f} for BASE on 100 records; 1st of 1 ranked so far",
        "sample score 1.0000 for v1 on 68 records, not all 100: the session's time is nearly "
        "out and the rest is kept for the submit; 1st of 2 ranked so far",
    ]


def test_a_submit_the_cache_answers_keeps_nothing_from_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """600 held out: a variant's 1,920 s submit cannot end inside the session, so no
    variant is ranked, while BASE, whose answers the cache holds, is ranked on all 100
    and submitted with no call."""
    ns, model, folder = _big_holdout_session(tmp_path, monkeypatch, 600)

    _, used = _sent_until_done(ns, model, "rank(BASE)")
    _sent_until_done(ns, model, "rank(G)", used)
    asked = len(model.asked)
    ns["submit"](ns["best"]())

    out = capsys.readouterr().out
    assert f"sample score {_base_right(ns, 100):.4f} for BASE on 100 records" in out
    assert (
        "sample score: none for v1; the session's time is nearly out and the rest is kept "
        "for the submit, so it is not ranked"
    ) in out
    assert "best: only BASE is ranked, so this is BASE" in out
    assert len(model.asked) == asked
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == ns["BASE"].system


def test_after_a_restart_a_new_prompt_never_takes_a_name_on_the_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank the cell's time cut posts no board row, so after a restart its prompt is
    named again: one past the highest name, not one another prompt already holds."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    model.seconds = 1.0
    cut = _variant(ns, model, "always right", _review_truth)
    other = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))
    ns["_cell_began"] = model.ticks
    ns["rank"](ns["BASE"])
    with pytest.raises(TimeoutError, match="stopped at 35 of 100 records"):
        ns["rank"](cut)
    ns["_cell_began"] = model.ticks
    ns["rank"](other)

    again = _restarted(model)
    again["rank"](cut)

    assert [row["name"] for row in _board(folder)] == ["BASE", "v2", "v3"]
    assert sorted(r["name"] for r in again["_ranked"].values()) == ["BASE", "v2", "v3"]


def test_best_says_plainly_when_the_submit_cannot_fit_a_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """8 s a call: the 20-record submit needs 160 s, more than the 135 s a 150 s cell
    runs, so nothing is kept for it and best() uses the cell."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    model.seconds = 8.0
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    asked = len(model.asked)
    ns["_cell_began"] = model.ticks

    with pytest.raises(TimeoutError, match="stopped at 108 records"):
        ns["best"]()

    assert len(model.asked) == asked + 16
    said = _last(capsys, 2)[0]
    assert said == (
        "best: the submit after it needs about 160 s for 20 holdout records at 8.00 s a "
        "call, more than one cell runs (135 s), so that cell will be cut while it submits; "
        "send the same cell again to finish, the answers so far are cached"
    )


def test_a_submit_that_leaves_best_no_room_in_any_cell_decides_on_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """6.5 s a call: the 130 s submit fits a 150 s cell with 5 s to spare, under one row
    of the top 2, so waiting for another cell would never finish the check."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    model.seconds = 6.5
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    asked = len(model.asked)
    ns["_cell_began"] = model.ticks

    assert ns["best"]() == winner

    assert len(model.asked) == asked
    assert _last(capsys, 2) == [
        "best: the submit after it takes nearly a whole cell, so the top 2 are compared on "
        "the records both have",
        "best: top 2 checked on 100 records: v1 1.0000, BASE 0.8100; v1 wins",
    ]


def test_the_prompt_cell_prefix_stamps_the_cell_and_the_session_then_resets_the_inputs() -> None:
    prefix = codegen.prompt_cell_prefix(412.34)
    assert prefix.endswith(codegen.RESET_INPUTS)
    stamped: dict[str, Any] = {}
    exec(compile(prefix, "<prefix>", "exec"), stamped)
    assert isinstance(stamped["_cell_began"], float)
    assert stamped["_session_used"] == pytest.approx(412.3)


def test_the_board_keeps_every_rank_and_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    winner = _variant(ns, model, "always right", _review_truth)
    template = ns["BASE"].user_template
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    ns["best"]()

    assert _board(folder) == [
        {
            "kind": "rank",
            "name": "BASE",
            "system": ns["BASE"].system,
            "user_template": template,
            "score": pytest.approx(0.81),
            "n": 100,
        },
        {
            "kind": "rank",
            "name": "v1",
            "system": "always right",
            "user_template": template,
            "score": 1.0,
            "n": 100,
        },
        {
            "kind": "best",
            "name": "v1",
            "system": "always right",
            "user_template": template,
            "score": 1.0,
            "n": 200,
            "runner_up": "BASE",
            "runner_up_score": pytest.approx(_base_right(ns, 200)),
            "stopped": None,
        },
    ]


def test_the_check_is_the_score_the_critic_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Before best() the trail is each rank's sample score. After it, the trail is the
    winner's score on the rows it was checked on, not the best of many sample scores."""
    from iterate.core import dossier

    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    capsys.readouterr()
    ns["rank"](_variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i))))
    ns["rank"](_variant(ns, model, "always right", _review_truth))
    ranked = {"stdout": capsys.readouterr().out, "source": "agent", "code": "rank(v)"}
    ns["best"]()
    checked = {"stdout": capsys.readouterr().out, "source": "agent", "code": "best()"}

    assert dossier._val_trail([ranked]) == [0.0, 1.0]
    assert dossier._val_trail([ranked, checked]) == [1.0]
    assert dossier.data_facts_from_cells([ranked, checked]) == []


def test_the_check_a_submit_runs_is_the_score_the_critic_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from iterate.core import dossier

    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    early, _steady = _first_on_the_sample_only(ns, model)
    ranked = {"stdout": capsys.readouterr().out, "source": "agent", "code": "rank(v)"}
    ns["submit"](early)
    submitted = {"stdout": capsys.readouterr().out, "source": "agent", "code": "submit(v1)"}

    assert dossier._val_trail([ranked]) == [pytest.approx(0.81), 1.0, 0.9]
    assert dossier._val_trail([ranked, submitted]) == [0.95]


def test_rank_warns_when_a_prompt_quotes_a_measured_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from iterate.core.prompting import Prompt

    ns, _, _ = _rank_session(tmp_path, monkeypatch)
    ns["rank"](ns["BASE"])
    measured = _review(_sample_ids(ns, 200)[150])
    unmeasured = str(ns["EXAMPLES"]["text"].iloc[0])
    copied = Prompt(system=f"Example: {measured} -> pos", user_template="{input}")
    honest = Prompt(system=f"Example: {unmeasured} -> pos", user_template="{input}")
    capsys.readouterr()

    ns["rank"](honest)
    assert "rank warning" not in capsys.readouterr().out
    ns["rank"](copied)
    warned = capsys.readouterr().out.splitlines()[0]

    assert warned == (
        "rank warning: this prompt quotes 1 measured training row(s) word for word, e.g. "
        f"{measured!r}; take few-shot examples from EXAMPLES, or its sample score stops "
        "predicting the holdout"
    )


def test_a_category_other_rows_share_is_no_quoted_row_and_a_row_counts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A long value many rows or the holdout hold names a category; a measured row quoted
    in two of its cells is one row."""
    from iterate.core.prompting import Prompt

    ns, _, _ = _rank_session(
        tmp_path,
        monkeypatch,
        extra={
            "country": lambda i: "United-States" if i % 3 else "Outlying-Islands",
            "note": lambda i: f"note on review {i:04d}",
        },
    )
    ns["rank"](ns["BASE"])
    measured = _sample_ids(ns, 200)[150]
    rule = Prompt(system="People from United-States tend to say pos.", user_template="{input}")
    copied = Prompt(
        system=f"Example: {_review(measured)}, note on review {measured:04d} -> pos",
        user_template="{input}",
    )
    capsys.readouterr()

    ns["rank"](rule)
    assert "rank warning" not in capsys.readouterr().out
    ns["rank"](copied)
    assert capsys.readouterr().out.startswith(
        "rank warning: this prompt quotes 1 measured training row(s) word for word"
    )


def test_records_the_provider_missed_are_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An outage is not held for the session, as the answer cache never holds one: once the
    provider answers, the next rank asks those records again, and so does best()."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch)
    base = ns["BASE"].system
    gaps = set(_sample_ids(ns, 100)[:3])

    def outage(i: int) -> str:
        raise RuntimeError("503")

    def patchy(i: int) -> str:
        if i in gaps:
            raise RuntimeError("503")
        return _review_truth(i)

    model.rules[base] = outage
    ns["rank"](ns["BASE"])
    del model.rules[base]
    during = len(model.asked_by(base))
    ns["rank"](ns["BASE"])
    winner = _variant(ns, model, "always right", patchy)
    ns["rank"](winner)
    assert _last(capsys, 2) == [
        "sample score 0.8100 for BASE on 100 records; 1st of 1 ranked so far",
        "sample score 1.0000 for v1 on 97 records (3 the provider never answered); 1st of 2 "
        "ranked so far",
    ]
    assert sorted(model.asked_by(base)[during:]) == sorted(_sample_ids(ns, 100))

    model.rules["always right"] = _review_truth
    before = len(model.asked_by("always right"))
    assert ns["best"]() == winner

    again = model.asked_by("always right")[before:]
    assert sorted(again) == sorted(gaps | set(_sample_ids(ns, 200)) - set(_sample_ids(ns, 100)))


def test_a_check_behind_many_missed_records_still_moves_every_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The variant's 30 missed sample records come before the check's new rows, and a cell
    holds fewer calls than that: each cell asks what fits, so the check ends."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    model.seconds = 8.0
    gaps = set(_sample_ids(ns, 100)[:30])

    def patchy(i: int) -> str:
        if i in gaps:
            raise RuntimeError("503")
        return _review_truth(i)

    winner = _variant(ns, model, "always right", patchy)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    model.rules["always right"] = _review_truth
    stops = 0
    while True:
        ns["_cell_began"] = model.ticks
        before = len(model.asked)
        try:
            picked = ns["best"]()
            break
        except TimeoutError:
            stops += 1
            assert len(model.asked) > before
            assert stops < 30

    assert picked == winner
    assert stops >= 2
    assert set(model.asked_by("always right")) == set(_sample_ids(ns, 200))
    assert _last(capsys)[0].startswith("best: top 2 checked on 200 records: v1 1.0000, BASE ")


def test_submit_says_when_its_prompt_was_never_ranked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    winner = _variant(ns, model, "always right", _review_truth)
    stranger = _variant(ns, model, "never ranked", _review_truth)
    ns["rank"](winner)
    capsys.readouterr()

    ns["submit"](ns["best"]())
    assert "never ranked" not in capsys.readouterr().out
    ns["submit"](stranger)
    out = capsys.readouterr().out

    assert out.splitlines()[0] == (
        "note: this prompt was never ranked, so nothing compared it with the other prompts on "
        "SAMPLE; rank(prompt) first, then submit(best())"
    )
    assert "submit: checked" not in out
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == "never ranked"
    # The holdout only: a prompt never ranked starts no check.
    assert model.asked_by("never ranked") == list(range(1000, 1020))


def _first_on_the_sample_only(ns: dict[str, Any], model: _ByPrompt) -> tuple[Any, Any]:
    """v1 is right on the sample and wrong past it; v2 misses 10 sample rows and is right
    past them: v1 ranks 1st, and the check picks v2."""
    sample = set(_sample_ids(ns, 100))
    misses = sorted(sample)[:10]
    early = _variant(
        ns,
        model,
        "right on the sample only",
        lambda i: _review_truth(i) if i in sample else _flip(_review_truth(i)),
    )
    steady = _variant(
        ns,
        model,
        "right past the sample",
        lambda i: _flip(_review_truth(i)) if i in misses else _review_truth(i),
    )
    for prompt in (ns["BASE"], early, steady):
        ns["rank"](prompt)
    return early, steady


def test_a_ranked_prompt_that_loses_the_check_is_not_the_one_submitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tony's top-2 rule holds when submit() is handed the 1st on the sample directly: the
    check runs first and its winner is submitted, its answers with it."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    early, steady = _first_on_the_sample_only(ns, model)
    capsys.readouterr()

    answers = ns["submit"](early)

    out = capsys.readouterr().out.splitlines()
    assert out[0] == (
        "submit: checked the top 2 first: v2 0.9500, v1 0.5000 on 200 records; v2 is "
        "submitted, not v1"
    )
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == steady.system
    assert answers == [_review_truth(i) for i in range(1000, 1020)]
    assert not set(model.asked_by(early.system)) & set(range(1000, 1020))
    assert _board(folder)[-1] == {
        "kind": "best",
        "name": "v2",
        "system": steady.system,
        "user_template": steady.user_template,
        "score": pytest.approx(0.95),
        "n": 200,
        "runner_up": "v1",
        "runner_up_score": pytest.approx(0.5),
        "stopped": None,
    }


def test_the_check_says_so_when_the_prompt_submitted_wins_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    capsys.readouterr()

    ns["submit"](winner)

    assert capsys.readouterr().out.splitlines()[0] == (
        f"submit: checked the top 2 first: v1 1.0000, BASE {_base_right(ns, 200):.4f} on 200 "
        "records; v1 is submitted"
    )
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == "always right"


def test_a_tie_in_the_check_a_submit_runs_keeps_the_prompt_ranked_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    first = _variant(ns, model, "right, said one way", _review_truth)
    second = _variant(ns, model, "right, said another way", _review_truth)
    for prompt in (ns["BASE"], first, second):
        ns["rank"](prompt)
    capsys.readouterr()

    ns["submit"](second)

    assert capsys.readouterr().out.splitlines()[0] == (
        "submit: checked the top 2 first: v1 1.0000, v2 1.0000 on 200 records; a tie keeps "
        "v1, so v1 is submitted, not v2"
    )
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == first.system


@pytest.mark.parametrize("cell", ["submit(best())", "W = best()\nsubmit(W)"])
def test_submitting_the_checks_winner_asks_only_the_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cell: str
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    _early, steady = _first_on_the_sample_only(ns, model)
    ns["best"]()
    asked = len(model.asked)
    capsys.readouterr()

    exec(cell, ns)

    out = capsys.readouterr().out
    assert "submit: checked" not in out
    assert out.count("best: top 2 checked on 200 records") == cell.count("best()")
    assert model.asked[asked:] == [(steady.system, i) for i in range(1000, 1020)]
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == steady.system
    # The same prompt rebuilt from its text is the same winner.
    from iterate.core.prompting import Prompt

    again = Prompt(system=steady.system, user_template=steady.user_template)
    ns["submit"](again)
    assert len(model.asked) == asked + 20
    assert "submit: checked" not in capsys.readouterr().out


def test_a_rank_after_best_that_moves_the_top_2_makes_the_submit_check_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    loser = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))
    ns["rank"](ns["BASE"])
    ns["rank"](loser)
    picked = ns["best"]()
    assert picked == ns["BASE"]
    newer = _variant(ns, model, "always right", _review_truth)
    ns["rank"](newer)
    capsys.readouterr()

    ns["submit"](picked)

    assert capsys.readouterr().out.splitlines()[0] == (
        f"submit: checked the top 2 first: v2 1.0000, BASE {_base_right(ns, 200):.4f} on 200 "
        "records; v2 is submitted, not BASE"
    )
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == "always right"


def test_a_submit_whose_check_stops_for_time_goes_on_when_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """best()'s numbers: 85 calls in the first 150 s cell, then the other 115 and the
    20-record submit of the winner in the next. No record is asked twice."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cell_seconds=150.0)
    model.seconds = 1.0
    base = ns["BASE"].system
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    ns["_cell_began"] = model.ticks

    with pytest.raises(TimeoutError, match=r"submit\(\) stopped at 142 records, .*same cell again"):
        ns["submit"](ns["BASE"])

    assert _last(capsys) == [
        "submit: time ran out checking the top 2 at 142 records; send the same cell again to "
        "finish, the answers so far are cached"
    ]
    assert model.ticks - ns["_cell_began"] == 85
    assert not (folder / codegen.PROMPT_JSON).exists()

    spent, _ = _sent_until_done(ns, model, "submit(BASE)")

    assert spent == [115 + 20.0]
    for system in (base, "always right"):
        trained = [i for i in model.asked_by(system) if i < 1000]
        assert sorted(trained) == sorted(_sample_ids(ns, 200)), system
    assert model.asked_by("always right")[200:] == list(range(1000, 1020))
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == "always right"
    assert any(
        line.startswith("submit: checked the top 2 first: v1 1.0000, BASE ")
        and line.endswith("on 200 records; v1 is submitted, not BASE")
        for line in capsys.readouterr().out.splitlines()
    )


def test_a_submit_ranks_base_first_when_the_session_never_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    loser = _variant(ns, model, "always wrong", lambda i: _flip(_review_truth(i)))
    ns["rank"](loser)
    capsys.readouterr()

    ns["submit"](loser)

    assert capsys.readouterr().out.splitlines()[:2] == [
        "sample score 0.8100 for BASE on 100 records; 1st of 2 ranked so far",
        f"submit: checked the top 2 first: BASE {_base_right(ns, 200):.4f}, v1 0.0000 on 200 "
        "records; BASE is submitted, not v1",
    ]
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == ns["BASE"].system


@pytest.mark.parametrize("cap", [340.0, 380.0, 420.0])
def test_the_check_a_submit_runs_keeps_the_money_the_submit_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cap: float
) -> None:
    """$1 a call, the two ranks paid: the check's 200 calls and the submit's 20 do not fit
    together, so the check asks nothing past the sample and the submit is scored, as
    submit(v1) was before it ran the check."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch, cap=cap)
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](ns["BASE"])
    ns["rank"](winner)
    capsys.readouterr()

    ns["submit"](winner)

    stopped = capsys.readouterr().out.splitlines()[0]
    assert len(model.asked) == 200 + 20
    assert stopped.startswith(
        "submit: the tuning budget stopped the check at 100 records, so the submit keeps what "
        f"is left (the tuning budget of ${cap:.0f} cannot pay for this pass: 100 calls and 120 "
        "more after it at about $1.00 each"
    )
    assert json.loads((folder / codegen.PROMPT_JSON).read_text())["system"] == "always right"
    assert not (folder / codegen.TUNING_BUDGET_TXT).exists()


def test_rank_refuses_a_string_with_how_to_build_a_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ns, _, _ = _rank_session(tmp_path, monkeypatch)

    with pytest.raises(TypeError, match=r"rank takes a Prompt, not str: build one with Prompt\("):
        ns["rank"]("say pos or neg")


def test_a_small_training_set_is_its_own_sample_and_leaves_no_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, model, _ = _rank_session(tmp_path, monkeypatch, rows=60)

    assert (ns["_base_n"], ns["_check_n"], len(ns["EXAMPLES"])) == (60, 60, 0)
    assert "EXAMPLES: none, every training row can be measured" in capsys.readouterr().out
    winner = _variant(ns, model, "always right", _review_truth)
    ns["rank"](winner)
    assert ns["best"]() == winner
    # The sample is every row, so the check is the sample: BASE's 60 and the variant's 60.
    assert len(model.asked) == 120
    assert _last(capsys)[0].startswith("best: top 2 checked on 60 records: v1 1.0000, BASE ")


def test_the_settings_in_meta_json_reach_every_call_and_file_its_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import AnswerCache, _key
    from iterate.core.prompting import render

    settings = CallSettings(max_tokens=200, temperature=None, thinking="disabled")
    ns, model, _ = _rank_session(tmp_path, monkeypatch, settings=settings.as_dict())

    ns["rank"](ns["BASE"])

    assert set(model.sent) == {(None, 200)}
    first = _review(_sample_ids(ns, 1)[0])
    call = {"max_tokens": 200, "temperature": None}
    key = _key(
        "ollama|", "fake-12b", ns["BASE"], render("{input}", {"text": first}, ["text"]), call
    )
    assert AnswerCache(tmp_path / "answers.db").get(key) is not None


def test_a_meta_json_with_no_settings_sends_day_7s_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A notebook delivered before Day 8: temperature 0 and the 64-token cap, and the
    answers filed under the key Day 7 filed them under."""
    from iterate.core.prompt_runtime import AnswerCache, _key
    from iterate.core.prompting import render

    ns, model, _ = _rank_session(tmp_path, monkeypatch)

    ns["rank"](ns["BASE"])

    assert set(model.sent) == {(0.0, 64)}
    first = _review(_sample_ids(ns, 1)[0])
    key = _key("ollama|", "fake-12b", ns["BASE"], render("{input}", {"text": first}, ["text"]))
    assert AnswerCache(tmp_path / "answers.db").get(key) is not None


def test_the_host_draws_the_kernels_sample_and_finds_its_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe's record is the sample's first: asked on the host at the run's settings,
    it is filed where the kernel's rank(BASE) looks, so that record is free there."""
    from iterate.core import slices
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import AskStats, make_ask
    from iterate.core.prompting import baseline_prompt
    from iterate.schemas.experiment import Candidate
    from iterate.targets.prompt import PromptTarget

    pd.DataFrame(
        {
            # Commas, quotes, unicode and a JSON record: what a CSV round trip can change.
            "text": [f'comment, "number" {i} ✓ {{"k": {i}}}' for i in range(300)],
            "label": ["toxic" if i % 4 == 0 else "not toxic" for i in range(300)],
        }
    ).to_csv(tmp_path / "data.csv", index=False)
    dataset = load_csv(tmp_path / "data.csv", target="label")
    settings = CallSettings(max_tokens=100)
    target = PromptTarget(
        dataset,
        metric="accuracy",
        task="Say whether the comment is toxic.",
        target_backend="ollama",
        target_model="fake-12b",
        cache_path=tmp_path / "answers.db",
        run=None,
        settings=settings,
    )
    frame = codegen.kernel_train_frame(dataset)
    order = slices.slice_order(frame["label"].tolist(), kind="classification")
    first = frame.drop(columns=["label"]).iloc[order[:1]].to_dict(orient="records")
    under_test = TargetUnderTest(truth_of(dataset))
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: under_test)
    probe = make_ask(
        columns=list(dataset.features),
        labels=target.labels,
        backend="ollama",
        model="fake-12b",
        cache_path=tmp_path / "answers.db",
        scoped=True,
        settings=settings.as_dict(),
    )
    probe(baseline_prompt("Say whether the comment is toxic.", target.labels), first)
    assert under_test.calls == 1

    folder = tmp_path / "kernel"
    folder.mkdir()
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    for name, blob in job.inputs.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    keep_import_hooks(monkeypatch)
    ns: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), ns)
    stats = AskStats()
    ns["_ask"](ns["BASE"], ns["SAMPLE"].head(1).to_dict(orient="records"), stats=stats)

    assert ns["_train"].equals(frame)
    assert ns["_order"] == order
    assert (stats.cached, stats.calls, under_test.calls) == (1, 0, 1)
    # The kernel's cell limit is the coder's.
    assert ns["_cell_limit"] == codegen.PROMPT_CELL_SECONDS


def test_the_sample_grows_past_100_until_it_holds_every_rows_of_a_small_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """60 intents of 4 rows each: only all 240 rows hold 4 of every one, and no ceiling
    stops the sample short of that."""
    ns, model, _ = _rank_session(
        tmp_path, monkeypatch, rows=240, truth=lambda i: f"intent {i % 60:02d}"
    )

    out = capsys.readouterr().out
    assert (ns["_base_n"], ns["_check_n"], len(ns["EXAMPLES"])) == (240, 240, 0)
    assert "labels have fewer than" not in out
    assert model.asked == []


def test_a_variant_the_provider_never_answers_is_not_ranked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no record answered there is no score: the board says so in strict JSON, and
    the prompt is left off the standing."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch)

    def outage(i: int) -> str:
        raise RuntimeError("503")

    silent = _variant(ns, model, "never answered", outage)
    ns["rank"](silent)

    assert _last(capsys) == [
        "sample score: none for v1; the provider answered none of its 100 records, so it is "
        "not ranked"
    ]
    assert ns["best"]() == ns["BASE"]
    assert (folder / codegen.NO_REPLY_TXT).exists()
    assert _board(folder)[-1] == {
        "kind": "rank",
        "name": "v1",
        "system": "never answered",
        "user_template": ns["BASE"].user_template,
        "score": None,
        "n": 0,
    }
    assert "NaN" not in (folder / codegen.BOARD_JSONL).read_text()
    with pytest.raises(NoReplyError):
        ns["submit"](silent)
    assert "never ranked" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("missed", "note"),
    [(3, None), (25, "the provider did not answer 25 of 100 records, each asked twice")],
)
def test_a_rank_that_asks_again_only_what_it_missed_weighs_them_on_its_whole_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    missed: int,
    note: str | None,
) -> None:
    """C1 on c23f0fe: at temperature 0 Ollama's 500 left the same 6 of gemma4's 750 sample
    records unanswered each time they were asked. A rank asks only what it holds no answer
    for, so the second rank here asks the ones it missed alone and weighs them on all 100,
    each once: 3 of 100 leaves no note, where 3 of 3 would, and 25 of 100 is past one in
    five and leaves it."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    gaps = set(_sample_ids(ns, 100)[:missed])
    variant = _variant(ns, model, "patchy", _silent_on(gaps))
    ns["rank"](variant)
    assert _note(folder) == note
    (folder / codegen.NO_REPLY_TXT).unlink(missing_ok=True)
    first = len(model.asked_by("patchy"))
    ns["rank"](variant)

    ranked = (
        f"sample score 1.0000 for v1 on {100 - missed} records ({missed} the provider never "
        "answered); 1st of 1 ranked so far"
    )
    assert set(model.asked_by("patchy")[first:]) == gaps
    assert _last(capsys, 2) == [ranked, ranked]
    assert _note(folder) == note


@pytest.mark.parametrize(("missed", "count"), [(0, "100 of 200"), (3, "103 of 200")])
def test_a_check_the_provider_stops_answering_leaves_the_note_on_its_whole_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missed: int, count: str
) -> None:
    """v1 answered all but ``missed`` of its 100 sample records, then nothing more: the
    check asks those again and the 100 rows past the sample. Past one in five of the 200
    it weighs v1 on, each record counted once, and the note says so."""
    ns, model, folder = _rank_session(tmp_path, monkeypatch)
    variant = _variant(ns, model, "goes silent", _silent_on(set(_sample_ids(ns, 100)[:missed])))
    ns["rank"](ns["BASE"])
    ns["rank"](variant)

    def outage(i: int) -> str:
        raise RuntimeError("503")

    model.rules["goes silent"] = outage

    assert ns["best"]() == variant
    assert _note(folder) == f"the provider did not answer {count} records, each asked twice"


def test_a_rank_whose_prompt_claude_refuses_says_so_and_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusals land in the session's own output, with what the prompt asks that
    Claude declines, so the coder can rewrite it."""
    from iterate.schemas.llm import ChatResponse, Usage

    ns, model, _ = _rank_session(tmp_path, monkeypatch)

    def refuses_every_tenth(i: int) -> Any:
        if i % 10:
            return _review_truth(i)
        return ChatResponse(
            model="fake-12b",
            finish_reason="refusal",
            refusal="reasoning_extraction",
            usage=Usage(prompt_tokens=100, completion_tokens=2),
        )

    shown = _variant(ns, model, "explain your reasoning step by step", refuses_every_tenth)
    capsys.readouterr()
    ns["rank"](shown)

    refused = sum(1 for i in _sample_ids(ns, 100) if not i % 10)
    # Each refused record was asked once, not retried.
    refused_asks = [i for i in model.asked_by("explain your reasoning step by step") if not i % 10]
    assert len(refused_asks) == refused
    ask_line, score_line = _last(capsys, 2)
    assert ask_line.startswith("ask: 100 calls, 0 cached, ")
    assert f"{refused} refused by Claude ({refused} reasoning_extraction)" in ask_line
    assert ask_line.endswith(
        "reasoning_extraction means the prompt asks the model to write out its reasoning, "
        "which Claude declines: ask for the answer alone"
    )
    assert score_line.startswith("sample score ")


def test_a_rank_with_nothing_refused_prints_no_pass_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ns, _, _ = _rank_session(tmp_path, monkeypatch)
    capsys.readouterr()

    ns["rank"](ns["BASE"])

    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("ask:")]


def test_a_metric_lower_is_better_ranks_and_checks_the_lower_error_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """rmse: the scores print as rmse, and the prompt with the smaller error is ahead."""
    ns, model, _ = _rank_session(tmp_path, monkeypatch, truth=lambda i: str(i % 5), metric="rmse")
    model.rules[ns["BASE"].system] = lambda i: str((i % 5 + 1) % 5)
    exact = _variant(ns, model, "exact", lambda i: str(i % 5))
    worse = _variant(ns, model, "worse", lambda i: "0" if i % 5 > 2 else "4")
    capsys.readouterr()

    assert ns["rank"](worse) > 3
    assert ns["rank"](exact) == pytest.approx(0.0)
    assert ns["best"]() == exact

    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "sample score 0.0000 for v2 on 100 records; 1st of 2 ranked so far"
    assert lines[2].endswith("; 2nd of 3 ranked so far")
    assert lines[2].startswith("sample score 2.")
    assert lines[3].startswith("best: top 2 checked on 200 records: v2 0.0000, BASE 2.")
    assert lines[3].endswith("; v2 wins")
    assert len(model.asked_by("worse")) == 100


def test_the_critic_reads_the_function_that_wrote_last_and_whole_lines() -> None:
    first = "a = Boost().fit(Xa, ya)\npd.Series(a.predict(Xh)).to_csv('predictions.csv')"
    second = (
        "def run(depth):\n    s = Scaler().fit(pd.concat([X_train, X_holdout]))\n"
        "    m = Boost(depth).fit(s.transform(X_train), y_train)\n"
        "    pd.Series(m.predict(s.transform(X_holdout))).to_csv('predictions.csv')"
    )

    assert codegen.behind_the_answers(f"{first}\n{second}\nrun(4)") == f"{second}\nrun(4)"
    # Defined and never called, it wrote nothing. An empty line on top moves no line.
    assert codegen.behind_the_answers(f"\n{first}\n{second}") == first


_WRITES = "pd.Series(p).to_csv('predictions.csv', index=False)"


@pytest.mark.parametrize(
    ("code", "model"),
    [
        (
            "model = Boost(random_state=42).fit(Xa, ya)\np = model.predict(Xh)\n"
            "probe = Boost(class_weight='balanced').fit(Xa, ya)\nprint(probe.score(Xb, yb))",
            "Boost(random_state=42)",
        ),
        (
            "pipe = make_pipeline(prep, Boost(max_depth=3))\npipe.fit(Xa, ya)\n"
            "p = pipe.predict_proba(Xh)[:, 1] > 0.3",
            "Boost(max_depth=3)",
        ),
        (
            "pipe = Pipeline([('prep', prep), ('model', Boost(max_depth=3))]).fit(Xa, ya)\n"
            "p = clone(pipe).fit(X, y).predict(Xh)",
            "Boost(max_depth=3)",
        ),
        (
            "search = GridSearchCV(Boost(random_state=1), grid, cv=5).fit(Xa, ya)\n"
            "best = search.best_estimator_\np = best.predict(Xh)",
            "Boost(random_state=1), with the settings its search found",
        ),
        (
            "search = GridSearchCV(Boost(random_state=1), grid, cv=5).fit(Xa, ya)\n"
            "p = search.predict(Xh)",
            "Boost(random_state=1), with the settings its search found",
        ),
        (
            "base = [('a', Boost()), ('b', Forest(n_estimators=9)), ('c', Boost(max_depth=2))]\n"
            "vote = VotingClassifier(estimators=base, voting='soft').fit(Xa, ya)\n"
            "p = vote.predict(Xh)",
            "VotingClassifier of 2 Boost and Forest",
        ),
        (
            "model = Boost(max_depth=3)\nmodel = BaggingClassifier(model, n_estimators=5)\n"
            "p = model.fit(Xa, ya).predict(Xh)",
            "BaggingClassifier of Boost",
        ),
        (
            "a = Boost().fit(Xa, ya)\nb = Forest(n_estimators=9).fit(Xa, ya)\n"
            "p = 0.5 * a.predict(Xh) + 0.5 * b.predict(Xh)",
            "a blend of Boost and Forest",
        ),
        (
            "def fitted(depth):\n    model = Boost(max_depth=depth)\n    return model.fit(Xa, ya)\n"
            "p = fitted(4).predict(Xh)",
            "Boost(max_depth=depth)",
        ),
        (
            "tried = Boost(max_depth=3).fit(Xa, ya)\nlast = Boost(**tried.get_params())\n"
            "p = last.fit(X, y).predict(Xh)",
            "Boost(max_depth=3)",
        ),
        ("p = sum(m.predict(Xh) for m in models) / 3", None),
        ("p = models['boost'].predict(Xh)", None),
        ("p = [0] * 9", None),
    ],
    ids=[
        *("a probe behind it", "a pipeline", "a copy of one", "a search", "a search asked itself"),
        "a vote",
        *("around itself", "a blend by hand", "a function", "another one's settings"),
        *("a loop", "a dict", "no model"),
    ],
)
def test_the_final_model_is_the_one_that_wrote_the_answers(code: str, model: str | None) -> None:
    lines = code.splitlines()
    at = next(n for n, line in enumerate(lines) if line.startswith("p = "))
    assert codegen.final_model("\n".join([*lines[: at + 1], _WRITES, *lines[at + 1 :]])) == model


_SESSION = (
    "Xa, Xb, ya, yb = train_test_split(X_train, y_train)\nXh = prep.transform(X_holdout)\n"
    "model = Boost(random_state=42).fit(Xa, ya)\nf = Forest(n_estimators=9).fit(Xa, ya)\n"
)


@pytest.mark.parametrize(
    ("code", "told"),
    [
        (
            "a = model.predict(Xh)\nb = f.predict(Xh)\np = (a + b) / 2",
            "a blend of Boost and Forest",
        ),
        (
            "p = model.predict(Xh)\np[young] = f.predict(Xh[young])",
            "a blend of Boost and Forest",
        ),
        (
            "h = model.predict_proba(Xh)[:, 1]\nt = cut(yb, f.predict_proba(Xb)[:, 1])\np = h >= t",
            "Boost(random_state=42)",
        ),
        (
            "t = cut(yb, f.predict_proba(Xb)[:, 1])\np = by(model.predict_proba(Xh)[:, 1], t)",
            "Boost(random_state=42)",
        ),
        ("p = model.predict(Xh) > median(f.predict(Xh))", "Boost(random_state=42)"),
        (
            "def tune(m, X):\n    return cut(yb, m.predict_proba(X)[:, 1])\nt = tune(f, Xb)\n"
            "p = by(model.predict_proba(Xh)[:, 1], t)",
            "Boost(random_state=42)",
        ),
        (
            "try:\n    m = Fast(depth=3)\nexcept ImportError:\n    m = Boost(depth=3)\n"
            "p = m.fit(Xa, ya).predict(Xh)",
            "Fast(depth=3) or Boost(depth=3)",
        ),
        (
            "try:\n    m = Fast(depth=3).fit(Xa, ya)\n    p = m.predict(Xh)\n"
            "except ImportError:\n    p = model.predict(Xh)",
            "Fast(depth=3) or Boost(random_state=42)",
        ),
        (
            "if s2 > s1:\n    best = f\nelse:\n    best = model\np = best.predict(Xh)",
            "Forest(n_estimators=9) or Boost(random_state=42)",
        ),
        (
            "best, s = None, 0\nfor d in (3, 6):\n    m = Boost(depth=d).fit(Xa, ya)\n"
            "    if score(m) > s:\n        best, s = m, score(m)\np = best.predict(Xh)",
            "Boost(depth=d)",
        ),
        (
            "s = GridSearchCV(Boost(random_state=1), grid).fit(Xa, ya)\nb = s.best_estimator_\n"
            "if hasattr(b, 'predict_proba'):\n    p = b.predict_proba(Xh)[:, 1] > 0.4\n"
            "else:\n    p = b.predict(Xh)",
            "Boost(random_state=1), with the settings its search found",
        ),
        (
            "def fitted(model, name):\n    model.fit(Xa, ya)\n    return model\n"
            "other = fitted(Trees(n_estimators=5), 'trees')\nt = cut(yb, model.predict(Xb))\n"
            "p = other.predict_proba(Xh)[:, 1] >= t + mean(model.predict(Xb))",
            "Trees(n_estimators=5)",
        ),
        (
            "iso = Isotonic().fit(model.predict(Xb), yb)\nraw = model.predict(Xh)\n"
            "p = iso.predict(raw)",
            "Boost(random_state=42), then Isotonic",
        ),
        (
            "Z = np.column_stack([model.predict(Xh), f.predict(Xh)])\n"
            "p = Logistic().fit(Zb, yb).predict(Z)",
            "a blend of Boost and Forest, then Logistic",
        ),
        ("Xh['c'] = Clusters().fit(Xa).predict(Xh)\np = model.predict(Xh)", "Boost(random_state=42)"),
        ("Xn = prep.transform(lost[X_train.columns])\np = f.predict(Xn)", "Forest(n_estimators=9)"),
        ("g, s = trained(Forest())\np = g.predict(Xh)", None),
    ],
    ids=[
        *("two lines", "a mask", "a cut-off from another", "a cut-off handed on"),
        *("held against another", "a function cuts", "a fallback"),
        *("asked in the fallback", "an if", "a loop that keeps one", "a search asked two ways"),
        *("a function with that argument", "a calibration by hand", "a stack by hand"),
        *("a cluster column", "rows of a cell that failed", "a pair"),
    ],
)
def test_the_final_model_is_told_by_all_that_reaches_the_answers(
    code: str, told: str | None
) -> None:
    assert codegen.final_model(f"{_SESSION}{code}\n{_WRITES}") == told


def test_models_stacked_on_models_are_not_told_without_end() -> None:
    """Each floor names all the floors below it twice."""
    floor = (
        "Z = np.c_[a, b]\na = Boost().fit(Zb, yb).predict(Z)\nb = Forest().fit(Zb, yb).predict(Z)"
    )
    code = f"{_SESSION}a, b = model.predict(Xh), f.predict(Xh)"
    assert len(str(codegen.final_model(f"{code}\n{floor}\np = a + b\n{_WRITES}"))) < 200
    assert codegen.final_model(f"{code}{12 * (chr(10) + floor)}\np = a + b\n{_WRITES}") is None


def test_many_columns_from_models_are_read_back_in_no_time() -> None:
    made = "".join(f"Xh['c{n}'] = K{n}().fit(Xa).predict(Xh)\n" for n in range(40))
    code = f"{_SESSION}{made}p = model.predict(Xh)\n{_WRITES}"
    assert codegen.final_model(code) == "Boost(random_state=42)"


def test_a_method_with_the_name_of_the_function_that_writes_wrote_nothing() -> None:
    writes = "def predict(m):\n    pd.Series(m.predict(X_holdout)).to_csv('predictions.csv')"
    code = f"{writes}\nmodel = Boost().fit(X_train, y_train)\npredict(model)"
    check = "print(f1_score(yb, model.predict(Xb)))"
    assert codegen.behind_the_answers(f"{code}\n{check}") == code


def test_a_line_that_holds_several_statements_stands_once_behind_the_answers() -> None:
    """In 32 of 72 live reviews the Critic read such a line two or three times over."""
    code = (
        "Xa = prep(a); Xb = prep(b); Xh = prep(h)\n"
        "m = Boost().fit(Xa, ya)\n"
        "pd.Series(m.predict(Xh)).to_csv('predictions.csv', index=False)"
    )
    first, *rest = code.splitlines()
    alone = [part for part in first.split("; ") if not part.startswith("Xb")]
    assert codegen.behind_the_answers(code).splitlines() == [*alone, *rest]


def test_reading_an_agents_cell_puts_no_warning_of_python_on_the_users_screen() -> None:
    """Fifteen of them stood in the output of a live run, one on its last page."""
    read = (
        "from iterate.core import codegen\n"
        "cell = \"p = '\\\\d'\\nm = Ridge().fit(X, y)\\nif m is 5: pass\"\n"
        "print(codegen.components_used(cell), codegen.changes(cell))"
    )
    ran = subprocess.run([sys.executable, "-c", read], capture_output=True, text=True, check=True)
    assert "Ridge" in ran.stdout
    assert "SyntaxWarning" not in ran.stderr
