"""Tests for the deterministic experiment dossier.

The contract under test is narrow and load-bearing: a dossier never invents. Every
fact it carries must be traceable to something the session printed or a count of
the cell records, because this record is the Summarizer's fallback and a fallback
that could hallucinate would be worse than none.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from iterate.core import dossier
from iterate.core.scoring import REGISTRY, direction, score
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

_CODE = (
    "from sklearn.preprocessing import OneHotEncoder\n"
    "from sklearn.ensemble import HistGradientBoostingClassifier\n"
    "enc = OneHotEncoder(); model = HistGradientBoostingClassifier()\n"
)


def _cell(
    stdout: str = "",
    *,
    error: str | None = None,
    source: str = "agent",
    timed_out: bool = False,
) -> dict[str, Any]:
    return {
        "code": "x = 1",
        "stdout": stdout,
        "stderr": "",
        "error": error,
        "source": source,
        "timed_out": timed_out,
    }


def _experiment(
    cells: list[dict[str, Any]], *, score: float | None = 0.61, metric: str = "f1", **marks: Any
) -> Experiment:
    result = (
        ExperimentResult(
            experiment_id="e",
            metrics=Metrics(
                values={metric: score}, primary=metric, direction=direction(metric), n_samples=100
            ),
        )
        if score is not None
        else ExperimentResult(experiment_id="e", error="code-gen contract: no predictions")
    )
    return Experiment(
        candidate=Candidate(
            description="Target encoding attempt",
            changes={"code": _CODE, "cells": cells, **marks},
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed" if score is not None else "failed",
        result=result,
    )


def _trail(printed: str, metric: str = "f1") -> list[float]:
    """The validation trail of a session on this score that printed this."""
    return dossier.build(_experiment([_cell(printed)], metric=metric)).val_trail


def test_techniques_and_score_come_from_the_deterministic_sources() -> None:
    d = dossier.build(_experiment([_cell("done")], score=0.61))
    assert d.techniques == ["OneHotEncoder", "HistGradientBoostingClassifier"]
    assert d.score == 0.61


def test_a_cell_that_failed_names_no_technique_of_the_try() -> None:
    kept = {"code": "m = HistGradientBoostingClassifier().fit(Xa, ya)", "source": "agent"}
    lost = {"code": "m = XGBClassifier().fit(Xa, ya)", "source": "agent", "error": "ValueError: x"}
    cut = {"code": "m = CatBoostClassifier(", "source": "agent", "error": "SyntaxError: x"}
    d = dossier.build(_experiment([lost, cut, kept], score=0.61))
    assert d.techniques == ["HistGradientBoostingClassifier"]


def test_data_facts_are_quoted_verbatim_never_paraphrased() -> None:
    """The anti-hallucination contract: every fact must appear literally in stdout."""
    printed = "train shape (1000, 14)\nmissing values: 37\nchurn class balance 0.27"
    d = dossier.build(_experiment([_cell(printed)]))
    for fact in d.data_facts:
        assert fact in printed


def test_progress_chatter_is_not_a_data_fact() -> None:
    d = dossier.build(_experiment([_cell("fitting model\ndone\nsaving")]))
    assert d.data_facts == []


def test_shape_tuples_qualify_without_a_keyword() -> None:
    d = dossier.build(_experiment([_cell("(1000, 14)")]))
    assert d.data_facts == ["(1000, 14)"]


def test_validation_scores_are_not_data_facts() -> None:
    """They have their own field; duplicating them would double-count in render()."""
    d = dossier.build(_experiment([_cell("val f1 0.5500\nrows 1000")]))
    assert d.val_trail == [0.55]
    assert all("0.5500" not in fact for fact in d.data_facts)


def test_val_trail_keeps_order_and_drops_consecutive_repeats() -> None:
    cells = [_cell("val 0.5500"), _cell("val 0.5500"), _cell("val 0.6100"), _cell("val 0.5800")]
    assert dossier.build(_experiment(cells)).val_trail == [0.55, 0.61, 0.58]


def test_an_image_sessions_own_payload_lines_are_not_validation_scores() -> None:
    """FIT and SUBMITTED carry `"val"` inside their JSON, so the last float on the line is
    whatever the payload ends with."""
    recipe = (
        '{"backbone": "resnet18", "image_size": 64, "epochs": 3, "label_smoothing": 0.0, '
        '"val": 0.9737, "seed": 42}'
    )
    cells = [
        _cell(
            f"FIT {recipe}\n"
            "val f1_macro = 0.9737 (resnet18 64px, 3/3 epochs, 79s)\n"
            "Validation Score: 0.9736982918764658\n"
            f"SUBMITTED {recipe}\n"
            "submitted 5400 predictions for the holdout"
        )
    ]
    assert dossier.build(_experiment(cells)).val_trail == [0.9737]


def test_an_own_code_cells_model_line_is_not_a_validation_score() -> None:
    """Live iteration 3, the cell that actually caused the misread: its only payload is a
    MODEL line, whose last float is `val_accuracy`, and that fed the critic 0.9440
    against a validation score of 0.9417."""
    cells = [
        _cell(
            'MODEL {"model": "efficientnet_b0", "image_size": 64, "epochs": 3, '
            '"seconds": 143, "val": 0.9417115871541657, "val_accuracy": 0.944}\n'
            "val f1_macro = 0.9417 (efficientnet_b0)\n"
            "submitted 5400 predictions for the holdout"
        )
    ]
    assert dossier.build(_experiment(cells)).val_trail == [0.9417]


def _fit(val: float, name: str = "resnet18 176px, 3/3 epochs, 45s") -> str:
    """What fit() prints when it is done, and then the cell's own print of the same score."""
    return (
        f'FIT {{"backbone": "resnet18", "epochs": 3, "seconds": 45, "val": {val}, "from": {{}}}}\n'
        f"val accuracy = {val:.4f} ({name})\n"
        f"Validation Score: {val}\n"
    )


def test_an_image_sessions_trail_is_the_score_the_harness_gave_each_fit() -> None:
    """Its cells print each score again unrounded, beside numbers that are no score: the
    seconds left, a dropout in the network's name, the best of an earlier session."""
    head = "resnet18 head linear(512) dropout(0.5) 176px, 3/3 epochs, 235s"
    cells = [
        _cell(_fit(0.9631578947368421) + "val 0.9631578947368421 seconds left 196.7754996669828"),
        _cell(
            _fit(0.9605263157894737, head)
            + "KEPT the earlier submission: its val accuracy 0.9632 is not beaten by 0.9605"
        ),
        _cell(
            'MODEL {"model": "b0 with lr = 0.0005", "seconds": 143, "val": 0.9368421052631579}\n'
            "val accuracy = 0.9368 (b0 with lr = 0.0005)\n"
            "0.9368421052631579 vs best val 0.9789; left 86"
        ),
    ]

    d = dossier.build(_experiment(cells, metric="accuracy", levers_moved=[]))

    assert d.val_trail == [0.9632, 0.9605, 0.9368]


def test_the_echoes_push_no_image_fit_off_the_eight_scores_a_trail_holds() -> None:
    first, *rest = 0.81321, 0.95075, 0.90091, 0.90451, 0.91181, 0.91202, 0.92012, 0.91874, 0.92111
    cells = [_cell(_fit(v)) for v in (first, *rest)]

    assert dossier.build(_experiment(cells)).val_trail == [round(v, 4) for v in rest]


def test_two_image_fits_in_a_row_with_the_same_score_stand_on_the_trail_once() -> None:
    cells = [_cell(_fit(v)) for v in (0.97384, 0.98218, 0.98218, 0.97384)]

    assert dossier.build(_experiment(cells)).val_trail == [0.9738, 0.9822, 0.9738]


def test_an_image_session_that_printed_no_fit_keeps_to_lines_that_say_val_or_score() -> None:
    cells = [_cell('{"task": "classification", "metric": "accuracy", "floor": 0.001}\nval 0.9123')]

    d = dossier.build(_experiment(cells, metric="accuracy", levers_moved=[]))

    assert d.val_trail == [0.9123]


def test_a_table_sessions_line_in_an_image_sessions_words_is_one_line_of_its_trail() -> None:
    cells = [_cell("MODEL {'depth': 3}\nval f1 = 0.5512 (logreg)\nBest F1: 0.6364")]

    assert dossier.build(_experiment(cells)).val_trail == [0.5512, 0.6364]


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("f1", "Best threshold 0.3 gives f1 0.6364", 0.6364),
        ("f1 of 1", "Best threshold: 0.2858, Best f1: 0.6387", 0.6387),
        ("f1", "threshold-tuned (F1, cutoff) (0.6366, 0.2863)", 0.6366),
        ("f1", "F1 with Threshold 0.35: 0.6488", 0.6488),
        ("f1", "Max F1 at threshold: 0.6409", 0.6409),
        ("f1", "Max F1 with threshold: 0.6409", 0.6409),
        ("f1", "old F1 0.5568, new F1 0.6278", 0.6278),
        ("f1_macro", "Macro F1: 0.7121", 0.7121),
        ("average_precision", "New Model Average Precision: 0.6473", 0.6473),
        ("average_precision", "Precision-Recall AUC: 0.6473", 0.6473),
        ("roc_auc", "ROC-AUC 0.8421 with 300 trees", 0.8421),
        ("roc_auc", "AUC (probabilities): 0.8421", 0.8421),
        ("r2", "R\u00b2: 0.8712", 0.8712),
        ("rmse", "Tuned Model RMSE: 305.3246", 305.3246),
    ],
)
def test_a_line_that_names_the_runs_own_score_is_a_validation_score(
    metric: str, line: str, score: float
) -> None:
    assert _trail(line, metric) == [score]


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("f1", "F1 (learning_rate=0.05, depth=3): 0.6123", 0.6123),
        ("f1", "F1 (HGB(learning_rate=0.05)): 0.6123", 0.6123),
        ("f1", "F1 [lr=0.05]: 0.6123", 0.6123),
        ("f1", "F1 (mean 0.6123, std 0.0121)", 0.6123),
        ("rmse", "RMSE (alpha=0.1): 320.5", 320.5),
        ("mae", "mae (te, abs loss, lr 0.05, 300 iters) 189.9945", 189.9945),
        ("precision of 1", "precision at recall 0.5: 0.7100", 0.71),
        ("f1", "f1 @ 0.30: 0.6364", 0.6364),
        ("f1", "f1@0.30 = 0.6364", 0.6364),
        ("f1", "f1 at 0.5 0.5568", 0.5568),
        ("f1", "f1 @0.5 0.5568", 0.5568),
        ("f1", "F1 at threshold 0.3 is 0.6364", 0.6364),
        ("f1", "F1 (0.6123), accuracy 0.8012", 0.6123),
        ("f1", "CV F1: [0.6012 0.6301] mean 0.6145", 0.6145),
        ("f1", "F1: [0.6139]", 0.6139),
        ("mae", "MAE: 181.72 -> 180.21", 180.21),
        ("mae", "MAE: 181.72 => 180.21", 180.21),
        ("f1", "F1 improved from 0.5568 to 0.6387", 0.6387),
    ],
)
def test_what_stands_between_the_scores_name_and_the_score_is_not_read_for_it(
    metric: str, line: str, score: float
) -> None:
    """A setting, a threshold, the scores of the folds, the score before the change."""
    assert _trail(line, metric) == [score]


@pytest.mark.parametrize(
    ("metric", "line"),
    [
        ("f1", "Train F1: 0.9812"),
        ("f1", "F1 on the training rows: 0.9812"),
        ("f1", "train_f1: 0.9812"),
        ("f1", "f1_train: 0.9812"),
        ("f1", "F1 (train): 0.9812"),
        ("rmse", "RMSE on Xa_train: 45.2"),
        ("f1", "Accuracy: 0.8123"),
        ("mse", "RMSE: 17.6012"),
        ("mean_squared_error", "root mean squared error: 17.6012"),
        ("accuracy", "balanced accuracy: 0.7012"),
        ("precision of 1", "average precision: 0.4512"),
        ("precision of 1", "precision-recall auc 0.6412"),
        ("recall of 1", "precision-recall auc 0.6412"),
        ("f1 of 1", "f1 per class: [0.8776 0.6139]"),
        ("f1", "F1 of the folds: [0.6012 0.6301"),
        ("f1_macro", "weighted f1: 0.8034"),
        ("f1", "Macro F1: 0.7121"),
        ("f1 of 1", "f1_weighted: 0.8034"),
        ("f1", "column f12 0.5000"),
        ("roc_auc", "AUC-PR: 0.6412"),
        ("roc_auc", "Precision-Recall AUC: 0.6412"),
    ],
)
def test_a_training_score_and_another_score_are_not_on_the_trail(metric: str, line: str) -> None:
    assert _trail(line, metric) == []


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("f1", "train_f1=0.9812 test_f1=0.6212", 0.6212),
        ("f1", "Test F1: 0.6212, Train F1: 0.9812", 0.6212),
        ("f1", "Val F1: 0.6212, Train F1: 0.9812", 0.6212),
        ("f1", "train/val f1: 0.9812 / 0.6212", 0.6212),
        ("f1", "Train score: 0.9812 | Val score: 0.6212", 0.6212),
        ("f1", "val f1, refit on the full train 0.6212", 0.6212),
        ("f1", "val split 0.25, refit on train+val: f1 0.6212", 0.6212),
        ("f1", "val (fit on train) 0.6212 | baseline 0.5568", 0.6212),
        ("f1", "fit on X_train, F1: 0.6212", 0.6212),
        ("f1_macro", "f1_macro 0.7212 f1_weighted 0.8034", 0.7212),
        ("accuracy", "balanced accuracy 0.7012 accuracy 0.8012", 0.8012),
        ("f1", "Weighted F1: 0.6278", 0.6278),
        ("f1", "F1 (weighted): 0.6278", 0.6278),
        ("f1_macro", "F1 (macro): 0.7212, F1 (weighted): 0.8034", 0.7212),
        ("f1_macro", "F1 [macro] 0.7212 F1 [weighted] 0.8034", 0.7212),
        ("precision_macro", "Precision (macro): 0.7012, Precision (weighted): 0.8034", 0.7012),
    ],
)
def test_the_sessions_own_score_is_read_beside_a_training_one_and_another(
    metric: str, line: str, score: float
) -> None:
    assert _trail(line, metric) == [score]


@pytest.mark.parametrize(
    ("metric", "line"),
    [
        ("f1", "Best threshold for F1: 0.35"),
        ("f1", "threshold maximizing F1 = 0.35"),
        ("f1", "optimal threshold (F1): 0.35"),
        ("f1", "Best F1 threshold: 0.35"),
        ("f1", "Best F1 decision threshold: 0.35"),
        ("f1", "F1-maximizing threshold: 0.35"),
        ("f1", "F1 optimal decision threshold = 0.35"),
        ("f1", "F1-optimized threshold: 0.35"),
        ("f1", "F1 tuned threshold: 0.35"),
        *(
            ("mae", f"MAE {word}: 3.2100")
            for word in ("change", "delta", "diff", "difference", "gain", "improvement", "std")
        ),
        ("f1", "column f1 importance 0.0812"),
        ("mae", "gain in MAE: 3.2100"),
        ("mae", "std of MAE: 3.2100"),
        ("mae", "delta MAE: 3.2100"),
        ("mae", "MAE gain over the baseline: 3.2100"),
        ("f1", "CV F1: [0.6012 0.6301] std 0.0121"),
        ("f1", "F1 +0.0082"),
        ("f1", "F1 (+0.0082)"),
        ("f1", "Best params (f1): {'C': 0.1}"),
    ],
)
def test_a_number_about_the_score_is_not_the_score(metric: str, line: str) -> None:
    """On a score where lower is better a gain of 3.21 would be the best one there is."""
    assert _trail(line, metric) == []


@pytest.mark.parametrize(
    "line",
    [
        "F1 after the change: 0.6393",
        "F1 (std scaler): 0.6393",
        "F1 importance-pruned: 0.6393",
        "F1 specs+ 0.6393",
        "F1 for 'HGB': 0.6393",
        "F1: 0.6393, F1 std: 0.0121",
        "tuned-threshold F1: 0.6393",
        "Best F1 at that threshold: 0.6393",
        "F1 (tuned threshold): 0.6393",
        "F1 using the best threshold: 0.6393",
        "F1, tuned threshold: 0.6393",
        "{'f1': 0.6393, 'accuracy': 0.8012}",
    ],
)
def test_the_words_of_such_a_number_do_not_hide_a_score(line: str) -> None:
    assert _trail(line) == [0.6393]


@pytest.mark.parametrize(
    ("metric", "printed"),
    [
        ("f1", "f0    0.1234\nf1    0.3512\nf2    0.0512\ndtype: float64"),
        ("f1_macro", "{'f1': 0.35, 'f12': 0.31}"),
        ("r2", "r1    0.1234\nr2    0.3512"),
        ("accuracy", "acc_x    0.4321\nacc_y    0.2111"),
        ("average_precision", "ap_hi    0.4321\nap_lo    0.0812"),
        ("matthews_corrcoef", "mcc_5411    0.4321\nmcc_5812    0.0812"),
    ],
)
def test_a_column_that_is_called_like_the_score_gives_no_score(metric: str, printed: str) -> None:
    assert _trail(printed, metric) == []
    assert _trail(f"{printed}\nval {metric} 0.6393", metric) == [0.6393]


@pytest.mark.parametrize("printed", ["F32    1204\nF41     988", "dtype('<f8')", "F2: 0.7012"])
def test_a_code_that_looks_like_such_a_column_hides_no_score_of_another_cell(printed: str) -> None:
    d = dossier.build(_experiment([_cell(printed), _cell("F1: 0.6209"), _cell("F1: 0.6393")]))

    assert d.val_trail == [0.6209, 0.6393]


@pytest.mark.parametrize(
    ("line", "trail"),
    [
        ("tuned val f1 0.6533 threshold 0.5836", [0.6533]),
        ("Validation F1: 0.6533 (at best threshold = 0.5836)", [0.6533]),
        ("Best Threshold: 0.3, Best Val F1: 0.6364", [0.6364]),
        ("val f1 at threshold 0.5836: 0.6533", [0.6533]),
        ("val_threshold: 0.6409", [0.6409]),
        ("val f1 at old threshold 0.6562 | 16 leaves at same threshold 0.6645", [0.6562]),
        ("val f1 with threshold 0.3: 0.6562 | 16 leaves 0.6645", [0.6562]),
        ("Val F1: 0.6533, Threshold: 0.58", [0.6533]),
        ("Baseline val F1: 0.6533 | Threshold: 0.58", [0.6533]),
        ("Best val F1: 0.6533 at threshold: 0.58", [0.6533]),
    ],
)
def test_the_threshold_behind_a_validation_score_is_not_the_score(
    line: str, trail: list[float]
) -> None:
    assert _trail(line) == trail


@pytest.mark.parametrize(
    "line",
    [
        "val f1 at 0.5: 0.5568, at best threshold: 0.6393",
        "val f1 at threshold 0.5: 0.5568, at best threshold: 0.6393",
        "val f1 @0.5: 0.5568, @best threshold: 0.6393",
        "val f1 (default): 0.5568, (best threshold): 0.6393",
        "val f1 default threshold 0.5568, tuned threshold 0.6393",
        "val f1 default 0.5568 | tuned threshold 0.6393",
        "val f1 at 0.5: 0.5568 | at best threshold: 0.6393",
        "val f1 @0.50: 0.5568 | tuned: 0.6393",
        "val f1: 0.5568 -> with threshold: 0.6393",
    ],
)
def test_a_score_at_the_tuned_threshold_is_read_behind_the_one_at_the_plain_one(line: str) -> None:
    assert _trail(line) == [0.6393]


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("mae", "val mae with pix_density 180.2022 | baseline 181.72", 180.2022),
        ("mae", "val MAE with ratio (same split): 180.2 vs no-ratio 181.72", 180.2),
        ("mae", "val MAE price-bin balanced weights: 185.51 | unweighted m4 179.91", 185.51),
        ("f1", "fixed-threshold val f1 0.6478 vs best 0.6471", 0.6478),
        ("f1", "best l2 12.0 same-threshold validation f1 0.6592 prior l2=20 0.6656", 0.6592),
        *(
            ("mae", f"val mae 180.2 ({older} 181.72)", 180.2)
            for older in ("baseline", "best so far", "old", "prev", "previous best", "prior", "was")
        ),
        ("mae", "val mae 180.2 with ratio, baseline: 181.72", 180.2),
        ("mae", "MAE: 180.2, baseline MAE: 181.72", 180.2),
        ("f1", "F1: 0.6592 (best F1 so far: 0.6656)", 0.6592),
        ("f1", "val f1 0.6592, previous best val f1 0.6656", 0.6592),
        *(
            ("f1", f"val f1 0.6592 {word} 0.6656", 0.6592)
            for word in ("versus", "against", "beats", "does not beat", "compared to")
        ),
        ("f1", "val f1 0.6592 compared with 0.6656 before", 0.6592),
        ("f1", "val acc 0.8012 | val f1 0.6393 | val auc 0.8421", 0.6393),
        ("log_loss", "val log loss 0.4512 | baseline 0.4712", 0.4512),
    ],
)
def test_a_line_that_goes_on_to_another_score_gives_the_trys_own(
    metric: str, line: str, score: float
) -> None:
    """As often as not the other one is the best so far, and better."""
    assert _trail(line, metric) == [score]


@pytest.mark.parametrize(
    "line",
    [
        *(
            f"val f1 {older} 0.5568 | with ratio 0.6393"
            for older in (
                *("baseline", "before", "current", "default", "old", "plain", "previous", "prev"),
                *("prior", "raw", "unweighted", "without"),
            )
        ),
        "baseline val f1 0.5568 | with ratio 0.6393 | 2.31 s",
        "baseline val f1 0.5568 | with ratio 0.6012 | with both 0.6393",
        "old val f1 0.5568 vs new 0.6393",
        "Baseline F1: 0.5568 | with ratio: 0.6393",
        "baseline val f1 0.5568 | with ratio (F1, cutoff) (0.6393, 0.2863)",
        "val_loss 0.4512 | val 0.6393",
    ],
)
def test_a_line_that_opens_with_the_older_score_gives_the_one_behind_it(line: str) -> None:
    assert _trail(line) == [0.6393]


@pytest.mark.parametrize("older", ["base", "baseline", "carried", "original", "previous"])
def test_an_older_score_that_was_better_is_not_the_trys_own(older: str) -> None:
    assert _trail(f"val f1 {older} 0.6656 | with ratio 0.6393") == [0.6393]


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("mae", "carried val mae 181.72 | 12.3s", 181.72),
        ("mae", "MAE (original units): 176.23 | MAE (log): 0.18", 176.23),
        ("mae", "baseline val mae 181.72 | rmse 281.12", 181.72),
        ("f1", "base val f1 0.6393 | auc 0.8412", 0.6393),
        ("f1", "carried val f1 0.6393 | thr 0.28", 0.6393),
    ],
)
def test_an_older_score_gives_way_only_to_one_that_can_be_the_newer(
    metric: str, line: str, score: float
) -> None:
    assert _trail(line, metric) == [score]


@pytest.mark.parametrize(
    "line",
    [
        "val f1 fold 3 baseline 0.6393",
        "val f1 at threshold 0.5 was 0.6393",
        "val f1 0.5568, baseline with ratio 0.6393",
        "Train F1: 0.9812, baseline val F1: 0.6393",
    ],
)
def test_the_word_for_an_older_score_does_not_hide_the_only_one(line: str) -> None:
    assert _trail(line) == [0.6393]


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("f1", "val f1 logistic 0.5703 | boosting 0.6393 | average 0.6233", 0.6393),
        ("mae", "val mae ridge 190.25 | boosting 176.23 | average 178.10", 176.23),
        ("mae", "val mae 176.23 | lr 0.05", 176.23),
        ("mae", "val mae 176.23 | improvement 3.21", 176.23),
        ("mae", "val mae 176.23 | 12.34 s", 176.23),
        ("f1", "val f1 0.6393 | cutoff 0.71", 0.6393),
        ("f1", "val f1 0.6393 | accuracy 0.8012", 0.6393),
        ("f1", "val f1 0.6393 | train 0.9812", 0.6393),
        ("f1", "val f1 0.6393 | best so far 0.6656", 0.6393),
        ("f1", "val f1 hgb 0.6393 | boosting 0.6533 | baseline 0.5568", 0.6393),
        ("f1", "val f1 hgb 0.6393 | auroc 0.8412", 0.6393),
        ("f1", "val f1 hgb 0.6393 | cutoff 0.71", 0.6393),
        ("f1", "val f1 0.6393 | fold1 0.6512 | fold2 0.6274", 0.6393),
        ("f1_macro", "val f1 macro 0.7212 | weighted 0.8034", 0.7212),
        ("mae", "val mae 176.23 | gaming 230.11 | notebook 110.21", 176.23),
    ],
)
def test_a_row_of_the_trys_own_models_gives_the_best_of_them(
    metric: str, line: str, score: float
) -> None:
    """Only where the first is named with a model, and every part behind it is a model and a
    number that can be such a score as well."""
    assert _trail(line, metric) == [score]


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("mae", "val mae raw 190.25, log-target 176.23", 176.23),
        ("f1", "val f1 rf 0.6121 lr 0.6393", 0.6393),
        ("accuracy", "val accuracy A: 0.8112, B: 0.8212, C: 0.8312", 0.8312),
        ("f1", "val f1 default 0.5703, thresholded 0.6393", 0.6393),
        ("log_loss", "val accuracy 0.8123, log loss 0.4312", 0.4312),
        ("f1", "val f1 0.6393 (log loss 0.4312)", 0.6393),
    ],
)
def test_a_model_that_is_called_like_a_setting_keeps_its_score(
    metric: str, line: str, score: float
) -> None:
    assert _trail(line, metric) == [score]


@pytest.mark.parametrize(
    "behind",
    [
        *("+/- 0.0121", "\u00b1 0.0121", "std 0.0121", "(+0.0024)", "change -0.0024"),
        *("thr 0.28", "@ 0.28", "t=0.28", "cutoff 0.28", "in 12.34s", "(12.3 sec)"),
        *("(log-space 0.1812)", "with alpha=0.05", "lr 0.05"),
    ],
)
@pytest.mark.parametrize("opens", ["val mae 176.23", "MAE: 176.23"])
def test_what_stands_right_behind_a_score_is_not_the_score(opens: str, behind: str) -> None:
    assert _trail(f"{opens} {behind}", "mae") == [176.23]


@pytest.mark.parametrize("line", ["val f1 | 0.6393", "F1 | 0.6393", "val f1 | hgb 0.6 | rf 0.6393"])
def test_a_score_that_stands_a_column_behind_its_name_is_read(line: str) -> None:
    assert _trail(line) == [0.6393]


@pytest.mark.parametrize(
    ("metric", "line"),
    [
        ("r2", "[LightGBM] [Info] Start training from score 0.812345"),
        ("mae", "[LightGBM] [Info] Start training from score 6.812345"),
        ("pearson", "Truth: 3.8 | Refined: 5.0 | Data: 'A soccer player scores a goal.'"),
        ("mae", "Truth: 3.8 | Refined: 4.2 | Data: 'A soccer player scores a goal.'"),
        ("f1", "val f1 " + "0.6393 " * 200),
    ],
    ids=["a log", "a log on an error", "a rating", "a rating on an error", "a dump of data"],
)
def test_a_librarys_log_a_models_answer_and_printed_data_are_no_scores(
    metric: str, line: str
) -> None:
    assert _trail(line, metric) == []


@pytest.mark.parametrize(
    ("metric", "line", "score"),
    [
        ("accuracy", "val accuracy: 61.20%", 0.612),
        ("f1", "F1 = 61.2 %", 0.612),
        ("mean_absolute_percentage_error", "val MAPE: 12.34%", 0.1234),
        ("rmse", "RMSE: 58,493.81", 58493.81),
        ("rmse", "val rmse: 1,058,493.81", 1058493.81),
        ("mae", "val mae 180.2, 61.25% under the baseline", 180.2),
        ("log_loss", "val log loss 0.4512, 5.20% better", 0.4512),
    ],
)
def test_a_score_is_read_as_the_run_counts_it(metric: str, line: str, score: float) -> None:
    """A percentage as a share of 1, and no comma. No percentage is an mae or a log loss."""
    assert _trail(line, metric) == [score]


def test_a_try_that_ended_without_answers_gives_its_scores_and_not_its_settings() -> None:
    cells = [_cell("threshold 0.26 val f1 0.6245"), _cell("lr 0.05 val f1 0.6471 at 0.39")]

    assert dossier.build(_experiment(cells, score=None)).val_trail == [0.6245, 0.6471]


@pytest.mark.parametrize("name", ["f1", "acc_auc"])
def test_a_line_full_of_scores_names_is_read_at_once(name: str) -> None:
    began = time.perf_counter()

    assert _trail(" ".join([name] * 22)) == []

    assert time.perf_counter() - began < 1


def test_a_number_above_1_is_no_score_whose_best_is_1() -> None:
    assert _trail("val f1 0.6393 in 12.5 s") == [0.6393]
    assert _trail("val accuracy: 61.20", "accuracy") == []
    assert _trail("F1 (C=1.5): 0.55") == [0.55]


@pytest.mark.filterwarnings("ignore:'k'")
def test_where_higher_is_better_the_best_there_is_is_1() -> None:
    """What the trail goes by when it drops a number. The samples averages need a target
    with several labels a row, which no run has."""
    truth = [0, 1, 0, 1, 1, 0]
    for name, spec in REGISTRY.items():
        if spec.direction == "maximize" and not name.endswith("_samples"):
            best = score(spec.task, truth, truth, y_proba=[float(t) for t in truth], include=[name])
            assert best[name] == pytest.approx(1), name


def test_a_line_that_says_val_still_gives_its_last_number() -> None:
    cells = [_cell("val mae (abs loss, lr 0.05, 300 iters) 189.9945")]

    assert dossier.build(_experiment(cells, metric="mae")).val_trail == [189.9945]


@pytest.mark.parametrize(
    ("metric", "scores", "trail"),
    [
        ("f1", [0.55, 0.66, *(0.56 + n / 100 for n in range(8))], [0.66, 0.57, 0.63]),
        ("mae", [180.0, 160.0, *(170.0 + n for n in range(8))], [160.0, 171.0, 177.0]),
        ("f1", [0.55, *(0.56 + n / 100 for n in range(8))], [0.56, 0.57, 0.63]),
    ],
    ids=["the best was earlier", "an error's best was earlier", "the best is among them"],
)
def test_a_trail_holds_the_last_eight_scores_and_the_best(
    metric: str, scores: list[float], trail: list[float]
) -> None:
    """The Critic tells a lucky holdout score by the best of them."""
    kept = _trail("\n".join(f"val {s:.2f}" for s in scores), metric)

    assert (len(kept), kept[0], kept[1], kept[-1]) == (8, *trail)


@pytest.mark.parametrize(
    ("metric", "holdout", "printed", "trail"),
    [
        ("mae", 169.16, (178.51, 0.1414, 178.51, 175.07), [178.51, 175.07]),
        ("mae", 0.1502, (0.1414, 0.1467), [0.1414, 0.1467]),
        ("mae", 169.16, (178.51, 12.3), [178.51, 12.3]),
        ("f1", 0.61, (0.55, 0.0203), [0.55, 0.0203]),
    ],
    ids=["on the log of a price", "a small error", "one far too good", "higher is better"],
)
def test_an_error_in_another_unit_than_the_runs_is_not_on_the_trail(
    metric: str, holdout: float, printed: tuple[float, ...], trail: list[float]
) -> None:
    """As the lowest it would be the best of them, and any holdout score worse than that."""
    lines = "\n".join(f"val {metric} {score}" for score in printed)
    d = dossier.build(_experiment([_cell(lines)], score=holdout, metric=metric))

    assert d.val_trail == trail


@pytest.mark.parametrize(
    ("metric", "before", "line", "trail"),
    [
        ("f1", "0.6275", "val @0.34 ratio 0.6355 baseline 0.6275", [0.6275, 0.6355]),
        ("mae", "185.9897", "val absolute_error loss 188.452 vs tuned 185.9897", [185.9897, 188.452]),
        ("mae", "208.4555", "val without Ram 217.8649  with: 208.4555", [208.4555, 217.8649]),
        # The run's own score names the older number, or a setting stands in front of it.
        ("f1", "0.6446", "val recall 0.7123 f1 0.6446", [0.6446]),
        ("f1", "0.6446", "threshold 0.3512 val f1 0.6446", [0.6446]),
        ("f1", "0.6446", "val @0.3412 0.6446", [0.6446]),
        # The older number alone is called a score, or the one in front is another.
        ("f1", "0.6446", "best_t: 0.3512 val: 0.6446", [0.6446]),
        ("mae", "208.4555", "fit took 121.4512 s, val 208.4555", [208.4555]),
        ("f1", "0.6446", "scores: train 0.9812, val 0.6446", [0.6446]),
        ("f1", "0.6446", "val recall 0.7123 score 0.6446", [0.6446]),
        ("mae", "178.51", "val SelectFromModel 179.2602 (best val 178.51)", [178.51, 179.2602]),
        ("f1", "0.6446", "val ratio 0.6512 train 0.9812 baseline 0.6446", [0.6446, 0.6512]),
        ("f1", "0.6446", "val ratio 0.6512 (recall 0.7123) baseline 0.6446", [0.6446, 0.6512]),
        # Too short to tell a number from another by, or none in front that can be such a score.
        ("f1", "0.64", "val 0.6612 with 0.64", [0.64]),
        ("mae", "208.4555", "lr 0.05123 val 208.4555", [208.4555]),
        ("mae", "208.4555", "val lr 0.05123 208.4555", [208.4555]),
        ("f1", "0.6446", "C 0.6512 f1 0.6446", [0.6446]),
        ("mae", "208.4555", "val 208.4555 (best so far)", [208.4555]),
    ],
)
def test_a_number_the_session_had_before_is_the_older_one_of_a_line(
    metric: str, before: str, line: str, trail: list[float]
) -> None:
    """In five of 24 live tries the trail took the best's number again and lost the new one."""
    assert _trail(f"val {before}\n{line}", metric) == trail


def test_a_number_written_into_a_cell_is_the_older_one_of_its_line() -> None:
    printed = _cell("val, no laptop_ID 183.88300012 (reference with laptop_ID: 179.08)")
    typed = {**printed, "code": "print('val, no laptop_ID', s, '(reference with laptop_ID: 179.08)')"}

    trails = [dossier.build(_experiment([c], metric="mae")).val_trail for c in (printed, typed)]

    assert trails == [[179.08], [183.88300012]]


def test_a_boosters_line_for_each_round_is_not_the_best_score_of_the_session() -> None:
    """XGBoost prints one by default. Where it names the run's own score it is one."""
    rounds = [f"[{n}]\tvalidation_0-logloss:{0.69 - n / 1000:.5f}" for n in range(40)]
    printed = "\n".join([*rounds, "val f1 0.6333"])
    assert _trail(printed, "f1") == [0.6333]
    own = "[1/6] 1 tree, 31 leaves, max depth = 10, train loss: 0.61118, val loss: 0.62394, in 0.01s"
    assert _trail(f"{own}\nval f1 0.5612") == [0.5612]


@pytest.mark.parametrize(
    ("metric", "called"),
    [("rmse", "validation_0-rmse:"), ("mae", "valid_0's l1: "), ("roc_auc", "validation_0-auc:")],
)
def test_a_boosters_line_that_gives_the_runs_own_score_counts(metric: str, called: str) -> None:
    """LightGBM calls an mae l1."""
    first, last = (0.8112, 0.8412) if metric == "roc_auc" else (310.25, 281.12)
    printed = f"[0]\t{called}{first}\n[50]\t{called}{last}"
    assert _trail(printed, metric) == [first, last]


def _names_error(column: str) -> str:
    """What scikit-learn raises when a column seen at fit time is gone, as the kernel gives it."""
    return (
        "ValueError                                Traceback (most recent call last)\n"
        "Cell In[7], line 9\n"
        "----> 9 model.predict(X_ho)\n\n"
        "ValueError: The feature names should match those that were passed during fit.\n"
        "Feature names seen at fit time, yet now missing:\n"
        f"- {column}\n"
    )


def test_an_error_that_ends_in_a_list_of_columns_is_named_by_its_type() -> None:
    d = dossier.build(_experiment([_cell(error=_names_error("Value"))]))

    assert d.failures == [
        "ValueError: The feature names should match those that were passed during fit. "
        "Feature names seen at fit time, yet now missing: - Value"
    ]


def test_two_errors_about_different_columns_are_two_failures() -> None:
    cells = [_cell(error=_names_error(c)) for c in ("Value", "tenure_monthly", "Value")]

    assert [f.rpartition("- ")[2] for f in dossier.build(_experiment(cells)).failures] == [
        "Value",
        "tenure_monthly",
    ]


def test_the_error_named_is_the_last_one_raised_not_the_one_it_came_from() -> None:
    error = (
        "KeyError                                  Traceback (most recent call last)\n"
        "Cell In[4], line 2\n"
        "KeyError: 'v1'\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        "PassTooBig                                Traceback (most recent call last)\n"
        "Cell In[4], line 4\n"
        "PassTooBig: the tuning budget of $15 cannot pay for this pass"
    )

    assert dossier.error_line(error) == (
        "PassTooBig: the tuning budget of $15 cannot pay for this pass"
    )


@pytest.mark.parametrize(
    ("error", "line"),
    [
        (
            "Traceback (most recent call last):\n  File x\nValueError: bad thing: 'Male'",
            "ValueError: bad thing: 'Male'",
        ),
        ("a.b.NotFittedError: fit it\nthen predict", "a.b.NotFittedError: fit it then predict"),
        ("OSError: it stopped\nError output is empty", "OSError: it stopped Error output is empty"),
        (
            "ValueError: All the 5 fits failed.\nTypeError: fit() needs y\nto encode",
            "TypeError: fit() needs y to encode",
        ),
        ("the kernel went away\nand did not say why", "and did not say why"),
        ("RuntimeError: " + "x" * 300, "RuntimeError: " + "x" * 146),
        ("", ""),
    ],
)
def test_an_error_is_one_line_of_at_most_160_characters(error: str, line: str) -> None:
    assert dossier.error_line(error) == line


def test_failures_dedupe_on_the_error_signature() -> None:
    """Same signature as the coder's own breaker, so both agree on "same failure"."""
    cells = [
        _cell(error="Traceback...\nNameError: name 'Xb' is not defined"),
        _cell(error="Traceback (different)...\nNameError: name 'Xb' is not defined"),
        _cell(error="Traceback...\nValueError: could not convert"),
    ]
    d = dossier.build(_experiment(cells))
    assert d.failures == [
        "NameError: name 'Xb' is not defined",
        "ValueError: could not convert",
    ]


def test_session_shape_counts_errors_and_timeouts() -> None:
    cells = [_cell("ok"), _cell(error="X: y", timed_out=True), _cell(error="Z: w")]
    d = dossier.build(_experiment(cells))
    assert (d.cells_run, d.cells_errored, d.cells_timed_out) == (3, 2, 1)
    assert not d.clean
    assert dossier.build(_experiment([_cell("ok")])).clean


def test_host_cells_are_excluded() -> None:
    """The preamble and the fallback floor are host-authored; crediting the agent
    with what the harness printed would misread every session that banked a floor."""
    cells = [
        _cell("loaded: (96, 2) train / (24, 2) holdout", source="preamble"),
        _cell("fallback baseline banked 24 predictions", source="fallback"),
        _cell("train shape (96, 2)"),
    ]
    d = dossier.build(_experiment(cells))
    assert d.cells_run == 1
    assert d.data_facts == ["train shape (96, 2)"]


def test_a_score_the_harness_handed_in_for_the_session_is_marked() -> None:
    lost = _cell(error="RuntimeError: boom")
    floor = _cell("fallback baseline banked 24 predictions", source="fallback")

    assert dossier.build(_experiment([lost, floor])).fallback
    assert not dossier.build(_experiment([lost, _cell("wrote 24")])).fallback
    assert not dossier.build(_experiment([lost, floor], score=None)).fallback


def test_a_failed_experiment_still_yields_a_record() -> None:
    d = dossier.build(_experiment([_cell(error="RuntimeError: boom")], score=None))
    assert d.score is None
    assert d.failures == ["RuntimeError: boom"]


def test_build_never_raises_on_a_malformed_session() -> None:
    """This is the path that runs when everything else already degraded."""
    # `changes` cannot be empty (the Candidate schema rejects that), so these are
    # the malformed shapes that are actually reachable at runtime.
    for changes in (
        {"cells": "not-a-list"},
        {"cells": [None, 7, "x"]},
        {"cells": [{"stdout": None, "source": "agent"}]},
        {"code": None, "cells": []},
    ):
        exp = Experiment(
            candidate=Candidate(description="d", changes=changes, rationale="r"),
            target="t",
            hypothesis="h",
            status="failed",
            result=None,
        )
        assert isinstance(dossier.build(exp), dossier.Dossier)


def test_render_is_bounded_and_states_the_session_shape() -> None:
    printed = "train shape (1000, 14)\nval 0.5500"
    text = dossier.build(_experiment([_cell(printed), _cell(error="A: b")])).render()
    assert "used: OneHotEncoder" in text
    assert "observed: train shape (1000, 14)" in text
    assert "validation: 0.5500" in text
    assert "failed: A: b" in text
    assert "2 cells, 1 errored" in text


def test_facts_and_failures_are_capped() -> None:
    many = "\n".join(f"rows {i} shape ({i}, 3)" for i in range(50))
    errors = [_cell(error=f"Err{i}: msg") for i in range(20)]
    d = dossier.build(_experiment([_cell(many), *errors]))
    assert len(d.data_facts) <= 12
    assert len(d.failures) <= 6


def test_the_result_filter_does_not_eat_ordinary_data_facts() -> None:
    """The substring form of this test ("val" in line) discarded the three most
    common EDA outputs there are, because each contains those letters. A fact the
    session printed and the extractor dropped is a fact the supervisor never sees.
    """
    kept = dossier.build(
        _experiment(
            [_cell("missing values: 11\nunique values in PaymentMethod: 4\ninterval columns: 3\n")]
        )
    ).data_facts

    assert len(kept) == 3


def test_validation_scores_are_still_kept_out_of_the_data_facts() -> None:
    """They are a result, not a data fact, and they have their own field."""
    d = dossier.build(
        _experiment([_cell("rows 1000\nValidation f1: 0.55\nval_f1: 0.61\nval score 0.58")])
    )

    assert d.data_facts == ["rows 1000"]
    assert d.val_trail == [0.55, 0.61, 0.58]


def test_each_rank_line_gives_its_own_sample_score() -> None:
    cells = [
        _cell(
            "sample score 0.7100 for BASE on 100 records; 1st of 1 ranked so far\n"
            "sample score 0.7400 for v1 on 97 records (3 the provider never answered); 1st "
            "of 2 ranked so far\n"
            "sample score: none for v2; the provider answered none of its 100 records, so it "
            "is not ranked\n"
            "sample score 0.6000 for v3 on 100 records; 3rd of 3 ranked so far"
        )
    ]

    assert dossier.build(_experiment(cells)).val_trail == [0.71, 0.74, 0.6]


def test_best_s_check_is_the_trail_once_it_is_printed() -> None:
    """The winner's score on the rows best() checked, listed first on its line, not the
    best of the sample scores before it, which luck flatters most."""
    ranks = "sample score 0.7100 for BASE on 100 records; 1st of 1 ranked so far\n"
    ranks += "sample score 0.7900 for v1 on 100 records; 1st of 2 ranked so far\n"
    checked = (
        "best: the tuning budget stopped the check at 140 records (the tuning budget of $5 "
        "cannot pay for this pass: 100 calls at about $1.00 each; $4.20 is left)\n"
        "best: top 2 checked on 140 records: v1 0.7500, BASE 0.7300; v1 wins"
    )
    stopped = "best: time ran out at 157 records; send the same cell again to finish, the "
    stopped += "answers so far are cached"

    assert dossier.build(_experiment([_cell(ranks)])).val_trail == [0.71, 0.79]
    assert dossier.build(_experiment([_cell(ranks + stopped)])).val_trail == [0.71, 0.79]
    assert dossier.build(_experiment([_cell(ranks), _cell(checked)])).val_trail == [0.75]
    tie = "best: top 2 checked on 200 records: BASE 0.7300, v1 0.7300; a tie keeps BASE"
    assert dossier.build(_experiment([_cell(ranks + tie)])).val_trail == [0.73]


def test_a_best_line_other_than_the_check_gives_the_trail_no_number() -> None:
    """Their numbers are dollars, seconds or records. "re-score" holds "score", so a line
    naming it once passed a dollar figure off as a validation score."""
    ranks = "sample score 0.7100 for BASE on 100 records; 1st of 1 ranked so far\n"
    ranks += "sample score 0.7900 for v1 on 100 records; 1st of 2 ranked so far\n"
    notes = (
        "best: BASE could not be ranked (the tuning budget of $2.00 cannot pay for this pass: "
        "100 calls at about $0.01 each; $1.50 is left, $0.50 more is held for the winner's "
        "re-score), so the top 2 are of the prompts ranked\n"
        "best: only v1 is ranked, so this is v1\n"
        "best: the submit after it needs about 1,500.5 s for 2,000 holdout records at 0.75 s "
        "a call, more than one cell runs (540 s), so that cell will be cut while it submits\n"
        "rank: time ran out at 54 of 100 records for v2; send the same cell again to finish, "
        "the answers so far are cached"
    )

    assert dossier.build(_experiment([_cell(ranks + notes)])).val_trail == [0.71, 0.79]


def test_the_copied_row_warning_gives_the_trail_no_number_from_the_quoted_row() -> None:
    cells = [
        _cell(
            "rank warning: this prompt quotes 1 measured training row(s) word for word, e.g. "
            "'rated 4.5 out of 5 by the reviewer'; take few-shot examples from EXAMPLES, or "
            "its sample score stops predicting the holdout\n"
            "sample score 0.8100 for v1 on 100 records; 1st of 2 ranked so far"
        )
    ]

    assert dossier.build(_experiment(cells)).val_trail == [0.81]


def test_a_table_sessions_cv_line_still_records_its_mean() -> None:
    cells = [_cell("CV scores: [0.7812 0.8034 0.8456] mean 0.8101\nval score 0.82")]

    assert dossier.build(_experiment(cells)).val_trail == [0.8101, 0.82]
