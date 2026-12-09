"""Tests for the deterministic experiment dossier.

The contract under test is narrow and load-bearing: a dossier never invents. Every
fact it carries must be traceable to something the session printed or a count of
the cell records, because this record is the Summarizer's fallback and a fallback
that could hallucinate would be worse than none.
"""

from __future__ import annotations

from typing import Any

from iterate.core import dossier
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


def _experiment(cells: list[dict[str, Any]], *, score: float | None = 0.61) -> Experiment:
    result = (
        ExperimentResult(
            experiment_id="e",
            metrics=Metrics(
                values={"f1": score}, primary="f1", direction="maximize", n_samples=100
            ),
        )
        if score is not None
        else ExperimentResult(experiment_id="e", error="code-gen contract: no predictions")
    )
    return Experiment(
        candidate=Candidate(
            description="Target encoding attempt",
            changes={"code": _CODE, "cells": cells},
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed" if score is not None else "failed",
        result=result,
    )


def test_techniques_and_score_come_from_the_deterministic_sources() -> None:
    d = dossier.build(_experiment([_cell("done")], score=0.61))
    assert d.techniques == ["OneHotEncoder", "HistGradientBoostingClassifier"]
    assert d.score == 0.61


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
    """Live on EuroSAT, 2026-09-18: FIT and SUBMITTED carry `"val"` inside their JSON,
    so the last float on the line is whatever the payload ends with, and the run's
    best.ipynb read `0.9737 -> 0.0000 -> 0.9804`."""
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
    # Both remaining entries are scores the session really printed, at two precisions.
    assert dossier.build(_experiment(cells)).val_trail == [0.9737, 0.9736982918764658]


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
