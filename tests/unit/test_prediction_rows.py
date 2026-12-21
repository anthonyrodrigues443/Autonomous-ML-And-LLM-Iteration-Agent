"""predictions.csv is read back as pandas writes it: a value holding a comma, a quote or
a line break comes back as it was written, so a class name or an answer with one scores
as itself. Every writer in iterate writes the file with pandas."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from iterate.adapters.data.tabular import load_csv
from iterate.core import codegen
from iterate.core.coder import _validate_predictions

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

# PlantVillage's class names, one with a comma, beside two without.
_CLASSES = ["Pepper,_bell___healthy", "Tomato___healthy", "Potato___Late_blight"]
_ANSWERS = ["Pepper,_bell___healthy", 'say "hi"', "two\nlines", "plain"]


def _written(values: list[Any]) -> bytes:
    """The file as the harness writes it, in every family."""
    return pd.Series(values).to_csv(index=False, header=False).encode()


def _dataset(tmp_path: Path, labels: list[str], rows: int = 60) -> Any:
    frame = pd.DataFrame(
        {"x": list(range(rows)), "label": [labels[i % len(labels)] for i in range(rows)]}
    )
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return load_csv(path, target="label")


def test_a_class_name_with_a_comma_scores_as_itself(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, _CLASSES)
    truth = [str(t) for t in ds.test_target]
    assert "Pepper,_bell___healthy" in truth

    result = codegen.score_predictions(ds, _written(truth), metric="accuracy", experiment_id="e")

    assert result.error is None
    assert result.metrics is not None
    assert result.metrics.primary_value == pytest.approx(1.0)


def test_an_answer_with_a_comma_a_quote_or_a_line_break_comes_back_as_written(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, _ANSWERS)
    truth = [str(t) for t in ds.test_target]
    assert set(truth) == set(_ANSWERS)

    result = codegen.score_predictions(
        ds, _written(truth), metric="accuracy", experiment_id="e", open_vocabulary=True
    )

    assert result.error is None
    assert result.metrics is not None
    assert result.metrics.primary_value == pytest.approx(1.0)
    assert json.loads(result.artifacts[codegen.ANSWERS_JSON]) == truth


def _spaced(tmp_path: Path) -> Any:
    """Labels written as "0, cat", so each keeps the space after the comma."""
    path = tmp_path / "spaced.csv"
    rows = "".join(f"{i}, {'cat' if i % 2 else 'dog'}\n" for i in range(60))
    path.write_text("x,label\n" + rows)
    return load_csv(path, target="label")


@pytest.mark.parametrize("open_vocabulary", [False, True], ids=["table and image", "prompt"])
def test_a_label_with_a_space_at_an_end_scores_as_itself(
    tmp_path: Path, open_vocabulary: bool
) -> None:
    ds = _spaced(tmp_path)
    truth = [str(t) for t in ds.test_target]
    assert all(label.startswith(" ") for label in truth)

    result = codegen.score_predictions(
        ds,
        _written(truth),
        metric="accuracy",
        experiment_id="e",
        open_vocabulary=open_vocabulary,
    )

    assert result.error is None
    assert result.metrics is not None
    assert result.metrics.primary_value == pytest.approx(1.0)


def test_the_host_scores_a_label_with_a_space_at_an_end_as_the_kernel_does(
    tmp_path: Path,
) -> None:
    from iterate.targets.prompt import PromptTarget

    ds = _spaced(tmp_path)
    target = PromptTarget(
        ds,
        metric="accuracy",
        task="name the animal",
        target_backend="ollama",
        target_model="m",
        run=None,
    )
    answers = [str(t) for t in ds.test_target]
    rows = list(range(ds.n_test))

    assert target._score(answers, rows)["accuracy"] == pytest.approx(1.0)
    # As the kernel stores them, without the space.
    assert target._score([a.strip() for a in answers], rows)["accuracy"] == pytest.approx(1.0)


def test_an_empty_value_reads_back_empty() -> None:
    text = _written(["a", "", float("nan"), "b"]).decode().strip()
    assert codegen.prediction_rows(text, expected=4) == ["a", "", "", "b"]


def test_a_file_written_as_plain_lines_reads_as_before() -> None:
    assert codegen.prediction_rows("a,b\nc\n d", expected=3) == ["a,b", "c", " d"]
    # A value opening with a quote that no writer closed: only plain lines make 3 rows.
    assert codegen.prediction_rows('"a\nb\nc', expected=3) == ['"a', "b", "c"]


def test_the_finish_check_counts_rows_as_the_scorer_does() -> None:
    assert _validate_predictions(_written(_ANSWERS), len(_ANSWERS)) is None


def test_the_finish_check_still_finds_an_index_column() -> None:
    with_index = pd.Series(_CLASSES * 2).to_csv(index=True, header=False).encode()
    assert "index column" in str(_validate_predictions(with_index, len(_CLASSES) * 2))


def test_a_record_never_answered_is_found_on_its_own_row() -> None:
    preds = _written(["two\nlines", "__no_reply__", "x"])
    assert codegen.unreported_no_reply(b'{"no_reply_rows": [1]}', preds, expected=3) is None
    assert "1 records as never answered" in str(
        codegen.unreported_no_reply(b'{"no_reply_rows": []}', preds, expected=3)
    )
