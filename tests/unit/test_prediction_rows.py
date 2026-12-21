"""predictions.csv is read back exactly as pandas writes it, as every writer in iterate
does: a value holding a comma, a quote, a line break or a space at either end comes back
as it was written, and every reader compares it exactly, as the session does."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from iterate.adapters.compute.runner import RunResult
from iterate.adapters.data.tabular import load_csv
from iterate.core import codegen
from iterate.core.coder import CodingAgent, _validate_predictions
from iterate.core.prompt_runtime import TUNING_RUN_ENV, scorer_for
from iterate.core.prompting import baseline_prompt
from iterate.targets.prompt import PromptTarget
from tests.unit.prompt_fixtures import (
    LABELS,
    MODEL,
    TASK,
    InProcessKernel,
    TargetUnderTest,
    comments,
    keep_import_hooks,
    meta_json,
    open_ledger,
    prompt_folder,
    truth_of,
)
from tests.unit.test_coder import _FakeLLM, _finish, _run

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


def _spaced(
    tmp_path: Path, classes: tuple[str, ...] = ("cat", "dog"), *, after: bool = False
) -> Any:
    """Labels written as "0, cat", so each keeps the space after the comma, or as
    "0,cat " with ``after``."""
    path = tmp_path / "spaced.csv"
    cell = "{},{} " if after else "{}, {}"
    rows = "".join(cell.format(i, classes[i % len(classes)]) + "\n" for i in range(60))
    path.write_text("x,label\n" + rows)
    return load_csv(path, target="label")


def _comments_of(tmp_path: Path, values: tuple[str, str]) -> Any:
    """40 comments, 32 to train on and 8 held out, each label one of ``values``, in a
    CSV pandas wrote."""
    path = tmp_path / "comments.csv"
    labels = [values[1] if i % 4 == 0 else values[0] for i in range(40)]
    texts = [f"comment number {i}" for i in range(40)]
    pd.DataFrame({"text": texts, "label": labels}).to_csv(path, index=False)
    return load_csv(path, target="label")


def _plain_with_an_open_quote(n: int) -> bytes:
    """Plain lines a cell wrote by hand: the first opens a quote nothing closes, so read
    as CSV it swallows every row after it, and the second is marked never answered."""
    return "\n".join(['"not toxic', "__no_reply__", *["not toxic"] * (n - 2)]).encode()


def _session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: Any,
    labels: list[str] | None,
    cells: tuple[str, ...],
    *,
    cap: float | None = None,
) -> tuple[Any, InProcessKernel]:
    """A prompt session on the live path, run in this process with the real preamble:
    the coder runs ``cells`` and finishes, the model under test answers every record
    right, and the run's tuning budget is ``cap``."""
    cache = tmp_path / "answers.db"
    ledger = open_ledger(cache, cap=cap)
    under_test = TargetUnderTest(truth_of(dataset))
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: under_test)
    monkeypatch.setenv(TUNING_RUN_ENV, ledger.run)
    keep_import_hooks(monkeypatch)
    meta = json.loads(meta_json(dataset, cache))
    meta.update(labels=labels, baseline_prompt=baseline_prompt(TASK, labels).as_dict())
    kernel = InProcessKernel(tmp_path / "kernel")
    agent = CodingAgent(
        _FakeLLM([*(_run(code) for code in cells), _finish(), _finish(), _finish()]),
        kernel,  # type: ignore[arg-type]
        metric="accuracy",
        preamble=codegen.prompt_session_preamble(),
        extra_inputs={codegen.META_JSON: json.dumps(meta).encode()},
        floor_cell=codegen.prompt_fallback_baseline(),
        family="prompt",
        install=False,
        max_cells=8,
    )
    return agent.run(dataset=dataset, brief="b", experiment_id="it-1"), kernel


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


def test_an_empty_value_reads_back_empty() -> None:
    text = _written(["a", "", float("nan"), "b"]).decode().strip()
    assert codegen.prediction_rows(text, expected=4) == ["a", "", "", "b"]


def test_a_file_written_as_plain_lines_reads_as_before() -> None:
    assert codegen.prediction_rows("a,b\nc\n d", expected=3) == ["a,b", "c", " d"]
    # A value opening with a quote that no writer closed: only plain lines make 3 rows.
    assert codegen.prediction_rows('"a\nb\nc', expected=3) == ['"a', "b", "c"]


def test_line_ends_after_the_last_row_are_not_rows(tmp_path: Path) -> None:
    """However many line ends a writer left after the last row, they go, on the reader,
    the scorer and the finish check."""
    assert codegen.prediction_rows("a\nb\n\n\n", expected=2) == ["a", "b"]
    assert codegen.prediction_rows(_written(_ANSWERS).decode() + "\r\n", expected=4) == _ANSWERS
    ds = _dataset(tmp_path, ["a", "b"])
    truth = [str(t) for t in ds.test_target]

    for blob in (("\n".join(truth) + "\n\n\n").encode(), _written(truth) + b"\r\n"):
        result = codegen.score_predictions(ds, blob, metric="accuracy", experiment_id="e")
        assert result.error is None
        assert result.metrics is not None
        assert result.metrics.primary_value == pytest.approx(1.0)
        assert _validate_predictions(blob, ds.n_test) is None


def test_a_marker_with_spaces_around_it_is_a_marker_and_a_file_of_spaces_is_empty(
    tmp_path: Path,
) -> None:
    """A never-answered or unusable marker a cell wrote with spaces around it is found,
    and stored as the marker; only the empty-file check reads the text stripped."""
    ds = _dataset(tmp_path, ["a", "b"])
    n = ds.n_test
    truth = [str(t) for t in ds.test_target]
    marked = "\n".join([" __no_reply__ ", *truth[1:]]).encode()

    result = codegen.score_predictions(
        ds, marked, metric="accuracy", experiment_id="e", open_vocabulary=True
    )

    assert result.metrics is not None
    assert result.metrics.n_samples == n - 1
    assert result.metrics.primary_value == pytest.approx(1.0)
    assert json.loads(result.artifacts[codegen.ANSWERS_JSON]) == ["__no_reply__", *truth[1:]]
    assert "1 records as never answered" in str(
        codegen.unreported_no_reply(b'{"no_reply_rows": []}', marked)
    )
    unusable = "\n".join([" __unparseable__"] * n).encode()
    assert "every record came back unusable" in str(
        codegen.score_predictions(
            ds, unusable, metric="accuracy", experiment_id="e", open_vocabulary=True
        ).error
    )
    for blob in (b"  \n", b"\n\n"):
        empty = codegen.score_predictions(ds, blob, metric="accuracy", experiment_id="e")
        assert "predictions file was empty" in str(empty.error)
        assert _validate_predictions(blob, n) == "predictions.csv is empty"


def test_a_marker_a_cell_wrote_with_spaces_is_compared_as_the_marker(tmp_path: Path) -> None:
    """On a number to predict, a pass is weighed against a bar that left a record
    unanswered on the records both answered. A marker a cell wrote with spaces around
    it is read there as the scorer reads it: unusable is the training median, not a
    number that cannot be read, and never answered is left out."""
    path = tmp_path / "numbers.csv"
    path.write_text("text,y\n" + "".join(f"q {i},{i * 0.5}\n" for i in range(60)))
    ds = load_csv(path, target="y")
    truth = [str(t) for t in ds.test_target]
    target = PromptTarget(
        ds, metric="rmse", task=TASK, target_backend="ollama", target_model=MODEL, run=None
    )

    def judged(answers: list[str]) -> Any:
        return codegen.score_predictions(
            ds, _written(answers), metric="rmse", experiment_id="e", open_vocabulary=True
        )

    mine = judged([truth[0], " __unparseable__", *truth[2:]])
    assert json.loads(mine.artifacts[codegen.ANSWERS_JSON])[1] == "__unparseable__"
    for marker in ("__no_reply__", " __no_reply__ "):
        bar = judged([marker, *truth[1:]])
        pair = target.paired_scores(mine, bar)
        assert pair is not None
        assert pair[0] > 0.0
        assert pair[1] == pytest.approx(0.0)


def test_a_value_of_spaces_that_opens_or_ends_the_file_is_a_value(tmp_path: Path) -> None:
    """Only the line ends after the last row go; the spaces of the first and last
    values stay, on every reader."""
    ds = _dataset(tmp_path, ["a", "b"])
    n = ds.n_test
    answers = [" ", *[str(t) for t in ds.test_target][1:-1], " "]
    written = _written(answers)
    assert written.startswith(b" \n")
    assert written.endswith(b"\n \n")

    result = codegen.score_predictions(
        ds, written, metric="accuracy", experiment_id="e", open_vocabulary=True
    )

    assert result.error is None
    assert json.loads(result.artifacts[codegen.ANSWERS_JSON]) == answers
    assert _validate_predictions(written, n) is None
    marked = _written([*answers[:-1], "__no_reply__"])
    reported = json.dumps({"no_reply_rows": [n - 1]}).encode()
    assert codegen.unreported_no_reply(reported, marked, expected=n) is None


def test_a_file_with_lone_carriage_returns_reads_as_plain_lines(tmp_path: Path) -> None:
    """The CSV reader refuses a carriage return inside an unquoted value, so the file is
    read as plain lines."""
    assert codegen.prediction_rows("a\rb\rc\r", expected=3) == ["a", "b", "c"]
    ds = _dataset(tmp_path, ["a", "b"])
    truth = [str(t) for t in ds.test_target]
    written = "\r".join(truth).encode()

    result = codegen.score_predictions(ds, written, metric="accuracy", experiment_id="e")

    assert result.error is None
    assert result.metrics is not None
    assert result.metrics.primary_value == pytest.approx(1.0)
    assert _validate_predictions(written, ds.n_test) is None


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


@pytest.mark.parametrize("open_vocabulary", [False, True], ids=["table and image", "prompt"])
@pytest.mark.parametrize("after", [False, True], ids=["space before", "space after"])
@pytest.mark.parametrize("classes", [("cat", "dog"), ("cat", "dog", "cow")], ids=["2", "3"])
def test_a_label_with_a_space_at_an_end_scores_as_itself(
    tmp_path: Path, classes: tuple[str, ...], after: bool, open_vocabulary: bool
) -> None:
    """Before, the scorer stripped each prediction and not the label, every prediction
    right: on the table path two classes could not be scored at all and three or more
    scored 0.0, and on the prompt path both scored 0.0."""
    ds = _spaced(tmp_path, classes, after=after)
    truth = [str(t) for t in ds.test_target]
    assert all(label != label.strip() for label in truth)
    assert len(set(truth)) == len(classes)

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


def test_every_scorer_compares_a_label_with_a_space_at_an_end_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The judge of a kernel pass, the host's own pass and the session's scorers give
    one number for the same answers, and an answer without the label's space is wrong
    on every one of them."""
    classes = (" cat", " dog", " cow")
    ds = _spaced(tmp_path, tuple(c.strip() for c in classes))
    truth = [str(t) for t in ds.test_target]
    rows = list(range(ds.n_test))
    answers = [classes[(classes.index(t) + 1) % 3] for t in truth[:2]] + truth[2:]
    target = PromptTarget(
        ds, metric="accuracy", task=TASK, target_backend="ollama", target_model=MODEL, run=None
    )
    monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    keep_import_hooks(monkeypatch)
    monkeypatch.chdir(prompt_folder(tmp_path / "kernel", ds, tmp_path / "answers.db"))
    session: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), session)

    def every_score(given: list[str]) -> list[float]:
        judged = codegen.score_predictions(
            ds, _written(given), metric="accuracy", experiment_id="e", open_vocabulary=True
        )
        assert judged.metrics is not None
        return [
            judged.metrics.primary_value,
            target._score(given, rows)["accuracy"],
            scorer_for("accuracy", "classification")(truth, given),
            session["evaluate"](given, ds.test_target),
        ]

    assert every_score(answers) == pytest.approx([(ds.n_test - 2) / ds.n_test] * 4)
    assert every_score([a.strip() for a in truth]) == pytest.approx([0.0] * 4)


_A_TREE = (
    "from sklearn.tree import DecisionTreeClassifier\n"
    "def train_and_predict(X_train, y_train, X_holdout):\n"
    "    model = DecisionTreeClassifier(random_state=0).fit(X_train[['k']], y_train)\n"
    "    return model.predict(X_holdout[['k']]), model.predict_proba(X_holdout[['k']])\n"
)


@pytest.mark.parametrize(
    "classes", [("a", "b", " c"), ("yes", "yes ", "no")], ids=["a b ' c'", "yes 'yes ' no"]
)
def test_probabilities_line_up_with_labels_that_keep_their_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classes: tuple[str, ...]
) -> None:
    """The model writes its probability columns in its own class order, the labels as
    it read them, and the scorer orders them by the holdout's labels as they are."""
    path = tmp_path / "data.csv"
    path.write_text("x,k,label\n" + "".join(f"{i},{i % 3},{classes[i % 3]}\n" for i in range(120)))
    ds = load_csv(path, target="label")
    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in codegen.build_inputs(ds).items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    exec(codegen.assemble_script(_A_TREE), {})

    def scored(metric: str) -> dict[str, float]:
        result = codegen.score_predictions(
            ds,
            (folder / codegen.PREDICTIONS_CSV).read_bytes(),
            metric=metric,
            experiment_id="e",
            probabilities_csv=(folder / codegen.PROBABILITIES_CSV).read_bytes(),
        )
        assert result.error is None
        assert result.metrics is not None
        return result.metrics.values

    ranked = scored("roc_auc")
    assert ranked["roc_auc"] == pytest.approx(1.0)
    assert ranked["accuracy"] == pytest.approx(1.0)
    assert scored("log_loss")["log_loss"] < 0.01


def test_a_malformed_extra_probabilities_file_still_scores_the_labels(tmp_path: Path) -> None:
    """On the prompt path an integer label is compared as text, and the score taken
    again without a probabilities file that cannot be read compares it the same way."""
    path = tmp_path / "data.csv"
    path.write_text("x,label\n" + "".join(f"{i},{i % 2}\n" for i in range(60)))
    ds = load_csv(path, target="label")
    assert ds.test_target.dtype.kind == "i"
    truth = [str(t) for t in ds.test_target]
    three_wide = pd.DataFrame([[0.2, 0.3, 0.5]] * ds.n_test).to_csv(index=False, header=False)

    result = codegen.score_predictions(
        ds,
        _written(truth),
        metric="accuracy",
        experiment_id="e",
        probabilities_csv=three_wide.encode(),
        open_vocabulary=True,
    )

    assert result.error is None
    assert result.metrics is not None
    assert result.metrics.primary_value == pytest.approx(1.0)


def test_the_fingerprint_reads_the_file_as_the_scorer_does() -> None:
    """`submit()` fingerprints the answers it wrote, and pandas wrote them quoted or with
    a space at either end of the file: read back, they are the same answers. The same
    answers rewritten by hand as plain lines are read by the holdout's size, as the
    scorer reads them: as plain lines where the CSV reading falls short of it, and
    without the quote of the last row when only that row opens one."""
    answers = [" cat", "a, b", 'say "hi"', "two\nlines", "", "dog "]
    digest = hashlib.sha256(chr(10).join(answers).encode()).hexdigest()
    submitted = json.dumps({"answers_sha256": digest}).encode()

    assert codegen.submission_was_swapped(submitted, _written(answers)) is None
    assert codegen.submission_was_swapped(submitted, _written(answers), expected=6) is None
    stripped = _written([a.strip() for a in answers])
    assert codegen.submission_was_swapped(submitted, stripped, expected=6) is not None
    by_hand = json.dumps({"answers_sha256": hashlib.sha256(b'"cat\ndog').hexdigest()})
    assert codegen.submission_was_swapped(by_hand.encode(), b'"cat\ndog\n', expected=2) is None
    assert codegen.prediction_rows('"cat\ndog\n', expected=2) == ['"cat', "dog"]
    last = json.dumps({"answers_sha256": hashlib.sha256(b'dog\n"cat').hexdigest()})
    assert codegen.submission_was_swapped(last.encode(), b'dog\n"cat\n', expected=2) is not None
    assert codegen.prediction_rows('dog\n"cat\n', expected=2) == ["dog", "cat"]


_RIGHT_ANSWERS = [
    pytest.param(("fine", "toxic, very"), True, id="a comma"),
    pytest.param(("fine", 'say "hi"'), True, id="a quote"),
    pytest.param((" not toxic", " toxic"), True, id="a space before, the first answer too"),
    pytest.param(("not toxic ", "toxic "), True, id="a space after, the last answer too"),
    pytest.param(("fine", "two\nlines"), False, id="free text with a line break"),
]


@pytest.mark.parametrize("stopped", [False, True], ids=["submit", "submit then a budget stop"])
@pytest.mark.parametrize(("values", "closed"), _RIGHT_ANSWERS)
def test_a_right_answer_pandas_quotes_or_edges_with_a_space_scores_on_the_live_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    values: tuple[str, str],
    closed: bool,
    stopped: bool,
) -> None:
    """`submit()` writes each file below with pandas, and read as plain lines and
    stripped, as the fingerprint read it, none is the answers it fingerprinted: every
    honest submit was refused as swapped. With a budget stop after the submit, the
    session is scored only on a submit it finished, so that check reads the file too.
    The cap leaves room for the submit's eight $1 calls and three of the sample's, at
    $64 a call at its worst for a label and $512 for free text."""
    ds = _comments_of(tmp_path, values)
    cells: tuple[str, ...] = ("submit(BASE)",)
    if stopped:
        cells = (*cells, "ask(BASE, X_train.head(20))", "print('after the stop')")

    out, kernel = _session(
        tmp_path,
        monkeypatch,
        ds,
        list(values) if closed else None,
        cells,
        cap=(75.0 if closed else 523.0) if stopped else None,
    )

    answers = [str(t) for t in ds.test_target]
    written = kernel.read_output(codegen.PREDICTIONS_CSV)
    assert written == _written(answers)
    assert written.decode().strip() != "\n".join(answers)
    assert (kernel.read_output(codegen.TUNING_BUDGET_TXT) is not None) is stopped
    assert out.result.error is None
    assert out.result.metrics is not None
    assert out.result.metrics.primary_value == pytest.approx(1.0)
    assert codegen.PROMPT_JSON in out.result.artifacts


@pytest.mark.parametrize("stopped", [False, True], ids=["submit", "submit then a budget stop"])
@pytest.mark.parametrize(
    ("quoted", "stands"),
    [('"quoted', True), ('"hi" there', False)],
    ids=["a quote nothing closes", "a quote closed on its line"],
)
def test_a_submit_written_again_as_plain_lines_is_read_as_the_scorer_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quoted: str, stands: bool, stopped: bool
) -> None:
    """A cell writes the submit's own answers again as plain lines, two opening a double
    quote, neither on the last row. Where the CSV reading falls short of the holdout's
    size the file is read as plain lines, the submit's answers, and it stands. Where
    each quote closes on its own line the CSV reading has the holdout's size and drops
    the quotes, so what would be scored is not what was fingerprinted, and the file is
    refused as swapped, or not scored after a budget stop."""
    values = ("fine", quoted)
    ds = _comments_of(tmp_path, values)
    cells: tuple[str, ...] = (
        "answers = submit(BASE)",
        "open('predictions.csv', 'w').write(chr(10).join(answers))",
    )
    if stopped:
        cells = (*cells, "ask(BASE, X_train.head(20))", "print('after the stop')")

    out, kernel = _session(
        tmp_path, monkeypatch, ds, list(values), cells, cap=75.0 if stopped else None
    )

    answers = [str(t) for t in ds.test_target]
    assert answers.count(quoted) == 2
    assert answers[-1] != quoted
    assert kernel.read_output(codegen.PREDICTIONS_CSV) == "\n".join(answers).encode()
    assert (kernel.read_output(codegen.TUNING_BUDGET_TXT) is not None) is stopped
    if stands:
        assert out.result.error is None
        assert out.result.metrics is not None
        assert out.result.metrics.primary_value == pytest.approx(1.0)
    else:
        assert out.result.metrics is None
        refused = "not scored: " if stopped else "does not match the answers submit() produced"
        assert refused in str(out.result.error)


_BY_HAND = "open('predictions.csv', 'w').write({!r})\n"
_REPORTS_NONE = (
    "open('prompt.json', 'w').write(json.dumps("
    "{'system': 's', 'user_template': '{text}', 'no_reply_rows': []}))\n"
)


@pytest.mark.parametrize("with_prompt", [False, True], ids=["no prompt.json", "prompt.json"])
def test_every_reader_reads_a_hand_written_file_by_the_holdout_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_prompt: bool
) -> None:
    """Read by the holdout's size, the file is plain lines on every reader: the scorer
    and the finish check count its rows, and the never-answered check finds the record
    a cell marked, on the host's path and on both of the live path's."""
    ds = comments(tmp_path / "data")
    n = ds.n_test
    plain = _plain_with_an_open_quote(n)
    scored = codegen.score_predictions(
        ds, plain, metric="accuracy", experiment_id="e", open_vocabulary=True
    )
    assert scored.metrics is not None
    assert scored.metrics.n_samples == n - 1
    assert _validate_predictions(plain, n) is None
    run_result = RunResult(
        stdout="",
        stderr="",
        exit_code=0,
        outputs={
            codegen.PREDICTIONS_CSV: plain,
            codegen.PROMPT_JSON: b'{"system": "s", "user_template": "{text}", "no_reply_rows": []}',
        },
    )
    target = PromptTarget(
        ds, metric="accuracy", task=TASK, target_backend="ollama", target_model=MODEL, run=None
    )
    assert "1 records as never answered" in str(target.score_code_job(run_result, "it-1").error)

    cell = _BY_HAND.format(plain.decode()) + (_REPORTS_NONE if with_prompt else "")
    out, kernel = _session(tmp_path, monkeypatch, ds, LABELS, (cell,))

    assert kernel.read_output(codegen.PREDICTIONS_CSV) == plain
    assert (kernel.read_output(codegen.PROMPT_JSON) is not None) is with_prompt
    assert out.result.metrics is None
    assert "1 records as never answered that submit() did not report" in str(out.result.error)
