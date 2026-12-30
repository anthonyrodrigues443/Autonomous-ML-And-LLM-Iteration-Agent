"""`iterate run --labels-as classes|numbers`: whole-number labels read as the flag says on a
table, a CSV of images, a folder and a prompt run, the metric still picked for the task the
flag names, and labels the flag cannot honestly name refused with the reason. The loop entry
is stubbed; nothing trains and no model is called."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.cli import app
from iterate.core import researcher as researcher_module
from tests.unit.evals_fixtures import with_no_evals
from tests.unit.image_fixtures import class_tree, png, stub_image_run
from tests.unit.test_cli_run import _plain, _stub_run_orchestrator, _stub_run_supervised
from tests.unit.test_cli_run_images import _Chooser, _csv, _Papers

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

runner = CliRunner(env={"COLUMNS": "1000"})
_RESEARCH = researcher_module.Researcher.research


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run folders, memory and copies under tmp_path, and a prompt run's probe answers 16
    tokens for nothing, as in test_cli_run."""
    from iterate.core import tuning

    def probe(*args: Any, **kwargs: Any) -> Any:
        return cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"),
            in_factor=1.0,
            cost="The probe made 1 call.",
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "dot" / "runs"))
    monkeypatch.setenv("ITERATE_MEMORY_DB", str(tmp_path / "dot" / "memory.db"))
    monkeypatch.setattr(cli_module, "_probe_target", probe)
    cli_module.get_settings.cache_clear()
    yield
    cli_module.get_settings.cache_clear()


@pytest.fixture
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    return stub_image_run(monkeypatch, tmp_path)


def _ids(tmp_path: Path) -> Path:
    """25 class ids, five rows each, which the rule reads as numbers."""
    path = tmp_path / "ids.csv"
    pd.DataFrame({"f1": range(125), "y": [i % 25 for i in range(125)]}).to_csv(path, index=False)
    return path


def _speeds(tmp_path: Path) -> Path:
    """15 wind-speed buckets, which the rule reads as classes."""
    path = tmp_path / "speeds.csv"
    pd.DataFrame({"f1": range(75), "speed": [5 * (i % 15) for i in range(75)]}).to_csv(
        path, index=False
    )
    return path


def test_labels_as_flips_a_tables_whole_number_labels_and_says_it_came_from_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for data, target, labels_as, task, metric, how in (
        (_ids(tmp_path), "y", "classes", "classification", "f1_macro", 25),
        (_speeds(tmp_path), "speed", "numbers", "regression", "mae", 15),
    ):
        captured = _stub_run_supervised(monkeypatch)
        argv = ["--data", str(data), "--target", target, "--labels-as", labels_as]
        result = runner.invoke(app, ["run", *argv, "--no-research", "--plain"])
        assert result.exit_code == 0, result.output
        assert captured["dataset"].task == task
        assert captured["target"]._metric == metric
        text = _plain(result.output)
        assert (
            f"target {target!r} read as {task} ({how} distinct integer values), from --labels-as"
            in text
        )
        assert "pass --metric to override" not in text


def test_a_spec_runs_notebook_loads_the_split_the_run_measured_on_as_the_flag_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nbformat

    from iterate.adapters.data.tabular import load_csv

    data = tmp_path / "scores.csv"
    pd.DataFrame(
        {"a": [(i * 37) % 101 for i in range(300)], "y": [1 + i % 5 for i in range(300)]}
    ).to_csv(data, index=False)
    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LinearRegression")
    argv = ["--data", str(data), "--target", "y", "--labels-as", "numbers", "--spec"]

    result = runner.invoke(app, ["run", *argv, "--no-research", "--plain"])

    assert result.exit_code == 0, result.output
    notebook = nbformat.read(tmp_path / "dot" / "runs" / "testrun" / "best.ipynb", as_version=4)
    load = next(cell.source for cell in notebook.cells if "load_csv(" in cell.source)
    loaded: dict[str, Any] = {}
    exec(load, loaded)
    measured = load_csv(data, target="y", labels_as="numbers")
    assert list(loaded["ds"].test_features.index) == list(measured.test_features.index)
    assert loaded["ds"].task == "regression"


def test_the_metric_step_still_picks_the_metric_from_the_metrics_of_the_flags_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    """On images whose evals cannot be worked out. Code picks a table's metric: its --spec run
    is offered no other, and keeps it whatever the step answers."""
    from iterate.core.researcher import Findings, Setup
    from iterate.core.scoring import CLASSIFICATION_METRICS, REGRESSION_METRICS

    offered: list[list[str]] = []

    def research(self: Any, *, allowed_metrics: Any = (), **kwargs: Any) -> Findings:
        offered.append(list(allowed_metrics))
        pick = "mse" if "mae" in allowed_metrics else "balanced_accuracy"
        return Findings(setup=Setup(metric=pick, why="w"))

    with_no_evals(monkeypatch)
    monkeypatch.setattr(researcher_module.Researcher, "research", research)
    for labels, labels_as, pick in (
        ([i % 25 for i in range(125)], "classes", "balanced_accuracy"),
        ([5 * (i % 15) for i in range(75)], "numbers", "mse"),
    ):
        calls.clear()
        csv = _csv(tmp_path / labels_as, labels)
        argv = ["--data", str(csv), "--target", "label", "--labels-as", labels_as]
        result = runner.invoke(app, ["run", *argv, "--plain"])
        assert result.exit_code == 0, result.output
        assert calls[0]["target"]._metric == pick
        assert f"metric: {pick}" in _plain(result.output)
    assert len(offered) == 2
    assert offered[0]
    assert set(offered[0]) <= CLASSIFICATION_METRICS
    assert offered[1]
    assert set(offered[1]) <= REGRESSION_METRICS
    for data, target, labels_as, metric in (
        (_ids(tmp_path), "y", "classes", "f1_macro"),
        (_speeds(tmp_path), "speed", "numbers", "mae"),
    ):
        offered.clear()
        captured = _stub_run_orchestrator(monkeypatch)
        argv = ["--data", str(data), "--target", target, "--labels-as", labels_as, "--spec"]
        result = runner.invoke(app, ["run", *argv, "--plain"])
        assert result.exit_code == 0, result.output
        assert offered == [[metric]]
        assert captured["run_record"].metric == metric


def test_labels_as_and_a_metric_of_the_other_task_are_refused_before_the_data_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _stub_run_supervised(monkeypatch)
    data = _ids(tmp_path)
    for flags, says in (
        (
            ["--labels-as", "numbers", "--metric", "accuracy"],
            "--metric accuracy scores classes and --labels-as numbers reads the labels as "
            "numbers; drop --metric and the run picks a metric for numbers",
        ),
        (
            ["--labels-as", "classes", "--metric", "rmse"],
            "--metric rmse scores numbers and --labels-as classes reads the labels as classes; "
            "drop --metric and the run picks a metric for classes",
        ),
        (["--labels-as", "ordinal"], "--labels-as is one of classes | numbers, got 'ordinal'"),
    ):
        # A target the file does not have: reading the data would refuse that first.
        result = runner.invoke(app, ["run", "--data", str(data), "--target", "nope", *flags])
        assert result.exit_code == 2, result.output
        assert says in _plain(result.output)
    assert "dataset" not in captured


def test_text_labels_as_numbers_and_fractional_labels_as_classes_are_refused_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _stub_run_supervised(monkeypatch)
    pets, prices = tmp_path / "pets.csv", tmp_path / "prices.csv"
    pd.DataFrame({"f1": range(60), "species": ["cat", "dog", "emu"] * 20}).to_csv(pets, index=False)
    pd.DataFrame({"f1": range(60), "price": [0.25 + 0.5 * i for i in range(60)]}).to_csv(
        prices, index=False
    )
    for data, target, labels_as, says in (
        (
            pets,
            "species",
            "numbers",
            "--labels-as numbers cannot read 'species' (3 text labels) as numbers: text and "
            "true/false labels are classes",
        ),
        (
            prices,
            "price",
            "classes",
            "--labels-as classes cannot read 'price' (60 distinct numbers with fractional "
            "values) as classes: a number with a fractional part is a measurement, never a "
            "class",
        ),
    ):
        argv = ["--data", str(data), "--target", target, "--labels-as", labels_as]
        result = runner.invoke(app, ["run", *argv])
        assert result.exit_code == 2, result.output
        text = _plain(result.output)
        assert says in text
        assert "could not be split" not in text
    assert "dataset" not in captured


def test_a_run_without_labels_as_reads_whole_number_labels_as_it_did_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _stub_run_supervised(monkeypatch)
    argv = ["--data", str(_ids(tmp_path)), "--target", "y", "--no-research", "--plain"]
    result = runner.invoke(app, ["run", *argv])
    assert result.exit_code == 0, result.output
    assert captured["dataset"].task == "regression"
    assert captured["dataset"].labels_as is None
    text = _plain(result.output)
    assert (
        "target 'y' read as regression (25 distinct integer values); pass --metric to override"
        in text
    )
    assert "--labels-as" not in text


@pytest.mark.parametrize("name", ["weight [kg]", "heart rate [/min]"])
def test_a_target_named_with_brackets_is_said_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """[/min] was read as a closing tag and ended the run in a traceback."""
    _stub_run_supervised(monkeypatch)
    data = tmp_path / "d.csv"
    marks = [int(i % 3 == 0) for i in range(60)]
    pd.DataFrame({"x": range(60), name: marks}).to_csv(data, index=False)

    argv = ["--data", str(data), "--target", name, "--no-research", "--plain"]
    result = runner.invoke(app, ["run", *argv])

    assert result.exit_code == 0, result.output
    said = _plain(result.output)
    assert f"target '{name}' read as classification (2 distinct integer values)" in said
    assert f"your data 33 of 100 rows have {name} = 1." in said
    assert (
        f"main f1_macro, the average of f1 over both labels, because {name} = 1 has too few "
        "holdout rows for an f1 of its own" in said
    )


def test_labels_as_flips_an_image_csvs_whole_number_labels_and_says_it_came_from_the_flag(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    for csv, labels_as, task, how in (
        (_csv(tmp_path / "ids", [i % 25 for i in range(125)]), "classes", "classification", 25),
        (_csv(tmp_path / "speeds", [5 * (i % 15) for i in range(75)]), "numbers", "regression", 15),
    ):
        calls.clear()
        argv = ["--data", str(csv), "--target", "label", "--labels-as", labels_as]
        result = runner.invoke(app, ["run", *argv, "--no-research"])
        assert result.exit_code == 0, result.output
        assert calls[0]["dataset"].task == task
        assert (
            f"labels read as {labels_as} ({how} distinct integer values), from --labels-as"
            in _plain(result.output)
        )


@pytest.mark.parametrize("label", ["[pos]", "[/id]"])
def test_the_picked_metrics_line_prints_a_label_in_brackets_as_the_file_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    """A prompt run prints that line where its evals cannot be worked out."""
    from iterate.core.researcher import Findings, Setup

    with_no_evals(monkeypatch)
    picked = Findings(setup=Setup(metric="f1", why="the rare one [matters]"))
    monkeypatch.setattr(researcher_module.Researcher, "research", lambda self, **_: picked)
    _stub_run_supervised(monkeypatch)
    data = tmp_path / "tone.csv"
    pd.DataFrame({"x": range(60), "tone": ["(neg)", label] * 30}).to_csv(data, index=False)

    for flags, line in (
        (["--task", "read the tone"], f"metric: f1 of {label} — the rare one [matters]"),
        (["--metric", "f1"], f"main f1 of tone = {label}, the label that sorts last"),
    ):
        argv = ["--data", str(data), "--target", "tone", *flags, "--plain"]
        result = runner.invoke(app, ["run", *argv])
        assert result.exit_code == 0, result.output
        assert line in _plain(result.output)


def test_the_image_metric_step_still_chooses_among_the_metrics_of_the_flags_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    """It is asked where the run's evals cannot be worked out."""
    from iterate.core import setup

    with_no_evals(monkeypatch)
    monkeypatch.setattr(researcher_module.Researcher, "research", _RESEARCH)
    monkeypatch.setattr(researcher_module, "OpenAlexClient", _Papers)
    monkeypatch.setattr(researcher_module, "ArxivClient", _Papers)
    chooser = _Chooser("balanced_accuracy")
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: chooser)
    csv = _csv(tmp_path / "ids", [i % 25 for i in range(125)])
    argv = ["--data", str(csv), "--target", "label", "--labels-as", "classes", "--plain"]
    result = runner.invoke(app, ["run", *argv])
    assert result.exit_code == 0, result.output
    (tools,) = [tools for name, _, tools in chooser.seen if name == "choose_setup"]
    enum = tools[0].parameters["properties"]["metric"]["enum"]
    assert enum == setup.offered_for_images(calls[0]["dataset"])
    assert "rmse" not in enum
    assert calls[0]["target"]._metric == "balanced_accuracy"


def test_labels_as_numbers_reads_numbered_class_folders_as_numbers_where_the_link_read_classes(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    for k in range(25):
        for i in range(5):
            png(tmp_path / "ids" / str(k) / f"{i}.png", i, klass=k)
    argv = ["--data", str(tmp_path / "ids"), "--labels-as", "numbers", "--no-research"]
    result = runner.invoke(app, ["run", *argv])
    assert result.exit_code == 0, result.output
    assert calls[0]["dataset"].task == "regression"
    assert (
        "labels read as numbers (25 distinct integer values), from --labels-as, where the link "
        "read them as classes" in _plain(result.output)
    )


def test_labels_as_numbers_on_named_class_folders_is_refused_with_the_reason(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    folder = class_tree(tmp_path / "pets", per_class=8)
    result = runner.invoke(app, ["run", "--data", str(folder), "--labels-as", "numbers"])
    assert result.exit_code == 2, result.output
    text = _plain(result.output)
    assert (
        "--labels-as numbers cannot read 'label' (3 text labels) as numbers: text and "
        "true/false labels are classes" in text
    )
    assert "could not be split" not in text
    assert "task: classification" not in text
    assert not (tmp_path / "dot" / "data").exists()
    assert calls == []


def test_labels_as_classes_on_a_folders_fractional_scores_is_refused_before_the_copy(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    _csv(tmp_path / "scores", [1.0 + i * 0.37 for i in range(24)])
    argv = ["run", "--data", str(tmp_path / "scores"), "--labels-as", "classes"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    text = _plain(result.output)
    assert "a number with a fractional part is a measurement, never a class" in text
    assert "task: regression" not in text
    assert not (tmp_path / "dot" / "data").exists()
    assert calls == []


def test_labels_as_numbers_splits_numbered_class_folders_without_a_floor_for_each_class(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    for k in range(25):
        for i in range(1 if k == 24 else 5):
            png(tmp_path / "ages" / str(k) / f"{i}.png", i, klass=k)
    argv = ["run", "--data", str(tmp_path / "ages"), "--no-research"]
    refused = runner.invoke(app, argv)
    assert refused.exit_code == 2
    assert "classes with a single image cannot be split: ['24']" in _plain(refused.output)
    result = runner.invoke(app, [*argv, "--labels-as", "numbers"])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "task: regression" in text
    assert "a number is predicted, no classes" in text
    assert calls[0]["dataset"].task == "regression"


def test_labels_as_numbers_on_a_folder_pair_with_two_holdout_values_is_not_refused(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    """The check before the link reads the labels as --labels-as says, so a holdout of
    two numbers is never counted as 2 of 25 classes."""
    for k in range(25):
        for i in range(5):
            png(tmp_path / "fit" / str(k) / f"{i}.png", i, klass=k)
    for k in (3, 7):
        for i in range(100, 103):
            png(tmp_path / "held" / str(k) / f"{i}.png", i, klass=k)
    pair = ["--train", str(tmp_path / "fit"), "--holdout", str(tmp_path / "held")]
    result = runner.invoke(app, ["run", *pair, "--labels-as", "numbers", "--no-research", "--yes"])
    assert result.exit_code == 0, result.output
    assert calls[0]["dataset"].task == "regression"


def test_labels_as_classes_stratifies_the_split_the_link_makes_of_a_folder_with_a_table(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    _csv(tmp_path / "ids", [i % 25 for i in range(125)])
    argv = ["--data", str(tmp_path / "ids"), "--labels-as", "classes", "--no-research"]
    result = runner.invoke(app, ["run", *argv])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "task: classification" in text
    assert (
        "labels read as classes (25 distinct integer values), from --labels-as, where the link "
        "read them as numbers" in text
    )
    assert sorted(calls[0]["dataset"].test_target) == list(range(25))


def test_labels_as_settles_a_folder_pair_whose_whole_number_tables_read_as_two_tasks(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    _csv(tmp_path / "fit", [i % 25 for i in range(125)])
    held = tmp_path / "held"
    for i in range(24):
        png(held / "images" / f"{i:03d}.png", 500 + i, klass=i % 7)
    pd.DataFrame(
        {"image": [f"images/{i:03d}.png" for i in range(24)], "label": [i % 12 for i in range(24)]}
    ).to_csv(held / "data.csv", index=False)
    argv = ["run", "--train", str(tmp_path / "fit"), "--holdout", str(held), "--no-research"]
    refused = runner.invoke(app, argv)
    assert refused.exit_code == 2
    assert "--train reads as regression and --holdout as classification" in _plain(refused.output)
    # 13 training classes have no holdout image, a finding a person accepts with --yes.
    for labels_as, task, accepted in (
        ("numbers", "regression", []),
        ("classes", "classification", ["--yes"]),
    ):
        calls.clear()
        result = runner.invoke(app, [*argv, "--labels-as", labels_as, *accepted])
        assert result.exit_code == 0, result.output
        assert f"task: {task}" in _plain(result.output)
        assert calls[0]["dataset"].task == task


def test_a_folder_pair_of_text_classes_and_fractional_scores_stays_refused_with_labels_as(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    pets = class_tree(tmp_path / "pets", per_class=5)
    scores = tmp_path / "scores"
    for i in range(12):
        png(scores / "img" / f"{i}.png", 700 + i)
    pd.DataFrame(
        {"id": [str(i) for i in range(12)], "score": [1.0 + i * 0.37 for i in range(12)]}
    ).to_csv(scores / "scores.csv", index=False)
    argv = ["run", "--train", str(pets), "--holdout", str(scores), "--labels-as", "classes"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert (
        "--train reads as classification and --holdout as regression; --labels-as settles "
        "whole-number labels only" in _plain(result.output)
    )
    assert calls == []


def test_labels_as_classes_gives_a_prompt_run_its_whole_number_label_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "eval.csv"
    pd.DataFrame(
        {"text": [f"comment {i}" for i in range(125)], "label": [i % 25 for i in range(125)]}
    ).to_csv(data, index=False)
    argv = [
        *["run", "--data", str(data), "--target", "label"],
        *["--task", "say which of the 25 topics the comment is about"],
        *["--no-research", "--plain"],
    ]
    captured = _stub_run_supervised(monkeypatch)
    result = runner.invoke(app, [*argv, "--labels-as", "classes"])
    assert result.exit_code == 0, result.output
    assert captured["dataset"].task == "classification"
    assert captured["target"].labels == sorted(str(i) for i in range(25))
    assert (
        "target 'label' read as classification (25 distinct integer values), from --labels-as"
        in _plain(result.output)
    )
    captured = _stub_run_supervised(monkeypatch)
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert captured["target"].labels is None
