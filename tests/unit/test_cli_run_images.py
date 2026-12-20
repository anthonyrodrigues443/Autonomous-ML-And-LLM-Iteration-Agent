"""`iterate run` on images, up to the loop: both input forms, the refusals and their
order, torch at the start, the task line, the metric step, what the coder and the
supervisor are given, and the monitor report in the run folder. The loop entry is
stubbed; nothing trains."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pickle
import signal
import subprocess
import sys
import textwrap
import threading
import time
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.adapters.compute import deps
from iterate.cli import app
from iterate.core import codegen
from iterate.core import researcher as researcher_module
from iterate.deliver import int8, saved_model
from iterate.schemas.llm import ChatResponse, ToolCall
from iterate.targets import net
from tests.unit.image_fixtures import class_tree, png, stub_image_run

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

pytestmark = pytest.mark.unit

runner = CliRunner(env={"COLUMNS": "1000"})
_RESEARCH = researcher_module.Researcher.research


def _plain(output: str) -> str:
    return " ".join("".join(ch for ch in output if ch not in "│╭╰─╮╯").split())


@pytest.fixture(autouse=True)
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "dot" / "runs"))
    monkeypatch.setenv("ITERATE_MEMORY_DB", str(tmp_path / "dot" / "memory.db"))
    cli_module.get_settings.cache_clear()
    yield stub_image_run(monkeypatch, tmp_path)  # type: ignore[misc]
    cli_module.get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _no_int8_child_unless_a_test_brings_one(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The int8 step's child imports torch, which no test here may start: the host reads
    as having none, and a test of the step brings the fake child instead."""
    started: list[bool] = []

    def refused() -> list[str]:
        started.append(True)
        return [sys.executable, "-c", "raise SystemExit(9)"]

    monkeypatch.setattr(int8, "torch_here", lambda: False)
    monkeypatch.setattr(int8, "_child_prefix", refused)
    yield
    assert not started, "the real int8 child was started"


def _csv(root: Path, labels: list[Any], name: str = "data.csv") -> Path:
    for i in range(len(labels)):
        png(root / "images" / f"{i:03d}.png", i, klass=i % 7)
    pd.DataFrame(
        {"image": [f"images/{i:03d}.png" for i in range(len(labels))], "label": labels}
    ).to_csv(root / name, index=False)
    return root / name


def _watch_torch(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Records every ensure_torch call without installing anything."""
    asked: list[bool] = []
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    monkeypatch.setattr(deps, "ensure_torch", lambda *, consent: asked.append(consent) or "")
    return asked


def test_every_form_reaches_the_loop_on_the_vision_target(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    csv = _csv(tmp_path / "flat", ["a", "b", "c"] * 8)
    frame = pd.read_csv(csv)
    frame.iloc[:18].to_csv(tmp_path / "flat" / "fit.csv", index=False)
    frame.iloc[18:].to_csv(tmp_path / "flat" / "held.csv", index=False)
    folder = class_tree(tmp_path / "pets", per_class=8)
    forms = {
        "csv": ["--data", str(csv), "--target", "label"],
        "pair": [
            "--train",
            str(tmp_path / "flat" / "fit.csv"),
            "--holdout",
            str(tmp_path / "flat" / "held.csv"),
            "--target",
            "label",
        ],
        "folder": ["--data", str(folder)],
    }
    for name, argv in forms.items():
        calls.clear()
        result = runner.invoke(app, ["run", *argv, "--metric", "accuracy", "--plain"])
        assert result.exit_code == 0, (name, result.output)
        (kw,) = calls
        assert type(kw["target"]).__name__ == "DLModelTarget", name
        assert kw["family"] == kw["supervisor"]._family == kw["critic"]._family == "vision"
        assert kw["researcher"]._family == "vision"
        assert "Training images per class" in kw["data_summary"]
        assert "Data checks: Data checks" not in kw["data_summary"], name
        if name == "folder":
            assert "Data checks before the run" in kw["data_summary"]
        # A number run must never be offered a class-only lever, so the supervisor is
        # told the task and the size a lever would change.
        assert kw["supervisor"]._task == "classification", name
        assert kw["supervisor"]._image_size == kw["target"]._image_size
        assert kw["supervisor"]._image_width > 0
        conf = dict(
            zip(
                kw["make_coder"].__code__.co_freevars,
                (c.cell_contents for c in kw["make_coder"].__closure__),
                strict=True,
            )
        )["confinement"]
        assert conf.reads == (Path(kw["dataset"].train_features["image"].iloc[0]).parent,)


@pytest.mark.parametrize(
    ("flags", "says"),
    [
        (["--compute", "e2b"], "Pass --compute local"),
        (["--task", "say what it shows"], "Drop --task"),
        (["--spec"], "Drop --spec"),
    ],
)
def test_a_flag_an_image_run_cannot_take_is_refused_before_anything_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
    flags: list[str],
    says: str,
) -> None:
    asked = _watch_torch(monkeypatch)
    memory = tmp_path / "dot" / "memory.db"
    memory.parent.mkdir(parents=True)
    memory.write_text("x")
    csv = _csv(tmp_path / "flat", ["a", "b"] * 6)
    folder = class_tree(tmp_path / "pets", per_class=6)
    for argv in (["--data", str(csv), "--target", "label"], ["--data", str(folder)]):
        result = runner.invoke(app, ["run", *argv, *flags, "--fresh"])
        assert result.exit_code == 2, result.output
        assert says in _plain(result.output)
    assert sorted(p.name for p in memory.parent.iterdir()) == ["memory.db"]
    assert not (tmp_path / "dot" / "data").exists()
    assert asked == []
    assert calls == []


def test_torch_is_checked_before_the_link_and_needs_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    asked: list[bool] = []
    monkeypatch.setattr(
        deps, "ensure_torch", lambda *, consent: asked.append(consent) or "no torch"
    )
    folder = class_tree(tmp_path / "pets", per_class=6)
    result = runner.invoke(app, ["run", "--data", str(folder), "--no-install"])
    assert result.exit_code == 2
    assert asked == [False]
    assert "no torch" in _plain(result.output)
    assert not (tmp_path / "dot" / "data").exists()

    monkeypatch.setattr(deps, "ensure_torch", lambda *, consent: asked.append(consent) or "")
    result = runner.invoke(app, ["run", "--data", str(folder), "--install", "--metric", "accuracy"])
    assert result.exit_code == 0, result.output
    assert asked == [False, True]
    text = _plain(result.output)
    assert text.index("torch and torchvision for this image run") < text.index("linked:")
    assert calls


def test_a_name_or_a_key_that_is_wrong_is_refused_before_the_link_and_before_an_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    asked = _watch_torch(monkeypatch)
    monkeypatch.setattr(cli_module, "_resolved_api_key_from_env", lambda settings, backend: None)
    folder = class_tree(tmp_path / "pets", per_class=6)
    typo = runner.invoke(app, ["run", "--data", str(folder), "--install", "--metric", "accuarcy"])
    assert typo.exit_code == 2
    assert "unknown metric 'accuarcy'" in _plain(typo.output)
    nokey = runner.invoke(app, ["run", "--data", str(folder), "--install", "--backend", "groq"])
    assert nokey.exit_code == 2
    assert "requires --api-key" in _plain(nokey.output)
    assert "linked:" not in _plain(nokey.output)
    assert not (tmp_path / "dot" / "data").exists()
    assert asked == []
    assert calls == []


def test_the_run_says_how_it_read_the_labels(tmp_path: Path, calls: list[dict[str, Any]]) -> None:
    csv = _csv(tmp_path / "ids", [i % 25 for i in range(125)])
    result = runner.invoke(app, ["run", "--data", str(csv), "--target", "label", "--no-research"])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "labels read as numbers (25 distinct integer values)" in text
    # The hint to flip the task with --metric is gone: taking it skips the metric step.
    assert "reads them as classes" not in text
    assert calls[0]["dataset"].task == "regression"
    calls.clear()
    result = runner.invoke(
        app, ["run", "--data", str(csv), "--target", "label", "--metric", "accuracy"]
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["dataset"].task == "classification"


def test_numbered_class_folders_stay_classes_after_the_link(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    for k in range(25):
        for i in range(5):
            png(tmp_path / "ids" / str(k) / f"{i}.png", i, klass=k)
    result = runner.invoke(app, ["run", "--data", str(tmp_path / "ids"), "--no-research"])
    assert result.exit_code == 0, result.output
    assert calls[0]["dataset"].task == "classification"
    assert "labels read as classes (25 distinct integer values)" in _plain(result.output)


def test_labels_a_metric_cannot_score_are_refused_before_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    asked = _watch_torch(monkeypatch)
    fit = _csv(tmp_path / "s", ["a", "b", "c"] * 6, "fit.csv")
    frame = pd.read_csv(fit)
    frame[frame.label != "c"].iloc[:6].to_csv(tmp_path / "s" / "held.csv", index=False)
    whole = ["--data", str(fit), "--target", "label"]
    jaccard = runner.invoke(app, ["run", *whole, "--metric", "jaccard", "--install"])
    assert jaccard.exit_code == 2
    assert "--metric jaccard cannot score a 3-class label" in _plain(jaccard.output)
    binary = runner.invoke(app, ["run", *whole, "--average", "binary"])
    assert binary.exit_code == 2
    assert "average='binary' needs a two-class target" in _plain(binary.output)
    short = runner.invoke(
        app,
        [
            "run",
            "--train",
            str(fit),
            "--holdout",
            str(tmp_path / "s" / "held.csv"),
            "--target",
            "label",
            "--metric",
            "accuracy",
        ],
    )
    assert short.exit_code == 2
    assert "the holdout holds 2 of the 3 training classes" in _plain(short.output)

    four = _csv(tmp_path / "q", ["a", "b", "c", "d"] * 6, "fit.csv")
    held = pd.read_csv(four)
    held[held.label != "d"].iloc[:9].to_csv(tmp_path / "q" / "held.csv", index=False)
    auc = runner.invoke(
        app,
        [
            "run",
            "--train",
            str(four),
            "--holdout",
            str(tmp_path / "q" / "held.csv"),
            "--target",
            "label",
            "--metric",
            "roc_auc",
        ],
    )
    assert auc.exit_code == 2
    assert "the holdout has no image of 1 training class(es)" in _plain(auc.output)
    # Every one of them is a label fact, so none of them reached an install.
    assert asked == []
    assert calls == []


def test_a_split_that_cannot_be_made_is_a_message_not_a_traceback(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    csv = _csv(tmp_path / "ids", [i % 25 for i in range(120)])
    result = runner.invoke(
        app, ["run", "--data", str(csv), "--target", "label", "--metric", "accuracy"]
    )
    assert result.exit_code == 2, result.output
    assert "the data could not be split as given" in _plain(result.output)
    assert calls == []


class _Papers:
    name = "fake"

    def __init__(self, cache_dir: Any = None) -> None:
        pass

    def search(self, query: str, *, limit: int = 5) -> list[Any]:
        return []


class _Chooser:
    def __init__(self, metric: str) -> None:
        self.metric = metric
        self.seen: list[tuple[str, list[Any], list[Any]]] = []

    @property
    def model(self) -> str:
        return "fake"

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None) -> ChatResponse:  # type: ignore[no-untyped-def]
        tool = tools[0]
        self.seen.append((tool.name, list(messages), list(tools)))
        args = (
            {"queries": ["image metrics"]}
            if tool.name == "plan_queries"
            else {"metric": self.metric, "why": "w"}
        )
        return ChatResponse(
            model="fake", tool_calls=[ToolCall(id="1", name=tool.name, arguments=args)]
        )


def test_the_metric_step_speaks_images_offers_what_scores_and_chooses_without_papers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    from iterate.core import setup

    monkeypatch.setattr(researcher_module.Researcher, "research", _RESEARCH)
    monkeypatch.setattr(researcher_module, "OpenAlexClient", _Papers)
    monkeypatch.setattr(researcher_module, "ArxivClient", _Papers)
    chooser = _Chooser("balanced_accuracy")
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: chooser)
    csv = _csv(tmp_path / "flat", ["a", "b", "c"] * 8)
    result = runner.invoke(app, ["run", "--data", str(csv), "--target", "label", "--plain"])
    assert result.exit_code == 0, result.output
    # No suggestion call: this pass picks a ruler, and the loop's Researcher suggests.
    assert [name for name, _, _ in chooser.seen] == ["plan_queries", "choose_setup"]
    _, messages, tools = chooser.seen[1]
    text = " ".join(m.content for m in messages)
    assert "IMAGE" in text
    assert "TABULAR" not in text
    assert "scikit-learn" not in text
    assert "no papers were found" in text
    enum = tools[0].parameters["properties"]["metric"]["enum"]
    assert enum == setup.offered_for_images(calls[0]["dataset"])
    assert "jaccard" not in enum
    assert calls[0]["target"]._metric == "balanced_accuracy"
    assert "metric: balanced_accuracy" in _plain(result.output)


def test_a_table_run_whose_search_finds_nothing_keeps_the_default_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Choosing a ruler with no papers is the image lane's call. A table run takes the
    deterministic default there, as it did before images."""
    monkeypatch.setattr(researcher_module.Researcher, "research", _RESEARCH)
    monkeypatch.setattr(researcher_module, "OpenAlexClient", _Papers)
    monkeypatch.setattr(researcher_module, "ArxivClient", _Papers)
    chooser = _Chooser("mean_absolute_error")
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: chooser)
    table = tmp_path / "table.csv"
    pd.DataFrame({"x": range(60), "label": [float(i) for i in range(60)]}).to_csv(
        table, index=False
    )
    result = runner.invoke(app, ["run", "--data", str(table), "--target", "label", "--plain"])
    assert result.exit_code == 0, result.output
    assert [name for name, _, _ in chooser.seen] == ["plan_queries"]
    assert "mean_absolute_error" not in _plain(result.output)


def test_the_monitor_report_lands_in_the_run_folder_at_the_first_experiment_and_at_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import agent_loop
    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import ExperimentResult

    runs = tmp_path / "dot" / "runs"
    seen: list[bool] = []

    def loop(**kw: Any) -> RunResult:
        kw["on_experiment"](experiment=None, baseline=None, is_best=False, run_id="r1")
        seen.append((runs / "r1" / "monitor.json").is_file())
        return RunResult(
            baseline=ExperimentResult(experiment_id="baseline", error="stub"),
            history=[],
            best=None,
            stopped_because="baseline_failed",
            run_id="r2",
        )

    monkeypatch.setattr(agent_loop, "run_supervised", loop)
    folder = class_tree(tmp_path / "pets", per_class=8)
    argv = ["run", "--data", str(folder), "--metric", "accuracy", "--notebooks", "none"]
    assert runner.invoke(app, argv).exit_code == 0
    assert seen == [True]
    (linked,) = (tmp_path / "dot" / "data").glob("pets-*")
    assert (runs / "r1" / "monitor.json").read_bytes() == (linked / "monitor.json").read_bytes()
    assert json.loads((runs / "r1" / "monitor.json").read_text())["findings"]

    def quiet(**kw: Any) -> RunResult:
        return RunResult(
            baseline=ExperimentResult(experiment_id="baseline", error="stub"),
            history=[],
            best=None,
            stopped_because="supervisor",
            run_id="r9",
        )

    monkeypatch.setattr(agent_loop, "run_supervised", quiet)
    assert runner.invoke(app, argv).exit_code == 0
    assert (runs / "r9" / "monitor.json").is_file()


@pytest.mark.skipif(
    not hasattr(codegen, "vision_session_preamble"),
    reason="the kernel-session lane's image session has not landed yet",
)
def test_make_coder_carries_every_image_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    """A fit gets 540 s, so the tabular 120 s cell timeout would kill every fine-tune,
    the tabular prefix would leave the last cell's device memory in place, and without
    the image summary the coder reads the images as a table of file names."""
    from iterate.core import coder as coder_module

    built: list[dict[str, Any]] = []
    monkeypatch.setattr(coder_module, "CodingAgent", lambda *a, **kw: built.append(kw) or object())
    folder = class_tree(tmp_path / "pets", per_class=8)
    result = runner.invoke(app, ["run", "--data", str(folder), "--metric", "accuracy", "--plain"])
    assert result.exit_code == 0, result.output
    calls[0]["make_coder"]()
    (kw,) = built
    assert kw["family"] == "vision"
    assert kw["preamble"] == codegen.vision_session_preamble()
    assert kw["floor_cell"] == codegen.vision_fallback_baseline()
    assert kw["cell_prefix"] == codegen.VISION_CELL_PREFIX
    assert kw["cell_timeout"] == 750.0
    assert kw["deadline_seconds"] == 2700.0
    assert kw["wall_ceiling_seconds"] == 5400.0
    assert kw["data_summary"] == calls[0]["data_summary"]
    assert kw["floor_carries_code"] is False
    assert codegen.META_JSON in kw["extra_inputs"]
    assert kw["keep_model"].name == saved_model.BEST_MODEL


# ─── the winner's network: staged by the coder, settled by the hook, delivered at the end ───

_FIT = {"backbone": "resnet18", "image_size": 64, "epochs": 3, "val": 0.9}


def _run_with_a_winner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    network: bytes | None,
    recipe: dict[str, Any] | None = None,
    wins: bool = True,
    recorded: dict[str, Any] | None = None,
    extra: tuple[str, ...] = (),
    on_loop: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[Any, Path]:
    """The real `iterate run` around a loop that stages `network` the way a session's
    coder does, calls the hook, and returns one finished try. `on_loop` is handed what
    the loop was called with, before it returns."""
    from iterate.core import agent_loop
    from iterate.core import coder as coder_module
    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

    def scored(name: str, value: float) -> ExperimentResult:
        metrics = Metrics(
            values={"accuracy": value}, primary="accuracy", direction="maximize", n_samples=24
        )
        return ExperimentResult(experiment_id=name, metrics=metrics)

    artifacts = {} if recorded is None else {codegen.RECIPE_JSON: json.dumps(recorded)}
    staging: list[Path] = []

    def loop(**kw: Any) -> RunResult:
        slot = kw["make_coder"]()["keep_model"]
        staging.append(slot.parent)
        assert slot.parent.is_dir()
        if network is not None:
            slot.write_bytes(network)
        # The real loop logs a hook's error and goes on.
        with contextlib.suppress(Exception):
            kw["on_experiment"](experiment=None, baseline=None, is_best=wins, run_id="r1")
        changes = {"code": "fit()", "cells": [], "recipe": recipe or _FIT}
        tried = Experiment(
            candidate=Candidate(description="a fine-tune", changes=changes, rationale="r"),
            target="dl-model",
            hypothesis="h",
            status="completed",
            iteration=1,
            result=scored("e1", 0.9).model_copy(update={"artifacts": artifacts}),
        )
        if on_loop is not None:
            on_loop(kw)
        return RunResult(
            baseline=scored("baseline", 0.5),
            history=[tried],
            best=tried if wins else None,
            stopped_because="supervisor",
            run_id="r1",
        )

    monkeypatch.setattr(agent_loop, "run_supervised", loop)
    monkeypatch.setattr(coder_module, "CodingAgent", lambda *a, **kw: kw)
    folder = class_tree(tmp_path / "pets", per_class=8)
    argv = ["run", "--data", str(folder), "--metric", "accuracy", "--notebooks", "none", "--plain"]
    result = runner.invoke(app, [*argv, *extra])
    (made,) = staging
    return result, made


def test_the_winners_network_lands_in_the_run_folder_with_its_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, staging = _run_with_a_winner(tmp_path, monkeypatch, network=b"weights")
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    assert kept.read_bytes() == b"weights"
    assert not os.access(kept, os.W_OK) or os.geteuid() == 0
    best = json.loads(kept.with_name("best.json").read_text())
    assert best["recipe"] == _FIT
    assert best["artifact_path"] == str(kept)
    assert best["score"] == 0.9
    assert "from iterate.vision import load" in _plain(result.output)
    assert "no network was saved" not in _plain(result.output)
    assert not staging.exists()


def test_an_image_winners_best_json_names_its_network_and_the_settings_it_trained_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submitted = {
        **_FIT,
        "lr": 0.001,
        "epochs_planned": 3,
        "epochs_run": 3,
        "seconds": 40,
        "val_accuracy": 0.9,
        "from": {"backbone": "simple_cnn"},
    }
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=b"weights", recipe=submitted)
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    best = json.loads(kept.with_name("best.json").read_text())
    assert best["model"] == "resnet18"
    assert best["params"] == {"image_size": 64, "epochs": 3, "lr": 0.001}
    assert best["recipe"] == submitted


def test_an_own_network_winners_best_json_keeps_the_settings_its_levers_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = {"image_size": 224, "epochs": 3, "dropout": 0.3, "weight_decay": 0.01}
    own = {"model": "efficientnet_b0", **settings, "trainable": "all", "seconds": 120, "val": 0.9}
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=None, recipe=own)
    assert result.exit_code == 0, result.output
    best = json.loads((tmp_path / "dot" / "runs" / "r1" / "best.json").read_text())
    assert best["model"] == "efficientnet_b0"
    assert best["params"] == {**settings, "trainable": "all"}


def _summary_of(title: str, changes: dict[str, Any]) -> str:
    """The run summary of a run whose one try, titled ``title``, beat the baseline."""
    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

    def scored(value: float) -> ExperimentResult:
        metrics = Metrics(values={"accuracy": value}, primary="accuracy", direction="maximize")
        return ExperimentResult(experiment_id=title, metrics=metrics)

    tried = Experiment(
        candidate=Candidate(description=title, changes=changes, rationale="r"),
        target="t",
        hypothesis="h",
        status="completed",
        iteration=2,
        result=scored(0.9576),
    )
    result = RunResult(
        baseline=scored(0.5), history=[tried], best=tried, stopped_because="max_iterations"
    )
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "accuracy")
    return _plain(captured.get())


def test_the_summary_names_the_network_an_image_try_trained_beside_its_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLUMNS", "1000")
    own = {"model": "efficientnet_b0", "image_size": 64, "epochs": 4, "val": 0.9576}
    said = _summary_of("Switch to ResNet18 Backbone", {"recipe": own})
    named = "Switch to ResNet18 Backbone (trained: efficientnet_b0 at 64 px)"
    assert f"2 {named} ← best 0.9576" in said
    assert f"best: {named} (accuracy=0.9576, +0.4576 vs baseline)" in said
    fit = _summary_of("a fine-tune", {"recipe": _FIT})
    assert "2 a fine-tune (trained: resnet18 at 64 px) ← best 0.9576" in fit
    table = _summary_of("a wide forest", {"model": "sklearn.ensemble.RandomForestClassifier"})
    assert "2 sklearn.ensemble.RandomForestClassifier ← best 0.9576" in table
    assert "best: a wide forest (accuracy=0.9576, +0.4576 vs baseline)" in table


@pytest.mark.parametrize("name", ["resnet18[pretrained]", "cnn[/]"])
def test_an_own_networks_name_with_brackets_prints_as_the_coder_wrote_it(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("COLUMNS", "1000")
    said = _summary_of("Own net", {"recipe": {"model": name, "image_size": 64}})
    assert f"2 Own net (trained: {name} at 64 px) ← best 0.9576" in said
    assert f"best: Own net (trained: {name} at 64 px) (accuracy=0.9576" in said


def test_output_moves_the_network_and_best_json_goes_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "models" / "pets.pt"
    result, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=b"weights", extra=("--output", str(out))
    )
    assert result.exit_code == 0, result.output
    assert out.read_bytes() == b"weights"
    assert json.loads(out.with_name("best.json").read_text())["artifact_path"] == str(out)
    run_dir = tmp_path / "dot" / "runs" / "r1"
    assert not (run_dir / saved_model.BEST_MODEL).exists()
    assert not (run_dir / "best.json").exists()


def test_a_winner_that_is_the_agents_own_network_says_nothing_was_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = {"model": "timm-vit", "epochs": 4, "val": 0.9}
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=None, recipe=own)
    assert result.exit_code == 0, result.output
    run_dir = tmp_path / "dot" / "runs" / "r1"
    assert not (run_dir / saved_model.BEST_MODEL).exists()
    best = json.loads((run_dir / "best.json").read_text())
    assert (best["artifact_path"], best["recipe"]) == (None, own)
    said = _plain(result.output)
    assert "no network was saved: the winner is the agent's own network" in said
    assert "saved best model" not in said


def test_a_fit_winner_whose_file_never_arrived_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=None)
    assert result.exit_code == 0, result.output
    assert "no network was saved: the winning try left no network file" in _plain(result.output)


def test_a_network_the_winners_recipe_json_vouches_for_is_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = {**_FIT, "model_sha256": hashlib.sha256(b"weights").hexdigest()}
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=b"weights", recorded=recorded)
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    assert kept.read_bytes() == b"weights"
    assert json.loads(kept.with_name("best.json").read_text())["artifact_path"] == str(kept)


@pytest.mark.parametrize(
    "recorded", [{**_FIT, "model_sha256": hashlib.sha256(b"the winner's").hexdigest()}, _FIT]
)
def test_another_trys_network_in_the_run_folder_is_never_delivered_as_the_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, Any]
) -> None:
    """What a failed settle leaves behind: the run folder still holds the earlier best."""
    result, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=b"an earlier best's", recorded=recorded
    )
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    assert not kept.exists()
    assert json.loads(kept.with_name("best.json").read_text())["artifact_path"] is None
    said = _plain(result.output)
    assert "no network was saved: the winning try left no network file" in said
    assert "saved best model" not in said


def test_a_run_no_try_won_says_why_there_is_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, staging = _run_with_a_winner(tmp_path, monkeypatch, network=b"a loser", wins=False)
    assert result.exit_code == 0, result.output
    assert "no network was saved: no try beat the baseline" in _plain(result.output)
    assert not (tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL).exists()
    assert not staging.exists()


def test_a_network_that_cannot_be_moved_is_a_warning_with_the_path_and_the_hook_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def full(*a: Any, **kw: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(saved_model, "settle", full)
    with caplog.at_level("WARNING"):
        result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=b"weights")
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    assert any(str(kept) in r.getMessage() and "No space" in r.getMessage() for r in caplog.records)
    assert (kept.parent / "monitor.json").is_file()


def test_the_network_is_settled_before_anything_else_in_the_hook_can_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next session clears the slot, so a hook that died ahead of the settle would
    lose the winner's network for good."""

    real, calls = cli_module._copy_report, []

    def broken_in_the_hook(*a: Any, **kw: Any) -> None:
        calls.append(a)
        if len(calls) == 1:
            raise RuntimeError("the report could not be copied")
        real(*a, **kw)

    monkeypatch.setattr(cli_module, "_copy_report", broken_in_the_hook)
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=b"weights")
    assert result.exit_code == 0, result.output
    assert len(calls) == 2
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    assert kept.read_bytes() == b"weights"


def test_the_staging_folder_goes_even_when_the_loop_dies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import agent_loop
    from iterate.core import coder as coder_module

    staging: list[Path] = []

    def loop(**kw: Any) -> Any:
        slot = kw["make_coder"]()["keep_model"]
        slot.write_bytes(b"weights")
        staging.append(slot.parent)
        raise KeyboardInterrupt

    monkeypatch.setattr(agent_loop, "run_supervised", loop)
    monkeypatch.setattr(coder_module, "CodingAgent", lambda *a, **kw: kw)
    folder = class_tree(tmp_path / "pets", per_class=8)
    result = runner.invoke(app, ["run", "--data", str(folder), "--metric", "accuracy", "--plain"])
    assert result.exit_code != 0
    (made,) = staging
    assert not made.exists()


def test_an_image_run_host_never_loads_lightgbm(tmp_path: Path) -> None:
    csv = _csv(tmp_path / "flat", ["a", "b"] * 6)
    script = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        import pytest
        from typer.testing import CliRunner
        from iterate.cli import app
        from tests.unit.image_fixtures import stub_image_run
        stub_image_run(pytest.MonkeyPatch(), Path({str(tmp_path)!r}))
        result = CliRunner().invoke(app, ["run", "--data", {str(csv)!r}, "--target", "label", "--plain"])
        assert result.exit_code == 0, result.output
        print("lightgbm" in sys.modules)
        """
    )
    env = {"ITERATE_RUNS_DIR": str(tmp_path / "runs"), "ITERATE_MEMORY_DB": str(tmp_path / "m.db")}
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        check=False,
        timeout=180,
    )
    assert out.stdout.strip().splitlines()[-1:] == ["False"], out.stderr[-2000:]


def test_the_notebook_inputs_are_the_bytes_the_session_was_started_with(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    """One build, from the dataset the loop hands the coder: a second build from a
    second read of the data could deliver a notebook that loads different rows."""
    csv = _csv(tmp_path / "flat", ["a", "b", "c"] * 8)
    result = runner.invoke(app, ["run", "--data", str(csv), "--target", "label", "--plain"])
    assert result.exit_code == 0, result.output
    (kw,) = calls
    hook = kw["on_experiment"]
    closed = dict(
        zip(
            hook.__code__.co_freevars,
            (c.cell_contents for c in hook.__closure__),
            strict=True,
        )
    )
    inputs = closed["session_inputs"]
    coder = kw["make_coder"]()
    started = codegen.build_inputs(kw["dataset"])
    started.update(coder._extra_inputs or {})
    assert inputs == started
    assert inputs[codegen.META_JSON] == kw["target"].meta_json()
    held = pd.read_csv(io.BytesIO(inputs[codegen.HOLDOUT_CSV]))
    assert "label" not in held.columns
    assert list(held.columns) == ["image"]


def test_the_run_folder_is_kept_out_of_the_users_git_history(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    csv = _csv(tmp_path / "flat", ["a", "b", "c"] * 8)
    result = runner.invoke(app, ["run", "--data", str(csv), "--target", "label", "--plain"])
    assert result.exit_code == 0, result.output
    marker = tmp_path / "dot" / ".gitignore"
    assert marker.read_text() == "*\n"
    marker.write_text("# mine\n")
    assert runner.invoke(app, ["run", "--data", str(csv), "--target", "label"]).exit_code == 0
    assert marker.read_text() == "# mine\n"  # written once, never rewritten


def test_a_folder_that_is_not_iterates_own_is_never_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    """`--runs-dir` inside a project would otherwise put a `*` in the project's root."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(project / "runs"))
    cli_module.get_settings.cache_clear()
    csv = _csv(tmp_path / "flat", ["a", "b", "c"] * 8)
    result = runner.invoke(app, ["run", "--data", str(csv), "--target", "label", "--plain"])
    assert result.exit_code == 0, result.output
    assert not (project / ".gitignore").exists()
    # The second run is the one that matters: by then a run folder is there, and a
    # guard that reads "the runs dir exists" would call the project iterate's own.
    (project / "runs" / "20260921_000000_abc").mkdir(parents=True)
    second = runner.invoke(app, ["run", "--data", str(csv), "--target", "label", "--plain"])
    assert second.exit_code == 0, second.output
    assert not (project / ".gitignore").exists()


def test_a_dot_iterate_an_earlier_version_left_is_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    """The upgrade case: v0.5 wrote no marker, so the folder is already there."""
    dot = tmp_path / "project" / ".iterate"
    dot.mkdir(parents=True)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(dot / "runs"))
    cli_module.get_settings.cache_clear()
    csv = _csv(tmp_path / "flat", ["a", "b", "c"] * 8)
    result = runner.invoke(app, ["run", "--data", str(csv), "--target", "label", "--plain"])
    assert result.exit_code == 0, result.output
    assert (dot / ".gitignore").read_text() == "*\n"
    assert not (tmp_path / "project" / ".gitignore").exists()


def _image_experiment() -> Any:
    from iterate.schemas.experiment import Candidate, Experiment

    cells = [
        {
            "code": "print(1)",
            "stdout": "1\n",
            "error": None,
            "source": "agent",
            "outputs": [],
            "thinking": "",
        }
    ]
    candidate = Candidate(
        description="a depth sweep",
        rationale="deeper backbones on this set",
        changes={"cells": cells, "started_from": {"backbone": "resnet18", "epochs": 3}},
    )
    return Experiment(iteration=2, hypothesis="h", candidate=candidate, target="label")


def _sources(notebook: Any) -> list[str]:
    return [cell.source for cell in notebook.cells]


def test_only_the_notebook_that_gets_the_input_files_carries_the_setup_cell() -> None:
    """The setup cell clears the folder it is run in. A journey notebook under
    `notebooks/` is run from the run folder, so it would clear the run folder."""
    exp = _image_experiment()
    common = {
        "baseline_score": 0.5,
        "metric": "accuracy",
        "data_path": "/tmp/d.csv",
        "target": "label",
    }
    delivered = _sources(
        cli_module._render_experiment(exp, is_best=True, with_setup=True, **common)
    )
    assert any("Setup (added by iterate" in source for source in delivered)
    assert any(codegen.INCUMBENT_JSON in source for source in delivered)
    for is_best in (True, False):
        journey = _sources(cli_module._render_experiment(exp, is_best=is_best, **common))
        assert not any("Setup (added by iterate" in source for source in journey), is_best
        assert not any(codegen.INCUMBENT_JSON in source for source in journey), is_best


# ─── the winner leaves with its serving price (Sprint 5 Day 1) ───────────


def test_a_recipe_winner_is_priced_in_the_sidecar_and_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=b"weights", extra=("--requests-per-hour", "20000")
    )
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    serving = json.loads(kept.with_name("best.json").read_text())["serving"]
    assert serving["requests_per_hour"] == 20000
    assert serving["chosen"]["host"]["kind"] == "cpu"
    assert serving["basis"][0] == "resnet18 at 64 px"
    assert serving["unpriced_because"] is None
    assert "serving: about $" in _plain(result.output)


def test_an_own_network_winner_is_not_priced_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = {"model": "hf_hub:timm/vit_base", "seconds": 12, "val": 0.9}
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=None, recipe=own)
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    serving = json.loads(kept.with_name("best.json").read_text())["serving"]
    assert serving["chosen"] is None
    assert "the agent's own network" in serving["unpriced_because"]
    assert "serving: not priced:" in _plain(result.output)


# ─── the serving budget is a wall (Sprint 5 Day 3) ──────────────────────────


def test_an_image_run_whose_baseline_is_over_the_budget_is_refused_before_a_folder_is_made(
    tmp_path: Path,
) -> None:
    folder = class_tree(tmp_path / "pets", per_class=8)
    result = runner.invoke(
        app,
        ["run", "--data", str(folder), "--metric", "accuracy", "--serving-budget", "5", "--plain"],
    )
    assert result.exit_code != 0, result.output
    text = _plain(result.output)
    assert "the baseline alone (the plain CNN at " in text
    assert "a month at 1,000 requests an hour on " in text
    assert "above your --serving-budget of $5; the cheapest machine that could hold it is " in text
    assert "so no request rate fits this budget. Raise the budget" in text
    assert "lower --requests-per-hour" not in text
    assert not (tmp_path / "dot" / "runs").exists()


def test_a_recipe_winner_within_the_budget_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # monkeypatch feeds the stubbed loop
    result, _ = _run_with_a_winner(
        tmp_path,
        monkeypatch,
        network=b"weights",
        extra=("--serving-budget", "40", "--requests-per-hour", "20000"),
    )
    assert result.exit_code == 0, result.output
    kept = tmp_path / "dot" / "runs" / "r1" / saved_model.BEST_MODEL
    serving = json.loads(kept.with_name("best.json").read_text())["serving"]
    assert serving["budget_usd_per_month"] == 40.0
    assert serving["within_budget"] is True
    assert "within the $40 serving budget, prices:" in _plain(result.output)


# ─── the int8 copy of a fit() winner (v0.7 Day 13d) ───

# The contract's files, written the way the torch side writes them. The class is read
# off each holdout image's green channel, where image_fixtures.png folds it.
_FAKE_QUANT = """
import json, os, pickle, sys, time, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from iterate.targets.net import INT8_SCHEME

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
mode = os.environ["FAKE_INT8_MODE"]
out = Path(args["--out"])
calibration = Path(args["--calibration"]).read_text(encoding="utf-8").splitlines()
holdout = Path(args["--holdout"]).read_text(encoding="utf-8").splitlines()
with open(os.environ["FAKE_INT8_LOG"], "a", encoding="utf-8") as log:
    seen = {"argv": sys.argv[1:], "calibration": calibration, "holdout": holdout}
    log.write(json.dumps({**seen, "cwd": os.getcwd()}) + "\\n")
if mode == "sleep":
    Path(os.environ["FAKE_INT8_PID"]).write_text(str(os.getpid()))
    time.sleep(120)
if mode == "fail":
    print("RuntimeError: the fake child broke", file=sys.stderr)
    sys.exit(1)
if mode == "cannot":
    (out / "status.json").write_text(json.dumps({"ok": False, "reason": "no int8 engine here"}))
    sys.exit(3)


def klass(path):
    with Image.open(path) as im:
        return round((im.convert("RGB").getpixel((0, 0))[1] - 60) / 40)


fp32 = np.full((len(holdout), 3), 0.05, dtype=np.float32)
for i, path in enumerate(holdout):
    fp32[i, klass(path)] = 0.9
quantized = fp32.copy()
if mode == "drop":
    quantized[0] = np.roll(quantized[0], 1)
np.save(out / "fp32.npy", fp32[:-1] if mode == "badnpy" else fp32)
np.save(out / "int8.npy", quantized)
made = {"format": 2, "precision": "int8", "quantization": {"scheme": INT8_SCHEME}}
meta = {"iterate_model": made, "state_dict": {}}
with zipfile.ZipFile(out / "model.int8.pt", "w") as archive:
    archive.writestr("model.int8/data.pkl", pickle.dumps(meta, protocol=2))
status = {
    "ok": True,
    "reason": None,
    "classes": ["cat", "dog", "emu"],
    "calibrated_on": len(calibration),
    "unreadable": {"calibration": 0, "holdout": 0},
    "bytes": {"fp32": os.path.getsize(args["--model"]), "int8": 300},
    "engine": "qnnpack",
    "scheme": INT8_SCHEME,
    "torch": "2.14.0",
    "seconds": {"calibrate": 0.1, "fp32": 0.1, "int8": 0.1},
}
(out / "status.json").write_text("{not json" if mode == "garbage" else json.dumps(status))
"""

_WEIGHTS = b"an fp32 network " * 4096
_PINNED = {**_FIT, "model_sha256": hashlib.sha256(_WEIGHTS).hexdigest()}
_RUN = Path("dot") / "runs" / "r1"


def _fake_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str = "ok") -> Path:
    """The fake child in place of `python -m iterate.targets.quant`, on a host that has
    torch; returns the log each start of it appends to."""
    script = tmp_path / "fake_quant.py"
    script.write_text(_FAKE_QUANT, encoding="utf-8")
    log = tmp_path / "children.jsonl"
    monkeypatch.setenv("FAKE_INT8_MODE", mode)
    monkeypatch.setenv("FAKE_INT8_LOG", str(log))
    monkeypatch.setenv("FAKE_INT8_PID", str(tmp_path / "child.pid"))
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    monkeypatch.setattr(int8, "_child_prefix", lambda: [sys.executable, str(script)])
    return log


def _children(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _iterate_copy(path: Path) -> Path:
    """An int8 copy an earlier run left: read-only, with iterate's format 2 metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    made = {"format": 2, "precision": "int8", "quantization": {"scheme": net.INT8_SCHEME}}
    meta = {net.SAVED_KEY: made, "state_dict": {}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{path.stem}/data.pkl", pickle.dumps(meta, protocol=2))
    path.chmod(0o444)
    return path


def _outcomes(text: str) -> int:
    """How many lines say what became of the int8 copy."""
    kinds = ("int8 copy:", "int8 copy not made:", "int8 copy not kept:", "int8 copy skipped:")
    return sum(text.count(kind) for kind in (*kinds, "int8 copy not saved:"))


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_a_fit_winner_gets_an_int8_copy_beside_best_model_pt_and_said_after_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / _RUN
    before, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=_WEIGHTS, recorded=_PINNED, extra=("--no-int8",)
    )
    assert before.exit_code == 0, before.output
    fp32_fields = json.loads((run_dir / "best.json").read_text())

    log = _fake_child(monkeypatch, tmp_path)
    seen: dict[str, Any] = {}
    result, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=_WEIGHTS, recorded=_PINNED, on_loop=seen.update
    )
    assert result.exit_code == 0, result.output
    kept, copy = run_dir / saved_model.BEST_MODEL, run_dir / "best_model.int8.pt"
    assert hashlib.sha256(kept.read_bytes()).hexdigest() == _PINNED["model_sha256"]
    assert int8.written_by_iterate(copy)
    assert not os.access(copy, os.W_OK) or os.geteuid() == 0
    assert not list(run_dir.glob(".iterate-int8-*"))
    best = json.loads((run_dir / "best.json").read_text())
    block = best.pop("int8")
    assert best == fp32_fields
    assert (block["kept"], block["skipped"], block["artifact_path"]) == (True, False, str(copy))
    assert (block["judged_on"], block["score"], block["fp32_score"], block["drop"]) == (
        "accuracy",
        1.0,
        1.0,
        0.0,
    )
    assert block["priced_as"] == "fp32"
    assert block["bytes"] == {"fp32": len(_WEIGHTS), "int8": copy.stat().st_size}
    # The two holdout passes ran on this machine's engine, not the x86 one the prices
    # are for, so their seconds side by side would read as an int8 speed.
    assert sorted(block["seconds"]) == ["calibrate", "step"]

    dataset = seen["dataset"]
    column = json.loads(seen["target"].meta_json())["image_column"]
    holdout = [os.path.abspath(p) for p in dataset.test_features[column]]
    training = {os.path.abspath(p) for p in dataset.train_features[column]}
    (child,) = _children(log)
    assert child["holdout"] == holdout
    assert set(child["calibration"]) <= training
    assert not set(child["calibration"]) & set(holdout)
    assert len(child["calibration"]) == min(dataset.n_train, int8.CALIBRATION_IMAGES)
    argv = child["argv"]
    assert argv[argv.index("--model") + 1] == str(kept.resolve())
    assert argv[argv.index("--seed") + 1] == str(dataset.seed)
    assert Path(argv[argv.index("--out") + 1]).parent == Path(child["cwd"])

    text = _plain(result.output)
    n = dataset.n_test
    working = (
        f"making an int8 copy of resnet18 at 64 px: calibrating on {len(training)} training "
        f"images, then scoring {n} holdout images on the CPU twice"
    )
    said = (
        f"int8 copy: accuracy 1.0000 on the CPU, the same as fp32's 1.0000 (recorded 0.9000; "
        f"one image of {n} is {1 / n:.4f}); 0.0 MB against 0.1 MB; runs on the CPU only; priced "
        "as fp32, since no int8 speed was measured on the x86 boxes the prices are for"
    )
    order = [
        "saved best model",
        working,
        "Run summary",
        "serving: about $",
        said,
        f"saved int8 copy → {copy}",
    ]
    assert [text.index(part) for part in order] == sorted(text.index(part) for part in order)


def test_no_int8_runs_no_child_writes_no_file_and_leaves_best_json_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_child(monkeypatch, tmp_path)
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=_WEIGHTS, extra=("--no-int8",))
    assert result.exit_code == 0, result.output
    assert _children(log) == []
    run_dir = tmp_path / _RUN
    assert (run_dir / saved_model.BEST_MODEL).read_bytes() == _WEIGHTS
    assert not (run_dir / "best_model.int8.pt").exists()
    assert "int8" not in json.loads((run_dir / "best.json").read_text())
    assert "int8 copy" not in _plain(result.output)


def test_an_own_network_a_layers_stack_and_a_convnext_winner_start_no_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_child(monkeypatch, tmp_path)
    run_dir = tmp_path / _RUN
    own = {"model": "timm-vit", "epochs": 4, "val": 0.9}
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=None, recipe=own)
    assert result.exit_code == 0, result.output
    assert "no network was saved: the winner is the agent's own network" in _plain(result.output)
    assert "int8 copy" not in _plain(result.output)
    assert "int8" not in json.loads((run_dir / "best.json").read_text())

    for recipe, said in (
        (
            {"backbone": "layers_net", "layers": "conv(16) pool conv(32) pool", "image_size": 64},
            "the layers= network is trained from zero, and v0.7 makes int8 copies of resnet18 "
            "and resnet50 only",
        ),
        (
            {"backbone": "convnext_tiny", "image_size": 64, "epochs": 3, "val": 0.9},
            "convnext_tiny has no static int8 path in torch's eager mode",
        ),
    ):
        result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=_WEIGHTS, recipe=recipe)
        assert result.exit_code == 0, result.output
        text = _plain(result.output)
        assert _outcomes(text) == text.count("int8 copy") == 1, text
        assert f"int8 copy skipped: {said}" in text
        best = json.loads((run_dir / "best.json").read_text())
        assert best["int8"] == {"kept": False, "skipped": True, "why": said, "artifact_path": None}
        assert (run_dir / saved_model.BEST_MODEL).read_bytes() == _WEIGHTS
        assert not (run_dir / "best_model.int8.pt").exists()
    assert _children(log) == []


@pytest.mark.parametrize(
    ("mode", "said"),
    [
        ("fail", "the int8 step failed with exit code 1: RuntimeError: the fake child broke"),
        ("sleep", "the int8 step ran past its "),
        ("garbage", "what the int8 step wrote could not be read: status.json could not be read"),
        ("badnpy", "what the int8 step wrote could not be read: fp32.npy is ("),
        ("cannot", "no int8 engine here"),
    ],
)
def test_a_child_that_fails_times_out_or_writes_garbage_leaves_the_fp32_run_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, said: str
) -> None:
    log = _fake_child(monkeypatch, tmp_path, mode)
    if mode == "sleep":
        monkeypatch.setattr(int8, "CAP_SECONDS", 1.0)
        monkeypatch.setattr(int8, "estimate_seconds", lambda *a, **kw: 0.1)
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=_WEIGHTS, recorded=_PINNED)
    assert result.exit_code == 0, result.output
    assert len(_children(log)) == 1
    run_dir = tmp_path / _RUN
    kept = run_dir / saved_model.BEST_MODEL
    assert hashlib.sha256(kept.read_bytes()).hexdigest() == _PINNED["model_sha256"]
    assert not (run_dir / "best_model.int8.pt").exists()
    assert not list(run_dir.glob(".iterate-int8-*"))
    best = json.loads((run_dir / "best.json").read_text())
    assert (best["score"], best["artifact_path"], best["recipe"]) == (0.9, str(kept), _FIT)
    assert best["serving"]["basis"][0] == "resnet18 at 64 px"
    assert (best["int8"]["kept"], best["int8"]["skipped"]) == (False, False)
    assert best["int8"]["why"].startswith(said)
    text = _plain(result.output)
    assert _outcomes(text) == 1
    assert f"int8 copy not made: {said}" in text
    if mode == "sleep":
        assert _gone(int((tmp_path / "child.pid").read_text()))


def test_output_elsewhere_puts_the_copy_beside_it_under_its_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_child(monkeypatch, tmp_path)
    out = tmp_path / "models" / "pets.pt"
    result, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=_WEIGHTS, extra=("--output", str(out))
    )
    assert result.exit_code == 0, result.output
    copy = tmp_path / "models" / "pets.int8.pt"
    assert int8.written_by_iterate(copy)
    assert out.read_bytes() == _WEIGHTS
    assert not (tmp_path / _RUN / "best_model.int8.pt").exists()
    assert json.loads(out.with_name("best.json").read_text())["int8"]["artifact_path"] == str(copy)
    assert f"saved int8 copy → {copy}" in _plain(result.output)


@pytest.mark.parametrize(("mode", "flags"), [("drop", ()), ("fail", ()), ("ok", ("--no-int8",))])
def test_an_earlier_runs_copy_beside_the_output_goes_when_this_run_keeps_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, flags: tuple[str, ...]
) -> None:
    out = tmp_path / "models" / "pets.pt"
    stale = _iterate_copy(tmp_path / "models" / "pets.int8.pt")
    _fake_child(monkeypatch, tmp_path, mode)
    result, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=_WEIGHTS, extra=("--output", str(out), *flags)
    )
    assert result.exit_code == 0, result.output
    assert out.read_bytes() == _WEIGHTS
    assert not stale.exists()
    text = _plain(result.output)
    assert (
        f"removed {stale}: the int8 copy an earlier run made of the network this run replaced"
        in (text)
    )
    if mode == "drop":
        n = json.loads(out.with_name("best.json").read_text())["int8"]["holdout_images"]
        assert (
            f"int8 copy not kept: accuracy {1 - 1 / n:.4f} on the CPU, {1 / n:.4f} under fp32's "
            f"1.0000 (recorded 0.9000; one image of {n} is {1 / n:.4f}), more than the 0.0000 "
            "allowed (a quarter of fp32's errors)"
        ) in text


def test_a_file_iterate_did_not_write_where_the_copy_goes_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "models" / "pets.pt"
    theirs = tmp_path / "models" / "pets.int8.pt"
    theirs.parent.mkdir(parents=True)
    theirs.write_bytes(b"the user's own file")
    _fake_child(monkeypatch, tmp_path)
    for flags in ((), ("--no-int8",)):
        result, _ = _run_with_a_winner(
            tmp_path, monkeypatch, network=_WEIGHTS, extra=("--output", str(out), *flags)
        )
        assert result.exit_code == 0, result.output
        assert theirs.read_bytes() == b"the user's own file"
    block = json.loads(out.with_name("best.json").read_text())
    assert "int8" not in block
    said = f"int8 copy not saved: a file iterate did not write is at {theirs}"
    assert said not in _plain(result.output)
    first, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=_WEIGHTS, extra=("--output", str(out))
    )
    assert said in _plain(first.output)
    assert json.loads(out.with_name("best.json").read_text())["int8"]["kept"] is False


def _ctrl_c_once_the_child_runs(pid_file: Path) -> threading.Thread:
    """A Ctrl-C at this process once the fake child has started, as a terminal sends it:
    to the host's process group, which the child is not in."""

    def press() -> None:
        until = time.monotonic() + 60
        while not pid_file.exists() and time.monotonic() < until:
            time.sleep(0.02)
        if pid_file.exists():
            time.sleep(0.2)
            os.kill(os.getpid(), signal.SIGINT)

    pressing = threading.Thread(target=press, daemon=True)
    pressing.start()
    return pressing


def test_a_ctrl_c_during_the_step_stops_the_child_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_child(monkeypatch, tmp_path, "sleep")
    pid_file = tmp_path / "child.pid"
    pressing = _ctrl_c_once_the_child_runs(pid_file)
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=_WEIGHTS)
    pressing.join(timeout=5)
    assert result.exit_code == 0, result.output
    assert _gone(int(pid_file.read_text()))
    run_dir = tmp_path / _RUN
    assert (run_dir / saved_model.BEST_MODEL).read_bytes() == _WEIGHTS
    assert not (run_dir / "best_model.int8.pt").exists()
    assert not list(run_dir.glob(".iterate-int8-*"))
    assert json.loads((run_dir / "best.json").read_text())["int8"] == {
        "kept": False,
        "skipped": True,
        "why": "stopped by hand",
        "artifact_path": None,
    }
    text = _plain(result.output)
    stopped = "int8 copy skipped: stopped by hand"
    # Said as the press lands, so a second press is not needed to see the first worked,
    # and again in the summary.
    order = [text.index("making an int8 copy"), text.index(stopped), text.index("Run summary")]
    assert order == sorted(order)
    assert text.rindex(stopped) > text.index("Run summary")


def test_a_ctrl_c_in_the_step_after_one_in_the_loop_stops_only_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a terminal the run's own handler quits the process at a second Ctrl-C, which
    would leave the child running and its temp folder behind; a press during the step is
    the step's, whatever came before it."""
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)

    def quit_here(code: int) -> None:
        raise SystemExit(77)

    monkeypatch.setattr(os, "_exit", quit_here)
    _fake_child(monkeypatch, tmp_path, "sleep")
    pid_file = tmp_path / "child.pid"

    def first_press_in_the_loop(kw: dict[str, Any]) -> None:
        with contextlib.suppress(KeyboardInterrupt):
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)  # type: ignore[operator]

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTTIN)}
    try:
        pressing = _ctrl_c_once_the_child_runs(pid_file)
        result, _ = _run_with_a_winner(
            tmp_path, monkeypatch, network=_WEIGHTS, on_loop=first_press_in_the_loop
        )
        pressing.join(timeout=5)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert result.exit_code == 0, result.output
    assert _gone(int(pid_file.read_text()))
    run_dir = tmp_path / _RUN
    assert not list(run_dir.glob(".iterate-int8-*"))
    assert json.loads((run_dir / "best.json").read_text())["int8"]["why"] == "stopped by hand"
    assert "int8 copy skipped: stopped by hand" in _plain(result.output)


_TERMINAL_HANDLERS = (signal.SIGINT, signal.SIGTTIN)


def test_a_typed_stop_during_the_step_ends_it_on_the_main_thread_and_the_run_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typed stop quits through os._exit, which runs no finally and would race the main
    thread, so during the step it stops the child and the main thread ends the step and
    the run. The copy an earlier run left beside --output is gone before the child
    starts, so no exit, kill or crash during the step can leave it beside the new fp32."""
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    exited: list[int] = []
    monkeypatch.setattr(os, "_exit", exited.append)
    _fake_child(monkeypatch, tmp_path, "sleep")
    out = tmp_path / "models" / "pets.pt"
    stale = _iterate_copy(out.with_name("pets.int8.pt"))
    pid_file = tmp_path / "child.pid"
    controllers: list[Any] = []
    during: list[Any] = []

    def stop_once_the_child_runs() -> None:
        until = time.monotonic() + 60
        while not pid_file.exists() and time.monotonic() < until:
            time.sleep(0.02)
        during.extend([stale.exists(), len(list(out.parent.glob(".iterate-int8-*")))])
        controllers[0].submit_line("stop")

    handlers = {sig: signal.getsignal(sig) for sig in _TERMINAL_HANDLERS}
    typing = threading.Thread(target=stop_once_the_child_runs, daemon=True)
    try:
        typing.start()
        result, _ = _run_with_a_winner(
            tmp_path,
            monkeypatch,
            network=_WEIGHTS,
            extra=("--output", str(out)),
            on_loop=lambda kw: controllers.append(kw["controller"]),
        )
        typing.join(timeout=10)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert result.exit_code == 0, result.output
    assert exited == []
    assert during == [False, 1]
    assert _gone(int(pid_file.read_text()))
    assert not list(out.parent.glob(".iterate-int8-*"))
    assert out.read_bytes() == _WEIGHTS
    assert not stale.exists()
    assert json.loads(out.with_name("best.json").read_text())["int8"] == {
        "kept": False,
        "skipped": True,
        "why": "stopped by hand",
        "artifact_path": None,
    }
    text = _plain(result.output)
    assert "exit code" not in text
    assert text.count("Run summary") == 1
    assert f"removed {stale}: the int8 copy an earlier run made" in text
    assert text.rindex("int8 copy skipped: stopped by hand") > text.index("Run summary")


def test_a_stop_typed_as_the_step_begins_starts_no_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop lands before the temp folder is made, so nothing may start after it."""
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    exited: list[int] = []
    monkeypatch.setattr(os, "_exit", exited.append)
    log = _fake_child(monkeypatch, tmp_path)
    controllers: list[Any] = []
    real_mkdtemp = int8.tempfile.mkdtemp

    def stop_then_make(*args: Any, **kwargs: Any) -> str:
        if kwargs.get("prefix") == ".iterate-int8-":
            controllers[0].submit_line("stop")
        return real_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(int8.tempfile, "mkdtemp", stop_then_make)
    handlers = {sig: signal.getsignal(sig) for sig in _TERMINAL_HANDLERS}
    try:
        result, _ = _run_with_a_winner(
            tmp_path,
            monkeypatch,
            network=_WEIGHTS,
            on_loop=lambda kw: controllers.append(kw["controller"]),
        )
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert result.exit_code == 0, result.output
    assert exited == []
    assert _children(log) == []
    run_dir = tmp_path / _RUN
    assert not list(run_dir.glob(".iterate-int8-*"))
    assert not (run_dir / "best_model.int8.pt").exists()
    assert json.loads((run_dir / "best.json").read_text())["int8"]["why"] == "stopped by hand"


def test_on_a_terminal_a_ctrl_c_after_the_steps_own_quits_now_with_the_scoreboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step's press counts as the run's first, so the next one is a second press: it
    quits now and shows the scoreboard, as a terminal run promises."""
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    exited: list[int] = []
    monkeypatch.setattr(os, "_exit", exited.append)
    _fake_child(monkeypatch, tmp_path, "sleep")
    real_summary = cli_module._render_summary

    def summary_after_a_second_press(*args: Any, **kwargs: Any) -> None:
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)
        real_summary(*args, **kwargs)

    monkeypatch.setattr(cli_module, "_render_summary", summary_after_a_second_press)
    handlers = {sig: signal.getsignal(sig) for sig in _TERMINAL_HANDLERS}
    try:
        pressing = _ctrl_c_once_the_child_runs(tmp_path / "child.pid")
        result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=_WEIGHTS)
        pressing.join(timeout=5)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert result.exit_code == 0, result.output
    assert exited == [0]
    assert "everything already saved is under .iterate/" in _plain(result.output)


@pytest.mark.parametrize(("paused", "kept"), [(True, True), (False, False)])
def test_until_is_spent_on_the_loops_clock_less_setup_and_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paused: bool, kept: bool
) -> None:
    """--until 30m. Forty minutes pass before the loop starts, and forty more inside it,
    either paused or working: the loop counts only the working ones, and so does the
    int8 step."""
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    _fake_child(monkeypatch, tmp_path)
    shift = [0.0]
    real_monotonic = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + shift[0])
    real_inputs = codegen.build_inputs

    def forty_minutes_of_setup(*args: Any, **kwargs: Any) -> Any:
        shift[0] += 2400.0
        return real_inputs(*args, **kwargs)

    def forty_minutes_in_the_loop(kw: dict[str, Any]) -> None:
        shift[0] += 2400.0
        if paused:
            kw["controller"].paused_seconds_total += 2400.0

    monkeypatch.setattr(codegen, "build_inputs", forty_minutes_of_setup)
    handlers = {sig: signal.getsignal(sig) for sig in _TERMINAL_HANDLERS}
    try:
        result, _ = _run_with_a_winner(
            tmp_path,
            monkeypatch,
            network=_WEIGHTS,
            extra=("--until", "30m"),
            on_loop=forty_minutes_in_the_loop,
        )
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert result.exit_code == 0, result.output
    block = json.loads((tmp_path / _RUN / "best.json").read_text())["int8"]
    if kept:
        assert (block["kept"], block["skipped"]) == (True, False)
    else:
        assert (block["kept"], block["skipped"]) == (False, True)
        assert block["why"].endswith("on the CPU, and --until has passed")


def test_a_ctrl_c_once_the_copy_is_in_place_keeps_it_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_child(monkeypatch, tmp_path)

    def placed_then_pressed(src: Path, dst: Path) -> None:
        os.replace(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(int8, "_place", placed_then_pressed)
    result, _ = _run_with_a_winner(tmp_path, monkeypatch, network=_WEIGHTS)
    assert result.exit_code == 0, result.output
    run_dir = tmp_path / _RUN
    copy = run_dir / "best_model.int8.pt"
    assert int8.written_by_iterate(copy)
    assert not os.access(copy, os.W_OK) or os.geteuid() == 0
    block = json.loads((run_dir / "best.json").read_text())["int8"]
    assert (block["kept"], block["artifact_path"]) == (True, str(copy))
    text = _plain(result.output)
    assert "stopped by hand" not in text
    assert "an earlier run made" not in text
    assert f"saved int8 copy → {copy}" in text


def test_a_hard_quit_makes_no_int8_copy_and_leaves_no_stale_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    monkeypatch.setattr(signal, "signal", lambda *a, **kw: None)
    log = _fake_child(monkeypatch, tmp_path)
    out = tmp_path / "models" / "pets.pt"
    stale = _iterate_copy(tmp_path / "models" / "pets.int8.pt")

    def quit_now(kw: dict[str, Any]) -> None:
        kw["controller"].quit_now = True

    result, _ = _run_with_a_winner(
        tmp_path, monkeypatch, network=_WEIGHTS, extra=("--output", str(out)), on_loop=quit_now
    )
    assert result.exit_code == 0, result.output
    assert _children(log) == []
    assert out.read_bytes() == _WEIGHTS
    assert not stale.exists()
    assert "int8" not in json.loads(out.with_name("best.json").read_text())
    assert _outcomes(_plain(result.output)) == 0


def test_a_table_run_and_a_prompt_run_never_reach_the_int8_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import agent_loop, tuning
    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
    from tests.unit.test_cli_run import _prompt_run

    log = _fake_child(monkeypatch, tmp_path)
    reached: list[str] = []
    monkeypatch.setattr(int8, "make", lambda *a, **kw: reached.append("make") or int8.Outcome())
    monkeypatch.setattr(int8, "off", lambda *a, **kw: reached.append("off") or int8.Outcome())

    def scored(value: float) -> ExperimentResult:
        metrics = Metrics(values={"accuracy": value}, primary="accuracy", direction="maximize")
        return ExperimentResult(experiment_id="e", metrics=metrics)

    def table_loop(**kw: Any) -> RunResult:
        won = Experiment(
            candidate=Candidate(description="a forest", changes={"code": "fit()"}, rationale="r"),
            target="tabular-model",
            hypothesis="h",
            status="completed",
            iteration=1,
            result=scored(0.9),
        )
        return RunResult(
            baseline=scored(0.5), history=[won], best=won, stopped_because="supervisor"
        )

    monkeypatch.setattr(agent_loop, "run_supervised", table_loop)
    table = tmp_path / "table.csv"
    pd.DataFrame({"x": range(60), "label": ["a", "b", "c"] * 20}).to_csv(table, index=False)
    argv = ["run", "--data", str(table), "--target", "label", "--metric", "accuracy", "--plain"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert "the winning approach is in best.ipynb" in _plain(result.output)

    monkeypatch.setattr(
        cli_module,
        "_probe_target",
        lambda *a, **kw: cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"),
            in_factor=1.0,
            cost="The probe made 1 call.",
        ),
    )
    (tmp_path / "prompt").mkdir()
    prompt, _ = _prompt_run(
        tmp_path / "prompt",
        monkeypatch,
        [],
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
        answer="toxic",
    )
    assert prompt.exit_code == 0, prompt.output
    assert "prompts written to" in _plain(prompt.output)
    assert reached == []
    assert _children(log) == []

    # An image run's winner is where the step is reached, so the spy above is not blind.
    image, _ = _run_with_a_winner(tmp_path / "images", monkeypatch, network=_WEIGHTS)
    assert image.exit_code == 0, image.output
    assert reached == ["make"]
