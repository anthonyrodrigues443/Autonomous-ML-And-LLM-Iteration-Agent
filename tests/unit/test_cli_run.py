"""Tests for the `iterate run` CLI command + its helpers.

Heavy on mocking — we want to verify *wiring*, not exercise the real LLM/data
path (the live integration test for the loop comes at Day 6).
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import re
from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd
import pytest
from typer.testing import CliRunner

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator
    from pathlib import Path

    from iterate.schemas.llm import Message, ToolSpec

from iterate import cli as cli_module
from iterate.cli import (
    _archive_memory_db,
    _check_baseline_divergence,
    _default_baseline_model,
    _parse_duration,
    _read_source,
    app,
)
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, ToolCall

# Error panels wrap at the terminal width, which can split a phrase a test looks for.
pytestmark = pytest.mark.unit

runner = CliRunner(env={"COLUMNS": "1000"})
_REAL_PROBE = cli_module._probe_target


@pytest.fixture(autouse=True)
def _the_probe_answers_without_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt run's probe calls the model under test before the archive; here it
    answers 16 tokens for nothing, unless a test puts the real probe back."""
    from iterate.core import tuning

    def stubbed(*args: Any, **kwargs: Any) -> Any:
        return cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"),
            in_factor=1.0,
            cost="The probe made 1 call.",
        )

    monkeypatch.setattr(cli_module, "_probe_target", stubbed)


# ─── Helpers ─────────────────────────────────────────────────────────────


def test_parse_duration_handles_h_m_s_combinations() -> None:
    assert _parse_duration("30s") == 30
    assert _parse_duration("15m") == 900
    assert _parse_duration("2h") == 7200
    assert _parse_duration("1h30m") == 5400
    assert _parse_duration("90") == 90  # bare number → seconds


def test_parse_duration_rejects_garbage() -> None:
    import typer

    with pytest.raises(typer.BadParameter):
        _parse_duration("forever")
    with pytest.raises(typer.BadParameter):
        _parse_duration("5x")


def test_default_baseline_model_is_task_aware() -> None:
    assert "Classifier" in _default_baseline_model("f1")
    assert "Classifier" in _default_baseline_model("accuracy")
    assert "Regressor" in _default_baseline_model("rmse")
    assert "Regressor" in _default_baseline_model("r2")


def test_read_source_returns_text_for_plain_files(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# my notes\nused CatBoost", encoding="utf-8")
    assert "CatBoost" in _read_source(path)


def test_read_source_walks_notebook_cells(tmp_path: Path) -> None:
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Churn baseline\n"]},
            {"cell_type": "code", "source": "import catboost\nm = catboost.CatBoostClassifier()\n"},
        ]
    }
    path = tmp_path / "approach.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    text = _read_source(path)
    assert "Churn baseline" in text
    assert "CatBoostClassifier" in text
    assert "```python" in text


def test_archive_memory_db_renames_existing_file(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    db.write_text("fake-db-bytes")

    archived = _archive_memory_db(db)

    assert archived is not None
    assert not db.exists()
    assert archived.exists()
    assert ".bak" in archived.name


def test_archive_memory_db_noop_when_missing(tmp_path: Path) -> None:
    assert _archive_memory_db(tmp_path / "does-not-exist.db") is None


def _a_finished_run(db: Path) -> str:
    """A memory db holding one run that ended at max_iterations; its id."""
    from iterate.core.memory import SqliteMemory

    memory = SqliteMemory(db)
    baseline = ExperimentResult(
        experiment_id="base",
        metrics=Metrics(values={"f1": 0.5}, primary="f1", direction="maximize"),
    )
    run_id = memory.start_run("tabular-model", baseline)
    memory.finish_run(run_id, "max_iterations")
    memory.close()
    return run_id


def test_archiving_undoes_a_write_a_dead_run_left_half_done(tmp_path: Path) -> None:
    """A run killed inside a commit leaves its change in the db file and the way back in
    a journal beside it. The journal does not move with the db, so the write is undone
    before the rename: the archive holds the run as it was last saved, not the change that
    was never saved."""
    import sqlite3
    import subprocess
    import sys

    from iterate.core import operating
    from iterate.core.memory import SqliteMemory

    db = tmp_path / "memory.db"
    run_id = _a_finished_run(db)
    killed_mid_commit = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "conn.execute('PRAGMA cache_size=1')\n"
        "conn.execute('BEGIN IMMEDIATE')\n"
        "conn.execute(\"UPDATE runs SET stopped_because = 'never-saved'\")\n"
        "conn.execute('CREATE TABLE filler (x)')\n"
        "conn.executemany('INSERT INTO filler VALUES (?)', [('x' * 1000,)] * 400)\n"
        "os._exit(0)\n"
    )
    subprocess.run([sys.executable, "-c", killed_mid_commit, str(db)], check=True, timeout=60)
    journal = db.with_name("memory.db-journal")
    assert journal.is_file()
    half = operating.read_run(db)
    assert isinstance(half, operating.CostError)
    assert half.kind == "half_written"

    archived = _archive_memory_db(db)

    assert archived is not None
    assert sorted(path.name for path in tmp_path.iterdir()) == [archived.name]
    SqliteMemory(db).close()
    found = operating.read_run(archived)
    assert isinstance(found, operating.RunCost)
    assert (found.run_id, found.stopped_because) == (run_id, "max_iterations")
    conn = sqlite3.connect(archived)
    assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'filler'").fetchall() == []
    conn.close()


def test_archiving_a_healthy_db_moves_it_byte_for_byte(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _a_finished_run(db)
    before = (db.read_bytes(), db.stat().st_mtime_ns)

    archived = _archive_memory_db(db)

    assert archived is not None
    assert (archived.read_bytes(), archived.stat().st_mtime_ns) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == [archived.name]


def test_baseline_divergence_warning_threshold(capsys: pytest.CaptureFixture[str]) -> None:
    # Within tolerance — silent.
    _check_baseline_divergence(reported=0.78, measured=0.80)
    out, _ = capsys.readouterr()
    assert "warning" not in out.lower()

    # Outside tolerance — warns.
    _check_baseline_divergence(reported=0.78, measured=0.60)
    out, _ = capsys.readouterr()
    assert "warning" in out.lower()


def test_baseline_divergence_safe_against_zero_reported() -> None:
    _check_baseline_divergence(reported=0, measured=0.5)  # must not divide by zero


_WEB_LIBRARIES = ("httpx", "httpcore", "httpx2", "httpcore2", "e2b")
_OPENAI_CLIENT = "openai._base_client"


@contextlib.contextmanager
def _logging_of_a_run(handler: logging.Handler | None) -> Generator[None, None, None]:
    """The logging a run sets up in a process that has none yet, put back after. A plain
    run logs to the console, a full-screen one to the handler of its log pane."""
    loggers = [logging.getLogger(name) for name in (None, *_WEB_LIBRARIES, _OPENAI_CLIENT)]
    before = [(each, each.handlers[:], each.filters[:], each.level) for each in loggers]
    try:
        loggers[0].handlers.clear()
        for library in loggers[1:]:
            library.setLevel(logging.NOTSET)
        cli_module._configure_logging(handler)
        yield
    finally:
        for each, handlers, filters, level in before:
            each.handlers[:] = handlers
            each.filters[:] = filters
            each.setLevel(level)


@pytest.mark.parametrize("full_screen", [False, True])
def test_a_web_librarys_request_line_never_reaches_the_screen(
    full_screen: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    pane = io.StringIO()
    with _logging_of_a_run(logging.StreamHandler(pane) if full_screen else None):
        for name in _WEB_LIBRARIES:
            logging.getLogger(name).info(
                "HTTP Request: POST https://api.example.com/v1 from %s", name
            )
        logging.getLogger("iterate.core.agent_loop").info("a line of the run")
    shown = pane.getvalue() if full_screen else capsys.readouterr().out
    assert "a line of the run" in shown
    assert "HTTP Request" not in shown


@pytest.mark.parametrize(("retry_after", "lines"), [("0.4", 0), ("4.9", 0), ("5", 2), ("20", 2)])
def test_a_refused_call_is_on_the_screen_only_when_the_provider_makes_the_run_wait(
    retry_after: str, lines: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The openai library, as installed, against a provider that turns every call away: it
    asks twice more, and logs a line before each wait."""
    import time

    import httpx
    from openai import OpenAI, RateLimitError

    def busy(request: httpx.Request) -> httpx.Response:
        body = {"error": {"message": "slow down"}}
        return httpx.Response(429, json=body, headers={"retry-after": retry_after})

    client = OpenAI(
        api_key="k",
        base_url="https://x.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(busy)),
    )
    waited: list[float] = []
    monkeypatch.setattr(time, "sleep", waited.append)
    pane = io.StringIO()
    with _logging_of_a_run(logging.StreamHandler(pane)), pytest.raises(RateLimitError):
        client.models.list()
    assert waited == [float(retry_after)] * 2
    assert pane.getvalue().count("Retrying request") == lines


def test_a_call_that_timed_out_is_on_the_screen_however_short_the_pause_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The library's own web client, httpx in 2.x and httpx2 in 3.x, against an address
    that takes a call and never answers it."""
    import socket
    import time

    from openai import APITimeoutError, OpenAI

    monkeypatch.setenv("NO_PROXY", "*")
    waited: list[float] = []
    monkeypatch.setattr(time, "sleep", waited.append)
    pane = io.StringIO()
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/v1"
        client = OpenAI(api_key="k", base_url=url, timeout=0.05)
        with _logging_of_a_run(logging.StreamHandler(pane)), pytest.raises(APITimeoutError):
            client.models.list()
    assert len(waited) == 2
    assert max(waited) < 5
    assert pane.getvalue().count("Retrying request") == 2


@pytest.mark.parametrize("full_screen", [False, True])
@pytest.mark.parametrize(
    ("short", "long"),
    [
        pytest.param(
            ("Retrying request to %s in %f seconds", "/chat/completions", 4.999),
            ("Retrying request to %s in %f seconds", "/chat/completions", 5.0),
            id="openai-2",
        ),
        pytest.param(
            ("Retrying request in %f seconds (retry %i of %s)", 4.999, 6, 8),
            ("Retrying request in %f seconds (retry %i of %s)", 5.0, 1, 2),
            id="openai-3",
        ),
    ],
)
def test_the_openai_library_loses_its_lines_about_short_waits_and_no_other(
    short: tuple[Any, ...],
    long: tuple[Any, ...],
    full_screen: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    others: list[tuple[Any, ...]] = [
        ("Retrying request, attempt %i", 2),
        ("Retrying due to status code %i", 3),
        ("the reply stopped after %f seconds", 1.5),
    ]
    pane = io.StringIO()
    handler = logging.StreamHandler(pane) if full_screen else None
    library = logging.getLogger(_OPENAI_CLIENT)
    with _logging_of_a_run(handler):
        once = library.filters[:]
        cli_module._configure_logging(handler)
        assert library.filters == once
        for line, *args in (short, long, *others):
            library.info(line, *args)
    shown = pane.getvalue() if full_screen else capsys.readouterr().out
    said = " ".join(shown.split())
    assert short[0] % short[1:] not in said
    for line, *args in (long, *others):
        assert line % tuple(args) in said


# ─── CLI flag validation ────────────────────────────────────────────────


def _write_tiny_csv(path: Path) -> None:
    # Need enough rows for stratified train/test split with both classes in each.
    n = 60
    frame = pd.DataFrame({"feat": list(range(n)), "churn": [i % 2 for i in range(n)]})
    frame.to_csv(path, index=False)


def test_run_rejects_baseline_without_source(tmp_path: Path) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)

    result = runner.invoke(
        app,
        [
            *["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--spec"],
            *["--baseline", "0.7"],
        ],
    )
    assert result.exit_code != 0
    assert "--baseline requires --source" in (result.stderr or result.stdout)


@pytest.mark.parametrize(
    "task", [None, "say whether the comment is toxic"], ids=["table", "prompt"]
)
@pytest.mark.parametrize(
    "flags",
    [
        ["--source", __file__],
        ["--baseline", "0.7"],
        ["--baseline", "0"],
        ["--source", __file__, "--baseline", "0.7"],
    ],
    ids=["source", "baseline", "baseline-zero", "both"],
)
def test_source_and_baseline_are_refused_on_a_run_that_writes_its_own_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], task: str | None
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, flags, task=task)
    assert (
        "--source and --baseline work only with --spec (one table, passed with --data): a "
        "normal run writes its own code from the data and does not read a --source file. Drop "
        "them, or add --spec. --fresh starts a new run memory"
    ) in _refused(result, tmp_path)


def test_source_and_baseline_are_refused_before_a_saved_install_is_carried_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = _saved(monkeypatch)
    result, _ = _prompt_run(tmp_path, monkeypatch, ["--baseline", "0.7", "--install"], task=None)
    assert "--source and --baseline work only with --spec" in _refused(result, tmp_path)
    assert ran == []


def test_source_and_baseline_are_refused_before_the_first_run_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a split, since the runs above are given one table. Nothing is saved and someone at
    a terminal has an answer to every question, so the setup would run to its end and save
    a config."""
    import sys

    from iterate import userconfig

    def at_a_terminal() -> bool:
        # The runner's own stdout, which is gone when the command ends.
        sys.stdout.isatty = lambda: True  # type: ignore[method-assign]
        return True

    monkeypatch.setattr(cli_module, "_stdin_owns_tty", at_a_terminal)
    train, holdout = _two_csvs(tmp_path)
    split = ["--train", str(train), "--holdout", str(holdout), "--target", "y"]
    result = runner.invoke(
        app, ["run", *split, "--source", __file__], input="ollama\n\nlocal\nn\nany\n\n\n"
    )
    assert result.exit_code == 2, result.output
    assert "--source and --baseline work only with --spec" in _plain(result.output)
    assert "No saved config found" not in result.output
    assert not userconfig.exists()


def test_the_spec_path_still_reads_the_source_and_checks_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import iterate.core.reconstructor as reconstructor_module

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    (tmp_path / "notes [v2].md").write_text("we used a forest", encoding="utf-8")
    memory_db = tmp_path / "memory.db"
    memory_db.write_bytes(_THE_RUN_BEFORE)
    read: list[str] = []

    class _Reconstructor:
        def __init__(self, client: Any) -> None: ...

        def reconstruct(self, *, source_text: str, **_: Any) -> Candidate:
            read.append(source_text)
            return Candidate(
                description="the forest of the notes [/id]",
                changes={"model": "sklearn.ensemble.RandomForestClassifier"},
                rationale="r",
            )

    monkeypatch.setattr(reconstructor_module, "Reconstructor", _Reconstructor)
    captured = _stub_run_orchestrator(monkeypatch)
    result = runner.invoke(
        app,
        [
            *["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--spec"],
            *["--source", str(tmp_path / "notes [v2].md"), "--baseline", "0.5"],
            *["--memory", str(memory_db)],
        ],
    )
    assert result.exit_code == 0, result.output
    assert read == ["we used a forest"]
    assert captured["baseline_model"] == "sklearn.ensemble.RandomForestClassifier"
    said = _plain(result.output)
    assert "baseline from source (notes [v2].md): the forest of the notes [/id]" in said
    assert "your reported baseline 0.5000 differs from our re-measurement 0.7000" in said
    (archived,) = tmp_path.glob("memory.*.bak.db")
    assert archived.read_bytes() == _THE_RUN_BEFORE


@pytest.mark.parametrize("source", [True, False], ids=["a source", "no source"])
def test_a_memory_no_run_can_use_ends_only_the_run_that_would_go_on_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: bool
) -> None:
    """A run on a source puts it aside and starts another."""
    from iterate.core import reconstructor as reconstructor_module

    class _Reconstructor:
        def __init__(self, client: Any) -> None: ...

        def reconstruct(self, **_: Any) -> Candidate:
            return Candidate(description="the notes", changes={"model": "a.B"}, rationale="r")

    monkeypatch.setattr(reconstructor_module, "Reconstructor", _Reconstructor)
    _stub_run_orchestrator(monkeypatch)
    _write_tiny_csv(tmp_path / "d.csv")
    (tmp_path / "notes.md").write_text("we used a forest", encoding="utf-8")
    mine = "my own notes. " * 300
    (tmp_path / "mine.txt").write_text(mine, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    flags = ["--metric", "f1", "--spec", "--memory", "mine.txt"]
    flags += ["--source", "notes.md"] if source else []

    result = runner.invoke(app, ["run", "--data", "d.csv", "--target", "churn", *flags])

    refused = "this run could not keep its tries in mine.txt" in _plain(result.output)
    assert (result.exit_code, refused) == ((0, False) if source else (2, True)), result.output
    kept = {path.name for path in tmp_path.glob("mine*") if mine.encode() in path.read_bytes()}
    assert len(kept) == 1
    assert ("mine.txt" in kept) == (not source)


def test_the_help_says_source_and_baseline_need_spec() -> None:
    text = _plain(runner.invoke(app, ["run", "--help"]).output)
    assert "Your reported baseline score (sanity check). Needs --spec and --source." in text
    assert "Needs --spec: a normal run does not read it." in text


def test_the_help_says_what_a_paper_search_holds_and_how_to_send_none() -> None:
    text = _plain(runner.invoke(app, ["run", "--help"]).output)
    assert (
        "The searches are written from the names of your columns and labels (on photos, of your "
        "classes) and the words of --task; --no-research sends none."
    ) in text


def test_run_rejects_unknown_metric(tmp_path: Path) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)

    result = runner.invoke(
        app,
        ["run", "--data", str(data), "--target", "churn", "--metric", "bleu"],
    )
    assert result.exit_code != 0
    assert "unknown metric" in (result.stderr or result.stdout)


def test_run_rejects_cloud_backend_without_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    # Make sure no env-var key sneaks in
    for env_attr in (
        "openai_api_key",
        "groq_api_key",
        "together_api_key",
        "deepseek_api_key",
        "iterate_backend_api_key",
    ):
        monkeypatch.setattr(cli_module.get_settings(), env_attr, None, raising=False)

    result = runner.invoke(
        app,
        ["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--backend", "groq"],
    )
    assert result.exit_code != 0
    assert "requires --api-key" in (result.stderr or result.stdout)


# ─── End-to-end wiring (with heavy mocking) ──────────────────────────────


class _StubProposer:
    def propose(self, **_: Any) -> Candidate:
        return Candidate(description="x", changes={"model": "stub.M"}, rationale="r")


def _stub_run_orchestrator(
    monkeypatch: pytest.MonkeyPatch, *, best_model: str | None = None
) -> dict[str, Any]:
    """Patch the heavyweight bits so `iterate run` returns instantly. Capture the wiring.

    If ``best_model`` is given, the stubbed run returns a RunResult with a winning
    Experiment using that model — so the model-save path is exercised end to end.
    """
    captured: dict[str, Any] = {}

    # Fake LLM client — never called because we also stub Proposer.
    class _FakeClient:
        @property
        def model(self) -> str:
            return "fake"

        def chat(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError("LLM client should not be invoked in this test")

    def _fake_build_client(name: str, **kw: Any) -> _FakeClient:
        captured["backend"] = name
        captured["client_kwargs"] = kw
        return _FakeClient()

    def _fake_proposer_ctor(client: Any) -> _StubProposer:
        return _StubProposer()

    def _fake_orchestrator_run(self: Any) -> Any:
        captured["data_summary"] = self._data_summary
        captured["baseline_model"] = self._initial_model
        captured["baseline_candidate"] = self._baseline_candidate
        captured["memory_type"] = type(self._memory).__name__
        captured["run_record"] = self._run_record
        from iterate.core.orchestrator import RunResult
        from iterate.schemas.experiment import Candidate, Experiment

        baseline = ExperimentResult(
            experiment_id="b",
            metrics=Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=100),
        )
        best: Experiment | None = None
        if best_model is not None:
            best = Experiment(
                candidate=Candidate(
                    description=f"winner {best_model}", changes={"model": best_model}, rationale="r"
                ),
                target="tabular-model",
                hypothesis="x",
                status="completed",
                result=ExperimentResult(
                    experiment_id="e1",
                    metrics=Metrics(
                        values={"f1": 0.8}, primary="f1", direction="maximize", n_samples=100
                    ),
                ),
            )
        return RunResult(
            baseline=baseline,
            history=[best] if best else [],
            best=best,
            stopped_because="max_iterations",
            run_id="testrun",
        )

    # `run()` imports these lazily (`from … import X`), so patch them at their
    # source modules — patching cli_module wouldn't be seen by the local import.
    import iterate.core.orchestrator as orch_module
    import iterate.core.proposer as proposer_module
    import iterate.llm.factory as factory_module

    monkeypatch.setattr(factory_module, "build_client", _fake_build_client)
    monkeypatch.setattr(proposer_module, "Proposer", _fake_proposer_ctor)
    monkeypatch.setattr(orch_module.Orchestrator, "run", _fake_orchestrator_run)
    return captured


def test_run_uses_default_baseline_when_no_source_and_empty_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    memory_db = tmp_path / "memory.db"

    captured = _stub_run_orchestrator(monkeypatch)

    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(memory_db),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert captured["baseline_candidate"] is None
    assert "Classifier" in captured["baseline_model"]
    assert captured["backend"] == "ollama"


def test_run_with_fresh_archives_existing_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    memory_db = tmp_path / "memory.db"
    memory_db.write_text("existing-data")  # pre-existing db

    _stub_run_orchestrator(monkeypatch)

    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(memory_db),
            "--fresh",
        ],
    )
    assert result.exit_code == 0, result.stdout
    # Original db got archived (renamed), so the original path no longer exists
    # until SqliteMemory creates a fresh one.
    # After the run, a new db exists at the path AND a .bak sibling exists.
    siblings = list(tmp_path.iterdir())
    assert any(".bak" in p.name for p in siblings), siblings


def test_run_uses_prior_best_from_memory_as_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When memory has a prior best and we're not --fresh, that becomes the baseline."""
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    memory_db = tmp_path / "memory.db"

    # Pre-seed a real SqliteMemory at that path with a prior best.
    from iterate.core.memory import SqliteMemory
    from iterate.schemas.experiment import Experiment

    seed_mem = SqliteMemory(memory_db)
    rid = seed_mem.start_run(
        "tabular-model",
        ExperimentResult(
            experiment_id="b0",
            metrics=Metrics(values={"f1": 0.6}, primary="f1", direction="maximize", n_samples=100),
        ),
    )
    prior = Experiment(
        candidate=Candidate(
            description="prior winner",
            changes={"model": "xgboost.XGBClassifier"},
            rationale="r",
        ),
        target="tabular-model",
        hypothesis="prior winner",
        status="completed",
        result=ExperimentResult(
            experiment_id="e1",
            metrics=Metrics(values={"f1": 0.79}, primary="f1", direction="maximize", n_samples=100),
        ),
    )
    seed_mem.record(rid, prior)
    seed_mem.finish_run(rid, "max_iterations")
    seed_mem.close()

    captured = _stub_run_orchestrator(monkeypatch)
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(memory_db),
        ],
    )
    assert result.exit_code == 0, result.stdout
    cand = captured["baseline_candidate"]
    assert cand is not None
    assert cand.changes["model"] == "xgboost.XGBClassifier"
    assert "memory" in result.stdout.lower()


def test_a_spec_run_never_starts_from_an_earlier_run_of_the_other_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.memory import RunRecord, SqliteMemory
    from iterate.schemas.experiment import Experiment

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    memory_db = tmp_path / "memory.db"
    seed_mem = SqliteMemory(memory_db)

    def rmse(value: float) -> Metrics:
        return Metrics(values={"rmse": value}, primary="rmse", direction="minimize", n_samples=9)

    rid = seed_mem.start_run("tabular-model", ExperimentResult(experiment_id="b", metrics=rmse(2)))
    seed_mem.describe_run(
        rid,
        RunRecord("d.csv", "f" * 16, ("feat",), "churn", "regression", "rmse", "minimize", 48, 12),
    )
    regressor = Candidate(
        description="forest",
        changes={"model": "sklearn.ensemble.RandomForestRegressor"},
        rationale="r",
    )
    seed_mem.record(
        rid,
        Experiment(
            candidate=regressor,
            target="tabular-model",
            hypothesis="h",
            status="completed",
            result=ExperimentResult(experiment_id="e", metrics=rmse(1)),
        ),
    )
    seed_mem.finish_run(rid, "max_iterations")
    seed_mem.close()
    captured = _stub_run_orchestrator(monkeypatch)
    argv = ["--data", str(data), "--target", "churn", "--metric", "f1", "--spec"]

    result = runner.invoke(app, ["run", *argv, "--memory", str(memory_db)])

    assert result.exit_code == 0, result.stdout
    assert captured["baseline_candidate"] is None
    assert "baseline from memory" not in result.stdout


def test_a_spec_run_hands_the_orchestrator_what_it_ran_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    captured = _stub_run_orchestrator(monkeypatch)
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(tmp_path / "memory.db"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    record = captured["run_record"]
    assert (record.data_file, record.rows, record.holdout_rows) == ("d.csv", 48, 12)


def test_a_code_run_hands_the_loop_what_it_ran_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.adapters.data.tabular import load_csv, train_fingerprint

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    seen: dict[str, Any] = {}
    _stub_run_supervised(monkeypatch, on_loop=lambda kwargs, result: seen.update(kwargs))
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--memory",
            str(tmp_path / "memory.db"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    record = seen["run_record"]
    assert record.data_file == "d.csv"
    assert record.fingerprint == train_fingerprint(load_csv(data, target="churn"))
    assert (record.columns, record.target, record.task) == (("feat",), "churn", "classification")
    assert (record.metric, record.direction) == ("f1 of 1", "maximize")
    assert (record.rows, record.holdout_rows) == (48, 12)


def test_in_memory_memory_used_when_fresh_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI still uses SqliteMemory; --fresh archives the OLD db; new db
    is written. The Memory type observed by the orchestrator is SqliteMemory."""
    # This test verifies the memory_type is SqliteMemory after archive (not
    # the in-memory implementation, just a fresh sqlite file).
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    memory_db = tmp_path / "memory.db"

    captured = _stub_run_orchestrator(monkeypatch)
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(memory_db),
            "--fresh",
        ],
    )
    assert result.exit_code == 0
    assert captured["memory_type"] == "SqliteMemory"


def test_run_saves_best_model_and_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The winning model + a best.json sidecar are written where --output points."""
    import joblib

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    out = tmp_path / "models" / "best_model.joblib"

    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LogisticRegression")
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(tmp_path / "memory.db"),
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert out.exists()
    sidecar = out.with_name("best.json")
    assert sidecar.exists()
    meta = json.loads(sidecar.read_text())
    assert meta["model"] == "sklearn.linear_model.LogisticRegression"
    assert meta["metric"] == "f1 of 1"
    # The saved artifact is a usable fitted pipeline.
    pipeline = joblib.load(out)
    assert hasattr(pipeline, "predict")


# ─── Code-path wiring: --think applies to the coder only ─────────────────


def _stub_run_supervised(
    monkeypatch: pytest.MonkeyPatch,
    *,
    invoke_hook: bool = False,
    stopped_because: str = "max_iterations",
    refusals: tuple[tuple[str, float, str], ...] = (),
    on_target: Any = None,
    winner_prompt: dict[str, Any] | None = None,
    answer: str | None = None,
    answer_usage: tuple[int, int] = (1000, 10),
    on_loop: Any = None,
) -> dict[str, Any]:
    """Stub the code path's heavy bits; capture which client each agent received.

    With ``invoke_hook``, the fake loop calls ``on_experiment`` once with a finished
    cells-experiment and returns an EMPTY history — so any notebook on disk can only
    have come from the incremental hook, never the end-of-run writer. ``refusals`` are
    recorded on the wall the CLI handed the loop, as the Supervisor would. ``on_target``
    is called with the target the loop was handed, as a pass of the loop would use it.
    ``winner_prompt`` makes the loop end with a winner whose prompt.json is the starting
    prompt with these fields beside it, so the run re-scores it. ``answer`` is what the
    model under test answers every record with, billed at ``answer_usage`` tokens in and
    out; with none, a call to it fails the test. ``on_loop`` is called with the loop's
    keyword arguments and its result as the loop returns, before it reads no more typed
    lines. What the local kernel was built with is kept, never started."""
    from iterate.schemas.llm import ChatResponse, ToolCall, Usage

    captured: dict[str, Any] = {"target_calls": 0}

    class _FakeClient:
        def __init__(self, think: bool, answers: bool = False) -> None:
            self.think = think
            self.answers = answers

        @property
        def model(self) -> str:
            return "fake"

        def chat(self, *a: Any, **kw: Any) -> Any:
            if not self.answers or answer is None:
                raise AssertionError("LLM client should not be invoked in this test")
            captured["target_calls"] += 1
            return ChatResponse(
                model="fake",
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": answer})],
                usage=Usage(prompt_tokens=answer_usage[0], completion_tokens=answer_usage[1]),
            )

    def _fake_build_client(name: str, **kw: Any) -> _FakeClient:
        # The first client a run builds is the harness's; the model under test's come after.
        answers = "harness" in captured and not kw.get("think")
        captured.setdefault("harness", {"backend": name, **kw})
        return _FakeClient(think=kw.get("think", False), answers=answers)

    def _fake_run_supervised(
        *,
        target: Any,
        dataset: Any,
        supervisor: Any,
        make_coder: Any,
        terminator: Any,
        memory: Any,
        data_summary: str,
        summarizer: Any = None,
        on_experiment: Any = None,
        controller: Any = None,
        tuning_stop: Any = None,
        # **kwargs so adding a loop parameter does not break every CLI test; the
        # ones these tests assert on are named explicitly above.
        **kwargs: Any,
    ) -> Any:
        from iterate.core.orchestrator import RunResult
        from iterate.schemas.experiment import Candidate, Experiment

        captured["target"] = target
        captured["terminator"] = terminator
        captured["data_summary"] = data_summary
        captured["tuning_stop"] = tuning_stop
        captured["tuning_check"] = kwargs.get("tuning_check")
        captured["tuning_top_up"] = kwargs.get("tuning_top_up")
        coder = make_coder()
        captured["coder"] = coder
        captured["kernel"] = coder._kernel
        captured["dataset"] = dataset
        captured["supervisor_client"] = supervisor._client
        captured["coder_client"] = coder._client
        captured["controller"] = controller
        captured["researcher"] = kwargs.get("researcher")
        captured["wall"] = kwargs.get("wall")
        for what, usd, kind in refusals:
            captured["wall"].record_refusal(what, usd, kind)
        baseline = ExperimentResult(
            experiment_id="b",
            metrics=Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=100),
        )
        if invoke_hook and on_experiment is not None:
            exp = Experiment(
                candidate=Candidate(
                    description="probe attempt",
                    changes={
                        "cells": [
                            {
                                "code": "x=1",
                                "stdout": "ok",
                                "error": None,
                                "source": "agent",
                                "outputs": [],
                                "thinking": None,
                            }
                        ]
                    },
                    rationale="r",
                ),
                target="tabular-model",
                hypothesis="h",
                status="completed",
                iteration=1,
                result=ExperimentResult(
                    experiment_id="e",
                    metrics=Metrics(
                        values={"f1": 0.8}, primary="f1", direction="maximize", n_samples=100
                    ),
                ),
            )
            on_experiment(experiment=exp, baseline=baseline, is_best=True, run_id="t")
        if on_target is not None:
            on_target(target)
        best = None
        if winner_prompt is not None:
            from iterate.core import codegen

            best = Experiment(
                candidate=Candidate(
                    description="the winner", changes={"system": "s"}, rationale="r"
                ),
                target="prompt",
                hypothesis="h",
                status="completed",
                iteration=1,
                result=ExperimentResult(
                    experiment_id="w",
                    metrics=Metrics(
                        values={"f1": 0.9}, primary="f1", direction="maximize", n_samples=2
                    ),
                    artifacts={
                        codegen.PROMPT_JSON: json.dumps(
                            {**target.baseline_prompt.as_dict(), **winner_prompt}
                        )
                    },
                ),
            )
        result = RunResult(
            baseline=baseline,
            history=[],
            best=best,
            stopped_because=stopped_because,
            run_id="t",
        )
        if on_loop is not None:
            on_loop({"controller": controller, "target": target, **kwargs}, result)
        if controller is not None:
            controller.close()
        return result

    # run() imports these lazily — patch at the source modules.
    import iterate.adapters.compute.kernel as kernel_module
    import iterate.core.agent_loop as loop_module
    import iterate.llm.factory as factory_module

    class _KeptKernel(kernel_module.LocalKernel):
        def __init__(self, **kwargs: Any) -> None:
            captured["kernel_kwargs"] = kwargs
            super().__init__(**kwargs)

    monkeypatch.setattr(factory_module, "build_client", _fake_build_client)
    monkeypatch.setattr(loop_module, "run_supervised", _fake_run_supervised)
    monkeypatch.setattr(kernel_module, "LocalKernel", _KeptKernel)
    return captured


def test_think_applies_to_the_coder_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    captured = _stub_run_supervised(monkeypatch)

    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--code",
            "--think",
            "--memory",
            str(tmp_path / "m.db"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    # the supervisor must NEVER think (single-tool-call role); only the coder does. Each
    # role holds its own counted wrapper; the client it calls is the wrapper's inner one.
    assert captured["supervisor_client"].inner.think is False
    assert captured["coder_client"].inner.think is True
    assert captured["supervisor_client"].inner is not captured["coder_client"].inner
    # no terminal attached under the test runner -> no interactive controller
    assert captured["controller"] is None


def test_without_think_both_agents_share_one_no_think_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    captured = _stub_run_supervised(monkeypatch)

    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--code",
            "--memory",
            str(tmp_path / "m.db"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    # same instance, inside each role's own counted wrapper
    assert captured["coder_client"].inner is captured["supervisor_client"].inner
    assert captured["coder_client"].inner.think is False


def test_each_iteration_notebook_is_saved_the_moment_it_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.config import get_settings

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()
    _stub_run_supervised(monkeypatch, invoke_hook=True)
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--data",
                str(data),
                "--target",
                "churn",
                "--metric",
                "f1",
                "--code",
                "--notebooks",
                "all",
                "--memory",
                str(tmp_path / "m.db"),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.stdout
    run_dir = tmp_path / "runs" / "t"
    # the stubbed loop returned an EMPTY history, so these files can only have been
    # written by the per-iteration hook — i.e. while the run was still going.
    assert list((run_dir / "notebooks").glob("iter_01_*.ipynb")), "incremental save missing"
    assert (run_dir / "best.ipynb").exists()  # best.ipynb tracks the best-so-far


def test_the_winner_notebook_gets_the_files_its_first_cell_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run All has failed at cell 1 since v0.2: the session read its three files from
    the kernel's folder, which is deleted when the run ends. They land beside the
    notebook now, as the same bytes the kernel was started with."""
    from iterate.config import get_settings
    from iterate.core import codegen

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()
    captured = _stub_run_supervised(monkeypatch, invoke_hook=True)
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--data",
                str(data),
                "--target",
                "churn",
                "--metric",
                "f1",
                "--code",
                "--memory",
                str(tmp_path / "m.db"),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.stdout
    run_dir = tmp_path / "runs" / "t"
    started = codegen.build_inputs(captured["dataset"])
    started.update(captured["coder"]._extra_inputs or {})
    assert started  # a table run adds none of its own, so this is build_inputs alone
    for name, sent in started.items():
        assert (run_dir / name).read_bytes() == sent, name
    assert "churn" not in (run_dir / codegen.HOLDOUT_CSV).read_text().splitlines()[0]


def test_a_prompt_winner_gets_the_rows_the_loop_scored_and_no_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt run swaps the dataset for a smaller-holdout one before the loop, so
    the delivered files have to come from that one and not from a second read."""
    import pandas as pd

    from iterate.config import get_settings
    from iterate.core import codegen

    data = tmp_path / "d.csv"
    pd.DataFrame(
        {"text": [f"comment {i}" for i in range(60)], "label": [i % 2 for i in range(60)]}
    ).to_csv(data, index=False)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()
    captured = _stub_run_supervised(monkeypatch, invoke_hook=True)
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--data",
                str(data),
                "--target",
                "label",
                "--task",
                "say whether the comment is toxic",
                "--loop-holdout",
                "4",
                "--memory",
                str(tmp_path / "m.db"),
                "--plain",
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.stdout
    run_dir = tmp_path / "runs" / "t"
    started = codegen.build_inputs(captured["dataset"])
    for name in (codegen.TRAIN_CSV, codegen.HOLDOUT_CSV):
        assert (run_dir / name).read_bytes() == started[name], name
    held = pd.read_csv(run_dir / codegen.HOLDOUT_CSV)
    assert "label" not in held.columns
    assert len(held) == 4  # the loop's slice, not the full holdout
    meta = json.loads((run_dir / codegen.META_JSON).read_text())
    assert meta["target_model"]
    assert meta["target_backend"]


def test_a_run_that_is_refused_leaves_no_run_folder_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `.gitignore` marker mkdirs the folder, so it has to sit below the last
    refusal: a serving budget is held against the data, once that is loaded."""
    from iterate.config import get_settings

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    dot = tmp_path / "dot"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(dot / "runs"))
    get_settings.cache_clear()
    run = ["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--plain"]
    try:
        result = runner.invoke(app, [*run, "--serving-budget", "0.01"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code != 0
    assert "--serving-budget" in _plain(result.output)
    assert not dot.exists()


def test_the_e2b_key_is_asked_for_before_the_data_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.config import get_settings

    monkeypatch.delenv("E2B_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "d.csv").write_bytes(b"PK\x03\x04 is no CSV")
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["run", "d.csv", "--compute", "e2b", "--plain"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 2
    assert "--compute e2b needs an E2B API key" in _plain(result.output)


def test_research_is_on_by_default_and_can_be_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-research must genuinely skip the specialist, so an offline or
    hurry-up run never waits on a literature API."""
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)

    captured = _stub_run_supervised(monkeypatch)
    result = CliRunner().invoke(
        app, ["run", "--data", str(data), "--target", "churn", "--metric", "f1"]
    )
    assert result.exit_code == 0, result.stdout
    assert captured["researcher"] is not None

    captured = _stub_run_supervised(monkeypatch)
    result = CliRunner().invoke(
        app,
        ["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--no-research"],
    )
    assert result.exit_code == 0, result.stdout
    assert captured["researcher"] is None


# ─── one input we split, or two the user split ────────────────────────────


def _two_csvs(tmp_path: Path) -> tuple[Path, Path]:
    frame = pd.DataFrame({"f1": range(40), "y": [i % 2 for i in range(40)]})
    train, holdout = tmp_path / "train.csv", tmp_path / "holdout.csv"
    frame.to_csv(train, index=False)
    frame.to_csv(holdout, index=False)
    return train, holdout


def _plain(output: str) -> str:
    """Typer draws the error inside a wrapped box; read it back as one line."""
    stripped = "".join(ch for ch in output if ch not in "│╭╰─╮╯")
    return " ".join(stripped.split())


def test_run_needs_data_or_both_of_train_and_holdout(tmp_path: Path) -> None:
    train, _ = _two_csvs(tmp_path)
    result = runner.invoke(app, ["run", "--target", "y"])
    assert result.exit_code != 0
    assert "both --train and --holdout" in _plain(result.output)
    result = runner.invoke(app, ["run", "--train", str(train), "--target", "y"])
    assert result.exit_code != 0
    assert "both --train and --holdout" in _plain(result.output)


def test_run_refuses_data_together_with_a_users_split(tmp_path: Path) -> None:
    train, holdout = _two_csvs(tmp_path)
    result = runner.invoke(
        app, ["run", "--data", str(train), "--holdout", str(holdout), "--target", "y"]
    )
    assert result.exit_code != 0
    assert "one form, not both" in _plain(result.output)


def test_the_same_file_for_train_and_holdout_is_refused(tmp_path: Path) -> None:
    train, _ = _two_csvs(tmp_path)
    result = runner.invoke(
        app, ["run", "--train", str(train), "--holdout", str(train), "--target", "y"]
    )
    assert result.exit_code != 0
    assert "the same file" in _plain(result.output)


def test_a_users_split_is_refused_on_the_spec_lane(tmp_path: Path) -> None:
    train, holdout = _two_csvs(tmp_path)
    result = runner.invoke(
        app,
        ["run", "--train", str(train), "--holdout", str(holdout), "--target", "y", "--spec"],
    )
    assert result.exit_code != 0
    assert "fast lane" in _plain(result.output)


def test_a_users_split_reaches_the_loop_unsplit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, holdout = _two_csvs(tmp_path)
    frame = pd.DataFrame({"f1": range(100, 112), "y": [i % 2 for i in range(12)]})
    frame.to_csv(holdout, index=False)
    captured = _stub_run_supervised(monkeypatch)

    result = runner.invoke(
        app,
        [
            "run",
            "--train",
            str(train),
            "--holdout",
            str(holdout),
            "--target",
            "y",
            "--metric",
            "f1",
            "--code",
            "--memory",
            str(tmp_path / "m.db"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    dataset = captured["dataset"]
    assert dataset.user_split is True
    assert (dataset.n_train, dataset.n_test) == (40, 12)
    assert sorted(dataset.test_features["f1"]) == list(range(100, 112))
    assert "your split: 40 train rows, 12 holdout rows" in _plain(result.output)


def test_an_explicit_metric_names_the_task_for_the_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "ratings.csv"
    pd.DataFrame({"f1": range(60), "rating": [1 + i % 5 for i in range(60)]}).to_csv(
        data, index=False
    )
    captured = _stub_run_supervised(monkeypatch)
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "rating",
            "--metric",
            "rmse",
            "--code",
            "--memory",
            str(tmp_path / "m.db"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert captured["dataset"].task == "regression"
    assert "read as" not in _plain(result.output)  # nothing guessed, nothing announced


# ─── every local kernel is confined where the machine can (Sprint 4 Day 5) ───


def _local_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, sandbox: bool, extra: list[str]
) -> tuple[Any, str]:
    captured, output = _captured_local_run(tmp_path, monkeypatch, sandbox=sandbox, extra=extra)
    return captured["kernel"], output


def _captured_local_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, sandbox: bool, extra: list[str]
) -> tuple[dict[str, Any], str]:
    from iterate.adapters.compute import confine
    from iterate.config import get_settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(confine, "sandbox_available", lambda: sandbox)
    get_settings.cache_clear()
    captured = _stub_run_supervised(monkeypatch)
    try:
        result = runner.invoke(app, ["run", "--compute", "local", "--no-research", *extra])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    return captured, _plain(result.output)


def test_a_local_run_confines_its_kernel_to_what_the_run_gave_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.adapters.compute.kernel import LocalKernel

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    memory = tmp_path / "elsewhere" / "m.db"
    kernel, output = _local_run(
        tmp_path,
        monkeypatch,
        sandbox=True,
        extra=["--data", "d.csv", "--target", "churn", "--metric", "f1", "--memory", str(memory)],
    )
    assert isinstance(kernel, LocalKernel)
    confinement = kernel._confinement
    assert confinement.weights == tmp_path / "cache" / "iterate" / "weights"
    assert confinement.files == ()
    assert set(confinement.protected) == {
        (tmp_path / ".iterate").resolve(),
        memory.resolve(),
        data.resolve(),
    }
    assert kernel._target_key is None
    assert (
        "cells are confined: they open their own folder, and model weights under "
        "~/cache/iterate/weights, nothing else of yours"
    ) in output


def test_a_local_run_without_a_sandbox_says_its_cells_are_not_confined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_tiny_csv(tmp_path / "d.csv")
    _, output = _local_run(
        tmp_path,
        monkeypatch,
        sandbox=False,
        extra=["--data", "d.csv", "--target", "churn", "--metric", "f1"],
    )
    assert "cells are NOT confined on this machine" in output
    assert "cells are confined" not in output


def test_the_weights_folder_is_shown_from_home(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from iterate.cli import _home_tilde

    monkeypatch.setenv("HOME", "/Users/tony")
    assert _home_tilde(Path("/Users/tony/.cache/iterate/weights")) == "~/.cache/iterate/weights"
    assert _home_tilde(Path("/Users/tonyx/weights")) == "/Users/tonyx/weights"


def test_a_prompt_kernel_gets_the_answer_cache_and_the_key_from_the_project_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = ["text,label"] + [
        f"comment {i},{'toxic' if i % 3 == 0 else 'clean'}" for i in range(30)
    ]
    (tmp_path / "eval.csv").write_text("\n".join(lines), encoding="utf-8")
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk-only-in-the-project\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ITERATE_TARGET_API_KEY", raising=False)
    kernel, output = _local_run(
        tmp_path,
        monkeypatch,
        sandbox=True,
        extra=[
            "--data",
            "eval.csv",
            "--target",
            "label",
            "--metric",
            "f1",
            "--task",
            "say whether the comment is toxic",
            "--target-backend",
            "groq",
            "--target-model",
            "llama-3.3-70b",
            "--memory",
            str(tmp_path / "m.db"),
        ],
    )
    assert kernel._target_key == "gsk-only-in-the-project"
    assert kernel._confinement.files == ((tmp_path / ".iterate" / "prompt-answers.db").resolve(),)
    assert "they open their own folder, the answer cache, and model weights" in output


@pytest.mark.parametrize(
    ("flags", "window", "cap", "reply"),
    [
        ([], None, 43_163, 1_500),
        (["--think"], None, 35_635, 4_096),
        ([], "32768", 90_677, 1_500),
        (
            ["--backend", "openai-compatible", "--base-url", "http://127.0.0.1:9/v1"],
            "32768",
            400_000,
            4_096,
        ),
    ],
    ids=["as installed", "thinking", "a bigger window", "another backend"],
)
def test_on_ollama_the_coders_prompt_leaves_its_reply_room_in_the_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    window: str | None,
    cap: int,
    reply: int,
) -> None:
    _write_tiny_csv(tmp_path / "d.csv")
    monkeypatch.setenv("ITERATE_BACKEND_API_KEY", "k")
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    if window is not None:
        monkeypatch.setenv("OLLAMA_NUM_CTX", window)
    captured, _ = _captured_local_run(
        tmp_path,
        monkeypatch,
        sandbox=False,
        extra=[
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--model", "m"],
            *["--memory", str(tmp_path / "m.db"), *flags],
        ],
    )
    assert captured["coder"]._context_budget_chars == cap
    assert captured["coder"]._max_tokens == reply


def test_a_table_run_and_a_prompt_run_hand_the_coder_no_network_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`keep_model` is the image family's alone: without it the coder never asks the
    kernel for a network, so these two families run exactly as they did. A prompt cell
    is stamped when it begins, so best() can stop before the limit meta.json names."""
    import tempfile

    from iterate.core import codegen
    from iterate.core import coder as coder_module

    real, built = coder_module.CodingAgent, []
    monkeypatch.setattr(
        coder_module, "CodingAgent", lambda *a, **kw: built.append(kw) or real(*a, **kw)
    )
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **kw: pytest.fail("only an image run stages a network")
    )
    _write_tiny_csv(tmp_path / "d.csv")
    lines = ["text,label"] + [
        f"comment {i},{'toxic' if i % 3 == 0 else 'clean'}" for i in range(30)
    ]
    (tmp_path / "eval.csv").write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    table = ["--data", "d.csv", "--target", "churn", "--metric", "f1"]
    prompt = [
        *["--data", "eval.csv", "--target", "label", "--metric", "f1"],
        *["--task", "say whether the comment is toxic"],
        *["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
    ]
    for argv in (table, prompt):
        built.clear()
        extra = [*argv, "--memory", str(tmp_path / "m.db")]
        captured, _ = _captured_local_run(tmp_path, monkeypatch, sandbox=False, extra=extra)
        (kw,) = built
        assert "keep_model" not in kw
        assert captured["coder"]._keep_model is None
    assert built[0]["family"] == "prompt"
    assert built[0]["cell_prefix"] is codegen.prompt_cell_prefix
    assert built[0]["cell_timeout"] == codegen.PROMPT_CELL_SECONDS
    assert built[0]["deadline_seconds"] == codegen.PROMPT_SESSION_SECONDS
    meta = json.loads(built[0]["extra_inputs"][codegen.META_JSON])
    assert meta["cell_timeout"] == codegen.PROMPT_CELL_SECONDS
    assert meta["session_seconds"] == codegen.PROMPT_SESSION_SECONDS


# ─── two sets of model settings: the harness and the model under test (v0.7 Day 5) ───

_PROVIDER_KEYS = (
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "DEEPSEEK_API_KEY",
    "ITERATE_BACKEND_API_KEY",
    "ITERATE_TARGET_API_KEY",
)


def _prompt_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    *,
    env: dict[str, str] | None = None,
    saved: dict[str, Any] | None = None,
    task: str | None = "say whether the comment is toxic",
    probe_client: Any = None,
    rows: int = 30,
    label: Any = None,
    data: list[str] | None = None,
    plain: bool = True,
    **stub: Any,
) -> tuple[Any, dict[str, Any]]:
    """A prompt run with no provider key in the environment but the ones given, in a
    folder of its own, on an eval set of ``rows`` comments, each labelled toxic or clean
    or ``label(i)``, or on the files ``data`` names. Returns the CLI result and what
    the prompt target was built with; the run is stubbed, so nothing is called.
    ``task`` None makes it a table run; ``stub`` goes to the stubbed loop. The probe is
    the fixture's stub unless ``probe_client`` is given: the real probe then asks it, as
    does every other host call to the model under test."""
    from iterate import userconfig
    from iterate.config import get_settings
    from iterate.llm import factory

    labelled = label or (lambda i: "toxic" if i % 3 == 0 else "clean")
    lines = ["text,label"] + [f"comment {i},{labelled(i)}" for i in range(rows)]
    (tmp_path / "eval.csv").write_text("\n".join(lines), encoding="utf-8")
    # Each call starts from a folder no run has touched, with a memory from a run before
    # and --fresh: a refusal below the archive would move it.
    import shutil

    shutil.rmtree(tmp_path / ".iterate", ignore_errors=True)
    for left in tmp_path.glob("m*"):
        left.unlink()
    (tmp_path / "m.db").write_bytes(_THE_RUN_BEFORE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    for name in _PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    if saved is not None:
        userconfig.save_user_config(
            saved.get("harness", {"backend": "ollama"}),
            allowed=saved.get("allowed"),
            providers=saved.get("providers", {}),
        )
    built: dict[str, Any] = {}
    real = cli_module._build_prompt_target

    def spy(dataset: Any, **kwargs: Any) -> Any:
        built.update(kwargs)
        return real(dataset, **kwargs)

    monkeypatch.setattr(cli_module, "_build_prompt_target", spy)
    probed: list[Any] = []
    if probe_client is None:
        stubbed = cli_module._probe_target

        def stubbed_probe(asking: Any, sample: Any, **kwargs: Any) -> Any:
            probed.append((asking, sample))
            return stubbed(asking, sample, **kwargs)

        monkeypatch.setattr(cli_module, "_probe_target", stubbed_probe)
    else:
        monkeypatch.setattr(cli_module, "_probe_target", _REAL_PROBE)
        monkeypatch.setattr(factory, "build_target_client", lambda *a, **kw: probe_client)
    captured = _stub_run_supervised(monkeypatch, **stub)
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "run",
                *(data or ["--data", "eval.csv"]),
                *["--target", "label", "--metric", "f1"],
                *(["--task", task] if task is not None else []),
                *["--no-research", "--fresh", "--memory", str(tmp_path / "m.db")],
                *(["--plain"] if plain else []),
                *extra,
            ],
        )
    finally:
        get_settings.cache_clear()
    built["kernel"] = captured.get("kernel")
    built["harness"] = captured.get("harness")
    built["loop"] = captured
    built["probed"] = probed
    return result, built


_THE_RUN_BEFORE = b"the run before"


def _refused(result: Any, tmp_path: Path) -> str:
    """The refusal's text, from a run that wrote nothing and moved nothing."""
    assert result.exit_code != 0, result.output
    assert not (tmp_path / ".iterate").exists()
    assert sorted(p.name for p in tmp_path.glob("m*")) == ["m.db"]
    assert (tmp_path / "m.db").read_bytes() == _THE_RUN_BEFORE
    return " ".join(_plain(result.output).split())


def _refused_after_probe(result: Any, tmp_path: Path) -> str:
    """The refusal's text, from a run refused once its probe was made: no run folder, the
    memory where it was, and the run's spend closed, holding what the probe cost."""
    import sqlite3

    assert result.exit_code != 0, result.output
    assert not (tmp_path / ".iterate" / "runs").exists()
    assert sorted(p.name for p in tmp_path.glob("m*")) == ["m.db"]
    assert (tmp_path / "m.db").read_bytes() == _THE_RUN_BEFORE
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        closed = conn.execute("SELECT closed_at FROM tuning_runs").fetchall()
    finally:
        conn.close()
    assert len(closed) == 1
    assert closed[0][0] is not None
    return " ".join(_plain(result.output).split())


def test_the_model_under_test_never_takes_the_harness_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--backend", "ollama", "--base-url", "http://gpu-box:11434"],
            *["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
        ],
        env={"GROQ_API_KEY": "gsk-env"},
    )
    assert result.exit_code == 0, result.output
    assert built["base_url"] == "https://api.groq.com/openai/v1"
    assert (built["api_key"], built["kernel"]._target_key) == ("gsk-env", "gsk-env")
    assert (
        "model under test: groq llama-3.3-70b at https://api.groq.com/openai/v1, "
        "key from GROQ_API_KEY" in " ".join(_plain(result.output).split())
    )


def test_the_prompt_runs_on_ollama_whatever_runs_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Named with --target-backend or not at all: a harness on a server of yours keeps
    its address and key, and the model under test is Ollama's."""
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--backend", "openai-compatible", "--base-url", "http://gpu-box:8000/v1"],
            *["--api-key", "box-key", "--model", "my-llama", "--target-model", "gemma4:12b"],
        ],
    )
    assert result.exit_code == 0, result.output
    assert (built["backend"], built["model"]) == ("ollama", "gemma4:12b")
    assert built["kernel"]._target_key is None
    harness = built["harness"]
    assert (harness["backend"], harness["model"]) == ("openai-compatible", "my-llama")
    assert (harness["base_url"], harness["api_key"]) == ("http://gpu-box:8000/v1", "box-key")
    assert "model under test: ollama gemma4:12b" in " ".join(_plain(result.output).split())


def test_a_harness_not_on_ollama_names_the_ollama_model_the_prompt_is_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path, monkeypatch, ["--backend", "openai", "--api-key", "k", "--model", "gpt-4o-mini"]
    )
    text = _refused(result, tmp_path)
    assert (
        "the model under test runs on Ollama unless --target-backend names another provider, "
        "and the harness's model on openai means nothing to Ollama"
    ) in text


def test_the_model_under_test_has_an_address_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "vllm", "--target-model", "my-llama"],
            *["--target-base-url", "http://gpu-box:8000/v1"],
        ],
    )
    assert result.exit_code == 0, result.output
    # The host is told there is no key, so it never looks for one in the environment.
    assert (built["base_url"], built["api_key"]) == ("http://gpu-box:8000/v1", "not-needed")
    assert built["kernel"]._target_key is None
    assert "at http://gpu-box:8000/v1, no key sent" in " ".join(_plain(result.output).split())


def test_an_ollama_model_under_test_is_handed_its_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settled on the host and written into meta.json, so the cell calls the host the
    baseline called whatever its own environment says."""
    result, built = _prompt_run(
        tmp_path, monkeypatch, ["--model", "gemma4:12b"], env={"OLLAMA_HOST": "http://box:11434"}
    )
    assert result.exit_code == 0, result.output
    assert (built["backend"], built["base_url"]) == ("ollama", "http://box:11434")


def test_a_key_saved_for_a_provider_reaches_the_model_under_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-4o-mini"],
        saved={
            "allowed": ["openai"],
            "providers": {"openai": SavedProvider("openai", api_key="sk-saved-for-prompts")},
        },
    )
    assert result.exit_code == 0, result.output
    assert built["kernel"]._target_key == "sk-saved-for-prompts"
    text = " ".join(_plain(result.output).split())
    assert "key from the saved config; prompt providers allowed: openai" in text
    # The request's settings on a line of their own, under where the model is called.
    assert "gpt-4o-mini: thinking left to the model, up to 64 tokens, temperature 0" in text
    assert "sk-saved-for-prompts" not in text


def test_a_provider_outside_the_list_is_refused_before_its_key_is_looked_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm import factory
    from iterate.userconfig import SavedProvider

    looked_up: list[str] = []
    real = factory.own_key_for
    monkeypatch.setattr(
        factory,
        "own_key_for",
        lambda name, *a, **kw: looked_up.append(name) or real(name, *a, **kw),
    )
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
        env={"GROQ_API_KEY": "gsk-env"},
        saved={
            "allowed": ["openai"],
            "providers": {"openai": SavedProvider("openai", api_key="sk-saved")},
        },
    )
    text = _refused(result, tmp_path)
    assert "served by groq, which is not among the prompt providers you allow (openai)" in text
    assert "Pass --providers groq for this run" in text
    assert "groq" not in looked_up


def test_a_runs_own_list_replaces_the_saved_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    saved = {
        "allowed": ["openai"],
        "providers": {"openai": SavedProvider("openai", api_key="sk-saved")},
    }
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "llama-3.3-70b", "--providers", "groq"],
        env={"GROQ_API_KEY": "gsk-env"},
        saved=saved,
    )
    assert result.exit_code == 0, result.output
    assert built["api_key"] == "gsk-env"

    # It replaces the list, it does not add to it: what was saved is now outside.
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-4o-mini", "--providers", "groq"],
        env={"GROQ_API_KEY": "gsk-env"},
        saved=saved,
    )
    text = _refused(result, tmp_path)
    assert "served by openai, which is not among the prompt providers you allow (groq)" in text


def test_every_allowed_provider_needs_its_key_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
            *["--providers", "groq,openai,vllm"],
        ],
        env={"GROQ_API_KEY": "gsk-env", "ITERATE_BACKEND_API_KEY": "the-harness-key"},
    )
    assert _refused(result, tmp_path).endswith(
        "these allowed prompt providers are not ready: openai (no key, set OPENAI_API_KEY), "
        "vllm (no base URL saved). Save them with `iterate setup`, or pass --providers groq "
        "to allow only the model under test"
    )


def test_the_model_under_test_with_no_key_is_refused_and_never_takes_the_harness_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
        env={"ITERATE_BACKEND_API_KEY": "the-harness-key", "OPENAI_API_KEY": "sk-other"},
    )
    assert "groq has no key" in _refused(result, tmp_path)


def test_the_exported_target_key_is_the_model_under_tests_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
            *["--providers", "groq,openai"],
        ],
        env={"ITERATE_TARGET_API_KEY": "gsk-for-this-run"},
    )
    text = _refused(result, tmp_path)
    assert "are not ready: openai (no key, set OPENAI_API_KEY)." in text
    assert "groq (" not in text


def test_a_key_the_provider_refuses_stops_the_run_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from openai import AuthenticationError

    def refuses(provider: Any, timeout: float, model: str | None) -> None:
        request = httpx.Request("GET", "https://api.groq.com/openai/v1/models")
        raise AuthenticationError(
            "bad key", response=httpx.Response(401, request=request), body=None
        )

    monkeypatch.setattr("iterate.llm.factory._list_models", refuses)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
        env={"GROQ_API_KEY": "gsk-wrong"},
    )
    text = _refused(result, tmp_path)
    assert "api.groq.com refused the groq key from GROQ_API_KEY" in text
    assert "gsk-wrong" not in text


def test_a_prompt_run_on_e2b_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path, monkeypatch, ["--compute", "e2b"], env={"E2B_API_KEY": "e2b-key"}
    )
    text = _refused(result, tmp_path)
    assert "a prompt run cannot use --compute e2b" in text
    assert "Pass --compute local" in text


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (
            ["--target-backend", "grok", "--target-model", "m"],
            "grok: not a provider iterate knows. Choose from ollama, anthropic, deepseek, groq",
        ),
        (["--providers", "openia"], "openia: not a provider iterate knows. Choose from"),
        (
            ["--target-backend", "vllm", "--target-model", "m"],
            "vllm is a server you run, so it has no address of its own",
        ),
        (
            [
                *["--target-backend", "vllm", "--target-model", "m"],
                *["--target-base-url", "http://me:pw@gpu:8000/v1"],
            ],
            "carries a user name, a password or a token",
        ),
        (
            [
                *["--target-backend", "vllm", "--target-model", "m"],
                *["--target-base-url", "https://gpu.test/v1?api_key=pw@in-the-query"],
            ],
            "carries a user name, a password or a token",
        ),
        (
            [
                *["--target-backend", "vllm", "--target-model", "m"],
                *["--target-base-url", "https://gpu.test:abc/v1"],
            ],
            "cannot be read: check its port",
        ),
        (
            [
                *["--target-backend", "vllm", "--target-model", "m"],
                *["--target-base-url", "gpu.test/v1"],
            ],
            "has to start with http:// or https://",
        ),
    ],
)
def test_a_model_under_test_that_cannot_be_called_is_refused_up_front(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], said: str
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, extra)
    text = _refused(result, tmp_path)
    assert said in text
    assert "pw@" not in text


def test_a_companys_address_with_a_port_on_it_is_still_that_company(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Named groq and aimed at OpenAI's host: it is openai, which the list leaves out,
    and the Groq key stays where it is."""
    from iterate.userconfig import SavedProvider

    for address in ("https://api.openai.com:443/v1", "https://API.openai.com./v1"):
        result, _ = _prompt_run(
            tmp_path,
            monkeypatch,
            [
                *["--target-backend", "openai-compatible", "--target-model", "gpt-4o-mini"],
                *["--target-base-url", address],
            ],
            saved={
                "allowed": ["groq"],
                "providers": {"groq": SavedProvider("groq", api_key="gsk-saved-for-groq")},
            },
        )
        text = _refused(result, tmp_path)
        assert "served by openai, which is not among the prompt providers you allow" in text


def test_a_company_reached_in_the_clear_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "openai", "--target-model", "gpt-4o-mini"],
            *["--target-base-url", "http://api.openai.com/v1"],
        ],
        env={"OPENAI_API_KEY": "sk-env"},
    )
    assert "openai takes its key over https only" in _refused(result, tmp_path)


def test_a_server_saved_under_its_own_name_at_a_companys_address_runs_under_either_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    saved = {
        "allowed": ["openai-compatible"],
        "providers": {
            "openai-compatible": SavedProvider(
                "openai-compatible", api_key="sk-saved", base_url="https://api.openai.com/v1"
            )
        },
    }
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai-compatible", "--target-model", "gpt-4o-mini"],
        saved=saved,
    )
    assert result.exit_code == 0, result.output
    assert (built["base_url"], built["api_key"]) == ("https://api.openai.com/v1", "sk-saved")
    assert "model under test: openai gpt-4o-mini" in " ".join(_plain(result.output).split())


def test_a_key_saved_for_a_server_you_run_goes_to_that_server_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    saved = {
        "allowed": ["vllm"],
        "providers": {
            "vllm": SavedProvider("vllm", api_key="key-of-server-a", base_url="http://a.test/v1")
        },
    }
    target = ["--target-backend", "vllm", "--target-model", "m"]
    result, built = _prompt_run(tmp_path, monkeypatch, target, saved=saved)
    assert result.exit_code == 0, result.output
    assert (built["base_url"], built["api_key"]) == ("http://a.test/v1", "key-of-server-a")

    result, built = _prompt_run(
        tmp_path, monkeypatch, [*target, "--target-base-url", "http://b.test/v1"], saved=saved
    )
    assert result.exit_code == 0, result.output
    assert (built["base_url"], built["api_key"]) == ("http://b.test/v1", "not-needed")


def test_with_no_list_saved_the_key_saved_for_the_provider_named_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
        saved={
            "allowed": None,
            "providers": {
                "groq": SavedProvider("groq", api_key="gsk-saved"),
                "openai": SavedProvider("openai", api_key="sk-never-read"),
            },
        },
    )
    assert result.exit_code == 0, result.output
    assert built["api_key"] == "gsk-saved"
    assert "prompt providers allowed" not in _plain(result.output)


def test_with_a_list_saved_the_prompts_default_ollama_has_to_be_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The harness saved on groq keeps its key; the model under test is Ollama unless a
    provider is named, and the list says where records may go."""
    from iterate.userconfig import SavedProvider

    saved = {
        "harness": {"backend": "groq", "api_key": "gsk-saved-harness"},
        "allowed": ["groq"],
        "providers": {"groq": SavedProvider("groq", base_url="https://gateway.test/v1")},
    }
    result, _ = _prompt_run(
        tmp_path, monkeypatch, ["--model", "llama-3.3-70b", "--target-model", "g"], saved=saved
    )
    assert "served by ollama, which is not among the prompt providers you allow (groq)" in (
        _refused(result, tmp_path)
    )

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--model", "llama-3.3-70b", "--target-model", "g", "--providers", "ollama"],
        saved=saved,
    )
    assert result.exit_code == 0, result.output
    assert built["harness"]["api_key"] == "gsk-saved-harness"
    assert built["backend"] == "ollama"


def test_a_harness_aimed_at_a_company_takes_that_companys_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`openai-compatible` names a wire, not a company: aimed at Groq it reads Groq's
    key, and OpenAI's stays home."""
    harness = ["--backend", "openai-compatible", "--model", "llama-3.3-70b"]
    harness += ["--base-url", "https://api.groq.com/openai/v1"]
    result, _ = _prompt_run(tmp_path, monkeypatch, harness, env={"OPENAI_API_KEY": "sk-openai"})
    assert "requires --api-key" in _refused(result, tmp_path)

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*harness, "--target-model", "g"],
        env={"OPENAI_API_KEY": "sk-openai", "GROQ_API_KEY": "gsk-env"},
    )
    assert result.exit_code == 0, result.output
    assert built["harness"]["api_key"] == "gsk-env"


def test_every_allowed_provider_is_settled_with_its_key_in_hand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    settled: list[Any] = []
    real = cli_module._model_under_test
    monkeypatch.setattr(
        cli_module, "_model_under_test", lambda **kw: settled.append(real(**kw)) or settled[-1]
    )
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
        env={"GROQ_API_KEY": "gsk-env", "ITERATE_TARGET_API_KEY": "gsk-this-run"},
        saved={
            "allowed": ["openai", "groq", "ollama"],
            "providers": {"openai": SavedProvider("openai", api_key="sk-saved")},
        },
    )
    assert result.exit_code == 0, result.output
    (found,) = settled
    assert (found.backend, found.model, found.listed) == (
        "groq",
        "llama-3.3-70b",
        ("openai", "groq", "ollama"),
    )
    assert {p.name: p.api_key for p in found.allowed} == {
        "groq": "gsk-this-run",
        "openai": "sk-saved",
        "ollama": None,
    }


def test_the_help_names_every_provider_iterate_knows() -> None:
    from iterate.llm import factory

    text = " ".join(_plain(runner.invoke(app, ["run", "--help"]).output).split())
    for name in factory.known_providers():
        assert name in text


def test_a_model_ollama_does_not_have_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A harness on a cloud with --target-model and no --target-backend asks Ollama:
    one that is not running, or has not pulled the model, stops the run up front."""
    monkeypatch.setattr("iterate.llm.factory._ollama_models", lambda host, timeout: ["g:1b"])
    harness = ["--backend", "openai", "--api-key", "k", "--model", "gpt-4o"]
    result, _ = _prompt_run(tmp_path, monkeypatch, [*harness, "--target-model", "gpt-4o-mini"])
    assert "Ollama at http://localhost:11434 has no model gpt-4o-mini" in _refused(result, tmp_path)

    def down(host: str, timeout: float) -> list[str]:
        raise ConnectionError("refused")

    monkeypatch.setattr("iterate.llm.factory._ollama_models", down)
    result, _ = _prompt_run(tmp_path, monkeypatch, [*harness, "--target-model", "g:1b"])
    assert "no Ollama server answers at http://localhost:11434" in _refused(result, tmp_path)


def test_claude_allowed_beside_the_model_under_test_is_installed_with_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from iterate.adapters.compute import deps
    from iterate.userconfig import SavedProvider

    real = pytest.importorskip("anthropic")
    monkeypatch.setitem(sys.modules, "anthropic", None)
    consents: list[bool] = []

    def installs(*, consent: bool, **kwargs: Any) -> str:
        consents.append(consent)
        if consent:
            sys.modules["anthropic"] = real
            return ""
        return "the anthropic package is not installed: pip install 'iterate-ai[anthropic]' (or pass --install)"

    monkeypatch.setattr(deps, "ensure_anthropic", installs)
    saved = {
        "allowed": ["ollama", "anthropic"],
        "providers": {"anthropic": SavedProvider("anthropic", api_key="sk-ant-saved")},
    }
    pinned = ["--model", "g", "--target-model", "g"]
    result, _ = _prompt_run(tmp_path, monkeypatch, pinned, saved=saved)
    assert "(or pass --install)" in _refused(result, tmp_path)
    result, built = _prompt_run(tmp_path, monkeypatch, [*pinned, "--install"], saved=saved)
    assert consents == [False, True]
    assert result.exit_code == 0, result.output
    assert built["backend"] == "ollama"


def test_a_run_refused_for_a_reason_no_library_mends_installs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from iterate.adapters.compute import deps
    from iterate.userconfig import SavedProvider

    monkeypatch.setitem(sys.modules, "anthropic", None)
    consents: list[bool] = []
    monkeypatch.setattr(deps, "ensure_anthropic", lambda *, consent, **kw: consents.append(consent))
    claude = ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5", "--install"]
    result, _ = _prompt_run(tmp_path, monkeypatch, claude)
    assert "anthropic has no key" in _refused(result, tmp_path)
    saved = {
        "allowed": ["anthropic", "groq"],
        "providers": {"anthropic": SavedProvider("anthropic", api_key="sk-ant-saved")},
    }
    result, _ = _prompt_run(tmp_path, monkeypatch, claude, saved=saved)
    assert "groq (no key, set GROQ_API_KEY)" in _refused(result, tmp_path)
    assert consents == []


def test_an_install_this_python_still_cannot_import_is_not_called_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from iterate.adapters.compute import deps

    monkeypatch.setitem(sys.modules, "anthropic", None)
    monkeypatch.setattr(deps, "ensure_anthropic", lambda **kwargs: "")
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5", "--install"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    text = _refused(result, tmp_path)
    assert "pip reported the install done, but this Python cannot import anthropic" in text
    assert "Anthropic's library is in" not in text


def test_the_harness_key_never_goes_to_the_model_under_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even on the harness's own company at its own address: the model under test is
    named apart, and takes the key of its provider or none."""
    harness = ["--backend", "openai", "--api-key", "sk-the-harness-key", "--model", "gpt-4o-mini"]
    target = ["--target-backend", "openai", "--target-model", "gpt-4o-mini"]
    for address in ("https://gateway.test/v1", "https://api.openai.com/v1/"):
        result, _ = _prompt_run(
            tmp_path, monkeypatch, [*harness, *target, "--target-base-url", address]
        )
        text = _refused(result, tmp_path)
        assert "openai has no key" in text


def test_a_provider_the_run_does_not_call_is_not_mended_by_a_flag_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned = ["--model", "gemma4:12b", "--target-model", "gemma4:12b"]
    result, _ = _prompt_run(tmp_path, monkeypatch, [*pinned, "--providers", "ollama,vllm"])
    text = _refused(result, tmp_path)
    assert "not ready: vllm (no base URL saved)" in text
    assert "--target-base-url" not in text
    assert "pass --providers ollama" in text


def test_named_apart_on_the_harnesss_own_backend_it_still_takes_nothing_of_the_harnesss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key and the address are the harness's and do not carry over: by the flag, or
    saved."""
    from iterate.userconfig import SavedProvider

    named = [
        *["--backend", "groq", "--model", "llama-3.3-70b"],
        *["--target-backend", "groq", "--target-model", "llama-3.3-70b"],
    ]
    result, _ = _prompt_run(tmp_path, monkeypatch, [*named, "--api-key", "gsk-the-harness-key"])
    assert "groq has no key" in _refused(result, tmp_path)

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--model", "llama-3.3-70b", "--target-backend", "groq", "--target-model", "llama-3.3-70b"],
        saved={"harness": {"backend": "groq", "api_key": "gsk-saved-harness-key"}},
    )
    assert "groq has no key" in _refused(result, tmp_path)

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*named, "--api-key", "gsk-the-harness-key"],
        saved={"allowed": None, "providers": {"groq": SavedProvider("groq", api_key="gsk-own")}},
    )
    assert result.exit_code == 0, result.output
    assert (built["model"], built["api_key"]) == ("llama-3.3-70b", "gsk-own")


def test_named_apart_it_does_not_follow_the_harness_to_its_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before v0.7 it did, so the run that relied on it is told what to pass, not moved
    to another server without a word."""
    flags = [
        *["--backend", "ollama", "--base-url", "http://gpu-box:11434", "--model", "gemma4:12b"],
        *["--target-model", "gemma4:12b"],
    ]
    result, _ = _prompt_run(tmp_path, monkeypatch, [*flags, "--target-backend", "ollama"])
    text = _refused(result, tmp_path)
    assert "Pass --target-base-url http://gpu-box:11434, or drop --target-backend" in text

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*flags, "--target-backend", "ollama", "--target-base-url", "http://gpu-box:11434"],
    )
    assert result.exit_code == 0, result.output
    assert built["base_url"] == "http://gpu-box:11434"


def test_a_saved_list_that_cannot_be_read_refuses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read as no list, it would let the run call a provider the user ruled out."""
    from iterate import userconfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    path = userconfig.config_path()
    path.parent.mkdir(parents=True)
    path.write_text("[prompt]\nallowed = 5\n", encoding="utf-8")
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "m"],
        env={"GROQ_API_KEY": "gsk-env"},
    )
    assert "has to be a list of names" in _refused(result, tmp_path)


def test_a_saved_file_that_is_not_toml_refuses_any_run_by_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate import userconfig

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    monkeypatch.chdir(tmp_path)
    path = userconfig.config_path()
    path.parent.mkdir(parents=True)
    path.write_text('backend = "groq\n', encoding="utf-8")
    result = runner.invoke(
        app, ["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--plain"]
    )
    assert result.exit_code == 2
    assert "is not valid TOML" in " ".join(_plain(result.output).split())
    assert not (tmp_path / ".iterate").exists()


def test_a_saved_key_with_no_backend_beside_it_is_the_runs_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--backend", "groq", "--target-model", "g"],
        saved={"harness": {"model": "saved-model", "api_key": "gsk-saved"}},
    )
    assert result.exit_code == 0, result.output
    assert (built["harness"]["model"], built["harness"]["api_key"]) == ("saved-model", "gsk-saved")


def test_a_name_on_the_list_does_not_cover_a_company_it_is_aimed_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list names where records may go. `vllm` on it is the server saved as vllm,
    not OpenAI reached through the name."""
    from iterate.llm import factory
    from iterate.userconfig import SavedProvider

    looked_up: list[str] = []
    real = factory.own_key_for
    monkeypatch.setattr(
        factory,
        "own_key_for",
        lambda name, *a, **kw: looked_up.append(name) or real(name, *a, **kw),
    )
    saved = {
        "allowed": ["vllm"],
        "providers": {
            "vllm": SavedProvider("vllm", api_key="key-of-server-a", base_url="http://a.test/v1")
        },
    }
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "vllm", "--target-model", "gpt-4o-mini"],
            *["--target-base-url", "https://api.openai.com/v1"],
        ],
        env={"OPENAI_API_KEY": "sk-env"},
        saved=saved,
    )
    text = _refused(result, tmp_path)
    assert "served by openai, which is not among the prompt providers you allow (vllm)" in text
    assert "Pass --providers openai for this run" in text
    assert "openai" not in looked_up


def test_aimed_at_a_company_by_a_flag_the_saved_key_of_your_server_is_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    saved = {
        "allowed": None,
        "providers": {
            "vllm": SavedProvider("vllm", api_key="key-of-server-a", base_url="http://a.test/v1")
        },
    }
    flags = ["--target-backend", "vllm", "--target-model", "gpt-4o-mini"]
    flags += ["--target-base-url", "https://api.openai.com/v1"]
    result, _ = _prompt_run(tmp_path, monkeypatch, flags, saved=saved)
    assert "openai has no key" in _refused(result, tmp_path)

    result, built = _prompt_run(
        tmp_path, monkeypatch, flags, env={"OPENAI_API_KEY": "sk-env"}, saved=saved
    )
    assert result.exit_code == 0, result.output
    assert (built["api_key"], built["kernel"]._target_key) == ("sk-env", "sk-env")


def test_an_ollama_model_under_test_aimed_at_a_company_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "ollama", "--target-model", "m"],
            *["--target-base-url", "https://api.openai.com/v1"],
        ],
        env={"OPENAI_API_KEY": "sk-env"},
    )
    text = _refused(result, tmp_path)
    assert "is openai's address, not an Ollama server. Pass --target-backend openai" in text


def test_claude_is_the_model_under_test_with_its_own_key_at_its_own_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("anthropic")
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env", "ITERATE_BACKEND_API_KEY": "harness-key"},
    )
    assert result.exit_code == 0, result.output
    assert built["base_url"] == "https://api.anthropic.com"
    assert (built["api_key"], built["kernel"]._target_key) == ("sk-ant-env", "sk-ant-env")
    assert (
        "model under test: anthropic claude-haiku-4-5 at https://api.anthropic.com, "
        "key from ANTHROPIC_API_KEY" in " ".join(_plain(result.output).split())
    )


@pytest.mark.parametrize("backend", ["anthropic", "mistral"])
def test_a_harness_that_cannot_run_the_loop_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--backend", backend, "--model", "m"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    text = _refused(result, tmp_path)
    said = {
        "anthropic": "anthropic runs as the model under test of a prompt run "
        "(--target-backend anthropic); as the harness that runs the loop it comes in v1.0",
        "mistral": "--backend mistral: not a backend iterate knows. Choose from ollama,",
    }
    assert said[backend] in text


@pytest.mark.parametrize(
    ("model", "line"),
    [
        (
            "claude-opus-5-5",
            "claude-opus-5-5: tool auto (strict), thinks first at effort low, up to 512 "
            "tokens; rules from the Models API",
        ),
        (
            "claude-fable-5-2",
            "claude-fable-5-2: tool auto (strict), thinks first at effort low, up to 512 "
            "tokens; rules from the Models API",
        ),
        (
            "claude-sonnet-5-5",
            "claude-sonnet-5-5: tool auto (strict), thinks only between tool calls, up to 512 "
            "tokens; rules from the Models API",
        ),
        (
            "claude-opus-4-8",
            "claude-opus-4-8: tool forced, thinking off, up to 64 tokens; rules from the "
            "Models API",
        ),
        (
            "claude-haiku-4-5",
            "claude-haiku-4-5: tool forced, thinking left to the model, up to 64 tokens; rules "
            "from the Models API",
        ),
    ],
)
def test_a_claude_model_is_asked_as_its_models_api_record_allows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, line: str
) -> None:
    """No list names it: the models that think first run, and the start line says how."""
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", model],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    assert result.exit_code == 0, result.output
    assert line in _said(result)
    settings = built["settings"]
    assert json.loads(built["loop"]["target"].meta_json())["target_settings"] == (
        settings.as_dict()
    )


def test_a_claude_model_with_no_record_read_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(provider: Any, timeout: float, model: str | None) -> Any:
        raise ConnectionError("down")

    monkeypatch.setattr("iterate.llm.factory._claude_serves", unreachable)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-opus-5-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    text = _refused(result, tmp_path)
    assert (
        "iterate reads how to call claude-opus-5-5 from Anthropic's Models API at "
        "https://api.anthropic.com, and it could not be read there (ConnectionError). Run "
        "again when it answers"
    ) in text
    # It is already Anthropic's own address: no gateway to blame, nowhere else to go.
    assert "gateway" not in text
    assert "call Claude at" not in text
    assert built["probed"] == []


def test_a_gateway_that_keeps_no_record_of_the_model_is_refused_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm.claude_models import Served

    monkeypatch.setattr(
        "iterate.llm.factory._claude_serves", lambda provider, timeout, model: Served([])
    )
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "anthropic", "--target-model", "haiku"],
            *["--target-base-url", "https://llm.gateway.test"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    text = _refused(result, tmp_path)
    assert (
        "Models API at https://llm.gateway.test, and https://llm.gateway.test has no record of "
        "haiku. A gateway in front of Claude has to pass the Models API through; run again "
        "when it answers, or call Claude at https://api.anthropic.com"
    ) in text


def test_a_retired_claude_model_is_refused_and_one_retiring_soon_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime, timedelta

    from iterate.llm.claude_models import Served
    from tests.unit.card_fixtures import with_fields

    def serving(**fields: Any) -> None:
        record = with_fields("claude-opus-5", **fields)
        monkeypatch.setattr(
            "iterate.llm.factory._claude_serves",
            lambda provider, timeout, model: Served([str(model), record["id"]], record),
        )

    flags = ["--target-backend", "anthropic", "--target-model", "claude-opus-5"]
    env = {"ANTHROPIC_API_KEY": "sk-ant-env"}
    serving(lifecycle="retired")
    result, _ = _prompt_run(tmp_path, monkeypatch, flags, env=env)
    assert "Anthropic retired claude-opus-5, as its Models API record says" in _refused(
        result, tmp_path
    )

    soon = (datetime.now(UTC) + timedelta(days=10)).date()
    serving(lifecycle="deprecated", retires_at=f"{soon.isoformat()}T00:00:00Z")
    result, _ = _prompt_run(tmp_path, monkeypatch, flags, env=env)
    assert result.exit_code == 0, result.output
    assert f"Anthropic retires claude-opus-5 on {soon.isoformat()}, in 10 days" in _said(result)


@pytest.mark.parametrize(
    ("model", "effort", "says"),
    [
        (
            "claude-sonnet-4-6",
            "xhigh",
            "--target-effort xhigh: this model takes low, medium, high, max or none",
        ),
        ("claude-haiku-4-5", "low", "--target-effort low: this model takes no effort level"),
        (
            "claude-opus-5-5",
            "none",
            "--target-effort none: this model cannot turn its thinking off; the lowest effort "
            "it takes is low",
        ),
    ],
)
def test_an_effort_a_claude_record_rules_out_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, effort: str, says: str
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", model, "--target-effort", effort],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    assert says in _refused(result, tmp_path)
    assert built["probed"] == []


def test_an_effort_a_claude_record_lists_is_taken_with_room_to_think(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.call_settings import CallSettings

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "anthropic", "--target-model", "claude-haiku-5-5"],
            *["--target-effort", "high"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    assert result.exit_code == 0, result.output
    assert built["settings"] == CallSettings(
        max_tokens=512,
        temperature=None,
        effort="high",
        thinking="adaptive",
        tool="auto",
        strict=True,
    )
    assert (
        "claude-haiku-5-5: tool auto (strict), thinks first at effort high, up to 512 tokens"
    ) in _said(result)


def test_a_claude_model_the_key_is_not_served_is_refused_up_front(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str | None] = []

    def serves(provider: Any, timeout: float, model: str | None) -> list[str]:
        asked.append(model)
        return []

    monkeypatch.setattr("iterate.llm.factory._claude_serves", serves)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5-20990101"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    text = _refused(result, tmp_path)
    assert asked == ["claude-haiku-4-5-20990101"]
    assert "anthropic's model list has no claude-haiku-4-5-20990101 for this key" in text


def test_claude_with_install_consent_gets_its_library_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As an image run gets torch: with --install the library is installed, not asked
    for, and this Python sees it only once its import caches are refreshed."""
    import importlib
    import sys

    from iterate.adapters.compute import deps

    real = pytest.importorskip("anthropic")
    monkeypatch.setitem(sys.modules, "anthropic", None)
    consents: list[bool] = []

    def installs(*, consent: bool, **kwargs: Any) -> str:
        consents.append(consent)
        return ""

    def refreshed() -> None:
        if consents:
            sys.modules["anthropic"] = real

    monkeypatch.setattr(deps, "ensure_anthropic", installs)
    monkeypatch.setattr(importlib, "invalidate_caches", refreshed)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5", "--install"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    assert consents == [True]
    assert result.exit_code == 0, result.output
    assert built["backend"] == "anthropic"
    assert "installs: Anthropic's library is in" in _plain(result.output)


def test_claude_without_its_library_is_refused_with_the_command_that_adds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "anthropic", None)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    text = _refused(result, tmp_path)
    assert (
        "the anthropic package is not installed: pip install 'iterate-ai[anthropic]' "
        "(or pass --install)"
    ) in text


def test_an_ollama_harness_aimed_at_a_company_is_told_both_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no --target-backend the model under test is the Ollama harness's own, at its
    address: an address that is a company's needs the company named, and a model."""
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--backend", "ollama", "--model", "gpt-4o-mini"],
            *["--base-url", "https://api.openai.com/v1"],
        ],
        env={"OPENAI_API_KEY": "sk-env"},
    )
    text = _refused(result, tmp_path)
    assert "Pass --backend openai to run the loop there" in text
    assert "--target-backend openai --target-model gpt-4o-mini" in text


def test_a_saved_backend_that_cannot_run_the_loop_is_named_as_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, [], saved={"harness": {"backend": "grok"}})
    text = _refused(result, tmp_path)
    assert "the saved backend grok (change it with `iterate setup`): not a backend" in text


def test_a_server_saved_at_claudes_address_needs_no_claude_library_for_another_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is called with the OpenAI client its name says, so a groq run it is allowed
    beside goes on as before Day 6."""
    import sys

    from iterate.userconfig import SavedProvider

    monkeypatch.setitem(sys.modules, "anthropic", None)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", "qwen/qwen3.8-27b"],
        env={"GROQ_API_KEY": "gsk-env"},
        saved={
            "allowed": ["groq", "openai-compatible"],
            "providers": {
                "openai-compatible": SavedProvider(
                    "openai-compatible", api_key="k", base_url="https://api.anthropic.com/v1"
                )
            },
        },
    )
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (
            [
                *["--target-backend", "openai-compatible", "--target-model", "m"],
                *["--target-base-url", "https://api.anthropic.com/v1"],
            ],
            "is anthropic's address, and iterate calls anthropic with its own client, not "
            "openai-compatible's. Pass --target-backend anthropic",
        ),
        (
            [
                *["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5"],
                *["--target-base-url", "https://api.groq.com/openai/v1"],
            ],
            "is groq's address, and iterate calls groq with its own client, not "
            "anthropic's. Pass --target-backend groq",
        ),
    ],
)
def test_a_client_aimed_at_a_company_it_cannot_speak_to_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], said: str
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        extra,
        env={"ANTHROPIC_API_KEY": "sk-ant-env", "GROQ_API_KEY": "gsk-env"},
    )
    assert said in _refused(result, tmp_path)


def test_a_key_saved_over_https_is_not_sent_over_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    saved = {
        "allowed": ["vllm"],
        "providers": {
            "vllm": SavedProvider("vllm", api_key="key-a", base_url="https://llm.corp.test/v1")
        },
    }
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "vllm", "--target-model", "m"],
            *["--target-base-url", "http://llm.corp.test/v1"],
        ],
        saved=saved,
    )
    assert result.exit_code == 0, result.output
    assert built["api_key"] == "not-needed"


def test_named_apart_it_is_called_at_the_address_saved_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The harness has an address of its own and so has the provider: nothing was taken
    from the harness, so nothing is refused."""
    from iterate.userconfig import SavedProvider

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--backend", "ollama", "--base-url", "http://gpu-box:11434", "--model", "gemma4:12b"],
            *["--target-backend", "ollama", "--target-model", "gemma4:12b"],
        ],
        saved={
            "allowed": None,
            "providers": {"ollama": SavedProvider("ollama", base_url="http://under-test:11434")},
        },
    )
    assert result.exit_code == 0, result.output
    assert built["base_url"] == "http://under-test:11434"


def test_the_harness_model_on_ollama_is_under_test_where_the_harness_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.userconfig import SavedProvider

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--model", "gemma4:12b"],
        saved={
            "allowed": None,
            "providers": {"ollama": SavedProvider("ollama", base_url="http://saved-box:11434")},
        },
    )
    assert result.exit_code == 0, result.output
    assert built["base_url"] == "http://localhost:11434"


def test_the_provider_of_the_model_under_test_is_read_whatever_its_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", " GROQ", "--target-model", "llama-3.3-70b"],
        env={"GROQ_API_KEY": "gsk-env"},
    )
    assert result.exit_code == 0, result.output
    assert (built["backend"], built["api_key"]) == ("groq", "gsk-env")


def test_a_refusal_names_the_flag_its_value_came_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for flags, said in (
        (["--target-backend", "grok", "--target-model", "m"], "--target-backend grok: not a"),
        (["--providers", "openia"], "--providers openia: not a provider"),
        (
            [
                *["--target-backend", "vllm", "--target-model", "m"],
                *["--target-base-url", "gpu.test/v1"],
            ],
            "--target-base-url gpu.test/v1 has to start with http:// or https://",
        ),
        (
            ["--backend", "ollama", "--model", "m", "--base-url", "http://me:pw@gpu.test:11434"],
            "--base-url http://gpu.test:11434 carries a user name, a password or a token",
        ),
    ):
        result, _ = _prompt_run(tmp_path, monkeypatch, flags)
        text = _refused(result, tmp_path)
        assert said in text
        assert "pw@" not in text


def test_a_harness_the_environment_aims_at_a_company_takes_that_companys_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ITERATE_BACKEND_URL` is the address the client calls when no flag gives one, so
    it is the address the key is picked by."""
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--backend", "openai-compatible", "--model", "gpt-4o-mini", "--target-model", "g"],
        env={"ITERATE_BACKEND_URL": "https://api.openai.com/v1", "OPENAI_API_KEY": "sk-env"},
    )
    assert result.exit_code == 0, result.output
    assert built["harness"]["api_key"] == "sk-env"


def test_a_harness_with_no_key_is_told_which_variables_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases: tuple[tuple[list[str], dict[str, Any] | None, str], ...] = (
        (["--backend", "groq"], None, "GROQ_API_KEY or ITERATE_BACKEND_API_KEY in the environment"),
        (
            ["--backend", "openai-compatible", "--base-url", "http://gpu.test/v1"],
            None,
            "requires --api-key, or ITERATE_BACKEND_API_KEY in the environment "
            "(OPENAI_API_KEY is not read for a server you run)",
        ),
        (
            ["--backend", "openai"],
            {"harness": {"backend": "groq", "api_key": "gsk-saved"}},
            "The key saved is for groq, so it is not sent here",
        ),
        (
            ["--backend", "vllm", "--base-url", "http://b.test/v1"],
            {"harness": {"backend": "vllm", "api_key": "k", "base_url": "http://a.test/v1"}},
            "The key saved is for vllm at http://a.test/v1, so it is not sent here",
        ),
    )
    for flags, saved, said in cases:
        result, _ = _prompt_run(tmp_path, monkeypatch, [*flags, "--model", "m"], saved=saved)
        assert said in _refused(result, tmp_path)


def test_the_flags_of_a_prompt_run_are_refused_on_a_run_that_is_not_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    monkeypatch.chdir(tmp_path)
    _stub_run_supervised(monkeypatch)
    for flag in (["--providers", "openai"], ["--target-base-url", "http://gpu:8000/v1"]):
        result = runner.invoke(
            app, ["run", "--data", str(data), "--target", "churn", "--metric", "f1", *flag]
        )
        assert result.exit_code != 0
        assert "this run has no --task" in " ".join(_plain(result.output).split())


def test_a_key_saved_for_the_harness_is_not_sent_to_another_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The saved key is the saved backend's. `--backend groq` on a file saved for openai
    finds groq's own key, or none."""
    from iterate import userconfig
    from iterate.config import get_settings

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    for name in _PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    userconfig.save_user_config(
        {"backend": "openai", "model": "gpt-4o", "api_key": "sk-saved-for-openai"}
    )
    seen: list[dict[str, Any]] = []
    captured = _stub_run_supervised(monkeypatch)
    import iterate.llm.factory as factory_module

    fake = factory_module.build_client
    monkeypatch.setattr(
        factory_module, "build_client", lambda name, **kw: seen.append(kw) or fake(name, **kw)
    )
    argv = ["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--no-research"]
    argv += ["--plain", "--memory", str(tmp_path / "m.db"), "--backend", "groq"]
    get_settings.cache_clear()
    try:
        refused = runner.invoke(app, argv)
        monkeypatch.setenv("GROQ_API_KEY", "gsk-env")
        get_settings.cache_clear()
        ran = runner.invoke(app, [*argv, "--model", "llama-3.3-70b-versatile"])
    finally:
        get_settings.cache_clear()
    assert refused.exit_code != 0
    assert "requires --api-key" in _plain(refused.output)
    assert ran.exit_code == 0, ran.output
    assert captured["kernel"] is not None
    assert {kw["api_key"] for kw in seen} == {"gsk-env"}
    assert {kw["model"] for kw in seen} == {"llama-3.3-70b-versatile"}


def test_an_e2b_run_with_no_key_keeps_the_memory_it_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal sits above the archive: `--fresh` on a run that cannot start moves
    nothing."""
    from iterate.config import get_settings

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    memory = tmp_path / "m.db"
    memory.write_bytes(b"the run before")
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                *["run", "--data", str(data), "--target", "churn", "--metric", "f1"],
                *["--compute", "e2b", "--fresh", "--plain", "--memory", str(memory)],
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code != 0
    assert "E2B API key" in result.output
    assert memory.read_bytes() == b"the run before"
    assert sorted(p.name for p in tmp_path.glob("m*")) == ["m.db"]


# ─── cells never install; the harness installs for local runs with consent ───


def test_a_local_run_with_install_consent_gives_each_session_an_installer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.adapters.compute import deps

    _write_tiny_csv(tmp_path / "d.csv")
    run = ["--data", "d.csv", "--target", "churn", "--metric", "f1"]
    captured, _ = _captured_local_run(
        tmp_path, monkeypatch, sandbox=False, extra=[*run, "--install"]
    )
    coder = captured["coder"]
    assert coder._install is True
    assert isinstance(coder._installer, deps.Installer)
    assert coder._installer._pending.parent == tmp_path / "cache" / "iterate" / "installs"
    captured, _ = _captured_local_run(tmp_path, monkeypatch, sandbox=False, extra=run)
    assert (captured["coder"]._install, captured["coder"]._installer) == (False, None)


def _saved(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from iterate.adapters.compute import deps

    ran: list[str] = []

    def install_pending(self: Any) -> list[str]:
        ran.append("install_pending")
        return ["installed sktime 1.1.0 saved by an earlier run (pandas 3.0.3 -> 2.3.3)"]

    monkeypatch.setattr(deps.Installer, "pending", lambda self: [{"package": "sktime"}])
    monkeypatch.setattr(deps.Installer, "install_pending", install_pending)
    return ran


def test_saved_installs_run_first_in_a_run_with_install_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_tiny_csv(tmp_path / "d.csv")
    ran = _saved(monkeypatch)
    run = ["--data", "d.csv", "--target", "churn", "--metric", "f1", "--install"]
    _, output = _captured_local_run(tmp_path, monkeypatch, sandbox=True, extra=run)
    assert ran == ["install_pending"]
    line = "installs: installed sktime 1.1.0 saved by an earlier run (pandas 3.0.3 -> 2.3.3)"
    assert output.index(line) < output.index("cells are confined")


def test_saved_installs_wait_for_install_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_tiny_csv(tmp_path / "d.csv")
    ran = _saved(monkeypatch)
    run = ["--data", "d.csv", "--target", "churn", "--metric", "f1"]
    _, output = _captured_local_run(tmp_path, monkeypatch, sandbox=True, extra=run)
    assert ran == []
    assert "installs: sktime saved by an earlier run, waiting for --install" in output


def test_an_e2b_run_leaves_saved_installs_alone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran = _saved(monkeypatch)
    cli_module._install_saved_packages(install=True, compute="e2b")
    assert ran == []
    assert "installs" not in capsys.readouterr().out


# ─── the winner leaves with its serving price (Sprint 5 Day 1) ───────────


def test_a_spec_winner_gets_a_serving_block_in_the_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """best.json carries the winner's serving profile, and the summary prints it."""
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    out = tmp_path / "models" / "best_model.joblib"

    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LogisticRegression")
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(tmp_path / "memory.db"),
            "--output",
            str(out),
            "--requests-per-hour",
            "5000",
        ],
    )
    assert result.exit_code == 0, result.stdout
    serving = json.loads(out.with_name("best.json").read_text())["serving"]
    assert serving["requests_per_hour"] == 5000
    assert serving["chosen"]["host"]["kind"] == "cpu"
    assert serving["usd_per_1k_requests"] > 0
    assert serving["basis"][0].startswith("linear pipeline (LogisticRegression)")
    assert "serving: about $" in _plain(result.output)
    assert "prices: aws shipped" in _plain(result.output)


def test_requests_per_hour_must_be_at_least_one(tmp_path: Path) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)

    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--requests-per-hour",
            "0",
        ],
    )
    assert result.exit_code != 0
    assert "requests-per-hour" in (result.stderr or result.stdout)


# ─── live prices: the flags and the two commands (Sprint 5 Day 2) ─────────


def test_region_needs_a_cloud_and_the_cloud_must_be_one_of_three(tmp_path: Path) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    base = ["run", "--data", str(data), "--target", "churn", "--metric", "f1"]

    result = runner.invoke(app, [*base, "--region", "us-east-1"])
    assert result.exit_code != 0
    assert "--region needs --cloud" in (result.stderr or result.stdout)

    result = runner.invoke(app, [*base, "--cloud", "ibm"])
    assert result.exit_code != 0
    assert "--cloud must be aws | gcp | azure" in (result.stderr or result.stdout)


def test_a_spec_winner_priced_on_one_cloud_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import prices as prices_mod

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    # The background refresh is wired, and a unit test never reaches for the network.
    started: list[str | None] = []
    monkeypatch.setattr(
        prices_mod, "refresh_azure_in_background", lambda region=None: started.append(region)
    )
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    out = tmp_path / "models" / "best_model.joblib"

    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LogisticRegression")
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(tmp_path / "memory.db"),
            "--output",
            str(out),
            "--cloud",
            "azure",
            "--region",
            "eastus",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert started == ["eastus"]
    serving = json.loads(out.with_name("best.json").read_text())["serving"]
    assert serving["chosen"]["host"]["cloud"] == "azure"
    assert [cost["host"]["cloud"] for cost in serving["by_cloud"]] == ["azure"]
    assert "prices: azure shipped" in _plain(result.output)
    assert "no price list cached for azure eastus" in _plain(result.output)


def test_prices_show_lists_every_cloud_and_the_timm_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    result = runner.invoke(app, ["prices", "show"])

    assert result.exit_code == 0, result.output
    assert "aws us-east-1: shipped rows" in result.output
    assert "gcp us-central1: shipped rows" in result.output
    assert "azure eastus: shipped rows" in result.output
    assert "timm:" in result.output


def test_prices_refresh_for_gcp_touches_no_network_and_says_the_shipped_rows_stand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import prices as prices_mod

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    fetched: list[str] = []
    monkeypatch.setattr(prices_mod, "refresh_timm", lambda **kw: fetched.append("timm"))

    result = runner.invoke(app, ["prices", "refresh", "--cloud", "gcp"])

    assert result.exit_code == 0, result.output
    assert "gcp: shipped rows stand" in result.output
    assert fetched == ["timm"]


def test_prices_refresh_refuses_a_region_without_a_cloud() -> None:
    result = runner.invoke(app, ["prices", "refresh", "--region", "eastus"])

    assert result.exit_code != 0
    assert "--region needs --cloud" in (result.stderr or result.stdout)


# ─── the serving budget is a wall (Sprint 5 Day 3) ──────────────────────────


@pytest.mark.parametrize("budget", ["0", "-5"])
def test_serving_budget_must_be_above_zero(tmp_path: Path, budget: str) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--serving-budget",
            budget,
        ],
    )
    assert result.exit_code != 0
    assert f"--serving-budget is dollars a month above zero, got {budget}" in _plain(result.output)


def test_the_size_of_the_starting_prompt_is_read_for_the_estimate(tmp_path: Path) -> None:
    prompt = tmp_path / "p.txt"
    prompt.write_text("x" * 2000)
    assert cli_module._prompt_chars(None, prompt) == 0  # not a prompt run
    assert cli_module._prompt_chars("say whether", None) == len("say whether")
    assert cli_module._prompt_chars("say whether", prompt) == len("say whether") + 2000
    assert cli_module._prompt_chars("say whether", tmp_path / "missing.txt") == len("say whether")


def test_an_earlier_prompts_yaml_is_sized_by_the_version_it_starts_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The file holds every version that run tried, and one of them is asked."""
    import yaml

    versions = [
        {"version": f"v{n}", "score": 0.5, "best": n == 2, "user_template": "{input}"}
        | {"system": "x" * 1000 * n}
        for n in range(5)
    ]
    path = tmp_path / "prompts.yaml"
    path.write_text(yaml.safe_dump({"metric": "f1 of toxic", "versions": versions}))

    assert cli_module._prompt_chars("say whether", path) == len("say whether" + "{input}") + 2000
    assert capsys.readouterr().out == ""


def _baseline_price(family: str, rate: int, **facts_kw: Any) -> tuple[float, str]:
    """What the run's table says the family's baseline costs, a prompt's model at the
    rate the test pages list, so the tests own no dollar figure a price change moves."""
    from iterate.core import serving
    from tests.unit.price_fixtures import live_price_row

    facts = serving.baseline_facts(family, **facts_kw)
    prices = serving.load_prices()
    if family == "prompt":
        row = live_price_row(facts_kw["provider"], facts_kw["model"])
        prices = prices.model_copy(update={"api_models": [row]})
    chosen = serving.profile(facts, rate, prices).chosen
    assert chosen is not None
    return chosen.usd_per_month, chosen.host.label


def test_a_table_run_whose_baseline_is_over_the_budget_is_refused_before_a_folder_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even the default boosting pipeline costs one small box a month; a budget under that
    is refused like a wrong metric, with the price, the budget and the table's floor."""
    from iterate.config import get_settings

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    dot = tmp_path / "dot"
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(dot / "runs"))
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--data",
                str(data),
                "--target",
                "churn",
                "--metric",
                "f1",
                "--serving-budget",
                "5",
                "--plain",
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code != 0
    usd, host = _baseline_price("tabular", 1000, n_features=1)
    assert usd > 5  # the fixture's premise: one small box costs more than the budget
    assert (
        f"the baseline alone (the default boosting pipeline on 1 features) costs about "
        f"${usd:,.2f} a month at 1,000 requests an hour on {host}, above your --serving-budget "
        f"of $5; the cheapest machine that could hold it is {host} at ${usd:,.2f} a month, so "
        "no request rate fits this budget. Raise the budget"
    ) in _plain(result.output)
    assert "lower --requests-per-hour" not in _plain(result.output)
    assert not dot.exists()


def test_a_prompt_run_whose_starting_prompt_is_over_the_budget_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.config import get_settings

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    dot = tmp_path / "dot"
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(dot / "runs"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-for-the-model-under-test")
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--data",
                str(data),
                "--target",
                "churn",
                "--metric",
                "f1",
                "--task",
                "say whether the customer churns",
                "--backend",
                "openai",
                "--model",
                "gpt-4o",
                "--api-key",
                "k",
                "--target-backend",
                "openai",
                "--target-model",
                "gpt-4o-mini",
                "--serving-budget",
                "100",
                "--requests-per-hour",
                "50000",
                "--plain",
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code != 0
    text = _plain(result.output)
    usd, host = _baseline_price(
        "prompt",
        50000,
        provider="openai",
        model="gpt-4o-mini",
        prompt_chars=len("say whether the customer churns"),
    )
    assert (
        f"the baseline alone (the starting prompt on gpt-4o-mini) costs about ${usd:,.2f} a "
        f"month at 50,000 requests an hour on {host}, above your --serving-budget of $100. "
        "Raise the budget, or lower --requests-per-hour"
    ) in text
    assert "cheapest machine" not in text  # an API has no machine floor to quote
    # Priced once the probe measured the call, so the refusal says what the probe cost,
    # and only the answer cache it was counted in is there.
    assert "--requests-per-hour. The probe made 1 call." in " ".join(text.split())
    assert not (dot / "runs").exists()


def test_the_prompt_baseline_is_priced_at_the_size_of_the_starting_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 2,000-character prompt file is not one token: the pre-run price reads it, the
    way the wall reads the winner's own prompt after the run."""
    from iterate.config import get_settings

    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    prompt = tmp_path / "p.txt"
    prompt.write_text("x" * 2000)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "dot" / "runs"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-for-the-model-under-test")
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--data",
                str(data),
                "--target",
                "churn",
                "--metric",
                "f1",
                "--task",
                "say whether the customer churns",
                "--prompt-file",
                str(prompt),
                "--backend",
                "openai",
                "--model",
                "gpt-4o",
                "--api-key",
                "k",
                "--target-backend",
                "openai",
                "--target-model",
                "gpt-4o-mini",
                "--serving-budget",
                "2000",
                "--requests-per-hour",
                "50000",
                "--plain",
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code != 0
    usd, _ = _baseline_price(
        "prompt",
        50000,
        provider="openai",
        model="gpt-4o-mini",
        prompt_chars=len("say whether the customer churns") + 2000,
    )
    assert usd > 2000
    assert f"costs about ${usd:,.2f} a month" in _plain(result.output)


def test_a_winner_within_the_budget_says_so_on_the_serving_line_and_in_the_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    out = tmp_path / "models" / "best_model.joblib"
    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LogisticRegression")
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--spec",
            "--memory",
            str(tmp_path / "memory.db"),
            "--output",
            str(out),
            "--serving-budget",
            "1000",
        ],
    )
    assert result.exit_code == 0, result.stdout
    serving = json.loads(out.with_name("best.json").read_text())["serving"]
    assert serving["budget_usd_per_month"] == 1000.0
    assert serving["within_budget"] is True
    assert "within the $1,000 serving budget, prices:" in _plain(result.output)


def test_the_summary_names_what_the_wall_turned_away_and_how_far_each_got(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iterate.core import serving
    from iterate.core.orchestrator import RunResult

    monkeypatch.setenv("COLUMNS", "200")  # a wide console, so the table row stays on one line

    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=100),
    )
    over = Experiment(
        candidate=Candidate(
            description="a wide forest", changes={"over_budget": 36.79}, rationale="r"
        ),
        target="t",
        hypothesis="h",
        status="completed",
        iteration=1,
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": 0.9}, primary="f1", direction="maximize", n_samples=100),
        ),
    )
    wall = serving.Wall(requests_per_hour=1000, prices=serving.load_prices(), budget=20.0)
    wall.record_refusal("swap the backbone to convnext_tiny", 36.79, "off the line")
    wall.record_refusal("swap the backbone to convnext_tiny", 36.79, "brief refused")
    wall.record_refusal("a wide forest", 36.79, "trained", budget=30.0)
    wall.budget = None  # lifted later: the refusals it made still print
    result = RunResult(baseline=baseline, history=[over], best=None, stopped_because="patience")
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1", wall=wall)
    text = _plain(captured.get())
    assert "no candidate within the serving budget beat the baseline" in text
    # The table cell may wrap, so the marker is checked in order, not as one string.
    assert re.search(r"a wide forest.*over the serving budget: \$37 a month", text)
    assert (
        "over the serving budget this run, taken off the line before a brief: swap the "
        "backbone to convnext_tiny ($37 against $20)"
    ) in text
    assert (
        "over the serving budget this run, briefed anyway and refused: swap the backbone to "
        "convnext_tiny ($37 against $20)"
    ) in text
    assert (
        "over the serving budget this run, trained, over the budget, never the winner: a wide "
        "forest ($37 against $30)"
    ) in text


# ─── the Researcher and the Pricer go back and forth (Sprint 5 Day 4) ──────


def _over_budget_result(stopped_because: str) -> Any:
    from iterate.core.orchestrator import RunResult

    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=100),
    )
    return RunResult(baseline=baseline, history=[], best=None, stopped_because=stopped_because)


def test_a_run_the_wall_stopped_says_what_nothing_fitted_and_how_to_open_it() -> None:
    from iterate.core import serving

    wall = serving.Wall(requests_per_hour=400_000, prices=serving.load_prices(), budget=20.0)
    wall.record_refusal("swap the backbone to convnext_tiny", 36.79, "off the line")
    wall.record_refusal("train at 128 px", 24.53, "off the line")
    with cli_module.console.capture() as captured:
        cli_module._render_summary(_over_budget_result("over_budget"), "f1", wall=wall)
    text = _plain(captured.get())

    assert "stopped: over_budget" in text
    assert (
        "nothing the run could try next fits the serving budget, $20 a month at 400,000 "
        "requests an hour. To open it, raise --serving-budget, lower --requests-per-hour, "
        'or run it on a terminal and type "budget $N" when it asks.'
    ) in text
    assert (
        "no candidate within the serving budget beat the baseline; what the wall held back "
        "was never tried."
    ) in text
    assert (
        "over the serving budget this run, taken off the line before a brief: swap the "
        "backbone to convnext_tiny ($37 against $20), train at 128 px ($25 against $20)"
    ) in text


def test_a_run_refused_only_off_the_line_closes_on_the_budget_not_on_the_baseline() -> None:
    """Nothing trained over the budget, yet the wall shaped the run: the closing line
    says so instead of reading as a plain loss to the baseline."""
    from iterate.core import serving

    wall = serving.Wall(requests_per_hour=1000, prices=serving.load_prices(), budget=20.0)
    wall.record_refusal("swap the backbone to convnext_tiny", 36.79, "off the line")
    with cli_module.console.capture() as captured:
        cli_module._render_summary(_over_budget_result("patience"), "f1", wall=wall)
    text = _plain(captured.get())

    assert "stopped: patience" in text
    assert "what the wall held back was never tried" in text
    assert "no candidate beat the baseline." not in text
    assert "To open it" not in text


def test_a_run_the_wall_never_touched_closes_as_before() -> None:
    from iterate.core import serving

    wall = serving.Wall(requests_per_hour=1000, prices=serving.load_prices(), budget=20.0)
    with cli_module.console.capture() as captured:
        cli_module._render_summary(_over_budget_result("patience"), "f1", wall=wall)
    text = _plain(captured.get())

    assert "no try was finished, so the baseline stays." in text
    assert "serving budget" not in text


def test_the_over_budget_line_reads_the_wall_the_cli_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scripted run the wall emptied ends on the budget and rate it was given, with the
    refusals the loop made on that same wall listed under it."""
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    captured = _stub_run_supervised(
        monkeypatch,
        stopped_because="over_budget",
        refusals=(("swap the backbone to convnext_tiny", 36.79, "off the line"),),
    )

    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            "--target",
            "churn",
            "--metric",
            "f1",
            "--code",
            "--memory",
            str(tmp_path / "m.db"),
            "--serving-budget",
            "20",
        ],
    )
    text = _plain(result.output)

    assert result.exit_code == 0, result.stdout
    assert captured["controller"] is None
    assert "stopped: over_budget" in text
    assert "fits the serving budget, $20 a month at 1,000 requests an hour" in text
    assert "swap the backbone to convnext_tiny ($37 against $20)" in text


def test_an_entry_the_pricer_could_not_size_is_listed_as_not_priced() -> None:
    from iterate.core import serving

    wall = serving.Wall(requests_per_hour=400_000, prices=serving.load_prices(), budget=20.0)
    wall.record_refusal("own model: google/vit-base-patch16-224", None, "off the line")
    with cli_module.console.capture() as captured:
        cli_module._render_summary(_over_budget_result("over_budget"), "f1", wall=wall)
    text = _plain(captured.get())

    assert "own model: google/vit-base-patch16-224 (not priced, under $20)" in text


def _scored(changes: dict[str, Any], f1: float) -> Any:
    return Experiment(
        candidate=Candidate(description="a try", changes=changes, rationale="r"),
        target="t",
        hypothesis="h",
        status="completed",
        iteration=1,
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": f1}, primary="f1", direction="maximize", n_samples=100),
        ),
    )


def test_a_stamped_try_that_lost_to_the_baseline_is_not_said_to_have_beaten_it() -> None:
    from dataclasses import replace

    from iterate.core import serving

    wall = serving.Wall(requests_per_hour=400_000, prices=serving.load_prices(), budget=20.0)
    lost = _scored({"model": "x", "over_budget": 36.79}, 0.6)
    wall.record_refusal("a try", 36.79, "trained")
    result = replace(_over_budget_result("max_iterations"), history=[lost])
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1", wall=wall)
    text = _plain(captured.get())
    assert "the ones that beat it" not in text
    assert "no candidate beat the baseline." in text


def test_a_network_held_back_then_trained_after_a_raise_is_not_called_never_tried() -> None:
    from dataclasses import replace

    from iterate.core import serving

    wall = serving.Wall(requests_per_hour=400_000, prices=serving.load_prices(), budget=20.0)
    wall.record_refusal("swap to convnext_tiny", 36.79, "off the line", network="convnext_tiny")
    wall.budget, wall.moves = 80.0, 1
    ran = _scored({"recipe": {"backbone": "convnext_tiny", "image_size": 64}}, 0.6)
    result = replace(_over_budget_result("max_iterations"), history=[ran])
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1", wall=wall)
    text = _plain(captured.get())
    assert "never tried" not in text
    assert "no candidate beat the baseline." in text


def test_the_summary_shows_the_common_records_comparison_it_banked_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stored, the winner's score is over fewer records and reads as worse than the
    baseline; the line under the table says what the loop weighed."""
    from iterate.core.agent_loop import COMPARED_ON_COMMON
    from iterate.core.orchestrator import RunResult

    monkeypatch.setenv("COLUMNS", "200")
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=20),
    )
    winner = Experiment(
        candidate=Candidate(
            description="shorter prompt",
            changes={COMPARED_ON_COMMON: [0.6875, 0.625]},
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        iteration=1,
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(
                values={"f1": 0.6875}, primary="f1", direction="maximize", n_samples=16
            ),
        ),
    )
    result = RunResult(baseline=baseline, history=[winner], best=winner, stopped_because="patience")
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1")
    text = " ".join(_plain(captured.get()).split())
    assert "1: 0.6875 against 0.6250 on those records" in text
    assert "the loop weighed it against the best so far on the records both got answers for" in text


# ─── the tuning spend, shown and capped (v0.7 Day 7) ──────────────────────

_QWEN = ["--target-backend", "groq", "--target-model", "qwen/qwen3.8-27b"]
_LLAMA = ["--target-backend", "groq", "--target-model", "llama-3.3-70b"]
_GROQ_KEY = {"GROQ_API_KEY": "gsk-test"}


def _said(result: Any) -> str:
    return " ".join(_plain(result.output).split())


def _row(tmp_path: Path, run: str) -> dict[str, Any]:
    import sqlite3

    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    conn.row_factory = sqlite3.Row
    found = conn.execute("SELECT * FROM tuning_runs WHERE run = ?", (run,)).fetchone()
    assert found is not None
    return dict(found)


def _spend(calls: int, *, prompt_tokens: int = 1000, completion_tokens: int = 10) -> Any:
    """A loop that paid for ``calls`` replies, counted the way a pass counts them."""

    def spend(target: Any) -> None:
        from iterate.core.prompt_runtime import AnswerCache
        from iterate.core.spend import SpendLedger
        from iterate.llm import factory

        ledger = SpendLedger.attach(AnswerCache(target._cache_path), target._run)
        assert ledger is not None
        scope = factory.cache_scope(target._target_backend, target._target_base_url)
        for _ in range(calls):
            ledger.record(scope, target._target_model, prompt_tokens, completion_tokens)

    return spend


@pytest.mark.parametrize("budget", ["0", "-1", "nan", "inf"])
def test_a_tuning_budget_that_is_not_dollars_above_zero_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: str
) -> None:
    result, _ = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--tuning-budget", budget], env=_GROQ_KEY
    )
    assert f"--tuning-budget is dollars above zero, got {budget}" in _refused(result, tmp_path)


def test_a_tuning_budget_on_a_run_with_no_task_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, ["--tuning-budget", "5"], task=None)
    assert (
        "--tuning-budget counts calls to the model under test, which only a prompt run (--task) has"
    ) in _refused(result, tmp_path)


def test_a_prompt_run_on_the_spec_lane_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It would spend a paid pass on an empty prompt for every estimator it picked."""
    result, _ = _prompt_run(tmp_path, monkeypatch, [*_QWEN, "--spec"], env=_GROQ_KEY)
    assert (
        "--spec picks a table estimator from a fixed list, and a prompt run writes and "
        "scores prompts. Drop --spec"
    ) in _refused(result, tmp_path)


def test_a_paid_model_with_no_price_is_refused_under_a_tuning_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, [*_LLAMA, "--tuning-budget", "5"], env=_GROQ_KEY)
    assert (
        "no live price for llama-3.3-70b on groq: the test pages do not list llama-3.3-70b on "
        "groq. --tuning-budget cannot count dollars without one. Drop --tuning-budget, or pick "
        "a model its provider's page lists"
    ) in _refused(result, tmp_path)


def test_a_budget_under_the_baseline_and_the_rescore_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "0.00001"],
        env=_GROQ_KEY,
    )
    said = _refused_after_probe(result, tmp_path)
    assert (
        "the baseline pass, the first experiment, room for the calls in flight and the "
        "winner's re-score come to about $"
    ) in said
    # Refused after the probe, so it says what the probe cost.
    assert said.endswith("above your --tuning-budget of $0.00001. Raise it. The probe made 1 call.")
    # The estimate it was refused on was printed first.
    assert "tuning spend estimate, calls to groq qwen/qwen3.8-27b only" in said


@pytest.mark.parametrize("model", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"])
def test_a_model_that_reasons_past_the_answer_cap_is_refused_by_its_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """No list names it: its probe writes all 64 tokens reasoning, and the refusal names
    the flag that gives it room."""
    client = _ProbeClient(value=None, usage=(180, 64), model=model)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "groq", "--target-model", model],
        env=_GROQ_KEY,
        probe_client=client,
    )
    said = _refused_after_probe(result, tmp_path)
    assert (
        f"probe: groq {model} wrote all 64 tokens an answer is allowed on one training record, "
        "so its answers would be cut. Pass a larger --target-max-tokens, such as 512. The probe "
        "made 3 calls"
    ) in said
    assert "--target-effort" not in said


def test_the_estimate_prints_before_a_priced_paid_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, [*_QWEN, "--loop-holdout", "2"], env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert (
        "tuning spend estimate, calls to groq qwen/qwen3.8-27b only (price read live 2026-09-30):"
        in said
    )
    assert "baseline: 2 calls, $" in said
    assert "(0 of 2 already cached)" in said
    assert "the winner's re-score: 4 calls, $" in said
    assert "only --tuning-budget bounds it" in said
    assert "--tuning-budget $" not in said
    # Printed above the archive, before the run folder is made.
    assert said.index("tuning spend estimate") < said.index("scoring candidates on 2 of 6")


def test_the_estimate_says_what_a_budget_holds_for_the_rescore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
    )
    assert result.exit_code == 0, result.output
    assert "--tuning-budget $5: about $" in _said(result)
    assert "of it is held for the winner's re-score" in _said(result)


def test_no_estimate_prints_for_a_model_on_ollama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, ["--target-model", "gemma4:12b"])
    assert result.exit_code == 0, result.output
    assert "tuning spend estimate" not in _said(result)
    assert "nothing to count" not in _said(result)


def test_ollama_under_a_tuning_budget_says_there_is_nothing_to_count_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path, monkeypatch, ["--target-model", "gemma4:12b", "--tuning-budget", "5"]
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert (
        "--tuning-budget: gemma4:12b on ollama has no API fees here, so there is nothing to count"
    ) in said
    assert "tuning spend estimate" not in said
    row = _row(tmp_path, built["run"])
    assert (row["cap_usd"], row["usd_per_1m_in"], row["usd_per_1m_out"]) == (None, None, None)
    assert row["budget_usd"] is None
    # No estimate to size an experiment by: the loop weighs one pass over its slice.
    loop = built["loop"]
    assert loop["tuning_stop"].__self__._pass_calls == loop["dataset"].n_test == 6


def test_a_paid_model_with_no_price_says_so_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, _LLAMA, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert (
        "no live price for llama-3.3-70b on groq (the test pages do not list llama-3.3-70b on "
        "groq): the tuning spend cannot be estimated"
    ) in said
    assert "tuning spend estimate" not in said


def test_one_run_token_reaches_the_target_the_kernel_the_terminator_and_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.prompt_runtime import TUNING_RUN_ENV
    from iterate.core.terminator import TuningBudget

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
    )
    assert result.exit_code == 0, result.output
    loop = built["loop"]
    token = built["run"]
    assert re.fullmatch(r"[0-9a-f]{32}", token)
    assert loop["target"]._run == token
    assert loop["kernel_kwargs"]["env"] == {TUNING_RUN_ENV: token}
    assert loop["tuning_stop"].__self__.run == token
    stops = [t for t in loop["terminator"]._terminators if isinstance(t, TuningBudget)]
    assert len(stops) == 1
    assert stops[0]._stop_reason.ledger.run == token

    row = _row(tmp_path, token)
    assert (row["provider"], row["model"]) == ("groq", "qwen/qwen3.8-27b")
    assert (row["usd_per_1m_in"], row["usd_per_1m_out"], row["prices_read_on"]) == (
        0.8,
        4.0,
        "2026-09-30",
    )
    # The loop's cap is the budget less what is held for the re-score: with no winner
    # there is no re-score to raise it for.
    assert 4.9 < row["cap_usd"] < 5.0
    assert row["reserve_usd"] > 0
    assert row["call_usd"] > 0
    assert row["closed_at"] is not None


def test_the_loops_cap_holds_back_the_rescores_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def cap(target: Any) -> None:
        seen.update(_row(tmp_path, target._run))

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        on_target=cap,
    )
    assert result.exit_code == 0, result.output
    assert 4.9 < seen["cap_usd"] < 5.0
    assert seen["budget_usd"] == pytest.approx(5.0)
    assert seen["closed_at"] is None


def test_a_refusal_inside_the_loop_names_the_budget_the_user_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel reads the run's row: it names the $5 typed, not the loop's share of it,
    and says what of the $5 is held for the winner's re-score."""
    from iterate.core.prompt_runtime import AnswerCache, TuningBudgetSpent
    from iterate.core.spend import SpendLedger

    refused: list[str] = []

    def too_big(target: Any) -> None:
        kernel = SpendLedger.attach(AnswerCache(target._cache_path), target._run)
        assert kernel is not None
        with pytest.raises(TuningBudgetSpent) as raised:
            kernel.admit(10_000_000)
        refused.append(str(raised.value))

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        on_target=too_big,
    )
    assert result.exit_code == 0, result.output
    assert len(refused) == 1
    assert refused[0].startswith("the tuning budget of $5 cannot pay for this pass: 10,000,000 ")
    assert re.search(
        r"; \$4\.\d+ is left, and \$0\.\d+ more is held for the winner's re-score$", refused[0]
    )


def test_the_loop_weighs_a_typical_experiment_not_one_pass_over_the_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What is left pays for dozens of passes over the 2-record slice and not quite a
    typical experiment's ranks and submit: the loop stops. The 24 training rows are the
    sample and its cap, and Groq has API fees, so a typical experiment ranks about 10
    prompts on all 24 and submits 1.6 times."""
    from iterate.core import tuning

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
    )
    assert result.exit_code == 0, result.output
    ledger = built["loop"]["tuning_stop"].__self__
    shape = tuning.API_SHAPE
    typical = round(shape.ranked[1] * 24) + round(shape.submits[1] * 2)
    assert ledger._pass_calls == typical == 243

    each = ledger.average_call_usd()
    ledger.set_cap(ledger.spent() + ledger.reserve() + (typical - 1) * each)

    assert ledger.stop_reason() == "tuning_budget"
    assert f"cannot pay for another experiment of about {typical} calls" in ledger.stopped()[1]


def test_a_capped_run_whose_spend_cannot_be_counted_stops_before_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Below the archive: the db every prompt run opens could not take the run's row."""
    from iterate.core import prompt_runtime, spend

    def cannot(*args: Any, **kwargs: Any) -> Any:
        raise prompt_runtime.TuningBudgetSpent(
            "the tuning budget cannot be counted: the answer cache at x cannot be opened"
        )

    monkeypatch.setattr(spend.SpendLedger, "open", cannot)
    result, built = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--tuning-budget", "5"], env=_GROQ_KEY
    )
    assert result.exit_code == 1
    assert "the tuning budget cannot be counted: the answer cache at x cannot be opened" in _said(
        result
    )
    assert "target" not in built["loop"]


def test_a_table_run_hands_its_kernel_no_run_and_its_loop_no_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.terminator import TuningBudget

    result, built = _prompt_run(tmp_path, monkeypatch, [], task=None)
    assert result.exit_code == 0, result.output
    loop = built["loop"]
    assert loop["kernel_kwargs"]["env"] is None
    assert loop["tuning_stop"] is None
    assert not any(isinstance(t, TuningBudget) for t in loop["terminator"]._terminators)
    assert not (tmp_path / ".iterate" / "prompt-answers.db").exists()


def _prompts_yaml(tmp_path: Path) -> dict[str, Any]:
    import yaml

    return dict(yaml.safe_load((tmp_path / ".iterate" / "runs" / "t" / "prompts.yaml").read_text()))


def test_a_run_the_tuning_budget_stopped_says_so_and_what_it_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        stopped_because="tuning_budget",
        on_target=_spend(3),
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    # 3 replies of 1,000 tokens in at $0.80 a million and 10 out at $4.
    assert "stopped: tuning_budget" in said
    assert (
        "the tuning budget of $5 cannot pay for another experiment ($0.00252 spent); the run "
        "kept its best so far. A new run with a higher --tuning-budget starts again from your "
        "starting prompt"
    ) in said
    assert "is spent" not in said
    assert (
        "tuning spend: $0.00252 of $5 on groq qwen/qwen3.8-27b, 3 calls, 3k tokens in and 30 "
        "out, calls to the model under test only"
    ) in said

    tuning = _prompts_yaml(tmp_path)["tuning"]
    assert tuning == {
        "spent_usd": 0.00252,
        "budget_usd": 5.0,
        "calls": 3,
        "tokens_in": 3000,
        "tokens_out": 30,
        "prices_read_on": "2026-09-30",
        "counts": "calls to the model under test only",
        "by_model": [
            {
                "scope": "groq|api.groq.com/openai/v1",
                "model": "qwen/qwen3.8-27b",
                "calls": 3,
                "tokens_in": 3000,
                "tokens_out": 30,
                "spent_usd": 0.00252,
            }
        ],
    }


def test_a_run_the_providers_spend_limit_stopped_says_what_the_provider_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    why = "the provider says this account's spend limit is reached (HTTP 400: blocked_api_access)"

    def stopped(target: Any) -> None:
        from iterate.core.prompt_runtime import AnswerCache
        from iterate.core.spend import SpendLedger

        _spend(1)(target)
        ledger = SpendLedger.attach(AnswerCache(target._cache_path), target._run)
        assert ledger is not None
        ledger.stop("provider_spend_limit", why)

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        _QWEN,
        env=_GROQ_KEY,
        stopped_because="provider_spend_limit",
        on_target=stopped,
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "stopped: provider_spend_limit" in said
    assert f"the provider stopped the calls: {why}. The run kept its best so far." in said
    assert "tuning spend: $0.00084 on groq qwen/qwen3.8-27b, 1 call, 1k tokens in" in said


def test_a_run_on_ollama_counts_its_calls_and_no_dollars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path, monkeypatch, ["--target-model", "gemma4:12b"], on_target=_spend(2)
    )
    assert result.exit_code == 0, result.output
    assert (
        "tuning spend: no API fees on ollama gemma4:12b, 2 calls, 2k tokens in and 20 out, "
        "calls to the model under test only"
    ) in _said(result)
    tuning = _prompts_yaml(tmp_path)["tuning"]
    assert (tuning["spent_usd"], tuning["budget_usd"], tuning["unpriced"]) == (
        None,
        None,
        "no API fees",
    )
    assert tuning["by_model"][0]["spent_usd"] is None


def test_a_run_on_a_model_with_no_price_counts_its_calls_and_says_why_no_dollars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, _LLAMA, env=_GROQ_KEY, on_target=_spend(1))
    assert result.exit_code == 0, result.output
    assert "tuning spend: no live price on groq llama-3.3-70b, 1 call," in _said(result)
    assert _prompts_yaml(tmp_path)["tuning"]["unpriced"] == (
        "no live price for llama-3.3-70b on groq"
    )


def test_a_run_that_paid_for_no_call_prints_no_spend_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    assert "tuning spend:" not in _said(result)
    tuning = _prompts_yaml(tmp_path)["tuning"]
    assert (tuning["calls"], tuning["spent_usd"], tuning["by_model"]) == (0, 0.0, [])


@pytest.mark.parametrize(
    ("n", "shown"),
    [
        (0, "0"),
        (950, "950"),
        (1_000, "1k"),
        (1_500, "1.5k"),
        (12_345, "12k"),
        (999_950, "1M"),
        (2_612_345, "2.6M"),
        (61_000_000, "61M"),
        (3_000_000_000, "3B"),
    ],
)
def test_a_token_count_reads_at_a_glance(n: int, shown: str) -> None:
    assert cli_module._count(n) == shown


def _estimate_inputs(tmp_path: Path) -> dict[str, Any]:
    from iterate.adapters.data.tabular import load_csv
    from iterate.core import serving
    from iterate.llm import factory
    from tests.unit.price_fixtures import live_price_row

    lines = ["text,label"] + [
        f"comment {i},{'toxic' if i % 3 == 0 else 'clean'}" for i in range(200)
    ]
    (tmp_path / "eval.csv").write_text("\n".join(lines), encoding="utf-8")
    return {
        "dataset": load_csv(tmp_path / "eval.csv", target="label"),
        "under_test": factory.Provider(
            "groq", base_url="https://api.groq.com/openai/v1", api_key="gsk-test"
        ),
        "backend": "groq",
        "model": "qwen/qwen3.8-27b",
        "prices": serving.load_prices().model_copy(
            update={"api_models": [live_price_row("groq", "qwen/qwen3.8-27b")]}
        ),
        "task": "say whether the comment is toxic",
        "loop_holdout": 10,
        "cache_path": tmp_path / "answers.db",
        "max_iterations": 10,
        "patience": 3,
    }


# What the probe measured, as the CLI's own stub has it: 16 tokens out, the guess's input.
_PROBED = {"answer": (16.0, "the probe's reply"), "in_factor": 1.0}


def _asking(inputs: dict[str, Any], **settings: Any) -> Any:
    return cli_module._settle_asking(
        inputs["dataset"],
        under_test=inputs["under_test"],
        backend=inputs["backend"],
        model=inputs["model"],
        task=inputs["task"],
        prompt_file=None,
        metric="f1",
        max_tokens=settings.get("max_tokens"),
        effort=settings.get("effort"),
    )


def _planned(
    inputs: dict[str, Any],
    *,
    budget: float | None,
    probe: Any = None,
    run: str | None = None,
    probe_tokens: tuple[int, int] | None = None,
    opened: list[Any] | None = None,
) -> Any:
    """The tuning plan as a run settles it: priced, its spend opened, the probe's call
    measured, then estimated. Refused as the run refuses, with the spend closed. With
    ``probe_tokens`` the probe's reply is counted in the run's spend first; the ledger
    is kept in ``opened``."""
    import uuid

    from iterate.core import tuning
    from iterate.llm import factory

    dataset = inputs["dataset"]
    asking = _asking(inputs)
    plan = cli_module._tuning_price(
        inputs["under_test"], model=inputs["model"], prices=inputs["prices"], budget=budget
    )
    ledger = cli_module._open_tuning_ledger(
        inputs["cache_path"], run or uuid.uuid4().hex, plan, max_tokens=asking.settings.max_tokens
    )
    if opened is not None:
        opened.append(ledger)
    if probe_tokens is not None:
        scope = factory.cache_scope(inputs["backend"], inputs["under_test"].base_url)
        ledger.record(scope, inputs["model"], *probe_tokens)
    holdout = inputs["loop_holdout"]
    return cli_module._tuning_estimate(
        dataset,
        plan=plan,
        asking=asking,
        sample=cli_module._draw_sample(dataset, metric="f1"),
        probe=probe
        or cli_module._Probe(
            answer=tuning.AnswerSize(*_PROBED["answer"]),
            in_factor=_PROBED["in_factor"],
            cost="The probe made 1 call.",
        ),
        in_loop=min(holdout, dataset.n_test) if holdout else dataset.n_test,
        cache_path=inputs["cache_path"],
        max_iterations=inputs["max_iterations"],
        patience=inputs["patience"],
        ledger=ledger,
    )


def _admit_the_baseline(
    inputs: dict[str, Any], plan: Any, ledger: Any = None, tokens: tuple[int, int] = (10, 1)
) -> list[str]:
    """The baseline pass the run sends, through the ledger the run opens and plans, or
    the one given, answered at ``tokens`` a call: pass admission refusing it raises."""
    import uuid

    from iterate.core import prompt_runtime
    from iterate.core.prompting import baseline_prompt
    from iterate.llm import factory
    from iterate.schemas.llm import ChatResponse, ToolCall, Usage
    from iterate.targets.prompt import label_set

    dataset, est = inputs["dataset"], plan.estimate
    labels = label_set(dataset)
    if ledger is None:
        ledger = cli_module._open_tuning_ledger(
            inputs["cache_path"], uuid.uuid4().hex, plan, max_tokens=64
        )
    cli_module._plan_tuning_ledger(
        ledger, plan, loop_calls=est.baseline_calls, in_factor=1.0, probe_cost="The probe ran."
    )

    class _Answers:
        model = inputs["model"]

        def chat(self, *a: Any, **kw: Any) -> ChatResponse:
            return ChatResponse(
                model=inputs["model"],
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})],
                usage=Usage(prompt_tokens=tokens[0], completion_tokens=tokens[1]),
            )

    return prompt_runtime.ask(
        baseline_prompt(inputs["task"], labels),
        dataset.test_features.head(est.baseline_calls).to_dict(orient="records"),
        client_factory=_Answers,
        columns=list(dataset.features),
        labels=labels,
        cache=prompt_runtime.AnswerCache(inputs["cache_path"]),
        cache_scope=factory.cache_scope(inputs["backend"], inputs["under_test"].base_url),
        model=inputs["model"],
        ledger=ledger,
    )


def _closed(cache_path: Path, run: str) -> bool:
    import sqlite3

    conn = sqlite3.connect(cache_path)
    try:
        row = conn.execute("SELECT closed_at FROM tuning_runs WHERE run = ?", (run,)).fetchone()
    finally:
        conn.close()
    return row is not None and row[0] is not None


def test_a_budget_the_run_starts_on_pays_for_its_baseline_and_one_experiment(
    tmp_path: Path,
) -> None:
    """The refusal before the run asks for the fixed part and the first experiment, at
    its own size with both of its top 2 checked, by pass admission's own test, so a run
    never pays for a baseline it cannot try to beat:
    a hair under is refused above the archive with the run's spend closed, a budget the
    baseline alone fits is refused too, and a hair over starts and its baseline is
    admitted."""
    import dataclasses

    import typer

    from iterate.core.prompt_runtime import PassTooBig

    inputs = _estimate_inputs(tmp_path)
    est = _planned(inputs, budget=None).estimate
    assert est is not None
    assert est.fixed == pytest.approx(
        est.rescore_reserve + est.workers * est.call[1] + est.baseline_uncached * est.call_typ
    )
    assert est.needed == pytest.approx(est.fixed + est.first_experiment_calls * est.call_typ)

    with pytest.raises(typer.BadParameter) as under:
        _planned(inputs, budget=est.needed * (1 - 1e-6), run="hair-under")
    assert str(under.value).endswith(". The probe made 1 call.")
    assert _closed(inputs["cache_path"], "hair-under")
    # The baseline alone fits, and no experiment after it would.
    assert est.baseline_fits(est.fixed * (1 + 1e-9))
    with pytest.raises(typer.BadParameter) as short:
        _planned(inputs, budget=est.fixed * (1 + 1e-9))
    assert "the first experiment" in str(short.value)

    # Admission at the baseline still applies the ledger's own test.
    under_plan = _planned(inputs, budget=None)
    with pytest.raises(PassTooBig):
        _admit_the_baseline(inputs, dataclasses.replace(under_plan, budget=est.fixed * (1 - 1e-6)))

    fits = _planned(inputs, budget=est.needed * (1 + 1e-9))
    assert fits.estimate == est
    assert len(_admit_the_baseline(inputs, fits)) == est.baseline_calls


def test_a_probe_dearer_than_the_typical_call_is_held_by_the_check_before_the_run(
    tmp_path: Path,
) -> None:
    """The probe is the ledger's first reply: its spend, its call and its reply's room are
    what admission weighs the baseline and the next experiment with, so the check before
    the run does too. A hair over what that asks starts a run whose baseline, answered at
    the probe's call, is admitted and can pay for an experiment after it; a hair under is
    refused."""
    import typer

    inputs = _estimate_inputs(tmp_path)
    plain = _planned(inputs, budget=None).estimate
    probed = _planned(inputs, budget=None, probe_tokens=(2_000, 16)).estimate
    assert plain is not None
    assert probed is not None
    assert probed.spent > 0
    assert probed.call_weighed > plain.call_weighed == plain.call_typ
    assert probed.needed > plain.needed

    with pytest.raises(typer.BadParameter):
        _planned(inputs, budget=probed.needed * (1 - 1e-6), probe_tokens=(2_000, 16))
    opened: list[Any] = []
    fits = _planned(
        inputs, budget=probed.needed * (1 + 1e-9), probe_tokens=(2_000, 16), opened=opened
    )
    (ledger,) = opened
    assert len(_admit_the_baseline(inputs, fits, ledger, (2_000, 16))) == probed.baseline_calls
    assert ledger.stop_reason() is None


def test_a_plan_the_db_will_not_take_says_what_the_probe_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refused after the probe, like every refusal after it: the probe was billed."""
    import sqlite3

    import typer

    inputs = _estimate_inputs(tmp_path)
    budget = _planned(inputs, budget=None, probe_tokens=(360, 33)).estimate.needed * 2
    opened: list[Any] = []
    plan = _planned(inputs, budget=budget, probe_tokens=(360, 33), opened=opened)
    (ledger,) = opened
    ledger._cache._conn.execute("PRAGMA busy_timeout = 50")
    writer = sqlite3.connect(inputs["cache_path"])
    writer.execute("BEGIN IMMEDIATE")
    capsys.readouterr()
    try:
        with pytest.raises(typer.Exit):
            cli_module._plan_tuning_ledger(
                ledger,
                plan,
                loop_calls=10,
                in_factor=1.0,
                probe_cost="The probe made 1 call, $0.00042 counted in this run's tuning spend.",
            )
    finally:
        writer.rollback()
        writer.close()

    said = " ".join(capsys.readouterr().out.split())
    assert said.startswith("the tuning budget cannot be counted: the answer cache at ")
    assert said.endswith(". The probe made 1 call, $0.00042 counted in this run's tuning spend.")


def test_the_whole_holdout_in_the_loop_is_offered_only_where_its_baseline_is_admitted(
    tmp_path: Path,
) -> None:
    """The re-score's share is dearer per record than the baseline's, so here the whole
    holdout in the loop needs less up front than a slice, though its experiments submit
    over more records. The advice is priced as a run with no --loop-holdout prices it, so
    a budget it is offered at starts a run whose baseline is admitted."""
    import typer

    from iterate.core import tuning

    inputs = _estimate_inputs(tmp_path)
    whole_inputs = {**inputs, "loop_holdout": 0}
    est = _planned(inputs, budget=None).estimate
    whole = _planned(whole_inputs, budget=None).estimate
    assert est is not None
    assert whole is not None
    assert whole.rescore_reserve == 0
    assert whole.needed < est.needed

    offered = (whole.needed + est.needed) / 2
    with pytest.raises(typer.BadParameter) as helps:
        _planned(inputs, budget=offered)
    assert (
        "Raise it, or leave out --loop-holdout: every candidate is then judged on all 40 "
        f"holdout records, about {tuning.small_money(whole.needed)} for the baseline, the first "
        "experiment and room for the calls in flight, and there is no re-score to hold"
    ) in str(helps.value)

    # A hair under what the whole holdout needs, it is not offered.
    with pytest.raises(typer.BadParameter) as does_not:
        _planned(inputs, budget=whole.needed * (1 - 1e-6))
    assert str(does_not.value).endswith("Raise it. The probe made 1 call.")

    taken = _planned(whole_inputs, budget=offered)
    assert len(_admit_the_baseline(whole_inputs, taken)) == 40


def test_a_budget_under_a_baseline_with_no_rescore_says_the_baseline_alone(
    tmp_path: Path,
) -> None:
    import typer

    inputs = {**_estimate_inputs(tmp_path), "loop_holdout": 0}
    with pytest.raises(typer.BadParameter) as refused:
        _planned(inputs, budget=0.000001)
    assert str(refused.value).startswith(
        "the baseline pass, the first experiment and room for the calls in flight come to about $"
    )
    assert str(refused.value).endswith("Raise it. The probe made 1 call.")


def test_answers_already_cached_are_left_out_of_the_baseline(tmp_path: Path) -> None:
    """Filed at Day 7's request, which the run's default settings are on groq."""
    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.prompting import baseline_prompt
    from iterate.targets.prompt import answer_keys, label_set

    inputs = _estimate_inputs(tmp_path)
    dataset = inputs["dataset"]
    prompt = baseline_prompt(inputs["task"], label_set(dataset))
    columns = list(dataset.features)
    first = [
        prompt.rendered_for(r, columns)
        for r in dataset.test_features.head(4).to_dict(orient="records")
    ]
    cache = AnswerCache(inputs["cache_path"])
    for key in answer_keys(
        prompt,
        first,
        backend="groq",
        model="qwen/qwen3.8-27b",
        base_url="https://api.groq.com/openai/v1",
    ):
        cache.put(key, "toxic")

    est = _planned(inputs, budget=None).estimate
    assert est is not None
    assert (est.baseline_calls, est.baseline_cached) == (10, 4)


def test_answers_cached_at_other_settings_are_asked_again(tmp_path: Path) -> None:
    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.prompting import baseline_prompt
    from iterate.targets.prompt import answer_keys, label_set

    inputs = _estimate_inputs(tmp_path)
    dataset = inputs["dataset"]
    prompt = baseline_prompt(inputs["task"], label_set(dataset))
    first = [
        prompt.rendered_for(r, list(dataset.features))
        for r in dataset.test_features.head(4).to_dict(orient="records")
    ]
    cache = AnswerCache(inputs["cache_path"])
    for key in answer_keys(
        prompt,
        first,
        backend="groq",
        model="qwen/qwen3.8-27b",
        base_url="https://api.groq.com/openai/v1",
        settings=_asking(inputs, max_tokens=128).settings,
        default_cap=64,
    ):
        cache.put(key, "toxic")

    est = _planned(inputs, budget=None).estimate
    assert est is not None
    assert est.baseline_cached == 0


def test_a_premium_tier_is_named_where_a_reply_can_be_billed_above_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli_module._premium_caveat("anthropic", "claude-opus-5") is not None
    assert cli_module._premium_caveat("anthropic", "claude-haiku-5-5") is not None
    # Every Claude from 4.6 on, read off the version: none of these was on a list.
    assert cli_module._premium_caveat("anthropic", "claude-sonnet-4-6") is not None
    assert cli_module._premium_caveat("anthropic", "claude-fable-5-2") is not None
    assert cli_module._premium_caveat("anthropic", "claude-haiku-4-5") is None
    assert cli_module._premium_caveat("anthropic", "claude-haiku-4-5-20251001") is None
    assert cli_module._premium_caveat("groq", "qwen/qwen3.8-27b") is None
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-4o-mini"],
        env={"OPENAI_API_KEY": "sk-test"},
    )
    assert result.exit_code == 0, result.output
    assert (
        "every call asks OpenAI for its standard tier; a reply served at another is counted "
        "at that tier's rate"
    ) in _said(result)
    assert "up to x2 where the OpenAI project's service tier is Fast" not in _said(result)


def test_a_budget_a_hair_under_what_the_run_needs_is_refused_and_one_over_scores_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    real = cli_module._tuning_estimate

    def spy(*args: Any, **kwargs: Any) -> Any:
        plan = real(*args, **kwargs)
        seen["estimate"] = plan.estimate
        return plan

    monkeypatch.setattr(cli_module, "_tuning_estimate", spy)
    flags = [*_QWEN, "--loop-holdout", "2"]
    result, _ = _prompt_run(tmp_path, monkeypatch, flags, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    fixed = seen["estimate"].needed

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*flags, "--tuning-budget", repr(fixed * (1 - 1e-6))],
        env=_GROQ_KEY,
    )
    assert (
        "the baseline pass, the first experiment, room for the calls in flight and the "
        "winner's re-score come to about $"
    ) in _refused_after_probe(result, tmp_path)

    scored: list[Any] = []
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*flags, "--tuning-budget", repr(fixed * (1 + 1e-9))],
        env=_GROQ_KEY,
        answer="toxic",
        answer_usage=(10, 1),
        on_target=lambda target: scored.append(target.baseline()),
    )
    assert result.exit_code == 0, result.output
    assert scored[0].metrics is not None, scored[0].error
    assert built["loop"]["target_calls"] == 2


def _spend_result(stopped_because: str, *, scored: bool) -> Any:
    from iterate.core.orchestrator import RunResult

    metrics = (
        Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=2)
        if scored
        else None
    )
    return RunResult(
        baseline=ExperimentResult(
            experiment_id="b", metrics=metrics, error=None if scored else "not scored: x"
        ),
        history=[],
        best=None,
        stopped_because=stopped_because,
        run_id="t" if scored else None,
    )


def _spend_said(result: Any, stop: tuple[str, str] | None, usd: float = 0.0) -> str:
    plan = cli_module._TuningPlan("groq", "qwen/qwen3.8-27b", budget=0.02, free=False)
    totals = {
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "usd": usd,
        "by_model": [],
    }
    spend = cli_module._TuningSpend(plan=plan, totals=totals, stop=stop, budget=0.02)
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1", tuning=spend)
    return " ".join(_plain(captured.get()).split())


def test_a_baseline_the_tuning_budget_refused_is_said_as_such() -> None:
    """Nothing was scored: no best was kept and no candidate had a baseline to beat."""
    said = _spend_said(
        _spend_result("tuning_budget", scored=False),
        ("tuning_budget", "the tuning budget of $0.02 cannot pay for this pass"),
    )

    assert (
        "the tuning budget of $0.02 cannot pay for the baseline pass ($0.00 spent). Run again "
        "with a higher --tuning-budget."
    ) in said
    assert "kept its best so far" not in said
    assert "no candidate beat the baseline" not in said


def test_a_baseline_the_provider_stopped_keeps_no_best() -> None:
    why = "the provider says this account's spend limit is reached (HTTP 402)"
    said = _spend_said(
        _spend_result("provider_spend_limit", scored=False), ("provider_spend_limit", why)
    )

    assert f"the provider stopped the calls: {why}." in said
    assert "kept its best so far" not in said
    assert "no candidate beat the baseline" not in said


def test_a_loop_the_tuning_budget_stopped_still_kept_its_best() -> None:
    said = _spend_said(_spend_result("tuning_budget", scored=True), None, usd=0.0123)

    assert (
        "the tuning budget of $0.02 cannot pay for another experiment ($0.0123 spent); the run "
        "kept its best so far. A new run with a higher --tuning-budget starts again from your "
        "starting prompt; answers already cached cost it nothing."
    ) in said
    assert "Raise --tuning-budget to go further" not in said
    # Stopped right after the baseline: nothing was tried, so nothing failed to beat it.
    assert "no candidate was tried: the spend stopped the run after the baseline." in said
    assert "no candidate beat the baseline." not in said


def test_a_loop_the_tuning_budget_stopped_says_the_stop_in_its_own_words() -> None:
    """A call refused mid-session is not an experiment the budget could not start."""
    why = "the tuning budget of $0.02 cannot pay for another call: $0.0199 spent so far"
    said = _spend_said(_spend_result("tuning_budget", scored=True), ("tuning_budget", why))

    assert f"{why}; the run kept its best so far." in said
    assert "cannot pay for another experiment" not in said


def test_the_summary_names_the_budget_the_run_ended_with() -> None:
    """A budget raised while the run ran is the one the summary names."""
    plan = cli_module._TuningPlan("groq", "qwen/qwen3.8-27b", budget=0.02, free=False)
    totals = {
        "requests": 3,
        "prompt_tokens": 3000,
        "completion_tokens": 30,
        "usd": 0.031,
        "by_model": [],
    }
    spend = cli_module._TuningSpend(plan=plan, totals=totals, stop=None, budget=0.05)
    with cli_module.console.capture() as captured:
        cli_module._render_summary(_spend_result("patience", scored=True), "f1", tuning=spend)
    said = " ".join(_plain(captured.get()).split())

    assert "tuning spend: $0.031 of $0.05 on groq qwen/qwen3.8-27b" in said
    assert cli_module._tuning_block(spend)["budget_usd"] == 0.05


def test_a_baseline_that_failed_for_another_reason_blames_no_money_and_no_try() -> None:
    said = _spend_said(_spend_result("baseline_failed", scored=False), None)

    assert "cannot pay" not in said
    assert "the baseline has no score, so nothing was tried." in said
    assert "no candidate beat" not in said


def _no_winner_of(
    *scores: float | None,
    direction: Any = "maximize",
    thrown_out: Collection[int] = (),
    by_try: dict[int, dict[str, Any]] | None = None,
    prompts: bool = False,
    stopped: str = "",
    best: int | None = None,
    **changes: Any,
) -> str:
    """The last lines of a run whose tries scored these against a baseline of 0.7000. Where it
    was ``stopped``, the line on a last try that nobody checked."""
    from dataclasses import replace

    from iterate.core import codegen
    from iterate.core.orchestrator import RunResult

    name = "f1" if direction == "maximize" else "mae"
    kept = {codegen.PROMPT_JSON: "{}"} if prompts else {}

    def result(score: float | None) -> ExperimentResult:
        if score is None:
            return ExperimentResult(experiment_id="e", error="not scored: x")
        values = Metrics(values={name: score}, primary=name, direction=direction, n_samples=100)
        return ExperimentResult(experiment_id="e", metrics=values, artifacts=kept)

    tries = [
        Experiment(
            candidate=Candidate(
                description="a try",
                changes={"code": "x = 1"}
                | changes
                | ({"failed_eval": "x"} if number in thrown_out else {})
                | (by_try or {}).get(number, {}),
                rationale="r",
            ),
            target="t",
            hypothesis="h",
            iteration=number,
            result=result(score),
        )
        for number, score in enumerate(scores, 1)
    ]
    run = RunResult(result(0.7), history=tries, best=None, stopped_because="max_iterations")
    if stopped:
        kept = tries[best - 1] if best is not None else None
        return str(cli_module._unchecked(replace(run, best=kept, stopped_because=stopped)))
    return " | ".join(cli_module._no_winner(run))


@pytest.mark.parametrize(
    ("direction", "scores", "said"),
    [
        ("maximize", (0.61, 0.6993, 0.65), "The closest of 3 tries, try 2, got 0.6993 against"),
        ("minimize", (0.81, 0.7206, 0.9), "The closest of 3 tries, try 2, got 0.7206 against"),
        ("maximize", (0.61,), "Try 1 got 0.6100 against"),
    ],
    ids=["higher is better", "lower is better", "one try"],
)
def test_a_run_with_no_winner_says_how_close_the_best_try_came(
    direction: str, scores: tuple[float, ...], said: str
) -> None:
    assert _no_winner_of(*scores, direction=direction) == (
        f"no candidate beat the baseline. | {said} 0.7000."
    )


def test_a_try_as_good_as_the_baseline_is_not_told_with_two_equal_numbers() -> None:
    assert _no_winner_of(0.7, 0.6) == (
        "no candidate beat the baseline. | The closest of 2 tries, try 1, got the same score."
    )
    assert _no_winner_of(0.69998).endswith("| Try 1 got the same score.")


def test_tries_without_a_score_are_told_as_that() -> None:
    assert _no_winner_of(None, None) == (
        "no candidate beat the baseline. | None of the 2 tries has a score."
    )
    assert _no_winner_of(None) == "no candidate beat the baseline. | The only try has no score."


@pytest.mark.parametrize("mark", ["critic_rejected", "failed_eval", "over_budget"])
def test_a_try_kept_from_winning_is_never_called_the_closest(mark: str) -> None:
    assert _no_winner_of(0.65, **{mark: "x"}) == "no candidate beat the baseline."


@pytest.mark.parametrize(
    ("scores", "out", "said"),
    [
        (
            (0.69, 0.48, 0.61),
            {1, 3},
            "The only try that nothing else kept from winning, try 2, got 0.4800 against 0.7000.",
        ),
        (
            (0.69, 0.48, 0.61, None),
            {1},
            "The closest of the 2 tries that nothing else kept from winning, try 3, got 0.6100"
            " against 0.7000.",
        ),
    ],
    ids=["one is left", "two are left"],
)
def test_where_a_closer_try_was_kept_from_winning_the_line_says_which_tries_it_means(
    scores: tuple[float | None, ...], out: set[int], said: str
) -> None:
    assert _no_winner_of(*scores, thrown_out=out) == f"no candidate beat the baseline. | {said}"


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_the_closest_try_is_told_with_the_two_scores_the_loop_held_against_each_other(
    direction: str,
) -> None:
    """Where the provider left records out, both scores are of the records both prompts got."""
    left_out = {"compared_on_common_records": [0.6667, 0.7121]}
    if direction == "minimize":
        left_out = {"compared_on_common_records": [0.7121, 0.6667]}
    alone = _no_winner_of(0.7667, direction=direction, by_try={1: left_out})
    got, against = left_out["compared_on_common_records"]
    assert alone == (
        "no candidate beat the baseline. | "
        f"Try 1 got {got:.4f} against {against:.4f} on the records both got."
    )
    # By how much each try missed, not by its score alone.
    for whole, closest in ((0.692, "try 2, got"), (0.64, "try 1, got")):
        two = [0.7667, whole if direction == "maximize" else 1.4 - whole]
        assert closest in _no_winner_of(*two, direction=direction, by_try={1: left_out})
    low = {"compared_on_common_records": [0.6, 0.61] if direction == "maximize" else [0.8, 0.79]}
    high = 0.65 if direction == "maximize" else 0.75
    assert "try 1, got" in _no_winner_of(0.7, high, direction=direction, by_try={1: low})


def test_the_closest_try_is_told_as_the_harness_own_where_it_answered_for_it() -> None:
    floor = {"cells": [{"code": "x = 1", "source": "agent"}, {"code": "y", "source": "fallback"}]}
    own = "answered by the harness's own fallback, got 0.6900 against 0.7000."
    assert _no_winner_of(0.69, by_try={1: floor}) == (
        f"no candidate beat the baseline. | Try 1, {own}"
    )
    assert _no_winner_of(0.69, 0.61, by_try={1: floor}).endswith(
        f"The closest of 2 tries, try 1, {own}"
    )
    # A prompt run's is the baseline's own answers.
    assert _no_winner_of(0.7, 0.61, by_try={1: floor}, prompts=True).endswith(
        "The only try that nothing else kept from winning, try 2, got 0.6100 against 0.7000."
    )


@pytest.mark.parametrize("stopped", ["interrupted", "stopped-by-user"])
def test_a_try_a_stop_left_unchecked_is_told_as_that_and_not_as_beaten(stopped: str) -> None:
    """A typed stop can come between its score and its verdict."""
    said = "the run was stopped before try {} was checked, so it was not kept. It got {} against {}."
    assert _no_winner_of(0.65, 0.75, stopped=stopped) == said.format(
        2, "0.7500", "the baseline's 0.7000"
    )
    assert _no_winner_of(0.65, direction="minimize", stopped=stopped) == said.format(
        1, "0.6500", "the baseline's 0.7000"
    )
    assert _no_winner_of(0.72, 0.75, best=1, stopped=stopped) == said.format(
        2, "0.7500", "the best's 0.7200"
    )


@pytest.mark.parametrize(
    ("scores", "how"),
    [
        ((0.72, 0.75), {"best": 1, "stopped": "max_iterations"}),
        ((0.72, 0.75), {"best": 2}),
        ((0.75, 0.72), {"best": 1}),
        ((0.72, 0.75), {"best": 1, "thrown_out": {2}}),
        ((0.72, 0.75), {"best": 1, "by_try": {2: {"switch": {}}}}),
        ((0.72,), {"by_try": {1: {"compared_on_common_records": [0.6667, 0.7121]}}}),
        ((0.72,), {"by_try": {1: {"cells": [{"code": "y", "source": "fallback"}]}}, "prompts": True}),
        ((0.72, None), {"best": 1}),
    ],
    ids=[
        *("no stop", "it is the best", "not better", "thrown out", "a switch"),
        *("it lost on the records both got", "a prompt run's fallback", "no score"),
    ],
)
def test_no_other_try_is_told_as_unchecked(
    scores: tuple[float | None, ...], how: dict[str, Any]
) -> None:
    assert _no_winner_of(*scores, **{"stopped": "interrupted"} | how) == "None"


def test_a_switch_that_lost_its_second_pass_is_not_told_as_stopped() -> None:
    lost = {"switch": {"won": False}}
    assert _no_winner_of(0.65, 0.75, by_try={2: lost}) == (
        "no candidate beat the baseline. | The only try that nothing else kept from winning, "
        "try 1, got 0.6500 against 0.7000."
    )


def test_a_run_stopped_before_its_first_try_was_done_says_so() -> None:
    assert _no_winner_of() == "no try was finished, so the baseline stays."


def test_the_loop_reads_the_stored_stop_at_its_baseline_and_weighs_an_experiment_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A baseline that failed for any reason but money reads baseline_failed: only a stop
    the run holds names it. Once the baseline scored, the stop reason weighs the first
    experiment at its own size before any session; the terminator weighs the rest at a
    typical one's."""
    from iterate.core.spend import SpendLedger
    from iterate.core.terminator import TuningBudget

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
    )
    assert result.exit_code == 0, result.output
    loop = built["loop"]
    stored, check = loop["tuning_stop"], loop["tuning_check"]
    assert stored.__func__ is SpendLedger.stopped_code
    assert check.__func__ is cli_module._ExperimentStop.start
    stops = [t for t in loop["terminator"]._terminators if isinstance(t, TuningBudget)]
    after = stops[0]._stop_reason
    assert after is check.__self__
    assert after.ledger is stored.__self__
    assert check() is None
    assert after() is None


def test_the_first_experiment_is_weighed_at_its_own_size_and_the_rest_at_a_typical_one(
    tmp_path: Path,
) -> None:
    """160 training rows: both of the first experiment's top 2 are checked on the 60 rows
    past the sample, so the loop's stop weighs it larger until an experiment has run."""
    opened: list[Any] = []
    inputs = _estimate_inputs(tmp_path)
    plan = _planned(inputs, budget=5.0, opened=opened)
    (ledger,) = opened
    est = plan.estimate
    assert est is not None
    assert (est.sample_records, est.check_records) == (100, 160)
    assert est.first_experiment_calls == est.experiment_calls[1] + 60

    cli_module._plan_tuning_ledger(
        ledger, plan, loop_calls=est.baseline_calls, in_factor=1.0, probe_cost="."
    )
    assert ledger._pass_calls == est.first_experiment_calls
    after = cli_module._experiment_stop(ledger, plan)
    assert after() is None
    assert ledger._pass_calls == est.experiment_calls[1]


def _experiments_run(tmp_path: Path, calls: list[int], budget: float = 5.0) -> tuple[Any, Any]:
    """A planned run's stop, started once its 10-record baseline is counted, then called
    after experiments that made ``calls`` each, as the loop calls it."""
    from iterate.llm import factory

    tmp_path.mkdir(exist_ok=True)
    opened: list[Any] = []
    inputs = _estimate_inputs(tmp_path)
    plan = _planned(inputs, budget=budget, opened=opened)
    (ledger,) = opened
    est = plan.estimate
    cli_module._plan_tuning_ledger(
        ledger, plan, loop_calls=est.baseline_calls, in_factor=1.0, probe_cost="."
    )
    scope = factory.cache_scope(inputs["backend"], inputs["under_test"].base_url)

    def made(n: int) -> None:
        for _ in range(n):
            ledger.record(scope, inputs["model"], 10, 1)

    made(est.baseline_calls)
    stop = cli_module._experiment_stop(ledger, plan)
    assert stop.start() is None
    for n in calls:
        made(n)
        stop()
    return stop, ledger


def test_a_first_experiment_dearer_than_the_estimate_makes_the_stop_weigh_its_size(
    tmp_path: Path,
) -> None:
    """The first experiment made 2.5 times a typical one's calls: the next is weighed at
    what it really made, and the stop names that size."""
    stop, ledger = _experiments_run(tmp_path, [])
    typical = stop.typical
    assert typical is not None
    stop, ledger = _experiments_run(tmp_path / "x", [round(2.5 * typical)])

    assert stop.measured() == round(2.5 * typical)
    assert ledger._pass_calls == round(2.5 * typical)
    each = ledger.average_call_usd()
    ledger.set_cap(ledger.spent() + ledger.reserve() + (round(2.5 * typical) - 1) * each)

    assert stop() == "tuning_budget"
    assert f"another experiment of about {round(2.5 * typical):,} calls" in ledger.stopped()[1]


def test_the_stop_weighs_the_average_of_the_experiments_that_made_a_call(
    tmp_path: Path,
) -> None:
    """An iteration that asked the model nothing (a brief the Supervisor never sent) is
    not an experiment: the average is over the two that made calls."""
    stop, _ = _experiments_run(tmp_path, [])
    typical = stop.typical
    assert typical is not None
    big = 3 * typical

    stop, ledger = _experiments_run(tmp_path / "x", [big, 0, typical])

    assert stop.measured() == round((big + typical) / 2)
    assert ledger._pass_calls == round((big + typical) / 2)


def test_experiments_that_grow_weigh_the_next_at_the_last_ones_size(tmp_path: Path) -> None:
    """1.0, 2.5 and 2.5 times a typical one: the average after the second is 1.75 times,
    below what the second really made; shrinking ones keep the average."""
    stop, _ = _experiments_run(tmp_path, [])
    typical = stop.typical
    assert typical is not None
    big = round(2.5 * typical)

    stop, ledger = _experiments_run(tmp_path / "x", [typical, big])

    assert stop.measured() == round((typical + big) / 2)
    assert ledger._pass_calls == big

    stop, ledger = _experiments_run(tmp_path / "y", [big, big, typical])

    assert ledger._pass_calls == stop.measured() == round((2 * big + typical) / 3)


def test_experiments_cheaper_than_the_estimate_never_weigh_less_than_a_typical_one(
    tmp_path: Path,
) -> None:
    stop, ledger = _experiments_run(tmp_path, [5, 7])

    assert stop.measured() == 6
    assert ledger._pass_calls == stop.typical


# ─── the settings of the model under test, and the probe (v0.7 Day 8) ────


class _ProbeClient:
    """The model under test as the probe meets it: every call answers ``value`` through
    the answer tool, or in plain words when it is None, billed at ``usage``, or raises
    ``error``. Keeps what each request asked for."""

    def __init__(
        self,
        value: str | None = "toxic",
        *,
        usage: tuple[int, int] = (120, 33),
        model: str = "m",
        error: Exception | None = None,
    ) -> None:
        self.value, self.usage, self.model, self.error = value, usage, model, error
        self.requests: list[dict[str, Any]] = []

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall, Usage

        self.requests.append({**kwargs, "user": messages[-1].content})
        if self.error is not None:
            raise self.error
        calls = (
            [ToolCall(id="1", name="answer", arguments={"value": self.value})]
            if self.value is not None
            else []
        )
        return ChatResponse(
            model=self.model,
            content=None if calls else "hmm, hard to say",
            tool_calls=calls,
            usage=Usage(prompt_tokens=self.usage[0], completion_tokens=self.usage[1]),
        )


def _first_record(tmp_path: Path) -> tuple[Any, dict[str, Any]]:
    """The base sample's first record of the eval set `_prompt_run` writes, drawn as the
    session draws it, and the starting prompt it is asked with."""
    from iterate.adapters.data.tabular import load_csv
    from iterate.core.prompting import baseline_prompt
    from iterate.targets.prompt import label_set

    dataset = load_csv(tmp_path / "eval.csv", target="label", task="classification")
    prompt = baseline_prompt("say whether the comment is toxic", label_set(dataset))
    return prompt, cli_module._draw_sample(dataset, metric="f1").first


def _spend_rows(tmp_path: Path) -> list[tuple[Any, ...]]:
    import sqlite3

    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        return conn.execute(
            "SELECT scope, requests, prompt_tokens, completion_tokens FROM tuning_spend"
        ).fetchall()
    finally:
        conn.close()


def test_the_settings_flags_reach_the_target_the_line_and_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.call_settings import CallSettings

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--target-max-tokens", "128", "--target-effort", "None "],
        env=_GROQ_KEY,
    )
    assert result.exit_code == 0, result.output
    asked = CallSettings(max_tokens=128)
    assert built["settings"] == asked
    assert json.loads(built["loop"]["target"].meta_json())["target_settings"] == asked.as_dict()
    assert built["probed"][0][0].settings == asked
    said = _said(result)
    assert (
        "model under test: groq qwen/qwen3.8-27b at https://api.groq.com/openai/v1, key from "
        "GROQ_API_KEY"
    ) in said
    assert "qwen/qwen3.8-27b: thinking left to the model, up to 128 tokens, temperature 0" in said
    assert _prompts_yaml(tmp_path)["call"] == asked.as_dict()


def test_with_no_settings_flags_a_run_asks_as_day_7_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.call_settings import CallSettings, legacy

    result, built = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    assert built["settings"] == CallSettings(max_tokens=64) == legacy("groq", "m", 64)


@pytest.mark.parametrize(
    "flags",
    [["--target-max-tokens", "128"], ["--target-effort", "none"]],
)
def test_the_settings_flags_on_a_run_with_no_task_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    result, _ = _prompt_run(tmp_path, monkeypatch, flags, task=None)
    assert (
        "--target-max-tokens and --target-effort set the calls to the model under test, "
        "which only a prompt run (--task) has"
    ) in _refused(result, tmp_path)


@pytest.mark.parametrize(
    ("effort", "says"),
    [
        (
            "turbo",
            "--target-effort is one of none | low | medium | high | xhigh | max, got 'turbo'",
        ),
        ("LOW", "--target-effort low: no effort level of this model is known to iterate"),
        ("max", "--target-effort max: no effort level of this model is known to iterate"),
    ],
)
def test_an_effort_not_taken_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, effort: str, says: str
) -> None:
    result, built = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--target-effort", effort], env=_GROQ_KEY
    )
    assert says in _refused(result, tmp_path)
    assert built["probed"] == []


def test_a_cap_of_no_tokens_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--target-max-tokens", "0"], env=_GROQ_KEY
    )
    assert "--target-max-tokens" in _refused(result, tmp_path)


def test_a_cap_over_the_models_own_limit_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import call_settings

    monkeypatch.setattr(
        call_settings,
        "rules_for_run",
        lambda provider, model, card=None, thinks=None: call_settings.ModelRules(max_output=100),
    )
    result, built = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--target-max-tokens", "200"], env=_GROQ_KEY
    )
    assert "--target-max-tokens 200: this model writes at most 100 tokens" in _refused(
        result, tmp_path
    )
    assert built["probed"] == []


def test_the_sample_is_drawn_and_checked_before_anything_is_priced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "sample check: 24 of 24 training rows; label shares within 0 points" in said
    assert said.index("sample check:") < said.index("price of qwen/qwen3.8-27b on groq")
    assert said.index("model under test:") < said.index("tuning spend estimate")
    asking, sample = built["probed"][0]
    assert (sample.size, sample.check) == (24, 24)
    assert asking.prompt == _first_record(tmp_path)[0]


@pytest.mark.parametrize(
    ("rows", "pool"),
    [
        (30, "Few-shot pool: none. Every training row can be measured, so EXAMPLES has no rows."),
        (300, "Few-shot pool: EXAMPLES, 40 training rows that are never measured."),
    ],
)
def test_the_supervisor_is_told_whether_examples_hold_any_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: int, pool: str
) -> None:
    """Up to 200 training rows every row can be measured, so few-shot has nothing to draw
    from; the ladder's few-shot rungs wait for a pool the data summary counts."""
    from iterate.prompts import PROMPTS

    result, built = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY, rows=rows)
    assert result.exit_code == 0, result.output
    assert built["loop"]["data_summary"].endswith(pool)
    waits = "the Few-shot pool line in the data summary counts some EXAMPLES rows"
    for ladder in ("prompt_system", "prompt_scoring_system"):
        assert waits in PROMPTS["supervisor"][ladder]


class _Reads:
    """A model that answers every call with one tool call and keeps what it read."""

    model = "fake"

    def __init__(self, **arguments: Any) -> None:
        self._arguments = arguments
        self.read: list[str] = []

    def chat(self, messages: list[Any], *, tools: Any = None, **kwargs: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall

        self.read.append(messages[1].content)
        call = ToolCall(id="1", name=tools[0].name, arguments=self._arguments)
        return ChatResponse(model="fake", tool_calls=[call])


def test_the_typed_task_leads_what_the_supervisor_and_the_researcher_read_on_a_prompt_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.proposer import summarize_dataset
    from iterate.core.researcher import Researcher
    from iterate.core.supervisor import Supervisor

    result, built = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    summary = built["loop"]["data_summary"]
    task, rest = summary.split("\n", 1)
    assert task == "The task, in the user's words: say whether the comment is toxic"
    assert rest.startswith(summarize_dataset(built["loop"]["dataset"]) + "\nFew-shot pool: ")

    plans = _Reads(stop=False, title="t", brief="next: read-the-mistakes")
    Supervisor(plans, metric="f1", family="prompt").decide(
        data_summary=summary,
        baseline=ExperimentResult(
            experiment_id="b",
            metrics=Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=9),
        ),
        history=[],
    )
    searches = _Reads(queries=["toxic comments"])
    Researcher(
        searches, metric="f1", direction="maximize", family="prompt", sources=[]
    ).research(profile=summary)
    assert plans.read[0].startswith(f"Eval set:\n{task}\nRows: ")
    assert searches.read[0].startswith(
        f"Dataset profile (established facts, computed by the host — trust these):\n{task}\nRows: "
    )


def test_a_table_run_reads_the_profile_of_its_rows_and_no_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.eval_builder import study_told
    from iterate.core.evals import look_at
    from iterate.core.proposer import summarize_dataset

    result, built = _prompt_run(tmp_path, monkeypatch, [], task=None)
    assert result.exit_code == 0, result.output
    dataset = built["loop"]["dataset"]
    note = study_told(look_at(dataset))
    assert note == (
        "No column that could be measured tells much about 'label' alone.\n"
        "Not measured, for most rows have a value of their own there: text."
    )
    assert built["loop"]["data_summary"] == summarize_dataset(dataset, note)


def test_the_probe_measures_a_call_that_sizes_the_estimate_and_the_runs_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import tuning
    from iterate.core.prompt_runtime import answer_tool

    client = _ProbeClient(usage=(360, 33))
    planned: list[Any] = []
    real = cli_module._tuning_estimate

    def spy(*args: Any, **kwargs: Any) -> Any:
        planned.append(real(*args, **kwargs))
        return planned[-1]

    monkeypatch.setattr(cli_module, "_tuning_estimate", spy)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        probe_client=client,
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    # 360 in at $0.80 a million and 33 out at $4.
    assert "probe: 1 call on a training record, 33 tokens out of 64, $0.00042 " in said
    assert "one answer: about 33 tokens (the probe's reply), at most 64" in said
    assert said.index("probe: 1 call") < said.index("tuning spend estimate")
    assert said.index("tuning spend estimate") < said.index("scoring candidates on 2 of 6")
    assert [(r["temperature"], r["max_tokens"]) for r in client.requests] == [(0.0, 64)]

    prompt, first = _first_record(tmp_path)
    assert client.requests[0]["user"] == prompt.rendered_for(first, ["text"])
    guess = tuning.call_tokens_in(
        len(prompt.system) + len(prompt.rendered_for(first, ["text"])),
        answer_tool(["clean", "toxic"]),
    )
    row = _row(tmp_path, built["run"])
    assert row["in_factor"] == pytest.approx(360 / guess)
    assert row["max_tokens"] == 64
    est = planned[0].estimate
    assert (est.in_factor, est.tokens_out, est.answer_basis) == (
        pytest.approx(360 / guess),
        (33.0, 64.0),
        "the probe's reply",
    )
    unscaled = tuning.call_tokens_in(len(prompt.system) + 9, answer_tool(["clean", "toxic"]))
    assert est.tokens_in[0] > unscaled * 2
    assert est.call_typ == row["call_usd"]
    assert 4.9 < row["cap_usd"] < 5.0
    # The probe is in the run's spend, once.
    assert _spend_rows(tmp_path) == [("groq|api.groq.com/openai/v1", 1, 360, 33)]
    record = _prompts_yaml(tmp_path)
    assert (record["tuning"]["calls"], record["tuning"]["tokens_out"]) == (1, 33)


@pytest.mark.parametrize("answers", ["labels", "numbers", "free text"])
def test_the_probes_record_is_the_first_of_the_sessions_sample_and_free_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: str
) -> None:
    """The session's own preamble, run on the inputs the run hands its kernel, draws a
    SAMPLE whose first record is the one the probe asked, filed under the key the
    session looks for at the run's settings, so asking it there costs nothing."""
    from iterate.core import codegen
    from iterate.core.prompt_runtime import TUNING_RUN_ENV, AskStats
    from tests.unit.prompt_fixtures import keep_import_hooks

    flags, label, reply, answered = {
        "labels": (["--metric", "f1"], None, "toxic", "toxic"),
        "numbers": (["--metric", "rmse"], lambda i: str(i % 7), "3", "3.0"),
        "free text": (["--metric", "accuracy", "--allow-free-text"], None, "hi", "hi"),
    }[answers]
    data = None
    if answers == "free text":
        # Every answer its own: no split by label can be drawn, so the user gives one.
        for name, ids in (("train.csv", range(30)), ("holdout.csv", range(30, 40))):
            lines = ["text,label"] + [f"comment {i},reply number {i}" for i in ids]
            (tmp_path / name).write_text("\n".join(lines), encoding="utf-8")
        data = ["--train", "train.csv", "--holdout", "holdout.csv"]
    client = _ProbeClient(reply)
    handed: dict[str, bytes] = {}

    def keep_inputs(target: Any) -> None:
        job = target.build_code_job(
            Candidate(description="x", changes={"code": "pass"}, rationale="r")
        )
        handed.update(job.inputs)

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, *flags, "--target-max-tokens", "128"],
        env=_GROQ_KEY,
        probe_client=client,
        on_target=keep_inputs,
        label=label,
        data=data,
    )
    assert result.exit_code == 0, result.output
    assert [r["max_tokens"] for r in client.requests] == [128]

    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in handed.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    keep_import_hooks(monkeypatch)
    ns: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), ns)
    stats = AskStats()
    first = ns["SAMPLE"].head(1).to_dict(orient="records")

    assert ns["_ask"](ns["BASE"], first, stats=stats) == [answered]
    assert client.requests[0]["user"] == ns["BASE"].rendered_for(first[0], ["text"])
    assert (stats.cached, stats.calls, len(client.requests)) == (1, 0, 1)


def test_a_probe_answered_from_the_cache_spends_nothing_and_still_measures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    client = _ProbeClient(usage=(360, 33))
    result, _ = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY, probe_client=client)
    assert result.exit_code == 0, result.output
    kept = tmp_path.parent / f"{tmp_path.name}-cache.db"
    shutil.copy(tmp_path / ".iterate" / "prompt-answers.db", kept)
    # _prompt_run starts from a folder with no .iterate: the earlier cache is put back.
    real_ignore = cli_module._ignore_run_folder

    def with_cache(runs_dir: Path) -> None:
        real_ignore(runs_dir)
        answers = runs_dir.parent / "prompt-answers.db"
        if not answers.exists():
            shutil.copy(kept, answers)

    monkeypatch.setattr(cli_module, "_ignore_run_folder", with_cache)
    result, _ = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY, probe_client=client)
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert (
        "probe: answered from the cache at these settings, 33 tokens out of 64, nothing spent"
    ) in said
    assert "one answer: about 33 tokens (the probe's reply), at most 64" in said
    assert len(client.requests) == 1


def test_a_free_model_is_probed_too_and_says_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _ProbeClient(usage=(90, 12), model="gemma4:12b")
    result, built = _prompt_run(
        tmp_path, monkeypatch, ["--target-model", "gemma4:12b"], probe_client=client
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "probe: 1 call on a training record, 12 tokens out of 64, free" in said
    assert "tuning spend estimate" not in said
    assert _spend_rows(tmp_path) == [("ollama|localhost:11434", 1, 90, 12)]
    assert _row(tmp_path, built["run"])["cap_usd"] is None
    assert "tuning spend: no API fees on ollama gemma4:12b, 1 call," in said


@pytest.mark.parametrize(
    ("client", "says"),
    [
        (
            _ProbeClient(None, usage=(120, 64)),
            "probe: groq qwen/qwen3.8-27b wrote all 64 tokens an answer is allowed on one "
            "training record, so its answers would be cut. Pass a larger --target-max-tokens, "
            "such as 512.",
        ),
        (
            _ProbeClient(None, usage=(120, 20)),
            "probe: groq qwen/qwen3.8-27b gave no usable answer on one training record (model "
            "did not produce a usable answer), in 20 of the 64 tokens --target-max-tokens "
            "allows, so no cap cut it.",
        ),
    ],
)
def test_a_probe_with_no_usable_answer_refuses_the_run_saying_what_it_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: _ProbeClient, says: str
) -> None:
    from iterate.core.prompt_runtime import _DEFAULT_RETRIES

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        probe_client=client,
    )
    said = _refused_after_probe(result, tmp_path)
    tries = _DEFAULT_RETRIES + 1
    assert says in said
    assert f"The probe made {tries} calls, $" in said
    assert said.endswith("counted in this run's tuning spend.")
    assert _spend_rows(tmp_path)[0][1] == tries
    assert "target" not in built["loop"]


def test_a_probe_the_provider_never_answers_refuses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    client = _ProbeClient(error=httpx.ConnectError("no route", request=request))
    result, _ = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--tuning-budget", "5"], env=_GROQ_KEY, probe_client=client
    )
    said = _refused_after_probe(result, tmp_path)
    assert (
        "probe: groq qwen/qwen3.8-27b did not answer one training record, asked twice "
        "(ConnectError: no route). The probe spent nothing."
    ) in said
    assert _spend_rows(tmp_path) == []


@pytest.mark.parametrize(
    ("field", "message", "code"),
    [
        (
            "max_tokens",
            "Unsupported parameter: 'max_tokens' is not supported with this model. Use "
            "'max_completion_tokens' instead.",
            "unsupported_parameter",
        ),
        (
            "temperature",
            "Unsupported value: 'temperature' does not support 0 with this model. Only the "
            "default (1) value is supported.",
            "unsupported_value",
        ),
    ],
)
def test_a_probe_refused_for_a_setting_iterate_sends_says_the_model_is_not_called_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, message: str, code: str
) -> None:
    """OpenAI's 400 for a reasoning model, as gpt-6-luna gave it live on 2026-12-09, when
    its page could not be read: the provider's words are kept, and plain sentences say
    what it means. A temperature is settled with one more call first; this model refuses
    every call alike, so the second is refused too."""
    import httpx

    openai = pytest.importorskip("openai")
    error = {"message": message, "type": "invalid_request_error", "param": field, "code": code}
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    client = _ProbeClient(
        error=openai.BadRequestError(
            f"Error code: 400 - {{'error': {error}}}",
            response=httpx.Response(400, request=request),
            body=error,
        )
    )
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6-luna"],
        env={"OPENAI_API_KEY": "sk-test"},
        probe_client=client,
    )
    said = _refused_after_probe(result, tmp_path)
    assert message in said
    assert (
        f"). iterate does not call this model yet: it refuses the {field} setting iterate "
        "sends. Its page could not be read (no test reads "
        "https://developers.openai.com/api/docs/models/gpt-6-luna.md), so iterate called it "
        "as a model that does not think; run again when the page answers. The probe spent "
        "nothing."
    ) in said
    assert "later release" not in said
    assert "Day" not in said
    # Each refusal is one call, never three.
    assert len(client.requests) == (2 if field == "temperature" else 1)
    if field == "temperature":
        assert "probe: gpt-6-luna does not take a temperature (a 400, not billed)" in said
        assert [r.get("temperature") for r in client.requests] == [0.0, None]
    assert _spend_rows(tmp_path) == []


@pytest.mark.parametrize(
    "why",
    [
        "RateLimitError: Error code: 429 - Unsupported parameter: 'max_tokens' (quota 400 tokens)",
        "BadRequestError: Error code: 400 - {'error': {'message': \"Unsupported parameter: "
        "'reasoning_effort' is not supported with this model.\"}}",
        "BadRequestError: Error code: 400 - Unrecognized request argument supplied: "
        "max_completion_tokens",
    ],
)
def test_the_not_called_yet_line_is_only_for_a_400_on_a_setting_iterate_sends(why: str) -> None:
    assert cli_module._not_called_yet("openai", why) == ""


def test_a_probe_refused_for_another_reason_adds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    openai = pytest.importorskip("openai")
    error = {"message": "Invalid 'messages[0].content'.", "type": "invalid_request_error"}
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    client = _ProbeClient(
        error=openai.BadRequestError(
            f"Error code: 400 - {{'error': {error}}}",
            response=httpx.Response(400, request=request),
            body=error,
        )
    )
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6-luna"],
        env={"OPENAI_API_KEY": "sk-test"},
        probe_client=client,
    )
    said = _refused_after_probe(result, tmp_path)
    assert "Invalid 'messages[0].content'." in said
    assert "does not call this model yet" not in said


def test_a_budget_under_one_call_refuses_the_probe_before_it_is_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _ProbeClient()
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "0.0000001"],
        env=_GROQ_KEY,
        probe_client=client,
    )
    said = _refused_after_probe(result, tmp_path)
    assert (
        "the probe, one call to groq qwen/qwen3.8-27b on a training record, was not sent: the "
        "tuning budget of $0.0000001 cannot pay for another call"
    ) in said
    assert said.endswith("The probe spent nothing.")
    assert client.requests == []
    assert "target" not in built["loop"]
    import sqlite3

    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        stops = conn.execute("SELECT stopped_code FROM tuning_runs").fetchall()
    finally:
        conn.close()
    assert stops == [("tuning_budget",)]


def test_claude_is_probed_with_no_temperature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("anthropic")
    client = _ProbeClient(model="claude-haiku-4-5")
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
        probe_client=client,
    )
    assert result.exit_code == 0, result.output
    assert [(r["temperature"], r["max_tokens"]) for r in client.requests] == [(None, 64)]
    assert built["settings"].temperature is None
    assert (
        "claude-haiku-4-5: tool forced, thinking left to the model, up to 64 tokens; rules from "
        "the Models API"
    ) in _said(result)


def _claude_sdk(
    monkeypatch: pytest.MonkeyPatch, answer: Any
) -> list[dict[str, Any]]:
    """Every Claude client the run builds, the probe's and a kernel's, is the real one,
    with the SDK's create answered by ``answer(params)``. Returns each request sent."""
    from iterate.llm import factory

    sent: list[dict[str, Any]] = []
    real = factory.build_target_client

    def build(*args: Any, **kwargs: Any) -> Any:
        client = real(*args, **kwargs)

        def create(**params: Any) -> Any:
            sent.append(params)
            return answer(params)

        monkeypatch.setattr(client._client.messages, "create", create)
        return client

    monkeypatch.setattr(factory, "build_target_client", build)
    monkeypatch.setattr(cli_module, "_probe_target", _REAL_PROBE)
    return sent


def _claude_says(value: str = "toxic", *, stop: str = "tool_use", **extra: Any) -> Any:
    from types import SimpleNamespace

    blocks = (
        [SimpleNamespace(type="tool_use", id="toolu_1", name="answer", input={"value": value})]
        if stop == "tool_use"
        else []
    )
    return SimpleNamespace(
        content=blocks,
        stop_reason=stop,
        model="claude-opus-4-8",
        usage=SimpleNamespace(input_tokens=900, output_tokens=12),
        **extra,
    )


def _forced_tool_400() -> Exception:
    """Anthropic's 400 for a forced tool_choice, built as the SDK builds it, on a real
    HTTP response."""
    import httpx

    anthropic = pytest.importorskip("anthropic")
    body = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": 'tool_choice: type "tool" and "any" are not supported for this model.',
        },
    }
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=request, json=body),
        body=body,
    )


def test_a_claude_that_refuses_a_forced_tool_is_asked_auto_from_the_probe_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record lets it turn thinking off, so the forced tool is tried; its free 400
    moves the run to tool_choice auto with a strict tool once, in the settings the
    kernel reads from meta.json, so no session sends the forced shape again."""
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import make_ask
    from iterate.core.prompting import Prompt

    def answer(params: dict[str, Any]) -> Any:
        if params["tool_choice"]["type"] == "tool":
            raise _forced_tool_400()
        return _claude_says()

    sent = _claude_sdk(monkeypatch, answer)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*["--target-backend", "anthropic", "--target-model", "claude-opus-4-8"]],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    assert result.exit_code == 0, result.output
    # One forced request, never tried again, then the probe's own call.
    assert [p["tool_choice"]["type"] for p in sent] == ["tool", "auto"]
    assert sent[1]["tools"][0]["strict"] is True
    assert sent[1]["tools"][0]["input_schema"]["additionalProperties"] is False
    assert sent[1]["thinking"] == {"type": "disabled"}
    # With the tool left to it, it gets the room every shape with tool_choice auto gets.
    auto = CallSettings(
        max_tokens=512, temperature=None, thinking="disabled", tool="auto", strict=True
    )
    assert built["settings"] == auto
    meta = json.loads(built["loop"]["target"].meta_json())
    assert meta["target_settings"] == auto.as_dict()
    said = _said(result)
    assert (
        "probe: claude-opus-4-8 does not take a forced answer tool (a 400, not billed), so the "
        "run asks it with tool_choice auto and a strict answer tool, up to 512 tokens"
    ) in said
    assert "probe: 1 call on a training record, 12 tokens out of 512" in said
    # A kernel reads the settings from meta.json and sends what the probe settled.
    kernel_ask = make_ask(
        columns=["text"],
        labels=meta["labels"],
        backend="anthropic",
        model="claude-opus-4-8",
        base_url=meta.get("target_base_url"),
        api_key="sk-ant-env",
        settings=meta["target_settings"],
    )
    sent.clear()
    assert kernel_ask(Prompt(system="s", user_template="{text}"), [{"text": "x"}]) == ["toxic"]
    (kernel_request,) = sent
    assert kernel_request["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert kernel_request["tools"][0]["strict"] is True


def test_a_reasoning_extraction_refusal_of_the_starting_prompt_refuses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    refused = SimpleNamespace(type="refusal", category="reasoning_extraction", explanation="")
    _claude_sdk(monkeypatch, lambda params: _claude_says(stop="refusal", stop_details=refused))
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-opus-5-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    said = _refused_after_probe(result, tmp_path)
    assert (
        "probe: Claude refused the starting prompt on one training record "
        "(reasoning_extraction): the prompt reads as asking the model to write out its "
        "reasoning. Reword --task or the prompt file to ask for the answer alone. The probe "
        "made 1 call"
    ) in said
    assert _spend_rows(tmp_path)


@pytest.mark.parametrize("category", ["frontier_llm", None])
def test_any_other_refusal_at_the_probe_is_reported_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, category: str | None
) -> None:
    from types import SimpleNamespace

    refused = SimpleNamespace(type="refusal", category=category, explanation="")
    sent = _claude_sdk(
        monkeypatch, lambda params: _claude_says(stop="refusal", stop_details=refused)
    )
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-opus-5-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    assert result.exit_code == 0, result.output
    named = category or "uncategorized"
    assert (
        f"probe: Claude refused one training record ({named}); the run goes on, and a refused "
        "record is scored as a wrong answer and named in each pass's line"
    ) in _said(result)
    # Not asked again.
    assert len(sent) == 1


@pytest.mark.parametrize("category", ["frontier_llm", "reasoning_extraction"])
def test_a_run_again_in_the_same_folder_judges_a_cached_probe_refusal_as_the_first_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, category: str
) -> None:
    """The probe's record is the same every run, so the second asks nothing: the refusal
    comes back from the answer cache with its category, not as an answer that cannot be
    read."""
    import shutil
    from types import SimpleNamespace

    refused = SimpleNamespace(type="refusal", category=category, explanation="")
    sent = _claude_sdk(
        monkeypatch, lambda params: _claude_says(stop="refusal", stop_details=refused)
    )
    flags = ["--target-backend", "anthropic", "--target-model", "claude-opus-5-5"]
    env = {"ANTHROPIC_API_KEY": "sk-ant-env"}
    first, _ = _prompt_run(tmp_path, monkeypatch, flags, env=env)
    kept = tmp_path / "kept.db"
    shutil.copy(tmp_path / ".iterate" / "prompt-answers.db", kept)
    clear = shutil.rmtree

    def keep_the_answers(path: Any, *args: Any, **kwargs: Any) -> None:
        clear(path, *args, **kwargs)
        if path == tmp_path / ".iterate":
            path.mkdir()
            shutil.copy(kept, path / "prompt-answers.db")

    monkeypatch.setattr(shutil, "rmtree", keep_the_answers)
    sent.clear()
    second, _ = _prompt_run(tmp_path, monkeypatch, flags, env=env)

    assert sent == []
    if category == "frontier_llm":
        assert first.exit_code == second.exit_code == 0, second.output
        assert "probe: Claude refused one training record (frontier_llm); the run goes on" in (
            _said(second)
        )
    else:
        said = [" ".join(_plain(r.output).split()) for r in (first, second)]
        assert first.exit_code == second.exit_code != 0
        assert all(
            "probe: Claude refused the starting prompt on one training record "
            "(reasoning_extraction)" in text
            for text in said
        )
    assert "gave no usable answer" not in _plain(second.output)


@pytest.mark.parametrize(
    ("model", "effort", "advice"),
    [
        # Low is the lowest it takes, and it cannot turn its thinking off.
        ("claude-opus-5-5", None, "such as 4096. The probe made 1 call"),
        ("claude-opus-5-5", "high", "such as 4096, or a lower --target-effort. The probe"),
        # At low it can still turn its thinking off with none.
        ("claude-haiku-5-5", "low", "such as 4096, or a lower --target-effort. The probe"),
    ],
)
def test_a_claude_probe_that_thinks_until_the_cap_names_the_effort_only_where_it_can_drop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    effort: str | None,
    advice: str,
) -> None:
    from types import SimpleNamespace

    def cut(params: dict[str, Any]) -> Any:
        reply = _claude_says(stop="max_tokens")
        reply.usage = SimpleNamespace(
            input_tokens=900, output_tokens=512, output_tokens_details={"thinking_tokens": 512}
        )
        return reply

    sent = _claude_sdk(monkeypatch, cut)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "anthropic", "--target-model", model],
            *(["--target-effort", effort] if effort else []),
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    said = _refused_after_probe(result, tmp_path)
    assert (
        f"probe: anthropic {model} wrote all 512 tokens an answer is allowed on one training "
        f"record, so its answers would be cut. Pass a larger --target-max-tokens, {advice}"
    ) in said
    assert len(sent) == 1


def test_a_claude_probe_that_writes_until_the_cap_with_the_tool_its_own_is_asked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.5 is left to call the tool and thinks only between tool calls: text before
    the call that the cap cuts is cut again, so it is not asked again, and it has no lower
    effort to name."""
    from types import SimpleNamespace

    def writes(params: dict[str, Any]) -> Any:
        reply = _claude_says(stop="max_tokens")
        reply.content = [SimpleNamespace(type="text", text="This comment is")]
        reply.usage = SimpleNamespace(input_tokens=900, output_tokens=params["max_tokens"])
        return reply

    sent = _claude_sdk(monkeypatch, writes)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-sonnet-5-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    said = _refused_after_probe(result, tmp_path)
    assert (
        "probe: anthropic claude-sonnet-5-5 wrote all 512 tokens an answer is allowed on one "
        "training record, so its answers would be cut. Pass a larger --target-max-tokens, "
        "such as 4096. The probe made 1 call"
    ) in said
    assert [p["max_tokens"] for p in sent] == [512]


def test_the_serving_wall_prices_the_starting_prompt_from_the_probes_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checked after the probe, so the refusal holds what the probe measured and says
    what it cost."""
    from iterate.core.serving import ProbeTokens

    client = _ProbeClient(usage=(5000, 30), model="gpt-4o-mini")
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "openai", "--target-model", "gpt-4o-mini"],
            *["--serving-budget", "1000", "--requests-per-hour", "50000"],
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        probe_client=client,
    )
    said = _refused_after_probe(result, tmp_path)
    prompt, _ = _first_record(tmp_path)
    probe = ProbeTokens(
        tokens_in=5000.0,
        tokens_out=30.0,
        prompt_chars=len(prompt.system) + len(prompt.user_template),
    )
    usd, host = _baseline_price(
        "prompt", 50000, provider="openai", model="gpt-4o-mini", probe=probe
    )
    unmeasured, _ = _baseline_price(
        "prompt", 50000, provider="openai", model="gpt-4o-mini", prompt_chars=len(prompt.system)
    )
    assert usd > unmeasured
    assert (
        f"the baseline alone (the starting prompt on gpt-4o-mini) costs about ${usd:,.2f} a "
        f"month at 50,000 requests an hour on {host}, above your --serving-budget of $1,000"
    ) in said
    assert said.endswith("counted in this run's tuning spend.")
    assert len(client.requests) == 1


# ─── a server you run, and a gateway ─────────────────────────────────────


def _served(backend: str, url: str, key: str | None) -> dict[str, Any]:
    from iterate.userconfig import SavedProvider

    return {
        "allowed": [backend],
        "providers": {backend: SavedProvider(backend, api_key=key, base_url=url)},
    }


@pytest.mark.parametrize(
    ("backend", "url", "key"),
    [
        ("openai-compatible", "https://openrouter.ai/api/v1", "sk-or-test"),
        ("openai-compatible", "https://my-box.example.com/v1", None),
        ("vllm", "http://gpu-box.lan:8000/v1", None),
    ],
)
def test_a_server_off_this_machine_and_its_network_is_refused_under_a_tuning_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, url: str, key: str | None
) -> None:
    """It may be a gateway that bills: a cap typed for it is never dropped as free."""
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", backend, "--target-model", "m-x", "--tuning-budget", "5"],
        saved=_served(backend, url, key),
    )
    said = _refused(result, tmp_path)
    assert (
        f"no live price for m-x on {backend} at {url}: {backend} has no price page iterate "
        "reads. --tuning-budget cannot count dollars without one. A server you run has no API "
        "fees only on this machine or a private network. Drop --tuning-budget"
    ) in said
    assert "no API fees here" not in said


def test_a_gateway_with_no_tuning_budget_counts_its_calls_with_no_public_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://openrouter.ai/api/v1"
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai-compatible", "--target-model", "m-x"],
        saved=_served("openai-compatible", url, "sk-or-test"),
        on_target=_spend(1),
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert (
        f"no live price for m-x on openai-compatible at {url} (openai-compatible has no price "
        "page iterate reads): the tuning spend cannot be estimated"
    ) in said
    assert "tuning spend: no live price on openai-compatible m-x, 1 call," in said
    assert _prompts_yaml(tmp_path)["tuning"]["unpriced"] == (
        "no live price for m-x on openai-compatible"
    )


@pytest.mark.parametrize(
    ("backend", "url", "key"),
    [
        ("vllm", "http://localhost:8000/v1", "local-secret"),
        ("vllm", "http://192.168.1.20:8000/v1", None),
        ("openai-compatible", "http://[::1]:8000/v1", "local-secret"),
    ],
)
def test_a_server_on_this_machine_or_its_network_has_nothing_to_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, url: str, key: str | None
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", backend, "--target-model", "m-x", "--tuning-budget", "5"],
        saved=_served(backend, url, key),
        on_target=_spend(1),
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert f"--tuning-budget: m-x on {backend} has no API fees here, so there is nothing" in said
    assert f"tuning spend: no API fees on {backend} m-x, 1 call," in said
    assert _row(tmp_path, built["run"])["cap_usd"] is None


# ─── the run's row is closed however the run ends ────────────────────────


@pytest.mark.parametrize("raised", [RuntimeError("boom"), KeyboardInterrupt()])
def test_the_runs_spend_is_closed_when_the_loop_dies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raised: BaseException
) -> None:
    def dies(target: Any) -> None:
        raise raised

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        on_target=dies,
    )
    assert result.exit_code != 0
    assert _row(tmp_path, built["run"])["closed_at"] is not None


def test_the_runs_spend_is_closed_when_the_rescore_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "_rescore_winner_on_full_holdout", interrupted)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
    )
    assert result.exit_code != 0
    assert _row(tmp_path, built["run"])["closed_at"] is not None


def test_a_bad_until_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused with the other flags, so it moves no memory and opens no spend."""
    result, _ = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--tuning-budget", "5", "--until", "soon"], env=_GROQ_KEY
    )
    assert "invalid duration" in _refused(result, tmp_path)


# ─── a stop typed by hand ────────────────────────────────────────────────


def _on_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run on a terminal, in plain mode: a controller, and no signal handlers set."""
    import signal

    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    monkeypatch.setattr(signal, "signal", lambda *args, **kwargs: None)


def test_a_hard_quit_stops_the_money_first_and_runs_no_rescore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The TUI hands back its snapshot while the loop's thread may still be inside a cell:
    the run's spend is stopped for that kernel too, and nothing is re-scored beside it."""
    from iterate.core.prompt_runtime import AnswerCache, TuningBudgetSpent
    from iterate.core.spend import SpendLedger

    _on_a_terminal(monkeypatch)
    kernels: list[Any] = []

    def kernel(target: Any) -> None:
        kernels.append(SpendLedger.attach(AnswerCache(target._cache_path), target._run))

    def hard_quit(loop: dict[str, Any], result: Any) -> None:
        loop["controller"].quit_now = True

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        on_target=kernel,
        on_loop=hard_quit,
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
        answer="toxic",
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "final re-score skipped: the run was stopped by hand; keeping the loop score" in said
    assert "re-scoring the winning prompt" not in said
    assert built["loop"]["target_calls"] == 0
    row = _row(tmp_path, built["run"])
    assert (row["stopped_code"], row["stopped_why"]) == (
        "stopped_by_user",
        "the run was stopped by hand",
    )
    # The loop's own cap was never lifted for a re-score.
    assert row["cap_usd"] < 5.0
    with pytest.raises(TuningBudgetSpent, match="the run was stopped by hand"):
        kernels[0].check()


def test_a_typed_stop_stops_the_money_shows_the_spend_and_closes_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    class _Exited(SystemExit):
        pass

    seen: dict[str, Any] = {}

    def exit_now(code: int) -> None:
        import sqlite3

        conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
        seen["row"] = conn.execute("SELECT stopped_code, closed_at FROM tuning_runs").fetchone()
        conn.close()
        raise _Exited(code)

    def typed_stop(loop: dict[str, Any], result: Any) -> None:
        loop["controller"].snapshot = lambda: result
        loop["controller"].on_stop_now()

    _on_a_terminal(monkeypatch)
    monkeypatch.setattr(os, "_exit", exit_now)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        on_target=_spend(3),
        on_loop=typed_stop,
    )
    said = _said(result)
    assert "row" in seen, result.output
    assert "stopped — everything already saved is under .iterate/" in said
    assert (
        "tuning spend: $0.00252 of $5 on groq qwen/qwen3.8-27b, 3 calls, 3k tokens in and 30 "
        "out, calls to the model under test only"
    ) in said
    stopped_code, closed_at = seen["row"]
    assert stopped_code == "stopped_by_user"
    assert closed_at is not None


# ─── the winner's re-score, through the run ──────────────────────────────


def test_the_run_skips_a_rescore_what_is_left_of_the_budget_cannot_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        # $4.80 of the $5 spent.
        on_target=_spend(1, prompt_tokens=6_000_000, completion_tokens=0),
        winner_prompt={"tokens_in_per_record": 1_000_000, "tokens_out_per_record": 0},
        answer="toxic",
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    # Six holdout records at a million tokens in each, $0.80 a million.
    assert "final re-score skipped: it would cost about $4.80 and $0.1" in said
    assert "re-scoring the winning prompt" not in said
    assert built["loop"]["target_calls"] == 0


def test_the_run_rescores_its_winner_into_the_same_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
        answer="toxic",
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "re-scoring the winning prompt on all 6 holdout records" in said
    assert "skipped" not in said
    assert "not scored" not in said
    assert built["loop"]["target_calls"] == 6
    assert "tuning spend: $0.00504 of $5 on groq qwen/qwen3.8-27b, 6 calls," in said
    assert _row(tmp_path, built["run"])["cap_usd"] == pytest.approx(5.0)
    record = _prompts_yaml(tmp_path)
    assert record["tuning"]["calls"] == 6
    assert record["full_holdout_records"] == 6


def test_by_default_every_submit_is_judged_on_the_whole_holdout_and_nothing_is_rescored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no --loop-holdout the winner already has its whole-holdout score, so no re-score
    is sent, priced or held back from the budget."""
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
        answer="toxic",
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert built["loop"]["target"]._dataset.n_test == 6
    assert "scoring candidates on" not in said
    assert "re-score" not in said
    assert "about 1.6 submits over 6 holdout records" in said
    assert built["loop"]["target_calls"] == 0
    assert _row(tmp_path, built["run"])["cap_usd"] == pytest.approx(5.0)
    assert "full_holdout_records" not in _prompts_yaml(tmp_path)


def test_a_hard_quit_at_the_default_says_nothing_of_a_rescore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_a_terminal(monkeypatch)

    def hard_quit(loop: dict[str, Any], result: Any) -> None:
        loop["controller"].quit_now = True

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        on_loop=hard_quit,
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
        answer="toxic",
    )
    assert result.exit_code == 0, result.output
    assert "re-score" not in _said(result)
    assert built["loop"]["target_calls"] == 0


def test_the_loop_holdout_help_offers_a_slice_and_no_longer_runs_down_the_whole() -> None:
    import inspect

    option = inspect.signature(cli_module.run).parameters["loop_holdout"].default
    assert option.default == 0
    text = " ".join(_plain(runner.invoke(app, ["run", "--help"]).output).split())

    assert "no more reliable" not in text
    assert "Leave it out (or pass 0) and every candidate is judged on the whole holdout" in text


def _loop_stopped_by_the_budget(spent: Any = None) -> Any:
    """A loop whose spend the tuning budget stopped, after ``spent`` (3 calls by default)."""

    def loop_stopped(target: Any) -> None:
        from iterate.core.prompt_runtime import AnswerCache
        from iterate.core.spend import SpendLedger

        (spent or _spend(3))(target)
        ledger = SpendLedger.attach(AnswerCache(target._cache_path), target._run)
        assert ledger is not None
        ledger.stop("tuning_budget", "the tuning budget of $5 cannot pay for another experiment")

    return loop_stopped


def test_a_provider_stop_first_met_in_the_rescore_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spend is read after the re-score: a loop the tuning budget stopped, then a
    provider stop in the re-score, says both."""
    from iterate.core.prompt_runtime import AnswerCache, ProviderSpendLimit
    from iterate.core.spend import SpendLedger
    from iterate.targets.prompt import PromptTarget

    why = "the provider says this account's spend limit is reached (HTTP 429: insufficient_quota)"
    lifted: list[Any] = []

    def refused(self: Any) -> Any:
        ledger = SpendLedger.attach(AnswerCache(self._cache_path), self._run)
        assert ledger is not None
        lifted.append(ledger.stopped())
        ledger.stop(ProviderSpendLimit.code, why)
        raise ProviderSpendLimit(why)

    monkeypatch.setattr(PromptTarget, "baseline", refused)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        stopped_because="tuning_budget",
        on_target=_loop_stopped_by_the_budget(),
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
    )
    assert result.exit_code == 0, result.output
    # The re-score was sent under the whole budget, its loop's stop lifted.
    assert lifted == [None]
    said = _said(result)
    assert "the tuning budget of $5 cannot pay for another experiment ($0.00252 spent)" in said
    assert f"the provider stopped the calls: {why}. The run kept its best so far." in said


def test_a_run_with_no_winner_to_rescore_keeps_the_stop_that_ended_its_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        stopped_because="tuning_budget",
        on_target=_loop_stopped_by_the_budget(),
    )
    assert result.exit_code == 0, result.output
    row = _row(tmp_path, built["run"])
    assert (row["stopped_code"], row["stopped_why"]) == (
        "tuning_budget",
        "the tuning budget of $5 cannot pay for another experiment",
    )
    assert 4.9 < row["cap_usd"] < 5.0
    assert row["closed_at"] is not None


def test_a_run_whose_rescore_is_skipped_keeps_the_stop_that_ended_its_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        stopped_because="tuning_budget",
        # $4.80 of the $5 spent.
        on_target=_loop_stopped_by_the_budget(
            _spend(1, prompt_tokens=6_000_000, completion_tokens=0)
        ),
        winner_prompt={"tokens_in_per_record": 1_000_000, "tokens_out_per_record": 0},
        answer="toxic",
    )
    assert result.exit_code == 0, result.output
    assert "final re-score skipped: it would cost about $4.80" in _said(result)
    assert built["loop"]["target_calls"] == 0
    row = _row(tmp_path, built["run"])
    assert row["stopped_code"] == "tuning_budget"
    assert 4.9 < row["cap_usd"] < 5.0
    assert row["closed_at"] is not None


def test_a_provider_stop_in_the_rescore_alone_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.prompt_runtime import AnswerCache, ProviderSpendLimit
    from iterate.core.spend import SpendLedger
    from iterate.targets.prompt import PromptTarget

    why = "the provider says this account's spend limit is reached (HTTP 402: x)"

    def refused(self: Any) -> Any:
        ledger = SpendLedger.attach(AnswerCache(self._cache_path), self._run)
        assert ledger is not None
        ledger.stop(ProviderSpendLimit.code, why)
        raise ProviderSpendLimit(why)

    monkeypatch.setattr(PromptTarget, "baseline", refused)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "stopped: max_iterations" in said
    assert "final re-score failed (ProviderSpendLimit); keeping the loop score" in said
    assert f"the provider stopped the calls: {why}. The run kept its best so far." in said


def _budgeted_ledger(tmp_path: Path, *, budget: float | None, cap: float | None) -> Any:
    import uuid

    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import SpendLedger

    return SpendLedger.open(
        AnswerCache(tmp_path / "answers.db"),
        uuid.uuid4().hex,
        provider="groq",
        model="qwen/qwen3.8-27b",
        usd_per_1m_in=0.8,
        usd_per_1m_out=4.0,
        prices_read_on="2026-09-30",
        budget_usd=budget,
        cap_usd=cap,
        reserve_usd=0.0,
        call_usd=0.001,
    )


def test_a_typed_tuning_budget_only_goes_up_and_keeps_the_rescores_share(
    tmp_path: Path,
) -> None:
    ledger = _budgeted_ledger(tmp_path, budget=1.0, cap=0.9)
    top_up = cli_module._tuning_top_up(ledger)
    assert top_up is not None

    moved, said = top_up.raise_to(0.5)
    assert not moved
    assert said == (
        "the tuning budget is $1 and can only go up while the run runs; type a higher one, e.g. "
        '"tuning $2"'
    )
    assert ledger.budget() == 1.0

    moved, said = top_up.raise_to(2.0)
    assert moved
    assert said == (
        "tuning budget is now $2 ($0.00 spent so far); it holds from the session's next cell on"
    )
    assert ledger.cap() == pytest.approx(1.9)
    assert top_up.short is not None
    assert top_up.short() is None


def test_the_tuning_ask_says_why_the_run_stopped_and_how_to_go_on(tmp_path: Path) -> None:
    ledger = _budgeted_ledger(tmp_path, budget=1.0, cap=1.0)
    top_up = cli_module._tuning_top_up(ledger)
    assert top_up is not None
    ledger.stop("tuning_budget", "the tuning budget of $1 cannot pay for another call")

    assert top_up.ask() == (
        'the tuning budget of $1 cannot pay for another call. Type "tuning $N" to raise it '
        'and go on from here, or "stop" to end the run with its best so far; the clocks are '
        "suspended while this waits."
    )


def test_a_run_with_no_tuning_budget_says_there_is_none_to_raise(tmp_path: Path) -> None:
    """Read as a tuning line, never sent to the Supervisor as a steer."""
    assert cli_module._tuning_top_up(None) is None
    top_up = cli_module._tuning_top_up(_budgeted_ledger(tmp_path, budget=None, cap=None))
    assert top_up is not None

    assert top_up.read("tuning $5") == (
        "this run has no tuning budget to raise: it was started without --tuning-budget, or "
        "its model has no API fees"
    )
    assert top_up.moves == 0


def test_a_raise_the_db_would_not_take_is_said_and_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _budgeted_ledger(tmp_path, budget=1.0, cap=0.9)
    top_up = cli_module._tuning_top_up(ledger)
    assert top_up is not None
    monkeypatch.setattr(ledger._cache, "write", lambda *a, **kw: "is locked")

    said = top_up.read("tuning $2")

    assert said == (
        "the raise was not saved (the answer cache is locked); the tuning budget is still $1. "
        "Type it again"
    )
    assert top_up.moves == 0
    assert (ledger.budget(), ledger.cap()) == (1.0, 0.9)


def test_the_cli_hands_the_loop_a_tuning_top_up_that_moves_the_runs_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.agent_loop import TuningTopUp

    result, built = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--tuning-budget", "5"], env=_GROQ_KEY
    )
    assert result.exit_code == 0, result.output
    top_up = built["loop"]["tuning_top_up"]
    assert isinstance(top_up, TuningTopUp)
    run = built["loop"]["target"]._run
    before = _row(tmp_path, run)

    assert top_up.read("tuning $9") is not None

    after = _row(tmp_path, run)
    assert (before["budget_usd"], after["budget_usd"]) == (5.0, 9.0)
    assert after["cap_usd"] == pytest.approx(before["cap_usd"] + 4.0)


def test_an_ollama_run_hands_the_loop_a_top_up_with_nothing_to_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built = _prompt_run(tmp_path, monkeypatch, [])
    assert result.exit_code == 0, result.output
    top_up = built["loop"]["tuning_top_up"]

    assert top_up is not None
    assert top_up.read("tuning $5").startswith("this run has no tuning budget to raise")


def test_a_serving_budget_is_refused_on_a_paid_prompt_run_with_no_live_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpriced is never refused by the wall, so with no live price the wall would hold
    nothing; the run is refused as --tuning-budget is."""
    result, _ = _prompt_run(
        tmp_path, monkeypatch, [*_LLAMA, "--serving-budget", "50"], env=_GROQ_KEY
    )
    assert (
        "no live price for llama-3.3-70b on groq: the test pages do not list llama-3.3-70b on "
        "groq. --serving-budget cannot price a prompt run without one. Drop --serving-budget, "
        "or pick a model its provider's page lists"
    ) in _refused(result, tmp_path)


def test_a_price_page_that_did_not_answer_says_to_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import api_prices

    def down(provider: str, model: str, **_: Any) -> Any:
        raise api_prices.PageUnreadable("console.groq.com did not answer (ConnectError)")

    monkeypatch.setattr(api_prices, "read", down)
    result, _ = _prompt_run(tmp_path, monkeypatch, [*_QWEN, "--tuning-budget", "5"], env=_GROQ_KEY)
    assert (
        "no live price for qwen/qwen3.8-27b on groq: console.groq.com did not answer "
        "(ConnectError). --tuning-budget cannot count dollars without one. Run again when the "
        "page answers, or drop --tuning-budget"
    ) in _refused(result, tmp_path)


def test_a_regional_host_has_no_live_price() -> None:
    """The page prices the public host; a regional one bills more."""
    from iterate.llm import factory

    eu = factory.Provider("openai", base_url="https://eu.api.openai.com/v1", api_key="k")
    row, why = cli_module._live_price(eu, "gpt-4o-mini", task="t")

    assert row is None
    assert str(why) == (
        "its page prices https://api.openai.com/v1, not https://eu.api.openai.com/v1, which "
        "can bill more"
    )
    public = factory.Provider("openai", base_url="https://api.openai.com/v1", api_key="k")
    assert cli_module._live_price(public, "gpt-4o-mini", task="t")[0] is not None


# ─── every score of every try, through the real loop ─────────────────────────


class _Models:
    """Every model a run asks, each request kept as it was sent beside the first tool it
    offers. A coder session runs the next of ``sessions``, a cell a turn, and finishes; a
    cell that is a function is called instead. A ``--spec`` run is proposed the next of
    them. The model under test gives each record the word of the column its prompt says to
    read, ``trap`` where it names none."""

    model = "fake"
    _SAYS: ClassVar[dict[str, dict[str, Any]]] = {
        "review_experiment": {"leak": False, "mirage": False},
        "summarize_experiment": {"takeaway": "one more column", "what_helped": ["the column"]},
        "route_message": {"kind": "question"},
        "read_notebook": {"iteration": 1},
        "plan_queries": {"queries": ["spam"]},
    }

    def __init__(self, *sessions: Any) -> None:
        self._sessions = sessions
        self._begun = 0
        self._cells: list[Any] = []
        self.asked: list[tuple[str, str]] = []

    def chat(self, messages: list[Message], *, tools: list[ToolSpec], **_: Any) -> ChatResponse:
        sent = [[m.model_dump(mode="json") for m in messages], [vars(t) for t in tools]]
        self.asked.append((tools[0].name, json.dumps(sent)))
        name, args = self._reply(tools[0].name, messages)
        call = ToolCall(id="1", name=name, arguments=args)
        return ChatResponse(model=self.model, tool_calls=[call])

    def _reply(self, tool: str, messages: list[Message]) -> tuple[str, dict[str, Any]]:
        if tool == "plan_next":
            return tool, {
                "title": f"try {self._begun % len(self._sessions) + 1}",
                "brief": "next: one more column",
                "want_research": True,
                "read_runs": ["00000001"],
            }
        if tool == "propose_candidate":
            return tool, {"model": self._next()}
        if tool == "answer":
            named = re.search(r"Read (\w+)", str(messages[0].content))
            record = dict(line.split(": ") for line in str(messages[-1].content).splitlines())
            return tool, {"value": record[named.group(1) if named else "trap"]}
        if tool != "run_cell":
            return tool, self._SAYS[tool]
        if not any(m.role == "assistant" for m in messages):
            self._cells = list(self._next())
        cell = self._cells.pop(0) if self._cells else None
        if callable(cell):
            cell()
        return (tool, {"code": cell}) if isinstance(cell, str) else ("finish", {})

    def _next(self) -> Any:
        self._begun += 1
        return self._sessions[(self._begun - 1) % len(self._sessions)]


def _spam_files(folder: Path) -> tuple[Path, Path]:
    """Sixty training rows and twelve held out, three of them spam. ``trap`` is the label in
    training and the other label in the holdout, so the baseline gets every row wrong.
    ``few`` and ``many`` are what two tries answer: ``few`` finds one spam and calls no ham
    spam, ``many`` finds all three and calls three ham spam."""
    fit, held = ["spam", "ham"] * 30, ["spam"] * 3 + ["ham"] * 9
    train, holdout = folder / "fit.csv", folder / "held.csv"
    pd.DataFrame({"trap": fit, "few": "ham", "many": "ham", "y": fit}).to_csv(train, index=False)
    pd.DataFrame(
        {
            "trap": ["ham"] * 3 + ["spam"] * 9,
            "few": ["spam"] + ["ham"] * 11,
            "many": ["spam"] * 6 + ["ham"] * 6,
            "y": held,
        }
    ).to_csv(holdout, index=False)
    return train, holdout


def _submits(column: str) -> str:
    return f"X_holdout[{column!r}].to_csv('predictions.csv', index=False, header=False)"


def _asks(column: str) -> str:
    return f"submit(Prompt(BASE.system + ' Read {column}.', BASE.user_template))"


def _rows_of(csv_file: Path) -> list[dict[str, str]]:
    import csv

    with csv_file.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


_IS_IT_SPAM = ("--task", "Is it spam?", "--target-model", "fake")


def _the_real_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    models: _Models,
    *flags: str,
    numbers: bool = False,
) -> tuple[Any, Path]:
    """`iterate run` on the spam rows with its loop, roles and coder real, the cells run in
    this process, and the run's folder. ``numbers`` writes the labels as 1 for spam and 0."""
    import itertools

    from iterate.adapters.compute import kernel as kernel_module
    from iterate.config import get_settings
    from iterate.llm import factory
    from tests.unit.prompt_fixtures import InProcessKernel, keep_import_hooks

    train, holdout = _spam_files(tmp_path)
    for file in (train, holdout) if numbers else ():
        file.write_text(file.read_text().replace("spam", "1").replace("ham", "0"))
    kernels = itertools.count()
    for build in ("build_client", "build_target_client"):
        monkeypatch.setattr(factory, build, lambda *a, **kw: models)
    monkeypatch.setattr(
        kernel_module,
        "LocalKernel",
        lambda **kw: InProcessKernel(tmp_path / f"kernel-{next(kernels)}"),
    )
    keep_import_hooks(monkeypatch)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                *["run", "--train", str(train), "--holdout", str(holdout), "--target", "y"],
                *["--memory", str(tmp_path / "m.db"), "--no-research", "--notebooks", "none"],
                *["--plain", *flags],
            ],
        )
    finally:
        get_settings.cache_clear()
    (folder,) = (tmp_path / "runs").iterdir()
    return result, folder


@pytest.mark.parametrize(
    ("picked", "winner", "score"), [("f1 of ham", "1", 0.9), ("f1 of spam", "2", 0.6667)]
)
def test_a_picked_label_picks_the_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, picked: str, winner: str, score: float
) -> None:
    """Try 1 is best at ham (0.9 against 0.8) and try 2 at spam (0.6667 against 0.5)."""
    models = _Models([_submits("few")], [_submits("many")])

    result, folder = _the_real_run(
        tmp_path, monkeypatch, models, "--metric", picked, "--max-iterations", "2"
    )

    assert result.exit_code == 0, result.output
    assert f"best: try {winner} ({picked} = {score:.4f}" in _plain(result.output)
    marks = {row["iter"]: row["mark"] for row in _rows_of(folder / "leaderboard.csv")}
    assert marks == {"base": "", "1": "", "2": "", winner: "best"}
    best = json.loads((folder / "best.json").read_text())
    assert (best["description"], best["metric"]) == (f"try {winner}", picked)
    assert best["score"] == pytest.approx(score, abs=1e-4)


# What a session was handed, a line a file.
_FILES = (
    "import hashlib, pathlib\n"
    "for file in sorted(pathlib.Path().iterdir()):\n"
    "    print(file, hashlib.sha256(file.read_bytes()).hexdigest())"
)
_PLANTED = "7373737373"
_TRIES: dict[str, tuple[Any, ...]] = {
    "table": ([_submits("few")], [_FILES, _submits("many")]),
    # The first is thrown out: the file is not what the model said.
    "prompt": (
        [_asks("few"), "open('predictions.csv', 'w').write('ham\\n' * 12)"],
        [_asks("few")],
        [_FILES, _asks("many")],
    ),
    "spec": (
        "NoSuchModel",
        "sklearn.linear_model.LogisticRegression",
        "sklearn.tree.DecisionTreeClassifier",
    ),
}
_LOOP_ROLES = {
    *("plan_next", "run_cell", "review_experiment", "summarize_experiment"),
    *("route_message", "read_notebook", "plan_queries"),
}


def _planted(result: ExperimentResult) -> ExperimentResult:
    """The result with every kept answer, and every score but the main one, swapped for the
    planted word."""
    from iterate.core import codegen

    if result.metrics is None:
        return result
    main = result.metrics.primary
    values = {k: v if k == main else float(_PLANTED) for k, v in result.metrics.values.items()}
    answers = [_PLANTED] * len(json.loads(result.artifacts[codegen.ANSWERS_JSON]))
    return result.model_copy(
        update={
            "metrics": result.metrics.model_copy(update={"values": values}),
            "artifacts": {**result.artifacts, codegen.ANSWERS_JSON: json.dumps(answers)},
        }
    )


def _two_runs(
    kind: str,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    each: Callable[[ExperimentResult], ExperimentResult],
) -> tuple[list[tuple[str, str]], Any]:
    """Two runs of one kind on one memory, so the second is told of the first: every request
    they made, and the second run. ``each`` is handed every result as it is made. The
    folder, the ids and the dates are the same in every call."""
    import itertools
    import shutil
    import uuid
    from datetime import UTC, datetime, timedelta

    from iterate.adapters.compute.local import LocalExecutor
    from iterate.adapters.data.tabular import load_split
    from iterate.core import codegen
    from iterate.core import memory as memory_module
    from iterate.core.agent_loop import run_supervised
    from iterate.core.coder import CodingAgent
    from iterate.core.critic import Critic
    from iterate.core.interactive import RunController
    from iterate.core.orchestrator import Orchestrator
    from iterate.core.proposer import Proposer
    from iterate.core.researcher import Researcher
    from iterate.core.summarizer import Summarizer
    from iterate.core.supervisor import Supervisor
    from iterate.core.terminator import MaxIterations
    from iterate.llm import factory
    from iterate.targets.model import ModelTarget
    from iterate.targets.prompt import PromptTarget
    from tests.unit.prompt_fixtures import InProcessKernel

    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    ids, days, kernels = itertools.count(1), itertools.count(), itertools.count()
    dataset = load_split(*_spam_files(folder), target="y")
    models, until = _Models(*_TRIES[kind]), MaxIterations(len(_TRIES[kind]))
    metric, family = "f1 of spam", "prompt" if kind == "prompt" else "tabular"
    session: dict[str, Any] = {}
    target: Any = ModelTarget(dataset, metric=metric)
    if kind == "prompt":
        target = PromptTarget(
            dataset,
            metric=metric,
            task="Is it spam?",
            target_backend="ollama",
            target_model="fake",
            cache_path=folder / "answers.db",
            run=None,
            max_workers=1,
        )
        session = {
            "preamble": target.session_preamble(),
            "extra_inputs": {codegen.META_JSON: target.meta_json()},
            "floor_cell": codegen.prompt_fallback_baseline(),
        }
    db = memory_module.SqliteMemory(folder / "m.db")

    def loop() -> Any:
        chat = RunController()

        def typed(event: str, _: Any) -> None:
            if event == "score":
                chat.submit_line("how did that try do?")

        chat.on_event = typed
        judge: dict[str, Any] = {"metric": metric, "direction": "maximize", "family": family}
        return run_supervised(
            target=target,
            dataset=dataset,
            supervisor=Supervisor(models, metric=metric, family=family),
            make_coder=lambda: CodingAgent(
                models,
                InProcessKernel(folder / f"kernel-{next(kernels)}"),
                metric=metric,
                controller=chat,
                install=False,
                family=family,
                **session,
            ),
            terminator=until,
            memory=db,
            data_summary="the rows",
            summarizer=Summarizer(models, metric=metric),
            researcher=Researcher(models, sources=[], **judge),
            critic=Critic(models, **judge),
            controller=chat,
            family=family,
        )

    def spec() -> Any:
        return Orchestrator(
            target,
            Proposer(models),
            LocalExecutor(),
            until,
            db,
            data_summary="the rows",
            baseline_model="HistGradientBoostingClassifier",
        ).run()

    with monkeypatch.context() as patched:
        patched.setattr(memory_module, "uuid4", lambda: uuid.UUID(int=next(ids) << 96))
        patched.setattr(
            memory_module, "_now", lambda: datetime(2026, 1, 1, tzinfo=UTC) + timedelta(next(days))
        )
        patched.setattr(factory, "build_client", lambda *a, **kw: models)
        for home, name in ((codegen, "score_predictions"), (target, "baseline"), (target, "run")):
            made = getattr(home, name)
            patched.setattr(home, name, lambda *a, made=made, **kw: each(made(*a, **kw)))
        _, ran = [spec() if kind == "spec" else loop() for _ in range(2)]
    return models.asked, ran


@pytest.mark.parametrize(
    ("kind", "roles"),
    [
        ("table", _LOOP_ROLES),
        ("prompt", {*_LOOP_ROLES, "answer"}),
        ("spec", {"propose_candidate"}),
    ],
    ids=["table", "prompt", "spec"],
)
def test_no_model_reads_a_kept_answer_or_a_label_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, roles: set[str]
) -> None:
    """The same runs twice, the second time with a planted word in the place of every kept
    answer and every score but the main one: no model may be sent another byte. A try that
    failed, or was thrown out, keeps no answers."""
    from iterate.core import codegen
    from tests.unit.prompt_fixtures import keep_import_hooks

    keep_import_hooks(monkeypatch)
    asked, _ = _two_runs(kind, tmp_path / "run", monkeypatch, lambda result: result)
    again, ran = _two_runs(kind, tmp_path / "run", monkeypatch, _planted)

    assert {role for role, _ in asked} == roles
    tries = [exp.result for exp in ran.history]
    held = [result for result in tries if codegen.ANSWERS_JSON in result.artifacts]
    assert held == [result for result in tries if result.metrics is not None]
    assert len(held) == 2
    assert all(_PLANTED in str(result) for result in held)
    for before, after in zip(asked, again, strict=True):
        assert after == before
        assert _PLANTED not in after[1]


@pytest.mark.parametrize(
    ("task", "flags", "why"),
    [
        (
            None,
            ["--metric", "f1 of Toxic"],
            "--metric: no row of 'label' is labelled 'Toxic'; its labels are clean (20), toxic (10)",
        ),
        (
            "say whether the comment is toxic",
            [*_QWEN, "--tuning-budget", "5", "--metric", "f1 of Toxic"],
            "--metric: no row of 'label' is labelled 'Toxic'; its labels are clean (20), toxic (10)",
        ),
        (
            None,
            ["--metric", "accuracy of toxic"],
            "accuracy is not about one label, so there is none to pick",
        ),
        (
            None,
            ["--metric", "f1 of "],
            'no label after "of"; name the one to score, as in --metric "f1 of ironic"',
        ),
        (
            None,
            ["--metric", "rmse"],
            "--metric: rmse scores numbers, and 'label' has 2 text labels",
        ),
        (
            "say whether the comment is toxic",
            [*_QWEN, "--metric", "mae"],
            "--metric: mae scores numbers, and 'label' has 2 text labels",
        ),
        (
            "say whether the comment is toxic",
            [*_QWEN, "--metric", "f1 of toxic", "--average", "macro"],
            "--average macro scores every label and 'f1 of toxic' scores one; drop one of the two",
        ),
    ],
    ids=[
        "table",
        "prompt",
        "a-score-of-no-label",
        "no-label",
        "a-score-of-numbers",
        "a-score-of-numbers-on-a-prompt",
        "every-label-and-one",
    ],
)
def test_a_wrong_label_stops_before_anything_is_archived_or_paid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str | None, flags: list[str], why: str
) -> None:
    under_test = _ProbeClient()

    result, built = _prompt_run(
        tmp_path, monkeypatch, flags, env=_GROQ_KEY, task=task, probe_client=under_test
    )

    assert why in _refused(result, tmp_path)
    assert result.exit_code == 2
    assert built["harness"] is None
    assert under_test.requests == []


def _two_files(tmp_path: Path, train: list[Any], held: list[Any]) -> list[str]:
    for name, labels in (("train.csv", train), ("held.csv", held)):
        rows = [f"{name} comment {i},{label}" for i, label in enumerate(labels)]
        (tmp_path / name).write_text("\n".join(["text,label", *rows]))
    return ["--train", "train.csv", "--holdout", "held.csv"]


@pytest.mark.parametrize(
    ("task", "train", "held", "flags", "why"),
    [
        (
            None,
            ["a", "b", "c"] * 8,
            ["a", "b"] * 4,
            [],
            "--metric: the holdout holds 2 of the 3 training labels, so it would be scored as "
            "two; add holdout rows of the missing ones, or score one label, as in --metric "
            '"f1 of b"',
        ),
        (
            "grade it",
            ["fine", "rude"] * 8,
            ["fine"] * 39 + ["rude"],
            ["--loop-holdout", "5"],
            "--metric: none of the 5 holdout rows the loop scores is 'rude', the label f1 scores "
            "when none is picked; raise --loop-holdout or leave it out",
        ),
        (
            "grade it",
            [7, 10] * 8,
            [5, 10] * 4,
            [],
            "--metric: no training rows hold '5', the label f1 scores when none is picked, so it "
            'cannot be learned. Pick one: --metric "f1 of 10"',
        ),
        (
            None,
            ["a", "b", "c"] * 8,
            ["a", "b", "c"] * 3,
            ["--average", "binary"],
            "--average: binary needs two labels and the holdout holds 3; leave it out, or score "
            'one label, as in --metric "f1 of c"',
        ),
        (
            "grade it",
            ["a", "b", "c"] * 8,
            ["a", "b", "c"] * 3,
            ["--average", "binary"],
            "--average: binary needs two labels and the holdout holds 3; leave it out, or score "
            'one label, as in --metric "f1 of c"',
        ),
    ],
    ids=[
        "a-table-short-of-a-label",
        "a-label-the-loop-leaves-out",
        "a-prompt-sorts-numbers-as-words",
        "binary-on-three-labels-table",
        "binary-on-three-labels-prompt",
    ],
)
def test_a_score_these_files_cannot_give_stops_the_run_at_the_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: str | None,
    train: list[Any],
    held: list[Any],
    flags: list[str],
    why: str,
) -> None:
    files = _two_files(tmp_path, train, held)
    under_test = _ProbeClient()
    if task is not None:
        flags = [*_QWEN, *flags]

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        flags,
        env=_GROQ_KEY,
        task=task,
        data=files,
        probe_client=under_test,
    )

    assert why in _refused(result, tmp_path)
    assert result.exit_code == 2
    assert built["harness"] is None
    assert under_test.requests == []


def test_a_label_picked_on_free_text_is_refused_and_no_answer_is_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, held = ([f"{side} answer {i}" for i in range(20)] for side in ("known", "sealed"))
    files = _two_files(tmp_path, train, held)
    flags = [*_QWEN, "--allow-free-text", "--metric", "f1 of reply seven"]

    result, built = _prompt_run(tmp_path, monkeypatch, flags, env=_GROQ_KEY, data=files)

    said = _refused(result, tmp_path)
    assert (
        "--metric: 'label' has 20 different answers in 20 training rows and reads as free text, "
        "so there is no label to pick"
    ) in said
    assert "sealed answer" not in said
    assert result.exit_code == 2
    assert built["harness"] is None


@pytest.mark.parametrize("task", [None, "say whether it is toxic"], ids=["table", "prompt"])
@pytest.mark.parametrize(
    ("flags", "metric", "main"),
    [
        (
            [],
            "f1 of toxic",
            "f1 of label = toxic, the label that sorts last, because you typed f1 and no label. "
            'For the other, type: main is f1 of clean (in a script: --metric "f1 of clean").',
        ),
        (
            ["--metric", "f1 of clean"],
            "f1 of clean",
            "f1 of label = clean, as you asked.",
        ),
        (
            ["--average", "macro"],
            "f1_macro",
            "f1_macro, the average of f1 over both labels, as you asked.",
        ),
    ],
    ids=["nobody-picks", "picked", "every-label"],
)
def test_a_run_says_whose_number_it_is_and_scores_that_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    metric: str,
    main: str,
    task: str | None,
) -> None:
    """In the main line of its evals. A prompt run takes the label its task names."""
    under_test = [] if task is None else _QWEN
    result, built = _prompt_run(
        tmp_path, monkeypatch, [*under_test, *flags], env=_GROQ_KEY, task=task
    )

    assert result.exit_code == 0, result.output
    assert built["harness"] is not None
    said = " ".join(_plain(result.output).split())
    if task is not None:
        main = main.replace("the label that sorts last", "the label your task names")
    assert f" main {main} " in said
    assert "of the 6 holdout rows" not in said
    asked = "macro" if "macro" in flags else None
    for part in ("target", "coder"):
        scores_with = built["loop"][part]
        assert (scores_with._metric, scores_with._average) == (metric, asked)


@pytest.mark.filterwarnings("ignore::pandas.errors.DtypeWarning")
def test_labels_part_numbers_and_part_words_are_refused_in_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pandas reads a long file in pieces, 262,144 rows each with two columns, and gives each
    piece a type of its own."""
    rows = ["a,0", "b,1"] * (262_144 // 2)
    (tmp_path / "long.csv").write_text("\n".join(["text,label", *rows, "c,yes"]))

    result, built = _prompt_run(tmp_path, monkeypatch, [], task=None, data=["--data", "long.csv"])

    assert (
        "some labels of 'label' are numbers and some are text, such as 0 and 'yes'; write them "
        "all one way"
    ) in _refused(result, tmp_path)
    assert result.exit_code == 2
    assert built["harness"] is None


def _pictures(root: Path, count: dict[str, int], *, first: int = 0) -> Path:
    """A folder for each class, no two pictures alike."""
    from tests.unit.image_fixtures import png

    for k, (label, n) in enumerate(count.items()):
        for i in range(first, first + n):
            png(root / label / f"{label}_{i}.png", i, klass=k)
    return root


def _run_on_pictures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *flags: str) -> Any:
    from iterate.config import get_settings

    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "dot" / "runs"))
    get_settings.cache_clear()
    try:
        return runner.invoke(
            app,
            [
                *["run", "--memory", str(tmp_path / "m.db"), "--notebooks", "none", "--plain"],
                *flags,
            ],
        )
    finally:
        get_settings.cache_clear()


def test_a_pictures_label_is_checked_again_after_copies_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ant is one picture, so the one held out is a copy of a training picture. Three
    classes are left without it, enough for the rule on how many there have to be."""
    from tests.unit.image_fixtures import stub_image_run

    loop = stub_image_run(monkeypatch, tmp_path)
    folder = _pictures(tmp_path / "pets", {"ant": 5, "bee": 5, "cat": 5, "dog": 5})
    ants = sorted((folder / "ant").iterdir())
    for copy in ants[1:]:
        copy.write_bytes(ants[0].read_bytes())
    files = sorted(folder.glob("*/*.png"))
    rows = pd.DataFrame({"image": map(str, files), "label": [f.parent.name for f in files]})
    rows.to_csv(folder / "pets.csv", index=False)
    data = ["--data", str(folder / "pets.csv"), "--target", "label"]

    result = _run_on_pictures(tmp_path, monkeypatch, *data, "--metric", "f1 of ant")

    assert result.exit_code == 2, result.output
    assert "--metric: the holdout holds no 'ant', so it cannot be scored" in _plain(result.output)
    assert loop == []


def _a_picture_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *flags: str
) -> tuple[Any, Path]:
    """`iterate run` on twelve held out pictures, three of them spam, around a loop that
    hands back a baseline wrong on every one and a try that finds the spam and calls three
    ham spam. The int8 step only writes its block. The result, and the run's folder."""
    from iterate.core import agent_loop, codegen
    from iterate.core.orchestrator import RunResult
    from iterate.deliver import int8, saved_model
    from tests.unit.image_fixtures import stub_image_run

    folder = tmp_path / "dot" / "runs" / "r1"

    def loop(*, dataset: Any, **_: Any) -> RunResult:
        def scored(name: str, answers: list[str]) -> ExperimentResult:
            written = "\n".join(answers).encode()
            return codegen.score_predictions(
                dataset, written, metric="f1 of spam", experiment_id=name
            )

        truth = [str(label) for label in dataset.test_target]
        ham = [i for i, label in enumerate(truth) if label == "ham"]
        tried = Experiment(
            candidate=Candidate(
                description="try 1",
                changes={"code": "fit()", "cells": [], "recipe": {"backbone": "resnet18"}},
                rationale="r",
            ),
            target="dl-model",
            hypothesis="h",
            status="completed",
            iteration=1,
            result=scored("e1", ["spam" if i in ham[:3] else y for i, y in enumerate(truth)]),
        )
        folder.mkdir(parents=True)
        (folder / saved_model.BEST_MODEL).write_bytes(b"weights")
        return RunResult(
            baseline=scored("b", ["ham" if y == "spam" else "spam" for y in truth]),
            history=[tried],
            best=tried,
            stopped_because="supervisor",
            run_id="r1",
        )

    def make(*_: Any, record: Callable[[dict[str, Any]], None], **__: Any) -> int8.Outcome:
        record({"kept": True})
        return int8.Outcome()

    stub_image_run(monkeypatch, tmp_path)
    monkeypatch.setattr(agent_loop, "run_supervised", loop)
    monkeypatch.setattr(int8, "make", make)
    fit = _pictures(tmp_path / "fit", {"ham": 6, "spam": 6})
    held = _pictures(tmp_path / "held", {"ham": 9, "spam": 3}, first=6)
    data = ["--train", str(fit), "--holdout", str(held)]
    flags = (*data, "--metric", "f1 of spam", *flags)
    return _run_on_pictures(tmp_path, monkeypatch, *flags), folder


@pytest.mark.parametrize("kind", ["table", "pictures"])
def test_best_json_holds_the_label_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The try finds the three spam and calls three of the nine ham spam; the baseline is
    wrong on all twelve. The table is scored by the average of both labels' f1, the pictures
    by the spam's. A picture run writes the file twice, the second time with what its int8
    step did."""
    if kind == "pictures":
        result, folder = _a_picture_winner(tmp_path, monkeypatch)
    else:
        models = _Models([_submits("many")])
        result, folder = _the_real_run(tmp_path, monkeypatch, models, "--max-iterations", "1")

    assert result.exit_code == 0, result.output
    said = " ".join(_plain(result.output).split())
    assert (f"the winning approach is in {folder / 'best.json'}" in said) is (kind == "table")
    best = json.loads((folder / "best.json").read_text())
    assert ("int8" in best) is (kind == "pictures")
    assert best["records"] == 12
    assert best["metrics"] == {
        **{"f1 of spam": 0.6667, "precision of spam": 0.5, "recall of spam": 1.0},
        **{"f1 of ham": 0.8, "precision of ham": 1.0, "recall of ham": 0.6667},
        "accuracy": 0.75,
        **({"f1_macro": 0.7333} if kind == "table" else {}),
    }
    nothing = {"found": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "too_few": True}
    assert best["by_label"] == {
        "ham": {
            **{"records": 9, "said": 6, "found": 6, "too_few": True},
            **{"precision": 1.0, "recall": 0.6667, "f1": 0.8},
        },
        "spam": {
            **{"records": 3, "said": 6, "found": 3, "too_few": True},
            **{"precision": 0.5, "recall": 1.0, "f1": 0.6667},
        },
    }
    assert best["baseline"]["by_label"] == {
        "ham": {"records": 9, "said": 3, **nothing},
        "spam": {"records": 3, "said": 9, **nothing},
    }
    assert best["baseline"]["metrics"]["accuracy"] == 0.0


def test_a_table_that_cannot_be_worked_out_never_costs_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.deliver import leaderboard

    def broken(*_: Any) -> Any:
        raise RuntimeError("no such label")

    monkeypatch.setattr(leaderboard, "label_scores", broken)

    result, folder = _the_real_run(
        tmp_path, monkeypatch, _Models([_submits("many")]), "--max-iterations", "1"
    )

    assert result.exit_code == 0, result.output
    said = _plain(result.output)
    assert "1 try 1 ← best 0.7333 +0.7333 0.6667 0.7500 0.5000 1.0000" in said
    assert "the scores of the labels could not be worked out: no such label" in said
    rows = _rows_of(folder / "leaderboard.csv")
    assert [(row["iter"], row["mark"], row["accuracy"]) for row in rows] == [
        ("base", "", "0.0"),
        ("1", "best", "0.75"),
    ]
    best = json.loads((folder / "best.json").read_text())
    assert (best["records"], best["metrics"]["accuracy"]) == (12, 0.75)
    assert "by_label" not in best


@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        # Half of an emoji in a title a model wrote.
        UnicodeEncodeError("utf-8", "\ud83d", 0, 1, "surrogates not allowed"),
    ],
    ids=["a full disk", "a letter utf-8 has no bytes for"],
)
def test_files_that_cannot_be_written_never_cost_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    from iterate.deliver import leaderboard

    def broken(*_: Any) -> Any:
        raise error

    monkeypatch.setattr(leaderboard, "write", broken)

    result, folder = _the_real_run(
        tmp_path, monkeypatch, _Models([_submits("many")]), "--max-iterations", "1"
    )

    assert result.exit_code == 0, result.output
    said = _plain(result.output)
    assert f"the leaderboard files were not written: {error}" in said
    assert "1 try 1 ← best 0.7333 +0.7333" in said
    assert "every score of every try" not in said
    assert "by_label" in json.loads((folder / "best.json").read_text())


def _said_and_failed(result: Any) -> str:
    """What a run that lost a file said: its exit code is 1, and no traceback ended it."""
    assert isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 1
    return " ".join(_plain(result.output).split())


@pytest.mark.parametrize("kind", ["table", "pictures"])
def test_an_output_that_cannot_be_written_never_costs_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    (tmp_path / "taken").write_text("a file")
    output = ("--output", str(tmp_path / "taken" / "model"))
    if kind == "pictures":
        result, folder = _a_picture_winner(tmp_path, monkeypatch, *output)
    else:
        models = _Models([_submits("many")])
        result, folder = _the_real_run(
            tmp_path, monkeypatch, models, "--max-iterations", "1", *output
        )

    said = _said_and_failed(result)
    lost = {"table": ["best.json"], "pictures": ["the network", "best.json"]}[kind]
    assert re.findall(r"(best\.json|the \w+) (?:was|were) not written: \[Errno", said) == lost
    score, best = {
        "table": ("0.7333", "f1_macro=0.7333"),
        "pictures": ("0.6667", "f1 of spam = 0.6667"),
    }[kind]
    assert f"← best {score} +{score}" in said
    assert f"({best}, +{score} vs baseline)" in said
    if kind == "pictures":
        kept = f"it is still at {folder / 'best_model.pt'} best.json was not written"
        assert kept in said
        assert (folder / "best_model.pt").read_bytes() == b"weights"


def test_a_photo_report_that_cannot_be_copied_never_costs_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("iterate.cli._copy_report", full)
    result, folder = _a_picture_winner(tmp_path, monkeypatch)

    said = _said_and_failed(result)
    assert "monitor.json was not written: [Errno 28] No space left on device" in said
    assert "← best 0.6667 +0.6667" in said
    assert "it is still at" not in said
    assert "load it: from iterate.vision import load" in said
    assert (folder / "best.json").is_file()


def test_a_spec_winner_that_cannot_be_written_never_costs_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "taken").write_text("a file")
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    monkeypatch.chdir(tmp_path)
    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LogisticRegression")
    flags = ["--spec", "--output", str(tmp_path / "taken" / "m.joblib"), "--memory", "m.db"]

    result = runner.invoke(app, ["run", "--data", "d.csv", "--target", "churn", *flags])

    said = _said_and_failed(result)
    assert re.findall(r"(best\.json|the model) was not written: \[Errno", said) == [
        "the model",
        "best.json",
    ]
    assert "load it:" not in said
    assert "best: winner sklearn.linear_model.LogisticRegression (f1" in said


@pytest.mark.parametrize("what", ["prompts.yaml", "the notebooks"])
@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        UnicodeEncodeError("utf-8", "\ud83d", 0, 1, "surrogates not allowed"),
    ],
    ids=["a full disk", "a letter utf-8 has no bytes for"],
)
def test_a_prompt_or_a_notebook_that_cannot_be_written_never_costs_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str, error: Exception
) -> None:
    from iterate.deliver import notebook, prompt_record

    def broken(*_: Any, **__: Any) -> Any:
        raise error

    home, name = (prompt_record, "write") if what == "prompts.yaml" else (notebook, "save_notebook")
    monkeypatch.setattr(home, name, broken)
    flags = ("--max-iterations", "1", "--notebooks", "best", *_IS_IT_SPAM)

    result, folder = _the_real_run(tmp_path, monkeypatch, _Models([_asks("many")]), *flags)

    said = _said_and_failed(result)
    assert f"{what} {'was' if what == 'prompts.yaml' else 'were'} not written: {error}" in said
    assert said.count("not written") == 1
    assert "1 try 1 ← best 0.7333 +0.7333" in said
    assert ("prompts written to" in said) == (what != "prompts.yaml")
    assert (folder / "prompts.yaml").exists() == (what != "prompts.yaml")
    assert (folder / "best.ipynb").exists() == (what == "prompts.yaml")


def test_a_ctrl_c_while_the_winner_is_rescored_keeps_the_loops_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.targets.prompt import PromptTarget

    def pressed(self: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(PromptTarget, "baseline", pressed)
    flags = [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"]

    result, _ = _prompt_run(tmp_path, monkeypatch, flags, env=_GROQ_KEY, winner_prompt={})

    assert result.exit_code == 0, result.output
    said = " ".join(_plain(result.output).split())
    assert "final re-score stopped by Ctrl-C; keeping the loop score" in said
    assert "Run summary" in said
    written = _prompts_yaml(tmp_path)
    assert written["versions"]
    assert not {"best_score_on_full_holdout", "full_holdout"} & set(written)


class _Exited(SystemExit):
    pass


def _keys(monkeypatch: pytest.MonkeyPatch, *, screen: bool = False) -> dict[int, Any]:
    """A run on a terminal whose signal handlers are kept here, and which leaves by raising
    where it would end the process. ``screen``: it opens the full screen, stood in for by one
    that only runs the loop."""
    import os
    import signal
    import sys

    from iterate.ui import tui

    handlers: dict[int, Any] = {}

    def owns() -> bool:
        # The runner puts its own stdout in place once the command has started.
        monkeypatch.setattr(sys.stdout, "isatty", lambda: screen)
        return True

    def exit_now(code: int) -> None:
        raise _Exited(code)

    monkeypatch.setattr(cli_module, "_stdin_owns_tty", owns)
    monkeypatch.setattr(cli_module, "_offer_setup_on_a_first_run", lambda: None)
    monkeypatch.setattr(tui, "run_in_tui", lambda loop, chat, **_: loop())
    monkeypatch.setattr(signal, "signal", handlers.__setitem__)
    monkeypatch.setattr(os, "_exit", exit_now)
    return handlers


def _first(monkeypatch: pytest.MonkeyPatch, home: Any, name: str, does: Any) -> None:
    """``does`` comes right before the first call of a function."""
    real = getattr(home, name)

    def called(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(home, name, real)
        does()
        return real(*args, **kwargs)

    monkeypatch.setattr(home, name, called)


def test_a_run_quit_while_its_baseline_is_asked_pays_for_no_more_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The full screen closes at once, with the loop's thread still inside the baseline."""
    from iterate.core.spend import SpendLedger
    from iterate.ui import tui

    _keys(monkeypatch, screen=True)
    monkeypatch.setattr(tui, "run_in_tui", lambda loop, chat, **_: setattr(chat, "quit_now", True))
    stops: list[str] = []
    stop = SpendLedger.stop
    monkeypatch.setattr(
        SpendLedger, "stop", lambda self, code, why, **at: (stops.append(why), stop(self, code, why, **at))
    )

    result, _ = _prompt_run(tmp_path, monkeypatch, ["--yes"], plain=False)

    assert result.exit_code == 0, result.output
    assert "the run ended before anything finished" in result.output
    assert len(stops) == 1


@pytest.mark.parametrize("presses", [1, 2])
@pytest.mark.parametrize("step", ["_leaderboard", "_serving_profile", "_render_summary"])
@pytest.mark.parametrize("how", ["--plain", "the full screen", "--spec"])
def test_a_ctrl_c_once_the_tries_are_done_leaves_the_table_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, step: str, presses: int
) -> None:
    """A second one is the way out, under --plain with the table."""
    import signal

    monkeypatch.chdir(tmp_path)
    _write_tiny_csv(tmp_path / "d.csv")
    if how == "--spec":
        _stub_run_orchestrator(monkeypatch)
    else:
        _stub_run_supervised(
            monkeypatch,
            on_loop=lambda loop, result: setattr(loop["controller"], "snapshot", lambda: result),
        )
    handlers = _keys(monkeypatch, screen=how == "the full screen")

    def press() -> None:
        for _ in range(presses):
            handlers[signal.SIGINT](signal.SIGINT, None)

    _first(monkeypatch, cli_module, step, press)
    flags = ["--metric", "f1", "--no-research", "--yes", "--memory", "m.db"]
    flags += [how] if how.startswith("--") else []

    result = runner.invoke(app, ["run", "--data", "d.csv", "--target", "churn", *flags])

    tables = _plain(result.output).count("Run summary")
    quits = presses == 2 and how != "--plain"
    assert (result.exit_code, tables) == ((130, 0) if quits else (0, 1)), result.output
    assert (">> stopped" in result.output) == (presses == 2 and how == "--plain")


def test_what_was_typed_too_late_is_answered_under_the_full_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screen is gone with every answer it showed."""
    monkeypatch.chdir(tmp_path)
    _write_tiny_csv(tmp_path / "d.csv")
    chats: list[Any] = []
    _stub_run_supervised(monkeypatch, on_loop=lambda loop, _: chats.append(loop["controller"]))
    _keys(monkeypatch, screen=True)
    _first(monkeypatch, cli_module, "_let_the_table_come", lambda: chats[0].submit_line("more"))
    flags = ["--metric", "f1", "--no-research", "--yes", "--memory", "m.db"]

    result = runner.invoke(app, ["run", "--data", "d.csv", "--target", "churn", *flags])

    said = _plain(result.output)
    late = ">> the run is over, so this came too late: more"
    assert said.count(late) == 1
    assert said.index(late) < said.index("Run summary")


def test_a_ctrl_c_waits_for_what_a_typed_line_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cut in two, the tries would be judged by two sets of evals."""
    import signal

    handlers = _keys(monkeypatch)
    seen: list[str] = []

    def moves(loop: dict[str, Any], _: Any) -> None:
        with contextlib.suppress(KeyboardInterrupt), loop["controller"].moving():
            handlers[signal.SIGINT](signal.SIGINT, None)
            seen.append("moved")

    monkeypatch.chdir(tmp_path)
    _write_tiny_csv(tmp_path / "d.csv")
    _stub_run_supervised(monkeypatch, on_loop=moves)
    flags = ["--metric", "f1", "--no-research", "--yes", "--plain", "--memory", "m.db"]

    result = runner.invoke(app, ["run", "--data", "d.csv", "--target", "churn", *flags])

    assert result.exit_code == 0, result.output
    assert seen == ["moved"]


def test_after_the_full_screen_the_first_press_only_asks_for_the_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import signal
    import threading

    handlers, rescoring, enough = _keys(monkeypatch), threading.Event(), threading.Event()
    cli_module._let_the_table_come(rescoring, enough)
    press = handlers[signal.SIGINT]
    press(signal.SIGINT, None)
    assert enough.is_set()
    with pytest.raises(KeyboardInterrupt):
        press(signal.SIGINT, None)
    enough.clear()
    rescoring.set()
    with pytest.raises(KeyboardInterrupt):
        press(signal.SIGINT, None)
    assert not enough.is_set()


_RESCORES = [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"]
_TOKENS = {"tokens_in_per_record": 1000, "tokens_out_per_record": 10}


@pytest.mark.parametrize("how", ["typed", "Ctrl-C"])
def test_a_stop_after_the_last_try_sends_no_rescore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    import signal

    chats: list[Any] = []
    handlers = _keys(monkeypatch)

    def stop() -> None:
        if how == "typed":
            chats[0].submit_line("stop")
        else:
            handlers[signal.SIGINT](signal.SIGINT, None)

    _first(monkeypatch, cli_module, "_leaderboard", stop)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        _RESCORES,
        env=_GROQ_KEY,
        on_loop=lambda loop, _: chats.append(loop["controller"]),
        winner_prompt=_TOKENS,
        answer="toxic",
    )

    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "final re-score skipped: the run was stopped by hand; keeping the loop score" in said
    assert "re-scoring the winning prompt" not in said
    assert built["loop"]["target_calls"] == 0
    assert said.count("Run summary") == 1
    assert _prompts_yaml(tmp_path)["versions"]


@pytest.mark.parametrize("how", ["typed", "Ctrl-C"])
def test_a_stop_while_the_winner_is_rescored_still_shows_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The last try is done, and this step is the one thing left that a stop cuts."""
    import signal

    from iterate.targets.prompt import PromptTarget

    chats: list[Any] = []
    handlers = _keys(monkeypatch)

    def stops(self: Any) -> Any:
        if how == "typed":
            chats[0].submit_line("stop")
        handlers[signal.SIGINT](signal.SIGINT, None)

    def opened(loop: dict[str, Any], result: Any) -> None:
        chats.append(loop["controller"])
        chats[0].snapshot = lambda: result

    monkeypatch.setattr(PromptTarget, "baseline", stops)
    result, _ = _prompt_run(
        tmp_path, monkeypatch, _RESCORES, env=_GROQ_KEY, on_loop=opened, winner_prompt=_TOKENS
    )

    assert result.exit_code == 0, result.output
    said = _said(result)
    assert said.count("Run summary") == 1
    kept = "final re-score stopped by Ctrl-C; keeping the loop score" in said
    assert (kept, ">> stopped —" in said) == (how != "typed", how == "typed")


@pytest.mark.parametrize("how", ["typed", "Ctrl-C", "Ctrl-C twice"])
def test_a_stop_after_the_rescore_leaves_the_table_and_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    import signal

    chats: list[Any] = []
    handlers = _keys(monkeypatch)

    def opened(loop: dict[str, Any], result: Any) -> None:
        loop["operating"].at(result.run_id)
        chats.append(loop["controller"])
        chats[0].snapshot = lambda: result

    def stop() -> None:
        if how == "typed":
            chats[0].submit_line("stop")
            return
        for _ in range(2 if "twice" in how else 1):
            handlers[signal.SIGINT](signal.SIGINT, None)

    _first(monkeypatch, cli_module, "_render_summary", stop)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        _RESCORES,
        env=_GROQ_KEY,
        on_loop=opened,
        winner_prompt=_TOKENS,
        answer="toxic",
    )

    assert result.exit_code == 0, result.output
    said = _said(result)
    assert built["loop"]["target_calls"] > 0
    assert said.count("Run summary") == 1
    assert (">> stopped —" in said) == ("twice" in how)
    # The file was there before the stop.
    assert "stopped before" not in said
    assert _prompts_yaml(tmp_path)["versions"]


def test_what_a_stop_needs_is_loaded_before_the_first_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C can cut an import in two, and the next one would find half of it."""
    import sys
    from importlib import import_module

    from iterate import deliver

    names = ["cases", "leaderboard", "notebook"]
    for name in names:
        import_module(f"iterate.deliver.{name}")
        monkeypatch.delattr(deliver, name)
        monkeypatch.delitem(sys.modules, f"iterate.deliver.{name}")
    there: list[str] = []
    _keys(monkeypatch)
    _stub_run_supervised(
        monkeypatch,
        on_loop=lambda *_: there.extend(x for x in names if f"iterate.deliver.{x}" in sys.modules),
    )
    monkeypatch.chdir(tmp_path)
    _write_tiny_csv(tmp_path / "d.csv")
    flags = ["--metric", "f1", "--no-research", "--yes", "--plain", "--memory", "m.db"]

    result = runner.invoke(app, ["run", "--data", "d.csv", "--target", "churn", *flags])

    assert result.exit_code == 0, result.output
    assert there == names


def _stopped_by_a_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, *flags: str, numbers: bool = False
) -> tuple[str, Path, dict[str, str]]:
    """A run whose first try is the cell ``first``, with "stop" typed inside its second: what
    it said, its folder, and the files there were when the process ended."""
    import os

    from iterate.core import interactive

    class _Exited(SystemExit):
        pass

    left: dict[str, str] = {}

    def exit_now(code: int) -> None:
        (folder,) = (tmp_path / "runs").iterdir()
        left.update({file.name: file.read_text() for file in folder.iterdir() if file.is_file()})
        raise _Exited(code)

    chats: list[Any] = []
    controller = interactive.RunController
    monkeypatch.setattr(
        interactive, "RunController", lambda: chats.append(controller()) or chats[-1]
    )
    monkeypatch.setattr(os, "_exit", exit_now)
    _on_a_terminal(monkeypatch)
    models = _Models([first], [lambda: chats[0].submit_line("stop")])
    flags = ("--max-iterations", "3", *flags)
    result, folder = _the_real_run(tmp_path, monkeypatch, models, *flags, numbers=numbers)
    return " ".join(_plain(result.output).split()), folder, left


def _csv_rows(text: str, *names: str) -> list[tuple[str, ...]]:
    import csv

    return [tuple(row[name] for name in names) for row in csv.DictReader(text.splitlines())]


def test_a_typed_stop_writes_the_leaderboard_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopped inside its second try. What counts is what is on disk when the process ends."""
    said, folder, left = _stopped_by_a_word(tmp_path, monkeypatch, _submits("many"))

    assert _csv_rows(left["leaderboard.csv"], "iter", "mark", "accuracy") == [
        ("base", "", "0.0"),
        ("1", "best", "0.75"),
    ]
    assert _csv_rows(left["leaderboard_by_label.csv"], "iter", "label", "found") == [
        ("base", "ham", "0"),
        ("base", "spam", "0"),
        ("1", "ham", "6"),
        ("1", "spam", "3"),
    ]
    assert "1 try 1 ← best 0.7333 +0.7333" in said
    assert f"every score of every try: {folder / 'leaderboard.csv'}" in said
    assert "best.json" not in left
    line = f"stopped before best.json was written; the winner is in {tmp_path / 'm.db'}"
    assert line in said


def test_a_stopped_prompt_run_on_number_labels_counts_its_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags = (*_IS_IT_SPAM, "--notebooks", "best")
    said, _, left = _stopped_by_a_word(tmp_path, monkeypatch, _asks("many"), *flags, numbers=True)

    assert _csv_rows(left["leaderboard_by_label.csv"], "iter", "label", "said", "found") == [
        ("base", "0", "3", "0"),
        ("base", "1", "9", "0"),
        ("1", "0", "6", "6"),
        ("1", "1", "6", "3"),
    ]
    assert "prompts.yaml" not in left
    assert "best.ipynb" in left
    assert "stopped before prompts.yaml was written; the winner is in best.ipynb" in said


def test_a_stopped_run_with_no_winner_names_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said, _, _ = _stopped_by_a_word(tmp_path, monkeypatch, _submits("trap"))

    assert "no candidate beat the baseline." in said
    assert "stopped before" not in said


def test_a_stopped_prompt_run_with_no_winner_says_which_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left to finish, it writes the file whether or not a prompt won."""
    said, _, left = _stopped_by_a_word(tmp_path, monkeypatch, _asks("trap"), *_IS_IT_SPAM)

    assert "no candidate beat the baseline." in said
    assert "prompts.yaml" not in left
    assert "stopped before prompts.yaml was written >> stopped" in said


@pytest.mark.parametrize("flags", [(), ("--loop-holdout", "6")], ids=["whole", "part"])
def test_a_prompt_run_on_number_labels_counts_its_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    """The model answers in words, and the table read the labels as numbers."""
    import yaml

    flags = ("--max-iterations", "1", *_IS_IT_SPAM, *flags)
    models = _Models([_asks("many")])

    result, folder = _the_real_run(tmp_path, monkeypatch, models, *flags, numbers=True)

    assert result.exit_code == 0, result.output
    assert ("12 records answered: " in result.output) == ("--loop-holdout" in flags)
    names = ("iter", "label", "records", "said", "found")
    rows = _csv_rows((folder / "leaderboard_by_label.csv").read_text(), *names)
    whole = [("0", "9", "6", "6"), ("1", "3", "6", "3")]
    written = yaml.safe_load((folder / "prompts.yaml").read_text())
    if "--loop-holdout" in flags:
        assert [row[1:] for row in rows if row[0] == "final"] == whole
        assert sum(int(row[2]) for row in rows if row[0] == "1") == 6
        by_label = written["full_holdout"]["by_label"]
    else:
        assert rows == [
            ("base", "0", "9", "3", "0"),
            ("base", "1", "3", "9", "0"),
            *(("1", *row) for row in whole),
        ]
        by_label = written["versions"][1]["by_label"]
    assert [(k, v["records"], v["said"], v["found"]) for k, v in by_label.items()] == [
        (label, *map(int, counts)) for label, *counts in whole
    ]


def test_a_prompt_runs_fallback_is_never_the_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provider never answers one record, so the starting prompt's answers are not all
    kept, and the session that submits nothing is given the most common answer for every
    row. It finds the spam the starting prompt misses, and it is no prompt's score."""
    import yaml

    class _Silent(_Models):
        def _reply(self, tool: str, messages: list[Message]) -> tuple[str, dict[str, Any]]:
            if tool == "answer" and "few: spam" in str(messages[-1].content):
                raise RuntimeError("APIConnectionError: Connection error.")
            return super()._reply(tool, messages)

    models = _Silent(["raise RuntimeError('a broken idea')"])
    flags = ("--max-iterations", "1", *_IS_IT_SPAM)

    result, folder = _the_real_run(tmp_path, monkeypatch, models, *flags)

    assert result.exit_code == 0, result.output
    said = " ".join(_plain(result.output).split())
    assert "no candidate beat the baseline." in said
    assert "← best" not in said
    mark = "fallback: no prompt was submitted"
    assert mark in said
    rows = _csv_rows((folder / "leaderboard.csv").read_text(), "iter", "mark", "f1 of spam")
    assert [row[:2] for row in rows] == [("base", ""), ("1", mark)]
    assert float(rows[1][2]) > float(rows[0][2])
    versions = yaml.safe_load((folder / "prompts.yaml").read_text())["versions"]
    assert [(v.get("kind"), v["best"]) for v in versions] == [
        ("baseline", True),
        ("fallback", False),
    ]


def test_the_rescored_winner_is_the_final_row_and_the_top_of_prompts_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The winner says toxic to all six records of the holdout, and two of them are. The loop
    scored it on two."""
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--loop-holdout", "2", "--tuning-budget", "5"],
        env=_GROQ_KEY,
        winner_prompt={},
        answer="toxic",
    )

    assert result.exit_code == 0, result.output
    whole = _prompts_yaml(tmp_path)["full_holdout"]
    assert whole["metrics"] == {
        **{"f1 of toxic": 0.5, "precision of toxic": 0.3333, "recall of toxic": 1.0},
        **{"f1 of clean": 0.0, "precision of clean": 0.0, "recall of clean": 0.0},
        "accuracy": 0.3333,
    }
    assert [
        (label, row["records"], row["said"], row["found"])
        for label, row in whole["by_label"].items()
    ] == [("clean", 4, 0, 0), ("toxic", 2, 6, 2)]
    *_, final = _rows_of(tmp_path / ".iterate/runs/t/leaderboard.csv")
    assert (final["iter"], final["records"], final["f1 of toxic"]) == ("final", "6", "0.5")
    assert (
        "vs baseline) on the whole holdout, 6 records answered: f1 of toxic = 0.5000, the number "
        "to quote" in _plain(result.output)
    )
