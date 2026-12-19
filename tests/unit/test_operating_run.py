"""Day 11's hooks and end line, through the real run paths with fake clients: each harness
call booked to the role whose object made it and to the iteration the loop was in, each
experiment's cost_usd, the model under test never counted as the harness, the typed stop,
and the one `operating:` line at the end of a run."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import shlex
import sqlite3
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd
import pytest
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.cli import app
from iterate.core import operating
from iterate.core.agent_loop import run_supervised
from iterate.core.coder import Cell, CodingResult
from iterate.core.critic import Verdict
from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.operating import (
    CODER,
    CRITIC,
    PROPOSER,
    RECONSTRUCTOR,
    RESEARCHER,
    SETUP,
    SUMMARIZER,
    SUPERVISOR,
    Harness,
    HarnessPrice,
    OperatingStore,
    OperatingTally,
    RoleClient,
)
from iterate.core.orchestrator import Orchestrator, RunResult
from iterate.core.researcher import Findings, Researcher
from iterate.core.supervisor import SupervisorDecision, SupervisorError
from iterate.core.terminator import Composite, MaxIterations, Patience
from iterate.core.tuning import per_call_usd, small_money
from iterate.schemas.experiment import Candidate, ExperimentDigest, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, Message, ToolCall, Usage
from tests.unit import screen_fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from iterate.schemas.llm import ToolSpec

pytestmark = pytest.mark.unit

runner = CliRunner(env={"COLUMNS": "1000"})


@pytest.fixture(autouse=True)
def _a_wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """rich fixes the console's width when iterate.cli is imported, from the COLUMNS the
    shell exported then, and the runner's own COLUMNS cannot widen it. The private field,
    so the undo puts None back: the public setter would leave later tests at 80."""
    monkeypatch.setattr(cli_module.console, "_width", 1000)


_ASK = [Message(role="user", content="go")]
FREE = HarnessPrice.free()
PRICED = HarnessPrice.priced(
    0.4, 1.6, source="https://developers.openai.com/api/docs/pricing.md", read_on="2026-12-19"
)
UNPRICED = HarnessPrice.unpriced("its page could not be read")
RUN = "3f9c2a1b" + "0" * 24


# ─── fakes ───────────────────────────────────────────────────────────────────


class _Client:
    """The harness model as a role meets it. A call answers with the next ``script``
    entry, else the tool call ``replies`` names for the first tool it was offered, else
    in plain words; billed at ``usage``. ``during`` runs inside the calls it is due on."""

    def __init__(
        self,
        model: str = "h-model",
        *,
        usage: tuple[int, int] = (100, 10),
        replies: dict[str, dict[str, Any]] | None = None,
        script: list[tuple[str, dict[str, Any]]] | None = None,
        think: bool = False,
    ) -> None:
        self.model, self.usage, self.think = model, usage, think
        self.replies = dict(replies or {})
        self.script = list(script or [])
        self.during: list[Callable[[], None]] = []
        self.calls = 0

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.calls += 1
        if self.during:
            self.during.pop(0)()
        name, args = self.script.pop(0) if self.script else ("", None)
        if not name and tools:
            name = tools[0].name
            args = self.replies.get(name)
        calls = (
            [ToolCall(id=f"c{self.calls}", name=name, arguments=args)] if args is not None else []
        )
        return ChatResponse(
            model=self.model,
            content=None if calls else "ok",
            tool_calls=calls,
            usage=Usage(prompt_tokens=self.usage[0], completion_tokens=self.usage[1]),
        )


def _result(score: float) -> ExperimentResult:
    return ExperimentResult(
        experiment_id="x",
        metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize", n_samples=100),
    )


def _tally(price: HarnessPrice = FREE, *, memory_path: Path | None = None) -> OperatingTally:
    paid = price.state != "free"
    return OperatingTally(
        Harness("openai" if paid else "ollama", "openai" if paid else "ollama", "h-model", price),
        memory_path=memory_path,
    )


class _Target:
    name = "tabular-model"

    def baseline(self) -> ExperimentResult:
        return _result(0.50)


class _Supervisor:
    """Plans with one call each time; a plan that is an exception is raised after it."""

    def __init__(self, client: RoleClient, plans: list[Any]) -> None:
        self._client, self._plans = client, list(plans)

    def decide(self, **kwargs: Any) -> SupervisorDecision:
        self._client.chat(_ASK)
        plan = self._plans.pop(0)
        if isinstance(plan, BaseException):
            raise plan
        return plan  # type: ignore[no-any-return]


class _Coder:
    """``turns`` calls a session and ``looks`` an inspect; ``fail`` is raised after them."""

    def __init__(
        self,
        client: RoleClient,
        *,
        turns: int = 2,
        looks: int = 1,
        score: float = 0.6,
        fail: Exception | None = None,
    ) -> None:
        self._client, self._turns, self._looks = client, turns, looks
        self._score, self._fail = score, fail

    def run(self, **kwargs: Any) -> CodingResult:
        for _ in range(self._turns):
            self._client.chat(_ASK)
        if self._fail is not None:
            raise self._fail
        cells = [
            Cell("# preamble", "", "", None, "preamble"),
            Cell("fit(); write predictions", "ok", "", None, "agent"),
        ]
        return CodingResult(result=_result(self._score), cells=cells)

    def inspect(self, **kwargs: Any) -> str:
        for _ in range(self._looks):
            self._client.chat(_ASK)
        return "rows: 60"


class _Summarizer:
    def __init__(self, client: RoleClient) -> None:
        self._client = client

    def summarize(self, experiment: Any) -> ExperimentDigest:
        self._client.chat(_ASK)
        return ExperimentDigest()


class _Critic:
    def __init__(self, client: RoleClient) -> None:
        self._client = client

    def review(self, experiment: Any, *, previous_best: float | None = None) -> Verdict:
        self._client.chat(_ASK)
        return Verdict()


class _Researcher:
    def __init__(self, client: RoleClient) -> None:
        self._client = client

    def research(self, **kwargs: Any) -> Findings:
        self._client.chat(_ASK)
        return Findings()


class _Proposer:
    """Proposes with one call each time."""

    def __init__(self, client: RoleClient) -> None:
        self._client = client

    def propose(self, **kwargs: Any) -> Candidate:
        self._client.chat(_ASK)
        return Candidate(description="x", changes={"model": "stub.M"}, rationale="r")


class _Executor:
    """Scores the baseline 0.5 and a candidate 0.6, or fails the candidate with ``error``."""

    def __init__(self, error: str | None = None) -> None:
        self._error = error

    def execute(self, target: Any, candidate: Any = None) -> ExperimentResult:
        if candidate is not None and self._error is not None:
            return ExperimentResult(experiment_id="x", error=self._error)
        return _result(0.6 if candidate is not None else 0.5)


class _Recording:
    """A memory that keeps what each experiment's cost_usd held at the moment it was
    written."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.written: list[float | None] = []

    def record(self, run_id: str, experiment: Any, target_name: str | None = None) -> None:
        self.written.append(experiment.result.cost_usd if experiment.result else None)
        self._inner.record(run_id, experiment, target_name=target_name)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _usage(db: Path) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return conn.execute(
            "SELECT iteration, role, model, calls FROM operating_usage ORDER BY iteration, role"
        ).fetchall()
    finally:
        conn.close()


def _tables(db: Path) -> set[str]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def _a_short_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store a command builds for itself gives up on a held db at once, where a test
    holds the db on purpose: the command takes the store's default wait, so that is what
    is shortened."""
    monkeypatch.setitem(OperatingStore.__init__.__kwdefaults__, "timeout", 0.05)


def _plain(output: str) -> str:
    return " ".join("".join(ch for ch in output if ch not in "│╭╰─╮╯").split())


# ─── the end line ────────────────────────────────────────────────────────────


def _the_dec_8_run(price: HarnessPrice, model: str) -> OperatingTally:
    """153 harness calls: 1.41M tokens in, 52k out, 24 minutes."""
    paid = price.state != "free"
    tally = OperatingTally(
        Harness("openai" if paid else "ollama", "openai" if paid else "ollama", model, price)
    )
    for _ in range(152):
        tally.record(CODER, model, Usage(prompt_tokens=9_000, completion_tokens=300), 9.0)
    tally.record(SUPERVISOR, model, Usage(prompt_tokens=42_000, completion_tokens=6_400), 72.0)
    tally.at(RUN)
    return tally


def test_the_end_line_on_a_free_harness_says_no_api_fees_and_the_time_its_calls_took() -> None:
    assert cli_module._operating_line(_the_dec_8_run(FREE, "gemma4:12b")) == (
        "operating: no API fees on ollama gemma4:12b, 153 harness calls, 1.4M tokens in and "
        "52k out, 24 min in calls; by role and experiment: iterate cost 3f9c2a1b"
    )


def test_the_end_line_prices_a_paid_harness_at_the_price_read_when_it_started() -> None:
    assert per_call_usd(1_410_000, 52_000, 0.4, 1.6) == pytest.approx(0.6472)
    assert cli_module._operating_line(_the_dec_8_run(PRICED, "gpt-4.1-mini")) == (
        "operating: $0.647 on openai gpt-4.1-mini, 153 harness calls, 1.4M tokens in and 52k "
        "out; by role and experiment: iterate cost 3f9c2a1b"
    )


def test_the_end_line_with_no_live_price_counts_the_calls_and_tokens_with_no_dollars() -> None:
    assert cli_module._operating_line(_the_dec_8_run(UNPRICED, "gpt-4.1-mini")) == (
        "operating: no live price for gpt-4.1-mini on openai, 153 harness calls, 1.4M tokens "
        "in and 52k out; by role and experiment: iterate cost 3f9c2a1b"
    )


def test_a_reply_with_no_token_counts_makes_a_priced_sum_a_floor() -> None:
    tally = _the_dec_8_run(PRICED, "gpt-4.1-mini")
    tally.record(CODER, "gpt-4.1-mini", None, 1.0)
    assert cli_module._operating_line(tally) == (
        "operating: at least $0.647 on openai gpt-4.1-mini, 154 harness calls, 1.4M tokens in "
        "and 52k out; by role and experiment: iterate cost 3f9c2a1b"
    )


def test_one_failed_call_is_one_harness_call_with_its_time_and_no_tokens() -> None:
    tally = _tally()
    tally.record(SUPERVISOR, "h-model", None, 3.0, failed=True)
    tally.at(RUN)
    assert cli_module._operating_line(tally) == (
        "operating: no API fees on ollama h-model, 1 harness call, 0 tokens in and 0 out, "
        "3.0 s in calls; by role and experiment: iterate cost 3f9c2a1b"
    )


def test_no_line_with_no_tally_and_none_before_the_run_has_an_id() -> None:
    assert cli_module._operating_line(None) is None
    tally = _tally()
    tally.record(CODER, "h-model", Usage(prompt_tokens=10, completion_tokens=1), 1.0)
    assert cli_module._operating_line(tally) is None


def test_the_end_line_names_the_memory_db_only_where_iterate_cost_would_not_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command the line ends with opens the run: none for the db `iterate cost` reads
    by default, however its path is spelled, and --memory for any other, quoted for the
    shell."""
    from iterate.config import get_settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ITERATE_MEMORY_DB", raising=False)
    (tmp_path / ".iterate").mkdir()
    (tmp_path / "my runs").mkdir()
    lines: list[str | None] = []
    get_settings.cache_clear()
    try:
        for where in (tmp_path / ".iterate" / "memory.db", tmp_path / "my runs" / "m.db"):
            tally = _tally(memory_path=where)
            tally.at(RUN)
            lines.append(cli_module._operating_line(tally))
    finally:
        get_settings.cache_clear()
    tail = "; by role and experiment: iterate cost 3f9c2a1b"
    assert lines[0] is not None
    assert lines[0].endswith(tail)
    assert lines[1] is not None
    assert lines[1].endswith(f"{tail} --memory '{tmp_path}/my runs/m.db'")


@pytest.mark.parametrize(
    ("typed", "names"),
    [(None, "elsewhere/m.db"), (".iterate/memory.db", ".iterate/memory.db")],
)
def test_the_end_line_names_the_db_whenever_a_variable_names_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed: str | None, names: str
) -> None:
    """ITERATE_MEMORY_DB may be set for the run alone and gone when the command is typed,
    so the db it names is named on the line. While it is set, `iterate cost` reads the db
    it names, so a run given the built-in default by --memory has that named too. Either
    way the command the line ends with opens the run, with the variable or without."""
    from iterate.config import get_settings

    monkeypatch.setenv("ITERATE_MEMORY_DB", "elsewhere/m.db")
    _table(tmp_path)
    seen: dict[str, Any] = {}
    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--no-research", "--no-critique"],
            *(["--memory", typed] if typed is not None else []),
        ],
        loop=_every_role(seen),
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / names).is_file()
    (line,) = [said for said in result.output.splitlines() if said.startswith("operating: ")]
    command = line.partition("; by role and experiment: ")[2]
    assert command == f"iterate cost {seen['run_id'][:8]} --memory {names}"
    for exported in (True, False):
        if not exported:
            monkeypatch.delenv("ITERATE_MEMORY_DB")
        get_settings.cache_clear()
        try:
            shown = runner.invoke(app, shlex.split(command)[1:])
        finally:
            get_settings.cache_clear()
        assert shown.exit_code == 0, shown.output
        assert shown.output.startswith(f"run {seen['run_id'][:8]} · ")


def test_the_end_line_is_never_broken_at_the_width_of_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """rich breaks what it prints at the terminal's width with real line ends, which
    would cut the command the line ends with inside a long path. This line is left to the
    terminal to wrap, so a copy of it keeps the command whole."""
    where = tmp_path / ("a-folder-with-a-long-name-" * 4) / "m.db"
    where.parent.mkdir()
    tally = _tally(memory_path=where)
    tally.at(RUN)
    result = RunResult(
        baseline=_result(0.5), history=[], best=None, stopped_because="patience", run_id=RUN
    )
    monkeypatch.setattr(cli_module.console, "_width", 80)
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1", operating=tally)
    line = cli_module._operating_line(tally)
    assert line is not None
    assert line.endswith(f"iterate cost 3f9c2a1b --memory {where}")
    assert len(line) > 2 * 80
    assert line in captured.get().splitlines()


def test_the_summary_prints_the_line_after_the_stop_reason_and_before_the_verdict() -> None:
    tally = _the_dec_8_run(FREE, "gemma4:12b")
    result = RunResult(
        baseline=_result(0.5), history=[], best=None, stopped_because="patience", run_id=RUN
    )
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1", operating=tally)
    lines = [line.strip() for line in captured.get().splitlines() if line.strip()]
    said = [i for i, line in enumerate(lines) if line.startswith("operating:")]
    assert len(said) == 1
    assert (
        lines.index("stopped: patience") < said[0] < lines.index("no candidate beat the baseline.")
    )
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1")
    assert "operating:" not in captured.get()


# ─── the roles, through the places the run builds them ──────────────────────


def _table(tmp_path: Path) -> Path:
    path = tmp_path / "d.csv"
    pd.DataFrame({"feat": range(60), "churn": [i % 2 for i in range(60)]}).to_csv(path, index=False)
    return path


def _cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    *,
    loop: Callable[..., RunResult] | None = None,
    replies: dict[str, dict[str, Any]] | None = None,
) -> tuple[Any, list[_Client]]:
    """`iterate run` in a folder of its own, every harness client a `_Client` of the model
    --model names, h-model with none (a second one built for --think is named h-think),
    and the loop ``loop`` where given."""
    from iterate.config import get_settings
    from iterate.core import agent_loop
    from iterate.llm import factory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    built: list[_Client] = []

    def build(name: str, **kw: Any) -> _Client:
        think = bool(kw.get("think"))
        model = "h-think" if think else kw.get("model") or "h-model"
        built.append(_Client(model, think=think, replies=replies))
        return built[-1]

    monkeypatch.setattr(factory, "build_client", build)
    if loop is not None:
        monkeypatch.setattr(agent_loop, "run_supervised", loop)
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["run", "--plain", *argv])
    finally:
        get_settings.cache_clear()
    return result, built


def _every_role(seen: dict[str, Any]) -> Callable[..., RunResult]:
    """A loop that starts its run as the real one does and asks each role it was handed
    once, through the objects the run built; two coders are made and asked once each."""

    def loop(**kw: Any) -> RunResult:
        seen.update(kw)
        memory, tally = kw["memory"], kw["operating"]
        baseline = _result(0.5)
        run_id = memory.start_run(kw["target"].name, baseline)
        tally.at(run_id)
        tally.iteration(1)
        kw["supervisor"]._client.chat(_ASK)
        if kw.get("researcher") is not None:
            kw["researcher"].research(profile=kw["data_summary"])
        coders = (kw["make_coder"](), kw["make_coder"]())
        for coder in coders:
            coder._client.chat(_ASK)
        seen["coder_clients"] = tuple(coder._client for coder in coders)
        if kw.get("summarizer") is not None:
            kw["summarizer"]._client.chat(_ASK)
        if kw.get("critic") is not None:
            kw["critic"]._client.chat(_ASK)
        memory.finish_run(run_id, "max_iterations")
        seen["run_id"] = run_id
        return RunResult(
            baseline=baseline,
            history=[],
            best=None,
            stopped_because="max_iterations",
            run_id=run_id,
        )

    return loop


def _researched(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every Researcher, the setup pass's and the loop's, makes one call and finds nothing."""

    def research(self: Researcher, **kwargs: Any) -> Findings:
        self._client.chat(_ASK)
        return Findings()

    monkeypatch.setattr(Researcher, "research", research)


def test_every_role_the_code_path_builds_books_its_calls_to_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup Researcher before the run, then the Supervisor, the Researcher, the coder
    (one wrapper for every session), the Summarizer and the Critic in iteration 1."""
    _researched(monkeypatch)
    _table(tmp_path)
    seen: dict[str, Any] = {}
    result, built = _cli(
        tmp_path,
        monkeypatch,
        ["--data", "d.csv", "--target", "churn", "--code", "--memory", str(tmp_path / "m.db")],
        loop=_every_role(seen),
    )
    assert result.exit_code == 0, result.output
    assert len(built) == 1
    assert _usage(tmp_path / "m.db") == [
        (0, "setup", "h-model", 1),
        (1, "coder", "h-model", 2),
        (1, "critic", "h-model", 1),
        (1, "researcher", "h-model", 1),
        (1, "summarizer", "h-model", 1),
        (1, "supervisor", "h-model", 1),
    ]
    first, second = seen["coder_clients"]
    assert first is second
    assert (first.role, first.inner) == (CODER, built[0])
    assert seen["supervisor"]._client.inner is built[0]
    conn = sqlite3.connect(tmp_path / "m.db")
    row = conn.execute(
        "SELECT run_id, backend, provider, model, coder_model, think, price_state, price_reason, "
        "tuning_run, answer_cache FROM operating_runs"
    ).fetchone()
    conn.close()
    assert row == (
        seen["run_id"],
        "ollama",
        "ollama",
        "h-model",
        None,
        0,
        "free",
        "no API fees",
        None,
        None,
    )
    assert re.search(
        r"operating: no API fees on ollama h-model, 7 harness calls, 700 tokens in and 70 out, "
        rf"[0-9.]+ s in calls; by role and experiment: iterate cost {seen['run_id'][:8]}",
        _plain(result.output),
    )


def test_think_books_the_second_client_as_the_coder_and_keeps_its_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(tmp_path)
    seen: dict[str, Any] = {}
    result, built = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code", "--think"],
            *["--no-research", "--no-critique", "--memory", str(tmp_path / "m.db")],
        ],
        loop=_every_role(seen),
    )
    assert result.exit_code == 0, result.output
    assert [client.think for client in built] == [False, True]
    assert seen["coder_clients"][0].inner is built[1]
    assert _usage(tmp_path / "m.db") == [
        (1, "coder", "h-think", 2),
        (1, "summarizer", "h-model", 1),
        (1, "supervisor", "h-model", 1),
    ]
    conn = sqlite3.connect(tmp_path / "m.db")
    row = conn.execute("SELECT model, coder_model, think FROM operating_runs").fetchone()
    conn.close()
    assert row == ("h-model", "h-think", 1)


class _Wire:
    """Every harness client the real `build_client` makes, of either wire, keeping what
    it was built with; it answers in plain words."""

    built: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, **kw: Any) -> None:
        from iterate.config import get_settings

        type(self).built.append(kw)
        # Both real clients run the settings' model when given none.
        self._model = kw.get("model") or get_settings().iterate_model

    @property
    def model(self) -> str:
        return self._model

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        return ChatResponse(
            model=self._model, content="ok", usage=Usage(prompt_tokens=100, completion_tokens=10)
        )


@pytest.mark.parametrize(
    ("backend", "thinks"), [("ollama", True), ("openai", False), ("openai-compatible", False)]
)
def test_think_is_kept_with_the_run_only_where_the_coder_thinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, thinks: bool
) -> None:
    """`build_client` hands --think to Ollama alone and builds every other backend's coder
    as it builds the rest, a server you run among them, so `iterate cost` says the coder
    thinks only where it does."""
    from iterate.config import get_settings
    from iterate.core import agent_loop
    from iterate.llm import factory

    _Wire.built = []
    monkeypatch.setattr(factory, "OllamaClient", _Wire)
    monkeypatch.setattr(factory, "OpenAICompatibleClient", _Wire)
    monkeypatch.setattr(agent_loop, "run_supervised", _every_role({}))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    if backend == "openai-compatible":
        monkeypatch.setenv("ITERATE_BACKEND_URL", "http://localhost:8000/v1")
        monkeypatch.setenv("ITERATE_BACKEND_API_KEY", "k")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    _table(tmp_path)
    db = tmp_path / "m.db"
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                *["run", "--plain", "--data", "d.csv", "--target", "churn", "--metric", "f1"],
                *["--code", "--think", "--backend", backend, "--model", "gpt-4.1-mini"],
                *["--no-research", "--no-critique", "--memory", str(db)],
            ],
        )
        shown = runner.invoke(app, ["cost", "--memory", str(db)])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert [kw.get("think") for kw in _Wire.built] == ([False, True] if thinks else [None, None])
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT think, coder_model FROM operating_runs").fetchone()
    conn.close()
    assert row == ((1, "gpt-4.1-mini") if thinks else (0, None))
    assert shown.exit_code == 0, shown.output
    harness = shown.output.splitlines()[1]
    assert harness.endswith("; the coder thinks (--think)") is thinks
    assert ("--think" in harness) is thinks


_PAGE = "https://developers.openai.com/api/docs/pricing.md"


@pytest.mark.parametrize(
    ("model", "start", "end"),
    [
        (
            "gpt-4.1-mini",
            f"harness price: gpt-4.1-mini on openai, $0.4 in and $1.6 out per million tokens, "
            f"read live from {_PAGE}",
            "operating: $0.000224 on openai gpt-4.1-mini, 4 harness calls, 400 tokens in and "
            "40 out; by role and experiment: iterate cost",
        ),
        (
            "h-model",
            "harness price: no live price for h-model on openai (the test pages do not list "
            "h-model on openai); its calls and tokens are counted, with no dollars",
            "operating: no live price for h-model on openai, 4 harness calls, 400 tokens in and "
            "40 out; by role and experiment: iterate cost",
        ),
    ],
)
def test_a_paid_harness_has_its_price_read_once_at_the_start_and_kept_with_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, start: str, end: str
) -> None:
    from iterate.core import api_prices

    read: list[tuple[str, str]] = []
    pages = api_prices.read
    monkeypatch.setattr(api_prices, "read", lambda p, m, **kw: read.append((p, m)) or pages(p, m))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    _table(tmp_path)
    seen: dict[str, Any] = {}
    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--backend", "openai", "--model", model, "--no-research", "--no-critique"],
            *["--memory", str(tmp_path / "m.db")],
        ],
        loop=_every_role(seen),
    )
    assert result.exit_code == 0, result.output
    assert read == [("openai", model)]
    said = _plain(result.output)
    assert said.count("harness price:") == 1
    assert start in said
    assert f"{end} {seen['run_id'][:8]}" in said
    conn = sqlite3.connect(tmp_path / "m.db")
    row = conn.execute(
        "SELECT backend, provider, price_state, usd_per_1m_in, usd_per_1m_out, price_source, "
        "price_read_on FROM operating_runs"
    ).fetchone()
    conn.close()
    if model == "gpt-4.1-mini":
        assert row == ("openai", "openai", "priced", 0.4, 1.6, _PAGE, "2026-09-30")
    else:
        assert row == ("openai", "openai", "unpriced", None, None, None, None)


@pytest.mark.parametrize(
    ("backend", "model", "address", "row", "start", "end"),
    [
        (
            "vllm",
            "llama",
            "http://localhost:8000/v1",
            ("vllm", "vllm", "free", "no API fees"),
            None,
            "operating: no API fees on vllm llama, 4 harness calls, 400 tokens in and 40 out",
        ),
        (
            "openai-compatible",
            "llama",
            "http://localhost:8000/v1",
            ("openai-compatible", "openai-compatible", "free", "no API fees"),
            None,
            "operating: no API fees on openai-compatible llama, 4 harness calls, 400 tokens in "
            "and 40 out",
        ),
        (
            "openai-compatible",
            "gpt-4.1-mini",
            "https://api.openai.com/v1",
            ("openai-compatible", "openai", "priced", None),
            "harness price: gpt-4.1-mini on openai, $0.4 in and $1.6 out per million tokens, "
            f"read live from {_PAGE}",
            "operating: $0.000224 on openai gpt-4.1-mini, 4 harness calls, 400 tokens in and "
            "40 out",
        ),
    ],
)
def test_a_harness_addressed_by_the_environment_alone_is_priced_at_that_address(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    model: str,
    address: str,
    row: tuple[Any, ...],
    start: str | None,
    end: str,
) -> None:
    """With no --base-url the client is called at ITERATE_BACKEND_URL, so that is the
    address the price rule is given. A server on this machine has no API fees and reads
    no page; the same variable aimed at OpenAI's host is OpenAI, at its page's price, and
    the end line names it by its provider, as the price line does."""
    from iterate.core import api_prices

    read: list[tuple[str, str]] = []
    pages = api_prices.read
    monkeypatch.setattr(api_prices, "read", lambda p, m, **kw: read.append((p, m)) or pages(p, m))
    monkeypatch.setenv("ITERATE_BACKEND_URL", address)
    monkeypatch.setenv("ITERATE_BACKEND_API_KEY", "k")
    _table(tmp_path)
    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--backend", backend, "--model", model, "--no-research", "--no-critique"],
            *["--memory", str(tmp_path / "m.db")],
        ],
        loop=_every_role({}),
    )
    assert result.exit_code == 0, result.output
    said = _plain(result.output)
    if start is None:
        assert read == []
        assert "harness price" not in said
    else:
        assert read == [("openai", model)]
        assert start in said
    assert end in said
    if row[1] != backend:
        assert f"{backend} {model}" not in said
    conn = sqlite3.connect(tmp_path / "m.db")
    found = conn.execute(
        "SELECT backend, provider, price_state, price_reason FROM operating_runs"
    ).fetchone()
    conn.close()
    assert found == row


def test_a_paid_harness_with_no_model_typed_is_priced_for_the_model_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no --model and none saved, the harness's client runs the model ITERATE_MODEL
    names, and that is the model whose price is read, never the flag that was not typed."""
    from iterate.config import get_settings
    from iterate.core import agent_loop, api_prices
    from iterate.llm import factory

    read: list[tuple[str, str]] = []
    pages = api_prices.read
    monkeypatch.setattr(api_prices, "read", lambda p, m, **kw: read.append((p, m)) or pages(p, m))
    _Wire.built = []
    monkeypatch.setattr(factory, "OpenAICompatibleClient", _Wire)
    monkeypatch.setattr(agent_loop, "run_supervised", _every_role({}))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ITERATE_MODEL", "gpt-4.1-mini")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    _table(tmp_path)
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                *["run", "--plain", "--data", "d.csv", "--target", "churn", "--metric", "f1"],
                *["--code", "--backend", "openai", "--no-research", "--no-critique"],
                *["--memory", str(tmp_path / "m.db")],
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert [kw.get("model") for kw in _Wire.built] == [None]
    assert read == [("openai", "gpt-4.1-mini")]
    said = _plain(result.output)
    assert (
        "harness price: gpt-4.1-mini on openai, $0.4 in and $1.6 out per million tokens, read "
        f"live from {_PAGE}"
    ) in said
    assert "operating: $0.000224 on openai gpt-4.1-mini, 4 harness calls" in said


def test_a_free_harness_reads_no_price_and_prints_no_line_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import api_prices

    monkeypatch.setattr(api_prices, "read", lambda *a, **kw: pytest.fail("no price is read"))
    _table(tmp_path)
    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--no-research", "--no-critique", "--memory", str(tmp_path / "m.db")],
        ],
        loop=_every_role({}),
    )
    assert result.exit_code == 0, result.output
    assert "harness price" not in result.output


def test_a_write_the_db_refused_last_goes_out_when_the_command_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a_short_wait(monkeypatch)
    _table(tmp_path)
    db = tmp_path / "m.db"
    seen: dict[str, Any] = {}

    def loop(**kw: Any) -> RunResult:
        memory, tally = kw["memory"], kw["operating"]
        baseline = _result(0.5)
        run_id = memory.start_run(kw["target"].name, baseline)
        tally.at(run_id)
        tally.iteration(1)
        held = sqlite3.connect(db, isolation_level=None)
        held.execute("BEGIN EXCLUSIVE")
        kw["supervisor"]._client.chat(_ASK)
        held.execute("ROLLBACK")
        held.close()
        seen["refused"] = _usage(db)
        memory.finish_run(run_id, "max_iterations")
        return RunResult(
            baseline=baseline,
            history=[],
            best=None,
            stopped_because="max_iterations",
            run_id=run_id,
        )

    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--no-research", "--no-critique", "--memory", str(db)],
        ],
        loop=loop,
    )
    assert result.exit_code == 0, result.output
    assert seen["refused"] == []
    assert _usage(db) == [(1, "supervisor", "h-model", 1)]


class _Reconstructor:
    clients: ClassVar[list[Any]] = []

    def __init__(self, client: Any) -> None:
        type(self).clients.append(client)
        self._client = client

    def reconstruct(self, **kwargs: Any) -> Candidate:
        self._client.chat(_ASK)
        return Candidate(
            description="the notes' model",
            changes={"model": "sklearn.linear_model.LogisticRegression"},
            rationale="r",
            source="human",
        )


def test_the_spec_path_books_the_reconstructor_before_the_run_and_the_proposer_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real Orchestrator, its real Proposer answered through the harness client, and
    the experiment it records priced: 0.0 on a free harness."""
    _Reconstructor.clients = []
    monkeypatch.setattr("iterate.core.reconstructor.Reconstructor", _Reconstructor)
    _table(tmp_path)
    (tmp_path / "notes.md").write_text("we used a logistic regression", encoding="utf-8")
    proposal = {
        "model": "sklearn.tree.DecisionTreeClassifier",
        "description": "a tree",
        "rationale": "r",
    }
    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--spec"],
            *["--source", "notes.md", "--max-iterations", "1", "--memory", str(tmp_path / "m.db")],
        ],
        replies={"propose_candidate": proposal},
    )
    assert result.exit_code == 0, result.output
    assert [client.role for client in _Reconstructor.clients] == [RECONSTRUCTOR]
    assert _usage(tmp_path / "m.db") == [
        (0, "reconstructor", "h-model", 1),
        (1, "proposer", "h-model", 1),
    ]
    (experiment,) = SqliteMemory(tmp_path / "m.db").history("tabular-model")
    assert experiment.candidate.changes["model"] == "sklearn.tree.DecisionTreeClassifier"
    assert experiment.result is not None
    assert experiment.result.cost_usd == pytest.approx(0.0)
    assert "operating: no API fees on ollama h-model, 2 harness calls" in _plain(result.output)


def test_the_linker_books_its_calls_before_the_loop_and_a_failed_baseline_keeps_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.image_fixtures import stub_image_run
    from tests.unit.test_cli_run_folder import _ambiguous, _FakeLinker

    class _CountedLinker(_FakeLinker):
        script: ClassVar[list[str | None]] = ["species_code"]
        calls: ClassVar[list[dict[str, Any]]] = []
        clients: ClassVar[list[Any]] = []

        def __init__(self, client: Any) -> None:
            super().__init__(client)
            type(self).clients.append(client)

        def propose(self, inv: Any, **kwargs: Any) -> Any:
            type(self).clients[-1].chat(_ASK)
            return super().propose(inv, **kwargs)

    monkeypatch.setattr("iterate.core.linker.Linker", _CountedLinker)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "dot" / "runs"))
    entered = stub_image_run(monkeypatch, tmp_path)
    root = _ambiguous(tmp_path / "birds")
    result, _ = _cli(
        tmp_path, monkeypatch, ["--data", str(root), "--yes", "--memory", str(tmp_path / "m.db")]
    )
    assert result.exit_code == 0, result.output
    assert [client.role for client in _CountedLinker.clients] == ["linker"]
    tally = entered[0]["operating"]
    assert [(r.iteration, r.role, r.counts.calls) for r in tally.rows()] == [(0, "linker", 1)]
    # The stubbed loop's baseline failed, so the run never started: nothing is written.
    assert tally.run_id is None
    assert "operating_usage" not in _tables(tmp_path / "m.db")
    assert "operating:" not in result.output


def test_a_fake_run_that_returns_an_id_it_never_started_prints_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_cli_run import _stub_run_orchestrator, _write_tiny_csv

    monkeypatch.chdir(tmp_path)
    _write_tiny_csv(tmp_path / "d.csv")
    _stub_run_orchestrator(monkeypatch)
    result = runner.invoke(
        app,
        [
            *["run", "--data", str(tmp_path / "d.csv"), "--target", "churn", "--metric", "f1"],
            *["--spec", "--memory", str(tmp_path / "m.db")],
        ],
    )
    assert result.exit_code == 0, result.output
    assert "operating:" not in result.output


def test_what_the_user_types_inside_a_session_is_booked_to_the_supervisor(
    tmp_path: Path,
) -> None:
    """The Supervisor's answers run from inside the coder's session; each role's own
    wrapper books them to the Supervisor, where a role flag set for the session would
    have booked them to the coder."""
    from iterate.adapters.data.tabular import load_csv
    from iterate.core.coder import CodingAgent
    from iterate.core.interactive import RunController
    from iterate.core.supervisor import Supervisor
    from tests.unit.test_coder import _FakeKernel

    class _Planner(Supervisor):
        def decide(self, **kwargs: Any) -> SupervisorDecision:  # type: ignore[override]
            self._client.chat(_ASK)
            return SupervisorDecision(False, "logreg", "fit a logistic regression")

    tally = _tally()
    dataset = load_csv(_table(tmp_path), target="churn")
    controller = RunController()
    planner_model = _Client(replies={"route_message": {"kind": "question"}})
    supervisor = _Planner(RoleClient(planner_model, SUPERVISOR, tally), metric="f1")
    coder_model = _Client(script=[("run_cell", {"code": "x = 1"})] + [("finish", {})] * 6)
    coder_model.during = [lambda: controller.submit_line("why is the score low?")]
    coder = CodingAgent(
        RoleClient(coder_model, CODER, tally),
        _FakeKernel([], predictions=b"0\n" * dataset.n_test),  # type: ignore[arg-type]
        metric="f1",
        max_cells=8,
        controller=controller,
    )
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=dataset,
        supervisor=supervisor,
        make_coder=lambda: coder,
        terminator=MaxIterations(1),
        memory=InMemoryMemory(),
        data_summary="d",
        controller=controller,
        operating=tally,
    )
    assert len(result.history) == 1
    by_role = tally.by_role()
    # The plan, then the label and the answer for the line typed during the session.
    assert planner_model.calls == by_role[SUPERVISOR].calls == 3
    assert coder_model.calls == by_role[CODER].calls >= 2


# ─── the model under test is never the harness ──────────────────────────────


class _Ollama:
    """Every Ollama client `build_client` makes. The harness's, built with no settings,
    answers in plain words; the model under test's, built with its settings, answers the
    answer tool. Each side's calls are counted."""

    lock = threading.Lock()
    counted: ClassVar[dict[str, int]] = {}

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        think: bool = False,
        settings: Any = None,
    ) -> None:
        self._model, self._side = (
            model or "h-model",
            "target" if settings is not None else "harness",
        )

    @property
    def model(self) -> str:
        return self._model

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        with _Ollama.lock:
            _Ollama.counted[self._side] = _Ollama.counted.get(self._side, 0) + 1
        if self._side == "harness":
            return ChatResponse(
                model=self._model,
                content="ok",
                usage=Usage(prompt_tokens=100, completion_tokens=10),
            )
        return ChatResponse(
            model=self._model,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})],
            usage=Usage(prompt_tokens=120, completion_tokens=33),
        )


def _prompt_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> tuple[Any, dict[str, Any]]:
    """A prompt run on Ollama whose harness and model under test both come out of the
    real `build_client` (the model under test's through `build_target_client`), with a
    loop that scores the baseline, starts the run and asks three roles once each."""
    from iterate.adapters.compute.local import run_in_process
    from iterate.config import get_settings
    from iterate.core import agent_loop
    from iterate.llm import factory

    _Ollama.counted = {}
    monkeypatch.setattr(factory, "OllamaClient", _Ollama)
    lines = ["text,label"] + [
        f"comment {i},{'toxic' if i % 3 == 0 else 'clean'}" for i in range(30)
    ]
    (tmp_path / "eval.csv").write_text("\n".join(lines), encoding="utf-8")
    seen: dict[str, Any] = {}

    def loop(**kw: Any) -> RunResult:
        seen.update(kw)
        memory, tally = kw["memory"], kw["operating"]
        baseline = run_in_process(kw["target"])
        run_id = memory.start_run(kw["target"].name, baseline)
        tally.at(run_id)
        tally.iteration(1)
        kw["supervisor"]._client.chat(_ASK)
        kw["make_coder"]()._client.chat(_ASK)
        kw["summarizer"]._client.chat(_ASK)
        memory.finish_run(run_id, "max_iterations")
        return RunResult(
            baseline=baseline,
            history=[],
            best=None,
            stopped_because="max_iterations",
            run_id=run_id,
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(agent_loop, "run_supervised", loop)
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                *["run", "--data", "eval.csv", "--target", "label"],
                *["--task", "say whether the comment is toxic", "--plain"],
                *["--model", "h-model", "--target-model", "t-model"],
                *["--memory", str(tmp_path / "m.db"), *argv],
            ],
        )
    finally:
        get_settings.cache_clear()
    return result, seen


def _answer_cache(tmp_path: Path, query: str) -> Any:
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        return conn.execute(query).fetchone()
    finally:
        conn.close()


def test_the_model_under_test_is_never_counted_as_the_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tally holds the harness's calls alone, while the tuning ledger counts every
    call to the model under test. A count put inside `build_client` would book the probe
    and the baseline's records here as well."""
    result, seen = _prompt_run(tmp_path, monkeypatch, ["--metric", "f1", "--no-research"])
    assert result.exit_code == 0, result.output
    tally = seen["operating"]
    assert _Ollama.counted["harness"] == tally.totals().calls == 3
    assert {row.model for row in tally.rows()} == {"h-model"}
    (requests,) = _answer_cache(tmp_path, "SELECT SUM(requests) FROM tuning_spend")
    # The probe and every holdout record of the baseline: none in the tally, all here.
    assert requests == _Ollama.counted["target"] > 1
    assert _usage(tmp_path / "m.db") == [
        (1, "coder", "h-model", 1),
        (1, "summarizer", "h-model", 1),
        (1, "supervisor", "h-model", 1),
    ]
    said = _plain(result.output)
    assert f"tuning spend: no API fees on ollama t-model, {requests} calls" in said
    assert "operating: no API fees on ollama h-model, 3 harness calls" in said


def test_a_prompt_runs_setup_researcher_and_its_tuning_run_are_kept_with_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The metric is picked before the probe, so its calls wait for the run's id; the
    run's row names its tuning run and answer cache, where `iterate cost` reads the
    tuning spend."""
    _researched(monkeypatch)
    result, _ = _prompt_run(tmp_path, monkeypatch, [])
    assert result.exit_code == 0, result.output
    assert _usage(tmp_path / "m.db")[0] == (0, "setup", "h-model", 1)
    (token,) = _answer_cache(tmp_path, "SELECT run FROM tuning_runs")
    conn = sqlite3.connect(tmp_path / "m.db")
    row = conn.execute("SELECT tuning_run, answer_cache FROM operating_runs").fetchone()
    conn.close()
    assert row == (token, str((tmp_path / ".iterate" / "prompt-answers.db").resolve()))


# ─── iterations and cost_usd ────────────────────────────────────────────────


def _per_call(calls: int) -> float:
    return calls * per_call_usd(1_000, 100, 0.4, 1.6)


def test_each_iteration_books_its_own_calls_and_its_experiment_carries_their_dollars(
    tmp_path: Path,
) -> None:
    """Iteration 1 researches, briefs, codes, digests and reviews; iteration 2 inspects
    first. A call made before the run waits in memory and lands under iteration 0 once
    the run has an id. Each experiment is written with its iteration's dollars, the
    Critic's call among them, and today's reader still reads every row."""
    db = tmp_path / "memory.db"
    tally = _tally(PRICED, memory_path=db)
    inner = _Client(usage=(1_000, 100))
    RoleClient(inner, SETUP, tally).chat(_ASK)
    assert not db.exists()
    memory = _Recording(SqliteMemory(db))
    plans = [
        SupervisorDecision(False, "a", "try a", want_inspect=True),
        SupervisorDecision(False, "b", "try b"),
    ]
    coders = [
        _Coder(RoleClient(inner, CODER, tally), turns=3),
        _Coder(RoleClient(inner, CODER, tally), looks=2),
        _Coder(RoleClient(inner, CODER, tally), turns=2, score=0.7),
    ]
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(RoleClient(inner, SUPERVISOR, tally), plans),  # type: ignore[arg-type]
        make_coder=lambda: coders.pop(0),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(2),
        memory=memory,  # type: ignore[arg-type]
        data_summary="d",
        summarizer=_Summarizer(RoleClient(inner, SUMMARIZER, tally)),  # type: ignore[arg-type]
        critic=_Critic(RoleClient(inner, CRITIC, tally)),  # type: ignore[arg-type]
        researcher=_Researcher(RoleClient(inner, RESEARCHER, tally)),  # type: ignore[arg-type]
        operating=tally,
    )
    assert tally.run_id == result.run_id
    assert _usage(db) == [
        (0, "setup", "h-model", 1),
        (1, "coder", "h-model", 3),
        (1, "critic", "h-model", 1),
        (1, "researcher", "h-model", 1),
        (1, "summarizer", "h-model", 1),
        (1, "supervisor", "h-model", 1),
        (2, "coder", "h-model", 4),
        (2, "critic", "h-model", 1),
        (2, "summarizer", "h-model", 1),
        (2, "supervisor", "h-model", 1),
    ]
    assert memory.written == [pytest.approx(_per_call(7)), pytest.approx(_per_call(7))]
    assert [e.result.cost_usd for e in result.history] == memory.written  # type: ignore[union-attr]
    assert [tally.usd(1), tally.usd(2)] == memory.written
    stored = SqliteMemory(db).history("tabular-model")
    assert [e.result.cost_usd for e in stored] == memory.written  # type: ignore[union-attr]


@pytest.mark.parametrize(("price", "expected"), [(FREE, 0.0), (UNPRICED, None)])
def test_cost_usd_is_zero_on_a_free_harness_and_empty_with_no_price(
    price: HarnessPrice, expected: float | None
) -> None:
    tally = _tally(price)
    inner = _Client()
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(  # type: ignore[arg-type]
            RoleClient(inner, SUPERVISOR, tally), [SupervisorDecision(False, "a", "try a")]
        ),
        make_coder=lambda: _Coder(RoleClient(inner, CODER, tally)),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(1),
        memory=InMemoryMemory(),
        data_summary="d",
        operating=tally,
    )
    (experiment,) = result.history
    assert tally.totals().calls == 3
    assert experiment.result is not None
    assert experiment.result.cost_usd == expected


def test_an_iteration_with_no_experiment_keeps_its_calls_and_says_why(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    tally = _tally(memory_path=db)
    inner = _Client()
    plans = [SupervisorError("no plan after 2 attempt(s)"), SupervisorDecision(False, "b", "try b")]
    coder = _Coder(
        RoleClient(inner, CODER, tally), turns=4, fail=TimeoutError("Server error '500'")
    )
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(RoleClient(inner, SUPERVISOR, tally), plans),  # type: ignore[arg-type]
        make_coder=lambda: coder,  # type: ignore[arg-type,return-value]
        terminator=Composite(MaxIterations(2), Patience(5)),
        memory=SqliteMemory(db),
        data_summary="d",
        operating=tally,
    )
    assert result.history == []
    found = operating.read_run(db)
    assert isinstance(found, operating.RunCost)
    by = {cost.iteration: cost for cost in found.by_iteration()}
    assert by[1].roles == (("supervisor", 1),)
    assert [(f.who, f.error) for f in by[1].failures] == [
        ("supervisor", "no plan after 2 attempt(s)")
    ]
    assert by[2].roles == (("supervisor", 1), ("coder", 4))
    assert [(f.who, f.error) for f in by[2].failures] == [("coder", "Server error '500'")]


def test_research_and_the_wall_rounds_are_booked_to_the_iteration_they_ran_in() -> None:
    from tests.unit.test_agent_loop import (
        _OVER,
        _OWN,
        _linear_wall,
        _RoundTripResearcher,
        _WalledSupervisor,
    )

    tally = _tally()
    inner = _Client()

    class _Walled(_WalledSupervisor):
        def decide(self, **kwargs: Any) -> SupervisorDecision:  # type: ignore[override]
            RoleClient(inner, SUPERVISOR, tally).chat(_ASK)
            return super().decide(**kwargs)

    class _Rounds(_RoundTripResearcher):
        def research(self, **kwargs: Any) -> Any:  # type: ignore[override]
            RoleClient(inner, RESEARCHER, tally).chat(_ASK)
            return super().research(**kwargs)

    wall, _ = _linear_wall(20.0)
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Walled([_OVER, _OWN], wall),  # type: ignore[arg-type]
        make_coder=lambda: _Coder(RoleClient(inner, CODER, tally), turns=1),  # type: ignore[arg-type,return-value]
        terminator=Composite(MaxIterations(1), Patience(1)),
        memory=InMemoryMemory(),
        data_summary="d",
        researcher=_Rounds(["fine-tune efficientnet_b0 with pretrained weights"]),  # type: ignore[arg-type]
        wall=wall,
        operating=tally,
    )
    (experiment,) = result.history
    assert experiment.candidate.changes["research_rounds"] == 1
    # The iteration's own pass and one budget round, two decides, one session: all 1.
    assert [(r.iteration, r.role, r.counts.calls) for r in tally.rows()] == [
        (1, "coder", 1),
        (1, "researcher", 2),
        (1, "supervisor", 2),
    ]


@pytest.mark.parametrize(("price", "switched"), [(FREE, 0.0), (PRICED, 0.0), (UNPRICED, None)])
def test_a_switch_makes_no_harness_call_so_it_costs_nothing(
    price: HarnessPrice, switched: float | None
) -> None:
    from tests.unit import test_switch_loop as sw

    class _Session(sw._Coder):
        def __init__(self, client: RoleClient, score: float, prompt: Any) -> None:
            super().__init__(score, prompt)
            self._client = client

        def run(self, **kwargs: Any) -> CodingResult:
            self._client.chat(_ASK)
            return super().run(**kwargs)

    tally = _tally(price)
    inner = _Client(usage=(1_000, 100))
    hooks = sw.FakeHooks({sw.B.name: 0.55}, {sw.B.name: 3, sw.A.name: 5})
    sessions = [
        _Session(RoleClient(inner, CODER, tally), score, sw.Prompt(f"tuned {i}", "{input}"))
        for i, score in enumerate((0.60, 0.58), 1)
    ]
    plans = [SupervisorDecision(False, f"session {i}", "try a prompt") for i in (1, 2)]
    result = run_supervised(
        target=sw._Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(RoleClient(inner, SUPERVISOR, tally), plans),  # type: ignore[arg-type]
        make_coder=lambda: sessions.pop(0),  # type: ignore[arg-type,return-value]
        terminator=Composite(MaxIterations(3), Patience(10)),
        memory=InMemoryMemory(),
        data_summary="d",
        switcher=sw._switcher(hooks),
        operating=tally,
    )
    assert sw._kinds(result) == ["session", "switch", "session"]
    session = (
        None if price.state == "unpriced" else (0.0 if price.state == "free" else _per_call(2))
    )
    assert [e.result.cost_usd for e in result.history] == [  # type: ignore[union-attr]
        session if session is None else pytest.approx(session),
        switched,
        session if session is None else pytest.approx(session),
    ]
    assert {r.iteration for r in tally.rows()} == {1, 3}


def test_the_spec_path_tells_the_tally_its_run_and_iterations_and_prices_each_experiment() -> None:
    tally = _tally(PRICED)
    inner = _Client(usage=(1_000, 100))
    RoleClient(inner, RECONSTRUCTOR, tally).chat(_ASK)
    memory = InMemoryMemory()
    result = Orchestrator(
        _Target(),  # type: ignore[arg-type]
        _Proposer(RoleClient(inner, PROPOSER, tally)),
        _Executor(),  # type: ignore[arg-type]
        MaxIterations(2),
        memory,
        data_summary="d",
        baseline_model="m",
        operating=tally,
    ).run()
    assert tally.run_id == result.run_id
    assert [(r.iteration, r.role, r.counts.calls) for r in tally.rows()] == [
        (0, "reconstructor", 1),
        (1, "proposer", 1),
        (2, "proposer", 1),
    ]
    assert [e.result.cost_usd for e in result.history] == [  # type: ignore[union-attr]
        pytest.approx(_per_call(1)),
        pytest.approx(_per_call(1)),
    ]
    assert [e.result.cost_usd for e in memory.history("tabular-model")] == [  # type: ignore[union-attr]
        pytest.approx(_per_call(1)),
        pytest.approx(_per_call(1)),
    ]


def test_a_run_the_tuning_spend_ends_before_its_first_pass_still_has_its_id_and_its_calls(
    tmp_path: Path,
) -> None:
    """A budget the baseline left short of one experiment ends the run between its start
    and its first pass. The run has an id and a row in runs, so the calls made before the
    loop are written and the end line is printed, though no pass ran."""
    db = tmp_path / "memory.db"
    tally = _tally(PRICED, memory_path=db)
    RoleClient(_Client(usage=(1_000, 100)), SETUP, tally).chat(_ASK)
    memory = SqliteMemory(db)
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=object(),  # type: ignore[arg-type]
        make_coder=lambda: pytest.fail("no session starts"),
        terminator=MaxIterations(1),
        memory=memory,
        data_summary="d",
        tuning_check=lambda: "tuning_budget",
        operating=tally,
    )
    memory.close()
    assert (result.stopped_because, result.history) == ("tuning_budget", [])
    assert result.run_id is not None
    assert tally.run_id == result.run_id
    assert _usage(db) == [(0, "setup", "h-model", 1)]
    assert cli_module._operating_line(tally) == (
        "operating: $0.00056 on openai h-model, 1 harness call, 1k tokens in and 100 out; by "
        f"role and experiment: iterate cost {result.run_id[:8]} --memory {db}"
    )
    found = operating.read_run(db)
    assert isinstance(found, operating.RunCost)
    assert (found.recorded, found.stopped_because) == (True, "tuning_budget")


def test_a_session_that_failed_still_carries_what_its_pass_cost() -> None:
    """An experiment whose session ended in an error is stored with its pass's dollars
    like any other: an empty cost_usd would read as no price."""

    class _Crashed(_Coder):
        def run(self, **kwargs: Any) -> CodingResult:
            self._client.chat(_ASK)
            failed = ExperimentResult(experiment_id="x", error="the session wrote no predictions")
            return CodingResult(result=failed, cells=[Cell("fit()", "", "boom", None, "agent")])

    tally = _tally(PRICED)
    inner = _Client(usage=(1_000, 100))
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(  # type: ignore[arg-type]
            RoleClient(inner, SUPERVISOR, tally), [SupervisorDecision(False, "a", "try a")]
        ),
        make_coder=lambda: _Crashed(RoleClient(inner, CODER, tally)),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(1),
        memory=InMemoryMemory(),
        data_summary="d",
        operating=tally,
    )
    (experiment,) = result.history
    assert experiment.result is not None
    assert experiment.result.error == "the session wrote no predictions"
    assert experiment.result.cost_usd == pytest.approx(_per_call(2))
    assert tally.usd(1) == pytest.approx(_per_call(2))


def test_a_spec_candidate_that_failed_still_carries_what_its_pass_cost() -> None:
    tally = _tally(PRICED)
    inner = _Client(usage=(1_000, 100))
    memory = InMemoryMemory()
    result = Orchestrator(
        _Target(),  # type: ignore[arg-type]
        _Proposer(RoleClient(inner, PROPOSER, tally)),
        _Executor(error="the fit raised"),  # type: ignore[arg-type]
        MaxIterations(1),
        memory,
        data_summary="d",
        baseline_model="m",
        operating=tally,
    ).run()
    (experiment,) = result.history
    assert experiment.status == "failed"
    assert experiment.result is not None
    assert experiment.result.error == "the fit raised"
    assert experiment.result.cost_usd == pytest.approx(_per_call(1))
    (stored,) = memory.history("tabular-model")
    assert stored.result is not None
    assert stored.result.cost_usd == pytest.approx(_per_call(1))


def test_what_is_typed_between_experiments_is_booked_to_the_pass_that_is_starting() -> None:
    """The loop tells the tally its pass before the checkpoint that answers what was
    typed since the last one, so the Supervisor's call for a line typed before the first
    brief, or while a session ran, belongs to the experiment being planned: its cost_usd
    holds it, and the pass before is not charged after its cost was saved."""
    from iterate.core.interactive import RunController

    class _Routing(_Supervisor):
        """Labels each typed line with one call, as the real Supervisor's route_message
        does."""

        def route_message(self, text: str, *, live_session: bool) -> str:
            self._client.chat(_ASK)
            return "steer_later"

    class _Typing(_Coder):
        """The user types a line while the first session runs."""

        def run(self, **kwargs: Any) -> CodingResult:
            if not typed:
                typed.append(True)
                controller.submit_line("try a deeper tree next")
            return super().run(**kwargs)

    tally = _tally(PRICED)
    inner = _Client(usage=(1_000, 100))
    controller = RunController()
    typed: list[bool] = []
    plans = [SupervisorDecision(False, f"plan {i}", "try it") for i in (1, 2)]
    controller.submit_line("keep it simple")
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Routing(RoleClient(inner, SUPERVISOR, tally), plans),  # type: ignore[arg-type]
        make_coder=lambda: _Typing(RoleClient(inner, CODER, tally), turns=1),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
        controller=controller,
        operating=tally,
    )
    assert len(result.history) == 2
    # Each pass: the label of the line typed before it, then its brief, then its session.
    assert [(row.iteration, row.role, row.counts.calls) for row in tally.rows()] == [
        (1, "coder", 1),
        (1, "supervisor", 2),
        (2, "coder", 1),
        (2, "supervisor", 2),
    ]
    assert [e.result.cost_usd for e in result.history] == [  # type: ignore[union-attr]
        pytest.approx(_per_call(3)),
        pytest.approx(_per_call(3)),
    ]


def test_no_price_however_high_ends_or_shortens_a_run() -> None:
    """Operating cost is reported, never a limit: a harness at a million dollars a million
    tokens runs the same passes, makes the same calls and stops for the same reason as
    one with no API fees."""

    def ran(price: HarnessPrice) -> tuple[str, int, int, float | None]:
        tally = _tally(price)
        inner = _Client(usage=(1_000_000, 100_000))
        plans = [SupervisorDecision(False, f"plan {i}", "try it") for i in range(3)]
        result = run_supervised(
            target=_Target(),  # type: ignore[arg-type]
            dataset=object(),  # type: ignore[arg-type]
            supervisor=_Supervisor(RoleClient(inner, SUPERVISOR, tally), plans),  # type: ignore[arg-type]
            make_coder=lambda: _Coder(RoleClient(inner, CODER, tally)),  # type: ignore[arg-type,return-value]
            terminator=Composite(MaxIterations(3), Patience(10)),
            memory=InMemoryMemory(),
            data_summary="d",
            operating=tally,
        )
        return result.stopped_because, len(result.history), inner.calls, tally.totals().usd

    dear = HarnessPrice.priced(1e6, 1e6, source=_PAGE, read_on="2026-12-19")

    assert ran(FREE) == ("max_iterations", 3, 9, 0.0)
    assert ran(dear) == ("max_iterations", 3, 9, pytest.approx(9 * 1_100_000.0))


def test_without_a_tally_the_loop_and_the_spec_path_write_no_cost() -> None:
    inner = _Client()
    tally = _tally()
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(  # type: ignore[arg-type]
            RoleClient(inner, SUPERVISOR, tally), [SupervisorDecision(False, "a", "try a")]
        ),
        make_coder=lambda: _Coder(RoleClient(inner, CODER, tally)),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(1),
        memory=InMemoryMemory(),
        data_summary="d",
    )
    assert result.history[0].result is not None
    assert result.history[0].result.cost_usd is None
    spec = Orchestrator(
        _Target(),  # type: ignore[arg-type]
        _Proposer(RoleClient(inner, PROPOSER, tally)),
        _Executor(),  # type: ignore[arg-type]
        MaxIterations(1),
        InMemoryMemory(),
        data_summary="d",
        baseline_model="m",
    ).run()
    assert spec.history[0].result is not None
    assert spec.history[0].result.cost_usd is None
    assert tally.run_id is None
    assert {r.iteration for r in tally.rows()} == {0}


def test_fresh_puts_the_calls_made_before_the_run_in_the_new_db_never_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real loop on a table run: --fresh moves the old db aside first, then the setup
    Researcher calls and waits in memory until the run has an id, and lands in the new db
    with the Researcher's call and the Supervisor's, whose plan never comes, in iteration
    1."""
    from iterate.core import agent_loop

    db = tmp_path / "m.db"
    before = SqliteMemory(db)
    before.finish_run(before.start_run("tabular-model", _result(0.4)), "max_iterations")
    before.close()
    _researched(monkeypatch)
    _table(tmp_path)
    seen: dict[str, Any] = {}
    real = agent_loop.run_supervised

    def loop(**kw: Any) -> RunResult:
        seen.update(kw)
        return real(**kw)

    result, built = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--code", "--fresh"],
            *["--max-iterations", "1", "--memory", str(db)],
        ],
        loop=loop,
    )
    assert result.exit_code == 0, result.output
    (archive,) = tmp_path.glob("m.*.bak.db")
    assert "operating_usage" not in _tables(archive)
    tries = seen["supervisor"]._max_retries + 1
    assert _usage(db) == [
        (0, "setup", "h-model", 1),
        (1, "researcher", "h-model", 1),
        (1, "supervisor", "h-model", tries),
    ]
    assert built[0].calls == 2 + tries
    found = operating.read_run(db)
    assert isinstance(found, operating.RunCost)
    assert found.other_runs == 0
    assert [f.who for f in found.failures] == ["supervisor"]
    assert (
        f"operating: no API fees on ollama h-model, {2 + tries} harness calls, "
        f"{(2 + tries) * 100} tokens in and {(2 + tries) * 10} out"
    ) in _plain(result.output)
    assert f"iterate cost {found.short_id}" in _plain(result.output)


def test_a_run_a_later_fresh_run_archived_is_found_from_the_command_its_end_line_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--fresh moves the db aside under the name the archive step gives it, so the command
    an earlier run's end line named finds no run in the new db. It says which archive
    holds the run, and the command it gives opens it."""
    from iterate.config import get_settings

    monkeypatch.delenv("ITERATE_MEMORY_DB", raising=False)
    _table(tmp_path)
    argv = [
        *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
        *["--no-research", "--no-critique"],
    ]
    first, _ = _cli(tmp_path, monkeypatch, argv, loop=_every_role({}))
    second, _ = _cli(tmp_path, monkeypatch, [*argv, "--fresh"], loop=_every_role({}))
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    (line,) = [said for said in first.output.splitlines() if said.startswith("operating: ")]
    command = shlex.split(line.partition("; by role and experiment: ")[2])
    assert command[:2] == ["iterate", "cost"]
    assert len(command) == 3
    (archive,) = (tmp_path / ".iterate").glob("memory.*.bak.db")
    get_settings.cache_clear()
    try:
        refused = runner.invoke(app, command[1:])
        shown = runner.invoke(app, shlex.split(refused.output.splitlines()[1])[1:])
    finally:
        get_settings.cache_clear()
    assert refused.exit_code == 1
    assert refused.output == (
        f"no run in .iterate/memory.db has an id that starts with {command[2]}; it is in an "
        "archive beside it:\n"
        f"  iterate cost {command[2]} --memory .iterate/{archive.name}\n"
    )
    assert shown.exit_code == 0, shown.output
    assert shown.output.startswith(f"run {command[2]} · tabular-model · ")


# ─── the typed stop ──────────────────────────────────────────────────────────


def test_a_typed_stop_writes_what_the_db_refused_on_its_own_thread_and_prints_the_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write refused while another connection held the db waits in memory; the typed
    stop, on the chat thread, writes it on a connection of its own and prints the line
    from what the tally holds, before the process ends."""
    import os

    from tests.unit.test_cli_run import _on_a_terminal

    class _ExitedError(Exception):
        pass

    exits: list[int] = []

    _a_short_wait(monkeypatch)
    _on_a_terminal(monkeypatch)
    monkeypatch.setattr(os, "_exit", exits.append)
    _table(tmp_path)
    db = tmp_path / "m.db"
    seen: dict[str, Any] = {}

    def loop(**kw: Any) -> RunResult:
        memory, tally, controller = kw["memory"], kw["operating"], kw["controller"]
        baseline = _result(0.5)
        run_id = memory.start_run(kw["target"].name, baseline)
        tally.at(run_id)
        tally.iteration(1)
        kw["supervisor"]._client.chat(_ASK)
        held = sqlite3.connect(db, isolation_level=None)
        held.execute("BEGIN EXCLUSIVE")
        kw["supervisor"]._client.chat(_ASK)
        held.execute("ROLLBACK")
        held.close()
        seen["before"] = _usage(db)
        result = RunResult(
            baseline=baseline,
            history=[],
            best=None,
            stopped_because="stopped-by-user",
            run_id=run_id,
        )
        controller.snapshot = lambda: result
        chat = threading.Thread(target=controller.on_stop_now, name="iterate-chat")
        chat.start()
        chat.join(10)
        seen["after"], seen["run_id"] = _usage(db), run_id
        raise _ExitedError

    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--no-research", "--no-critique", "--memory", str(db)],
        ],
        loop=loop,
    )
    assert isinstance(result.exception, _ExitedError)
    assert exits == [0]
    assert seen["before"] == [(1, "supervisor", "h-model", 1)]
    assert seen["after"] == [(1, "supervisor", "h-model", 2)]
    said = _plain(result.output)
    assert re.search(
        r"stopped: stopped-by-user operating: no API fees on ollama h-model, 2 harness calls, "
        rf"200 tokens in and 20 out, [0-9.]+ s in calls; by role and experiment: iterate cost "
        rf"{seen['run_id'][:8]}",
        said,
    )
    assert said.count("operating:") == 1
    assert "everything already saved is under .iterate/" in said


def _end(db: Path, run_id: str) -> tuple[str | None, str | None]:
    conn = sqlite3.connect(db)
    try:
        found: tuple[str | None, str | None] = conn.execute(
            "SELECT stopped_because, finished_at FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
    finally:
        conn.close()
    return found


def test_a_typed_stop_records_the_runs_end_so_iterate_cost_reads_it_as_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The typed stop quits with os._exit before the loop can record the run's end, so
    the stop records it, on the chat thread: the run its summary calls stopped-by-user
    reads the same in the command its end line names, never `in progress`."""
    import os

    from tests.unit.test_cli_run import _on_a_terminal

    class _ExitedError(Exception):
        pass

    _on_a_terminal(monkeypatch)
    monkeypatch.setattr(os, "_exit", lambda code: None)
    _table(tmp_path)
    db = tmp_path / "m.db"
    seen: dict[str, Any] = {}

    def loop(**kw: Any) -> RunResult:
        memory, tally, controller = kw["memory"], kw["operating"], kw["controller"]
        baseline = _result(0.5)
        run_id = memory.start_run(kw["target"].name, baseline)
        tally.at(run_id)
        tally.iteration(1)
        kw["supervisor"]._client.chat(_ASK)
        result = RunResult(
            baseline=baseline,
            history=[],
            best=None,
            stopped_because="stopped-by-user",
            run_id=run_id,
        )
        controller.snapshot = lambda: result
        seen["before"] = _end(db, run_id)
        chat = threading.Thread(target=controller.on_stop_now, name="iterate-chat")
        chat.start()
        chat.join(10)
        seen["run_id"] = run_id
        raise _ExitedError

    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--no-research", "--no-critique", "--memory", str(db)],
        ],
        loop=loop,
    )
    assert isinstance(result.exception, _ExitedError)
    assert "stopped: stopped-by-user" in _plain(result.output)
    assert seen["before"] == (None, None)
    why, when = _end(db, seen["run_id"])
    assert why == "stopped-by-user"
    assert when is not None
    (line,) = [said for said in result.output.splitlines() if said.startswith("operating: ")]
    command = shlex.split(line.partition("; by role and experiment: ")[2])
    shown = runner.invoke(app, command[1:])
    assert shown.exit_code == 0, shown.output
    lines = shown.output.splitlines()
    assert lines[0].endswith(" · 0 experiments · stopped: stopped-by-user")
    assert "no end is recorded" not in shown.output
    assert "in progress" not in shown.output


@pytest.mark.parametrize("quit_now", [True, False])
def test_a_hard_quit_handed_back_by_the_screen_records_the_runs_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quit_now: bool
) -> None:
    """The screen's hard quit hands back the loop's snapshot while the loop's thread is
    still inside its pass, so that loop never records the end: the command does. A run
    that was not quit is left to its loop."""
    from tests.unit.test_cli_run import _on_a_terminal

    _on_a_terminal(monkeypatch)
    _table(tmp_path)
    db = tmp_path / "m.db"
    seen: dict[str, Any] = {}

    def loop(**kw: Any) -> RunResult:
        memory, tally, controller = kw["memory"], kw["operating"], kw["controller"]
        baseline = _result(0.5)
        run_id = memory.start_run(kw["target"].name, baseline)
        tally.at(run_id)
        controller.quit_now = quit_now
        seen["run_id"] = run_id
        return RunResult(
            baseline=baseline,
            history=[],
            best=None,
            stopped_because="stopped-by-user",
            run_id=run_id,
        )

    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--metric", "f1", "--code"],
            *["--no-research", "--no-critique", "--memory", str(db)],
        ],
        loop=loop,
    )
    assert result.exit_code == 0, result.output
    why, when = _end(db, seen["run_id"])
    if quit_now:
        assert why == "stopped-by-user"
        assert when is not None
    else:
        assert (why, when) == (None, None)


def test_a_stop_that_lands_inside_the_tallys_own_write_never_waits_on_it(tmp_path: Path) -> None:
    """A second Ctrl-C runs the stop from a signal handler on the loop's own thread,
    which may be inside the tally at that moment: it reads the line and flushes."""
    said: list[str | None] = []

    class _Landing(OperatingStore):
        def write(self, run_id: str, run: Any, rows: Any) -> bool:
            if not said:
                said.append(cli_module._operating_line(tally))
                tally.flush()
            return super().write(run_id, run, rows)

    tally = OperatingTally(
        Harness("ollama", "ollama", "h-model", FREE), store=_Landing(tmp_path / "m.db")
    )

    def inside() -> None:
        tally.at(RUN)
        with tally._lock:
            said.append(cli_module._operating_line(tally))
            tally.flush()

    worker = threading.Thread(target=inside, daemon=True)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    line = (
        "operating: no API fees on ollama h-model, 0 harness calls, 0 tokens in and 0 out, "
        f"0.0 s in calls; by role and experiment: iterate cost 3f9c2a1b --memory {tmp_path}/m.db"
    )
    assert said == [line, line]


# ─── no operating number reaches a model ────────────────────────────────────


class _Heard(_Client):
    """A `_Client` that keeps every request it is sent, as the wire would carry it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.heard: list[str] = []

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.heard.append(
            json.dumps(
                {
                    "messages": [message.model_dump(mode="json") for message in messages],
                    "tools": [tool.model_dump(mode="json") for tool in tools or []],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                sort_keys=True,
            )
        )
        return super().chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)


# A price no request could hold by chance, so each pass's dollars are odd figures.
_ODD = HarnessPrice.priced(123.456789, 98.7654321, source=_PAGE, read_on="2026-12-19")


def _figures(costs: list[float | None]) -> set[str]:
    """Each way a cost could be written into a prompt."""
    shown: set[str] = set()
    for cost in costs:
        assert cost is not None
        shown |= {repr(cost), f"{cost:.4f}", f"{cost:.6f}", small_money(cost)}
    return shown


def _requests_on_the_loop(db: Path, tally: OperatingTally | None) -> tuple[list[str], list[Any]]:
    """Two passes of the real loop, the real Supervisor, Summarizer and Critic answered by
    fakes that keep each request; with ``tally``, every role's client is wrapped and the
    run is priced. Returns every request, each role's in the order sent, and each stored
    experiment's cost_usd, read back as the next brief reads its history."""
    from iterate.core.critic import REVIEW_EXPERIMENT, Critic
    from iterate.core.summarizer import SUMMARIZE, Summarizer
    from iterate.core.supervisor import PLAN_NEXT, Supervisor

    plans = [
        (PLAN_NEXT.name, {"stop": False, "title": "a tree", "brief": "next: fit a tree"}),
        (PLAN_NEXT.name, {"stop": False, "title": "a forest", "brief": "next: fit a forest"}),
    ]
    planner = _Heard(usage=(1_000, 100), script=plans)
    coder = _Heard(usage=(1_000, 100))
    digest = {"takeaway": "a tree helps", "what_helped": ["depth 5"], "score": 0.6}
    summarizer = _Heard(usage=(1_000, 100), replies={SUMMARIZE.name: digest})
    review = {"leak": False, "mirage": False}
    critic = _Heard(usage=(1_000, 100), replies={REVIEW_EXPERIMENT.name: review})

    def held(client: _Heard, role: str) -> Any:
        return client if tally is None else RoleClient(client, role, tally)

    coders = [
        _Coder(held(coder, CODER), turns=2, score=0.6),
        _Coder(held(coder, CODER), turns=2, score=0.7),
    ]
    memory = SqliteMemory(db)
    run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=Supervisor(held(planner, SUPERVISOR), metric="f1"),
        make_coder=lambda: coders.pop(0),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(2),
        memory=memory,
        data_summary="60 rows, 1 feature",
        summarizer=Summarizer(held(summarizer, SUMMARIZER), metric="f1"),
        critic=Critic(held(critic, CRITIC), metric="f1", direction="maximize"),
        operating=tally,
    )
    stored = [e.result.cost_usd if e.result else None for e in memory.history("tabular-model")]
    memory.close()
    return [said for model in (planner, coder, summarizer, critic) for said in model.heard], stored


def test_no_operating_figure_reaches_the_harness_on_the_loop(tmp_path: Path) -> None:
    """The never-cut rule, on the loop's real brief path: with a priced tally the harness
    is sent, byte for byte, what a run with none is sent, though each experiment now
    carries its dollars into the history every later brief reads."""
    plain, none = _requests_on_the_loop(tmp_path / "plain.db", None)
    tally = OperatingTally(Harness("openai", "openai", "h-model", _ODD))
    priced, costs = _requests_on_the_loop(tmp_path / "priced.db", tally)

    assert none == [None, None]
    assert costs == [pytest.approx(tally.usd(1)), pytest.approx(tally.usd(2))]
    assert len(priced) == tally.totals().calls >= 9
    assert priced == plain
    assert not {figure for figure in _figures(costs) if any(figure in said for said in priced)}


def _requests_on_the_spec_path(
    db: Path, tally: OperatingTally | None
) -> tuple[list[str], list[Any]]:
    """Two passes of the spec path, its real Proposer answered by a fake that keeps each
    request, the candidates scored by a fake executor."""
    from iterate.core.proposer import PROPOSE_CANDIDATE, Proposer

    proposals = [
        (
            PROPOSE_CANDIDATE.name,
            {"model": f"sklearn.{name}", "description": f"a {name}", "rationale": "r"},
        )
        for name in ("tree.DecisionTreeClassifier", "ensemble.RandomForestClassifier")
    ]
    model = _Heard(usage=(1_000, 100), script=proposals)

    class _Executor:
        def execute(self, target: Any, candidate: Any = None) -> ExperimentResult:
            return _result(0.6 if candidate is not None else 0.5)

    memory = SqliteMemory(db)
    Orchestrator(
        _Target(),  # type: ignore[arg-type]
        Proposer(model if tally is None else RoleClient(model, PROPOSER, tally)),
        _Executor(),  # type: ignore[arg-type]
        MaxIterations(2),
        memory,
        data_summary="60 rows, 1 feature",
        baseline_model="sklearn.linear_model.LogisticRegression",
        operating=tally,
    ).run()
    stored = [e.result.cost_usd if e.result else None for e in memory.history("tabular-model")]
    memory.close()
    return model.heard, stored


def test_no_operating_figure_reaches_the_proposer_on_the_spec_path(tmp_path: Path) -> None:
    plain, none = _requests_on_the_spec_path(tmp_path / "plain.db", None)
    tally = OperatingTally(Harness("openai", "openai", "h-model", _ODD))
    priced, costs = _requests_on_the_spec_path(tmp_path / "priced.db", tally)

    assert none == [None, None]
    assert costs == [pytest.approx(tally.usd(1)), pytest.approx(tally.usd(2))]
    assert len(priced) == 2
    assert priced == plain
    assert not {figure for figure in _figures(costs) if any(figure in said for said in priced)}


def test_what_a_model_reads_of_an_experiment_is_the_same_with_or_without_its_dollars() -> None:
    """Every place a role renders a stored experiment for a model: the Supervisor's
    history and its answers' index and notebook, and the Proposer's history."""
    from iterate.core import proposer, supervisor
    from iterate.schemas.experiment import Experiment

    cells = [
        {
            "code": "model.fit(X, y)",
            "stdout": "Validation f1: 0.61",
            "error": None,
            "source": "agent",
            "outputs": [],
        }
    ]
    plain = Experiment(
        candidate=Candidate(
            description="a tree",
            changes={
                "model": "sklearn.tree.DecisionTreeClassifier",
                "code": "fit()",
                "cells": cells,
            },
            rationale="r",
        ),
        target="tabular-model",
        hypothesis="next: fit a tree",
        status="completed",
        iteration=1,
        result=_result(0.61),
        digest=ExperimentDigest(takeaway="a tree helps", what_helped=["depth 5"]),
    )
    assert plain.result is not None
    priced = plain.model_copy(
        update={"result": plain.result.model_copy(update={"cost_usd": 0.123456})}
    )

    for family in ("tabular", "vision", "prompt"):
        assert supervisor._format_history([priced], "f1", family) == supervisor._format_history(
            [plain], "f1", family
        )
    assert supervisor._experiment_index([priced]) == supervisor._experiment_index([plain])
    assert supervisor._render_experiment([priced], 1) == supervisor._render_experiment([plain], 1)
    assert proposer._format_history([priced], "f1") == proposer._format_history([plain], "f1")


# ─── the whole path: what iterate run writes, iterate cost reads ────────────


class _Session:
    """The coder the run builds, holding the client the run handed it: each session asks
    it once a turn, for the next of ``turns``, then submits the next of ``scores`` on the
    run's metric."""

    turns: ClassVar[list[int]] = []
    scores: ClassVar[list[float]] = []

    def __init__(self, client: Any, kernel: Any, *, metric: str, **kwargs: Any) -> None:
        self._client, self._metric = client, metric

    def run(self, **kwargs: Any) -> CodingResult:
        from iterate.core.scoring import direction

        for _ in range(type(self).turns.pop(0)):
            self._client.chat(_ASK)
        metrics = Metrics(
            values={self._metric: type(self).scores.pop(0)},
            primary=self._metric,
            direction=direction(self._metric),
            n_samples=60,
        )
        cells = [
            Cell("# preamble", "", "", None, "preamble"),
            Cell("fit(); write predictions", "ok", "", None, "agent"),
        ]
        return CodingResult(
            result=ExperimentResult(experiment_id="x", metrics=metrics), cells=cells
        )


def _whole_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    turns: list[int],
    scores: list[float],
    argv: list[str],
) -> str:
    """`iterate run` on the real loop with gpt-4.1-mini as the harness, at the recorded
    page's price, into ``tmp_path/m.db``: the Supervisor and every Researcher make one call
    each, the coder one a turn, and the real Summarizer and Critic are answered by the
    harness. Each call takes one second on the tally's clock. Returns the end line."""
    from iterate.core.critic import REVIEW_EXPERIMENT
    from iterate.core.summarizer import SUMMARIZE
    from iterate.core.supervisor import Supervisor

    def decide(self: Supervisor, **kwargs: Any) -> SupervisorDecision:
        self._client.chat(_ASK)
        return SupervisorDecision(False, "a tree", "fit a decision tree")

    _researched(monkeypatch)
    monkeypatch.setattr(Supervisor, "decide", decide)
    monkeypatch.setattr("iterate.core.coder.CodingAgent", _Session)
    ticks = itertools.count()
    monkeypatch.setattr(operating, "time", SimpleNamespace(monotonic=lambda: float(next(ticks))))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    _Session.turns, _Session.scores = list(turns), list(scores)
    result, _ = _cli(
        tmp_path,
        monkeypatch,
        [
            *["--data", "d.csv", "--target", "churn", "--code", "--backend", "openai"],
            *["--model", "gpt-4.1-mini", "--memory", str(tmp_path / "m.db"), *argv],
        ],
        replies={
            SUMMARIZE.name: {"takeaway": "a tree helps"},
            REVIEW_EXPERIMENT.name: {"leak": False, "mirage": False},
        },
    )
    assert result.exit_code == 0, result.output
    assert (_Session.turns, _Session.scores) == ([], [])
    (line,) = [said for said in result.output.splitlines() if said.startswith("operating: ")]
    return line


def _words(output: str) -> list[str]:
    return [" ".join(line.split()) for line in output.splitlines()]


def _holds(lines: list[str], block: list[str]) -> bool:
    return any(lines[at : at + len(block)] == block for at in range(len(lines)))


def test_what_a_run_writes_is_what_iterate_cost_reads_and_the_end_line_opens_that_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two table runs into one db through `iterate run`, then `iterate cost` through the
    command each end line names: the calls by role and by pass are the ones each run made,
    each experiment's cost_usd is its pass's dollars, and the first run's line opens the
    first run, not the latest."""
    _table(tmp_path)
    db = tmp_path / "m.db"
    first = _whole_run(
        tmp_path, monkeypatch, turns=[3, 2], scores=[0.95, 0.97], argv=["--max-iterations", "2"]
    )
    second = _whole_run(
        tmp_path,
        monkeypatch,
        turns=[4],
        scores=[0.98],
        argv=["--metric", "f1", "--max-iterations", "1"],
    )
    call = per_call_usd(100, 10, 0.4, 1.6)

    def usd(calls: int) -> str:
        return small_money(calls * call)

    opened: list[tuple[str, list[str]]] = []
    for line, calls, tokens in (
        (first, 13, "1.3k tokens in and 130 out"),
        (second, 8, "800 tokens in and 80 out"),
    ):
        head, _, command = line.partition("; by role and experiment: ")
        argv = shlex.split(command)
        assert argv[:2] == ["iterate", "cost"]
        assert argv[3:] == ["--memory", str(db)]
        assert head.startswith(f"operating: {usd(calls)} on openai gpt-4.1-mini, {calls} harness")
        assert tokens in head
        shown = runner.invoke(app, argv[1:])
        assert shown.exit_code == 0, shown.output
        opened.append((argv[2], _words(shown.output)))
    (first_id, lines), (second_id, second_lines) = opened
    found = operating.read_run(db, first_id)
    assert isinstance(found, operating.RunCost)
    assert found.run_id.startswith(first_id)
    assert found.short_id != second_id
    assert lines[0].startswith(f"run {first_id} · tabular-model · ")
    assert lines[0].endswith(" · 2 experiments · stopped: max_iterations")
    later = operating.read_run(db, second_id)
    assert isinstance(later, operating.RunCost)
    began = cli_module._cost_moment(later.began_at)
    assert began is not None
    assert _holds(
        lines,
        [
            "harness: openai gpt-4.1-mini, $0.4 in and $1.6 out per million tokens, read live "
            "from https://developers.openai.com/api/docs/pricing.md when the run started",
            "",
            f"operating: {usd(13)}, 13 calls, 1.3k tokens in and 130 out, 13 s in calls",
            "the harness's own calls; reported, never a limit",
            "",
            "by role calls in out cost time",
            f"coder 5 500 50 {usd(5)} 5.0 s",
            f"supervisor 2 200 20 {usd(2)} 2.0 s",
            f"summarizer 2 200 20 {usd(2)} 2.0 s",
            f"critic 2 200 20 {usd(2)} 2.0 s",
            f"setup 1 100 10 {usd(1)} 1.0 s",
            f"researcher 1 100 10 {usd(1)} 1.0 s",
            "",
            f"by experiment, f1 (baseline {found.baseline_score:.4f}) calls cost time",
            f"before the loop 1 {usd(1)} 1.0 s setup",
            f"1 0.9500 7 {usd(7)} 7.0 s researcher, supervisor, coder 3, summarizer, critic",
            f"2 0.9700 5 {usd(5)} 5.0 s supervisor, coder 2, summarizer, critic",
            "",
            "tuning: none (a table run calls no model under test)",
            "",
            f"other runs in {db}, newest first (iterate cost <id> --memory {db} reads one):",
            f"{second_id} tabular-model {began:%Y-%m-%d %H:%M}",
        ],
    ), "\n".join(lines)
    # Each experiment was written with what its pass had cost when it was saved.
    passes = {cost.iteration: cost.counts.usd for cost in found.by_iteration()}
    assert [e.cost_usd for e in found.experiments] == [
        pytest.approx(7 * call),
        pytest.approx(5 * call),
    ]
    assert [e.cost_usd for e in found.experiments] == [
        pytest.approx(passes[1]),
        pytest.approx(passes[2]),
    ]
    # The second run is the latest: what `iterate cost` with no id reads.
    assert second_lines[0].startswith(f"run {second_id} · tabular-model · ")
    assert f"operating: {usd(8)}, 8 calls, 800 tokens in and 80 out, 8.0 s in calls" in (
        second_lines
    )
    latest = runner.invoke(app, ["cost", "--memory", str(db)])
    assert _words(latest.output) == second_lines


# ─── the pinned screens ──────────────────────────────────────────────────────

# sha256 of each pinned golden as main (fafc1dc) kept it:
# git show fafc1dc:tests/fixtures/screen/<name> | shasum -a 256
# They hold for the one change that added the operating line: drop the test below at the
# next intended change to a pinned screen.
_MAIN = {
    "pinned-main-budget-too-small.txt": (
        "5618bf104557fd084f48d4021f105f444645a6dbd6148c073d119641e8cb434c"
    ),
    "pinned-main-claude-effort.txt": (
        "339e3aa8705a076bea49813ffbf2d39a611e9c6c03ec65dde369df9bd4eba23a"
    ),
    "pinned-main-ollama-default.txt": (
        "570c43d7b76894413128eb73e4ed3d9f6ccb6ac057b7cd78546cccbacef28528"
    ),
    "pinned-search-claude-budget.txt": (
        "d3176a63ffa1fc233c1ad9d3a8c30a5aa2c385b770b3ec6a71f8055e0895c12c"
    ),
    "pinned-main-claude-effort.yaml": (
        "e0dbfc53c00e7e93ef3a1f4a4b5b4e55b90d2db1ad5b460f102d101407f561a6"
    ),
    "pinned-main-ollama-default.yaml": (
        "bfaab43e88c1c8c893caa020c2716b18537e24a1f8a6e2e5271d648d39312d67"
    ),
}
_LINE = re.compile(r" operating: [^;]*; by role and experiment: iterate cost \S+(?: --memory \S+)?")


@pytest.mark.parametrize("name", sorted(_MAIN))
def test_a_pinned_golden_differs_from_mains_by_the_operating_line_alone(name: str) -> None:
    """A run that reached its summary gains one line; the run refused at its probe and
    the two prompts.yaml records are main's, byte for byte."""
    now = (fx.SCREEN / name).read_text()
    said = _LINE.findall(now)
    assert len(said) == (1 if name.endswith(".txt") and "too-small" not in name else 0)
    assert hashlib.sha256(_LINE.sub("", now).encode()).hexdigest() == _MAIN[name]
