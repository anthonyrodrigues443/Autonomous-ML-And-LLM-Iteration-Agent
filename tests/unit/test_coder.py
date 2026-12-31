"""Tests for the coding agent — the cell-by-cell session.

End-to-end through a REAL LocalKernel + real ModelTarget scoring, driven by a
deterministic fake LLM that scripts cells. No real LLM, no e2b. Proves the loop
runs cells, persists state, scores the written predictions, captures the cells,
and recovers from a cell error mid-session.
"""

from __future__ import annotations

import hashlib
import json
import textwrap
import warnings
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from iterate.adapters.compute.deps import Plan, Route
from iterate.adapters.compute.kernel import Blocked, CellResult, LocalKernel
from iterate.adapters.data.tabular import dataset_from_frames, load_csv, load_split
from iterate.core import agent_loop, codegen
from iterate.core.agent_loop import run_supervised
from iterate.core.coder import CodingAgent
from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.prompt_runtime import TUNING_RUN_ENV, UNPARSEABLE
from iterate.core.supervisor import SupervisorDecision
from iterate.core.terminator import MaxIterations
from iterate.deliver import leaderboard
from iterate.prompts import PROMPTS
from iterate.schemas.llm import ChatResponse, Message, ToolCall
from iterate.targets.model import ModelTarget
from tests.unit.ollama_fixtures import GARBLED_ANSWER, GARBLED_CELLS, error_of
from tests.unit.prompt_fixtures import (
    InProcessKernel,
    TargetUnderTest,
    comments,
    keep_import_hooks,
    meta_json,
    open_ledger,
    truth_of,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.coder import CodingResult
    from iterate.core.memory import Memory
    from iterate.core.orchestrator import RunResult
    from iterate.core.spend import SpendLedger
    from iterate.schemas.experiment import Experiment
    from iterate.schemas.llm import ToolSpec


class _FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    @property
    def model(self) -> str:
        return "fake-model"

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.calls.append(list(messages))
        return self._responses.pop(0)


def _run(code: str) -> ChatResponse:
    return ChatResponse(
        model="fake-model", tool_calls=[ToolCall(id="c", name="run_cell", arguments={"code": code})]
    )


def _finish() -> ChatResponse:
    return ChatResponse(
        model="fake-model", tool_calls=[ToolCall(id="f", name="finish", arguments={})]
    )


_FIT_AND_WRITE = """
import pandas as pd
from sklearn.linear_model import LogisticRegression
Xtr = pd.get_dummies(X_train)
Xho = pd.get_dummies(X_holdout).reindex(columns=Xtr.columns, fill_value=0)
preds = LogisticRegression(max_iter=1000).fit(Xtr, y_train).predict(Xho)
pd.Series(preds).to_csv('predictions.csv', index=False, header=False)
print('wrote', len(preds), 'predictions')
"""


def _dataset(tmp_path: Path):
    n = 120
    frame = pd.DataFrame(
        {
            "num": [i % 10 for i in range(n)],
            "cat": (["a", "b", "c"] * (n // 3 + 1))[:n],
            "churn": [1 if (i % 10) >= 6 else 0 for i in range(n)],
        }
    )
    path = tmp_path / "clf.csv"
    frame.to_csv(path, index=False)
    return load_csv(path, target="churn")


def test_session_runs_cells_scores_and_captures_transcript(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run("print(X_train.dtypes)"), _run(_FIT_AND_WRITE), _finish(), _finish()])
    agent = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8)
    out = agent.run(dataset=ds, brief="logreg on one-hot features", experiment_id="e1")

    assert out.result.succeeded, out.result.error
    assert out.result.metrics is not None
    assert out.result.metrics.primary == "f1"
    assert out.result.metrics.n_samples == ds.n_test
    # transcript: preamble + the two agent cells (EDA + fit), in order
    assert out.cells[0].source == "preamble"
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert len(agent_cells) == 2
    assert "wrote 24 predictions" in (out.result.logs or "")


def test_session_recovers_from_a_cell_error(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    # cell 1 raises (undefined name); cell 2 fixes and writes predictions.
    fake = _FakeLLM([_run("preds = Undefined()"), _run(_FIT_AND_WRITE), _finish(), _finish()])
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8).run(
        dataset=ds, brief="b", experiment_id="e2"
    )
    assert out.result.succeeded, out.result.error  # the kernel survived the error and finished
    errored = [c for c in out.cells if c.error]
    assert len(errored) == 1
    assert "NameError" in (errored[0].error or "")


class _FakeKernel:
    """A scripted kernel: returns preset CellResults; records installs; serves preds."""

    def __init__(
        self,
        results: list[CellResult],
        predictions: bytes | None = None,
        install_error: str = "",
    ) -> None:
        self._results = list(results)
        self._predictions = predictions
        self._install_error = install_error
        self.installed: list[str] = []

    def start(self, inputs: dict[str, bytes]) -> None:
        pass

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        if code == codegen.STOOD_AT:
            return CellResult("-1", "")
        return self._results.pop(0) if self._results else CellResult("ok", "")

    def install(self, packages: list[str]) -> str:
        self.installed += packages
        return self._install_error

    def namespace_summary(self) -> str:
        return ""

    def read_output(self, name: str) -> bytes | None:
        # A scripted session spends no tuning budget.
        return None if name == codegen.TUNING_BUDGET_TXT else self._predictions

    def blocked(self, error: str | None) -> Blocked | None:
        return None

    def close(self) -> None:
        pass


def test_auto_installs_a_missing_module_and_retries(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    # run_cell calls: 1) preamble ok, 2) agent cell -> ModuleNotFoundError, 3) retry ok.
    kernel = _FakeKernel(
        [
            CellResult("loaded", ""),
            CellResult("", "", error="ModuleNotFoundError: No module named 'category_encoders'"),
            CellResult("worked after install", ""),
        ],
        predictions=b"0\n" * ds.n_test,  # so the verified finish accepts
    )
    fake = _FakeLLM([_run("import category_encoders"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=4).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e4"
    )
    assert kernel.installed == ["category_encoders"]  # mapped + installed on demand
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert agent_cells[0].error is None  # the retried (post-install) result was recorded


def test_failed_auto_install_is_surfaced_not_silently_retried(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    # run_cell calls: 1) preamble ok, 2) agent cell -> ModuleNotFoundError. The pip
    # failure means NO transparent re-run; the agent must be told to pivot.
    kernel = _FakeKernel(
        [
            CellResult("loaded", ""),
            CellResult("", "", error="ModuleNotFoundError: No module named 'catboost'"),
        ],
        predictions=b"0\n" * ds.n_test,
        install_error="No module named pip",
    )
    fake = _FakeLLM([_run("import catboost"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=4).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e7"
    )
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert "ModuleNotFoundError" in (agent_cells[0].error or "")  # original result kept
    sent = "\n".join(m.content or "" for m in fake.calls[-1])
    assert "auto-install of 'catboost' FAILED" in sent  # ...and the failure is visible
    assert "switch to a library" in sent


def test_finish_shim_turns_finish_call_into_guidance(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    # models append finish() to otherwise-perfect cells; the preamble shim must turn
    # that into printed guidance instead of a NameError that fails the whole cell.
    fake = _FakeLLM([_run(_FIT_AND_WRITE + "\nfinish()"), _finish(), _finish()])
    out = CodingAgent(fake, LocalKernel(), metric="f1").run(
        dataset=ds, brief="b", experiment_id="e8"
    )
    assert out.result.succeeded, out.result.error
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert agent_cells[0].error is None
    assert "finish is a tool call" in agent_cells[0].stdout


def test_zero_deadline_ends_before_any_llm_call(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    fake = _FakeLLM([])  # any chat would raise IndexError — proves none happens
    out = CodingAgent(
        fake,
        _FakeKernel([CellResult("loaded", "")]),
        metric="f1",
        deadline_seconds=0.0,  # type: ignore[arg-type]
    ).run(dataset=ds, brief="b", experiment_id="e9")
    assert fake.calls == []
    assert not out.result.succeeded  # captured failure, not a crash


def test_deadline_does_not_charge_llm_latency(tmp_path: Path) -> None:
    import time as _time

    ds = _dataset(tmp_path)

    class _SlowLLM(_FakeLLM):
        def chat(self, messages, *, tools=None, temperature=None, max_tokens=None):  # type: ignore[override]
            _time.sleep(0.1)  # model latency far beyond the whole deadline
            return super().chat(
                messages, tools=tools, temperature=temperature, max_tokens=max_tokens
            )

    kernel = _FakeKernel(
        [CellResult("loaded", ""), CellResult("ok", ""), CellResult("ok", "")],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _SlowLLM([_run("a=1"), _run("b=2"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", deadline_seconds=0.05).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e10"
    )
    # under wall-clock accounting one 0.1s LLM call would exhaust the 0.05s budget;
    # charging kernel time only, all turns run (incl. the improve nudge) and finish.
    assert len(fake.calls) == 4
    assert out.result.succeeded, out.result.error


def test_context_budget_elides_oldest_observations(tmp_path: Path) -> None:
    from iterate.core.coder import _ELIDED

    ds = _dataset(tmp_path)
    kernel = _FakeKernel(
        [CellResult("loaded", "")] + [CellResult("X" * 3000, "") for _ in range(3)],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _FakeLLM([_run("a=1"), _run("b=2"), _run("c=3"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", context_budget_chars=16_000).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e11"
    )
    assert out.result.succeeded, out.result.error
    last = fake.calls[-1]
    assert last[0].role == "system"
    assert last[0].content  # system never elided
    tool_msgs = [m for m in last if m.role == "tool"]
    assert tool_msgs[0].content == _ELIDED  # oldest gave way...
    # ...newest cell observation stays intact (the last tool msg is the improve nudge)
    assert "XXX" in (tool_msgs[-2].content or "")


def _long_session(cells: int, notes: int) -> list[Message]:
    messages = [Message(role="system", content="rules"), Message(role="user", content="THE TASK")]
    for n in range(cells):
        code = "# why this step\n" * notes + f"x{n} = {n}\nprint(x{n})"
        call = ToolCall(id=str(n), name="run_cell", arguments={"code": code})
        messages.append(Message(role="assistant", tool_calls=[call]))
        messages.append(Message(role="tool", name="run_cell", content=str(n)))
    return messages


def _cells_in(messages: list[Message]) -> list[str]:
    return [m.tool_calls[0].arguments["code"] for m in messages if m.tool_calls]


def test_in_a_full_window_the_notes_of_older_cells_go_and_the_task_stays() -> None:
    """Ollama leaves out the oldest message, the task, where the prompt is over its window: 13 of
    433 calls of a night, and one session then did something else."""
    from iterate.core.coder import _fit_context

    messages = _long_session(20, 100)
    whole = _cells_in(messages)
    _fit_context(messages, 400_000)
    assert _cells_in(messages) == whole
    _fit_context(messages, 20_000)
    left = _cells_in(messages)
    assert messages[1].content == "THE TASK"
    assert len(left) == 20
    assert left[0] == "x0 = 0\nprint(x0)"
    assert left[-2:] == whole[-2:]
    assert sum(map(len, left)) < 20_000
    _fit_context(messages, 1_000)
    assert _cells_in(messages)[-2:] == whole[-2:]


def test_where_notes_are_not_enough_old_cells_go_whole_that_show_nothing() -> None:
    """Four calls of a session lost the task with every output and every note taken out."""
    from iterate.core.coder import _ELIDED, _fit_context

    messages = _long_session(12, 0)
    for n, m in enumerate(messages):
        if m.role == "tool":
            messages[n] = m.model_copy(update={"content": "row\n" * 300 if n < 20 else "val 0.6"})
    for n, m in enumerate(messages):
        if m.tool_calls:
            code = f"x{n} = '{'a' * 900}'"
            call = m.tool_calls[0].model_copy(update={"arguments": {"code": code}})
            messages[n] = m.model_copy(update={"tool_calls": [call]})
    _fit_context(messages, 7_000)
    assert [m.content for m in messages[:2]] == ["rules", "THE TASK"]
    assert [m.role for m in messages[2:]] == ["assistant", "tool"] * (len(messages) // 2 - 1)
    assert [m.content for m in messages if m.role == "tool"][-3:] == ["val 0.6"] * 3
    assert 3 <= len(_cells_in(messages)) < 12
    assert sum(len(c) for c in _cells_in(messages)) < 7_000
    assert _ELIDED not in str(messages[2].content)


def test_a_heading_inside_a_text_is_no_note() -> None:
    from iterate.core.coder import _bare

    code = 'prompt = """\n# Task\nSay yes or no.\n"""\n# send it\nask(prompt)  # once'
    assert _bare(code) == 'prompt = """\n# Task\nSay yes or no.\n"""\nask(prompt)  # once'
    assert _bare("# only words") == "# only words"
    assert _bare("# a cell cut off\nfit(x,\n# more\n  y") == "fit(x,\n  y"
    assert _bare("s = 'a\u2028b'\n# c\ny = 2") == "s = 'a\u2028b'\ny = 2"


def test_one_output_takes_at_most_a_fifth_of_the_window(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    for budget, most in ((40_000, 8_100), (400_000, 20_100)):
        kernel: Any = _FakeKernel(
            [CellResult("loaded", ""), CellResult("X" * 30_000, "")],
            predictions=b"0\n" * ds.n_test,
        )
        fake = _FakeLLM([_run("print(names)"), _finish(), _finish()])
        CodingAgent(fake, kernel, metric="f1", context_budget_chars=budget).run(
            dataset=ds, brief="b", experiment_id="w1"
        )
        shown = next(m.content or "" for m in fake.calls[-1] if "XXX" in (m.content or ""))
        assert most - 200 < shown.count("X") < most


_LIST = "\n\nVariables defined now (build on these; don't re-import or re-load):\n"


class _ListingKernel(_FakeKernel):
    """Its list of variables says how often it was asked for."""

    asked = 0

    def namespace_summary(self) -> str:
        self.asked += 1
        return f"a = {self.asked}"


def _listed(tmp_path: Path, *cells: CellResult) -> list[list[str]]:
    """What stands under the session's cells at each call after the first."""
    ds = _dataset(tmp_path)
    kernel = _ListingKernel([CellResult("loaded", ""), *cells], predictions=b"0\n" * ds.n_test)
    sent = [_run(f"a = {n}") for n, cell in enumerate(cells) if cell.stdout != "loaded again"]
    fake = _FakeLLM([*sent, _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1").run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e"
    )
    calls = fake.calls[1 : len(sent) + 1]
    return [[m.content or "" for m in call if m.role == "tool"] for call in calls]


def test_only_the_newest_output_carries_the_list_of_variables(tmp_path: Path) -> None:
    assert _listed(tmp_path, *(CellResult(f"out {n}", "") for n in (1, 2, 3))) == [
        [f"out 1{_LIST}a = 1"],
        ["out 1", f"out 2{_LIST}a = 2"],
        ["out 1", "out 2", f"out 3{_LIST}a = 3"],
    ]


def test_a_cell_that_timed_out_leaves_the_last_list_where_it_was(tmp_path: Path) -> None:
    first, second = _listed(
        tmp_path, CellResult("out 1", ""), CellResult("out 2", "", timed_out=True)
    )[-1]
    assert first == f"out 1{_LIST}a = 1"
    assert _LIST not in second


@pytest.mark.parametrize("ended", [False, True], ids=["it would not stop", "Python ended"])
def test_a_restart_leaves_no_list_from_before_it(tmp_path: Path, ended: bool) -> None:
    gone = CellResult("", "", timed_out=True, restarted=True, ended=ended)
    cells = (CellResult("out 1", ""), gone, CellResult("loaded again", ""))
    first, second = _listed(tmp_path, *cells)[-1]
    assert first == "out 1"
    assert _LIST not in second


class _Lists(_FakeKernel):
    """Its lists of variables, in turn. None: Python had ended by then."""

    def __init__(self, results: list[CellResult], lists: list[str | None], preds: bytes) -> None:
        super().__init__(results, predictions=preds)
        self._lists = [*lists]

    def namespace_summary(self) -> str | None:  # type: ignore[override]
        return self._lists.pop(0)


def _told_after(tmp_path: Path, lists: list[str | None], *results: CellResult) -> list[str]:
    ds = _dataset(tmp_path)
    kernel = _Lists([CellResult("loaded", ""), *results], lists, b"0\n" * ds.n_test)
    fake = _FakeLLM([*(_run(f"a = {n}") for n in range(len(lists))), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1").run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e"
    )
    return _tool_replies(fake)[: len(lists)]


def test_a_python_that_ends_behind_a_cell_is_opened_again_and_the_model_told(
    tmp_path: Path,
) -> None:
    """exit() lets its cell run on, so the list of variables is what meets the dead kernel."""
    results = [CellResult(said, "") for said in ("out 1", "worked on", "loaded again", "out 3")]
    first, second, third = _told_after(tmp_path, ["a = 1", None, "a = 3"], *results)

    assert first == "out 1"
    assert second.startswith("worked on\n\nPython itself ended")
    assert second.endswith("loaded again")
    assert third == f"out 3{_LIST}a = 3"


def test_where_nothing_is_defined_any_more_no_list_says_otherwise(tmp_path: Path) -> None:
    results = [CellResult(said, "") for said in ("out 1", "all gone")]
    assert _told_after(tmp_path, ["a = 1", ""], *results) == ["out 1", "all gone"]


def test_a_long_session_keeps_its_results_where_the_lists_would_have_filled_the_prompt(
    tmp_path: Path,
) -> None:
    from iterate.core.coder import _ELIDED

    class _Wide(_FakeKernel):
        def namespace_summary(self) -> str:
            return "\n".join(f"Xa_{n} DataFrame (4507, {n})" for n in range(40))

    ds = _dataset(tmp_path)
    results = [f"val f1 0.6{n}" for n in range(8)]
    kernel = _Wide(
        [CellResult("loaded", ""), *(CellResult(r, "") for r in results)],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _FakeLLM([*(_run(f"a = {n}") for n in range(8)), _finish(), _finish()])
    CodingAgent(  # type: ignore[arg-type]
        fake, kernel, metric="f1", context_budget_chars=sum(map(len, _opening(ds, "f1"))) + 4_000
    ).run(dataset=ds, brief="b", experiment_id="e")

    replies = _tool_replies(fake)
    assert [r.partition(_LIST)[0] for r in replies[:8]] == results
    assert _ELIDED not in replies


def test_starting_code_seeds_the_prompt(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run(_FIT_AND_WRITE), _finish(), _finish()])
    CodingAgent(fake, LocalKernel(), metric="f1").run(
        dataset=ds,
        brief="b",
        experiment_id="e",
        starting_code="WINNING_PIPELINE = 1  # prior best",
        starting_score=0.55,
    )
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "BEST APPROACH SO FAR" in sent  # the prior best is offered as a starting point
    assert "WINNING_PIPELINE" in sent
    assert "0.5500" in sent


def test_predictions_with_an_index_column_are_rejected_at_finish(tmp_path: Path) -> None:
    # run 18 iter 3: to_csv without index=False shipped "0,0" lines — right line
    # count, unscorable values, the only FAILED iteration in 100+. The finish gate
    # must catch it in-session with the precise fix named.
    from iterate.core.coder import _validate_predictions

    n = 5
    indexed = "\n".join(f"{i},1" for i in range(n)).encode()
    reason = _validate_predictions(indexed, n)
    assert reason is not None
    assert "index=False" in reason
    # a clean single-column file still passes
    assert _validate_predictions(b"1\n0\n1\n0\n1\n", n) is None
    # string labels containing commas but NOT an index pattern also pass
    assert _validate_predictions(b"a,b\nc,d\nx\ny\nz\n", n) is None


def test_finish_is_rejected_until_valid_predictions_exist(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    # 1st finish has no predictions yet -> rejected; then it writes them; 2nd finish -> ends.
    fake = _FakeLLM([_finish(), _run(_FIT_AND_WRITE), _finish(), _finish()])
    out = CodingAgent(fake, LocalKernel(), metric="f1").run(
        dataset=ds, brief="b", experiment_id="e5"
    )
    assert out.result.succeeded, out.result.error  # the early finish didn't end it empty-handed
    assert out.result.metrics is not None
    # finish(rejected) -> run(write) -> finish(improve nudge) -> finish(accepted)
    assert len(fake.calls) == 4
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert len(agent_cells) == 1  # only the write cell; finish runs no code


def test_early_finish_gets_one_improve_nudge_then_accepts(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    # predictions are valid from the start, but ~no budget was spent: the first
    # finish is answered with the improve nudge; the second always ends the session.
    kernel = _FakeKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1").run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e12"
    )
    assert out.result.succeeded, out.result.error
    sent = "\n".join(m.content or "" for m in fake.calls[-1])
    assert "make at least one more data-justified improvement" in sent
    assert sent.count("data-justified improvement") == 1  # nudged exactly once


def test_no_improve_nudge_when_budget_mostly_spent(tmp_path: Path) -> None:
    import time as _time

    ds = _dataset(tmp_path)

    class _SlowKernel(_FakeKernel):
        def run_cell(self, code: str, *, timeout: float) -> CellResult:
            if "a=1" not in code:  # only the agent cell is slow, not the preamble
                return super().run_cell(code, timeout=timeout)
            _time.sleep(0.06)
            return super().run_cell(code, timeout=timeout)

    kernel = _SlowKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    fake = _FakeLLM([_run("a=1"), _finish()])  # a lone finish — no nudge expected
    out = CodingAgent(fake, kernel, metric="f1", deadline_seconds=0.1).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e13"
    )
    assert out.result.succeeded, out.result.error
    assert len(fake.calls) == 2  # over half the budget spent -> finish accepted directly


class _CountingKernel(_FakeKernel):
    """Records how many cells actually reached the kernel (the breaker should keep
    duplicates from ever executing)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.executed: list[str] = []

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        self.executed.append(code)
        return super().run_cell(code, timeout=timeout)


def test_identical_cell_is_not_executed_twice(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _CountingKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    # the model submits the SAME cell twice, then finishes
    fake = _FakeLLM(
        [_run("print(X_train.shape)"), _run("print(X_train.shape)"), _finish(), _finish()]
    )
    out = CodingAgent(fake, kernel, metric="f1", max_cells=6).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e14"
    )
    assert out.result.succeeded, out.result.error
    # only ONE print cell reached the kernel (executed code carries a reset prefix)
    assert sum(1 for c in kernel.executed if "print(X_train.shape)" in c) == 1
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert len(agent_cells) == 1  # the duplicate was never recorded as a run cell
    sent = "\n".join(m.content or "" for m in fake.calls[-1])
    assert "already ran an identical cell" in sent


def _ran(tmp_path: Path, *sent: str, results: tuple[CellResult, ...] = (), **family: Any) -> str:
    """Which of the cells sent ran, as a letter for each: "x" for one that was refused."""
    ds = _dataset(tmp_path)
    kernel = _CountingKernel([CellResult("loaded", ""), *results], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([*map(_run, sent), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=len(sent) + 2, **family).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e"
    )
    refused = ["already ran an identical cell" in reply for reply in _tool_replies(fake)]
    assert sum(any(code.endswith(cell) for cell in sent) for code in kernel.executed) == (
        len(sent) - sum(refused[: len(sent)])
    )
    return "".join("x" if no else "o" for no in refused[: len(sent)])


@pytest.mark.parametrize(
    ("cells", "ran"),
    [
        (("m = A().fit(X, y)", "write(m)", "m = B().fit(X, y)", "write(m)"), "oooo"),
        (("m = A().fit(X, y)", "write(m)", "m.set_params(c=2)", "write(m)"), "oooo"),
        (("m = A().fit(X, y)", "write(m)", "print(m)", "write(m)"), "ooox"),
        (("write(m)", "write(m)"), "ox"),
        (("m = A()", "m.fit(X, y)", "m.fit(X, y)"), "oox"),
        # Two that take turns, each with a model of its own under the same name.
        (("m = A()\nwrite(m)", "m = B()\nwrite(m)") * 2, "ooxx"),
        (("from z import A\nprint(A)", "from z import A\nwrite(A)") * 2, "ooxx"),
        # Lists and settings that change in place.
        (("how = {}", "fit(**how)", "how.update(c=1)", "fit(**how)", "fit(**how)"), "oooox"),
        (("cols = pick(X)", "fit(cols)", "cols.remove('a')", "fit(cols)"), "oooo"),
        # What a cell does to the rows ends with the cell.
        (("X_train['r'] = 1\nprint(X_train)", "X_train['q'] = 1\nwrite(X_train)") * 2, "ooxx"),
    ],
)
def test_a_cell_is_a_repeat_until_something_it_reads_has_changed(
    tmp_path: Path, cells: tuple[str, ...], ran: str
) -> None:
    assert _ran(tmp_path, *cells) == ran


def test_a_photo_cell_may_run_again_once_the_network_it_asks_was_handed_to_another(
    tmp_path: Path,
) -> None:
    """A call trains it in place, and nothing in the cell says so."""
    made, submits, trains = "net = Net()", "submit(evaluate(net))", "train(net, 30)"
    assert _ran(tmp_path, made, submits, submits, trains, submits, family="vision") == "ooxoo"
    assert _ran(tmp_path, made, submits, "train(other, 30)", submits, family="vision") == "ooox"
    assert _ran(tmp_path, made, submits, trains, submits) == "ooox"
    # What every cell reads of the harness's own is no network.
    first, second = "a = fit(DEVICE, FIT_IDX)", "b = fit(DEVICE, FIT_IDX, 9)"
    assert _ran(tmp_path, first, second, first, second, family="vision") == "ooxx"


@pytest.mark.parametrize("ranks", ["rank(A)", "for p in (A, B):\n    rank(p)"])
def test_the_best_prompt_is_submitted_again_once_another_one_was_ranked(
    tmp_path: Path, ranks: str
) -> None:
    submits = "submit(best())"
    sent = (submits, submits, ranks, submits, submits)
    assert _ran(tmp_path, *sent, family="prompt") == "oxoox"


def test_a_prompt_ranked_through_a_function_of_the_sessions_own_counts_as_ranked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its cell does not say rank(). What was ranked stands on the board."""
    ranked: list[str] = []
    runs, reads = _CountingKernel.run_cell, _CountingKernel.read_output

    def run_cell(self: _CountingKernel, code: str, *, timeout: float) -> CellResult:
        ranked.extend(["a row\n"] * code.endswith("attempt(A)"))
        return runs(self, code, timeout=timeout)

    def read_output(self: _CountingKernel, name: str) -> bytes | None:
        return "".join(ranked).encode() if name == codegen.BOARD_JSONL else reads(self, name)

    monkeypatch.setattr(_CountingKernel, "run_cell", run_cell)
    monkeypatch.setattr(_CountingKernel, "read_output", read_output)
    sent = ("submit(best())", "print(A)", "submit(best())", "attempt(A)", "submit(best())")
    assert _ran(tmp_path, *sent, family="prompt") == "ooxoo"


@pytest.mark.parametrize(
    ("family", "ended", "ran"),
    [("prompt", False, "oox"), ("prompt", True, "oxx"), ("tabular", False, "oxx")],
    ids=["a prompt", "Python ended", "a table"],
)
def test_a_prompt_cell_that_was_stopped_goes_on_from_its_answers_when_it_is_sent_again(
    tmp_path: Path, family: str, ended: bool, ran: str
) -> None:
    """The next finish asks for this very cell. On a table it would fit for as long again."""
    results = (CellResult("", "", timed_out=True, ended=ended, restarted=ended),)
    assert _ran(tmp_path, *("submit(best())",) * 3, results=results, family=family) == ran


def test_a_cell_the_provider_gave_no_reply_to_may_be_sent_again(tmp_path: Path) -> None:
    failed = "NoReplyError: the provider did not answer 40 of 40 records, each asked twice"
    results = (CellResult("", "", error=failed), CellResult("submitted 8 answers", ""))
    sent = ("submit(best())",) * 3
    assert _ran(tmp_path, *sent, results=results, family="prompt") == "oox"


@pytest.mark.parametrize(
    "result",
    [
        CellResult("", "", timed_out=True, restarted=True, ended=True),
        CellResult("", "", timed_out=True, restarted=True),
    ],
    ids=["Python ended", "it would not stop"],
)
def test_a_cell_that_cost_the_kernel_is_not_run_again_whatever_is_made_anew(
    tmp_path: Path, result: CellResult
) -> None:
    results = (CellResult("", ""), result)
    sent = ("m = A()", "m.fit(X, y)", "m = A()", "m.fit(X, y)")
    assert _ran(tmp_path, *sent, results=results) == "ooox"


def test_a_cell_whose_best_stopped_for_time_may_run_again(tmp_path: Path) -> None:
    """best() goes on from the answers it already has, so the same cell sent again does
    new work: the breaker lets it through, once per stop."""
    ds = _dataset(tmp_path)
    stopped = CellResult(
        f"best: time ran out at 157 records; send the same cell {codegen.GOES_ON}",
        "",
        error="TimeoutError: best() stopped at 157 records, before this cell's time limit",
    )
    kernel = _CountingKernel(
        [CellResult("loaded", ""), stopped, CellResult("submitted 8 answers", "")],
        predictions=b"0\n" * ds.n_test,
    )
    cell = "submit(best())"
    fake = _FakeLLM([_run(cell), _run(cell), _run(cell), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e14b"
    )

    assert sum(1 for c in kernel.executed if c.endswith(cell)) == 2
    sent = "\n".join(m.content or "" for m in fake.calls[-1])
    assert "already ran an identical cell" in sent


def test_a_check_that_takes_many_cells_is_not_a_run_of_errors(tmp_path: Path) -> None:
    """Each stop is progress the cache keeps, so seven in a row do not end the session the
    way seven errored cells do."""
    ds = _dataset(tmp_path)
    stopped = CellResult(
        f"rank: time ran out at 54 of 1,000 records for BASE; send the same cell {codegen.GOES_ON}",
        "",
        error="TimeoutError: rank() stopped at 54 of 1,000 records",
    )
    kernel = _CountingKernel(
        [CellResult("loaded", ""), *[stopped] * 7, CellResult("submitted 8 answers", "")],
        predictions=b"0\n" * ds.n_test,
    )
    cell = "rank(BASE)"
    fake = _FakeLLM([*[_run(cell)] * 8, _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=12).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e14c"
    )

    assert sum(1 for c in kernel.executed if c.endswith(cell)) == 8


def test_a_callable_prefix_is_handed_the_kernel_seconds_used_before_each_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import coder as coder_mod

    ticks = iter(float(t) for t in range(0, 100, 5))
    monkeypatch.setattr(coder_mod.time, "monotonic", lambda: next(ticks))
    ds = _dataset(tmp_path)
    kernel = _CountingKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_run("a = 1"), _run("b = 2"), _finish(), _finish()])
    CodingAgent(  # type: ignore[arg-type]
        fake, kernel, metric="f1", max_cells=6, cell_prefix=lambda used: f"# used {used}\n"
    ).run(dataset=ds, brief="b", experiment_id="e14d")

    agent = [c for c in kernel.executed if c.endswith(("a = 1", "b = 2"))]
    assert [c.splitlines()[0] for c in agent] == ["# used 0.0", "# used 5.0"]


def test_a_prompt_cell_cut_at_its_limit_is_told_its_answers_are_kept() -> None:
    """A table cell that times out should change approach; a prompt cell's answers are
    cached as they land, so sending it again goes on from them."""
    agent = CodingAgent(object(), object(), metric="f1", family="prompt")  # type: ignore[arg-type]
    said = agent._nudge("timeout_nudge").format(seconds=600)

    assert "LogisticRegression" not in said
    assert "Every answer that landed is cached" in said
    assert "again to finish" in said


@pytest.mark.parametrize(
    ("written", "said"),
    [
        (
            False,
            "Not done: predictions.csv was not found in the working directory. A rank() score is "
            "not a submission. In your NEXT cell call submit(best()) and read the line it prints, "
            "THEN call finish.",
        ),
        (
            True,
            "Your submission is valid, and most of the working budget remains. rank() ONE more "
            "variant, shaped by a mistake you read, then call submit(best()) and finish again. If "
            "no change is justified, call finish again now and it will be accepted.",
        ),
    ],
    ids=["with nothing", "early"],
)
def test_a_prompt_session_that_ends_with_nothing_or_early_is_sent_to_submit_the_best(
    tmp_path: Path, written: bool, said: str
) -> None:
    ds = _dataset(tmp_path)
    kernel = _FakeKernel(
        [CellResult("loaded", "")], predictions=b"0\n" * ds.n_test if written else None
    )
    fake = _FakeLLM([_finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", family="prompt", max_cells=2).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e"
    )
    assert _tool_replies(fake) == [said]


def test_breaker_catches_a_cycle_within_the_window(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _CountingKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    # cycle A,B,A,B — the second A and second B must both be rejected (window > 1)
    fake = _FakeLLM([_run("a"), _run("b"), _run("a"), _run("b"), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=10).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e15"
    )
    # executed cells carry a reset prefix, so match on the trailing agent code
    assert sum(1 for c in kernel.executed if c.endswith("\na")) == 1
    assert sum(1 for c in kernel.executed if c.endswith("\nb")) == 1


def test_breaker_treats_whitespace_noise_as_repeat_but_real_change_runs(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _CountingKernel(
        [CellResult("loaded", ""), CellResult("ok", ""), CellResult("ok", "")],
        predictions=b"0\n" * ds.n_test,
    )
    # only-whitespace/blank-line and full-line-comment edits normalize to the original
    # (a repeat); any real code change runs.
    noise = "  x = 1\n\n# a comment line"
    fake = _FakeLLM([_run("x = 1"), _run(noise), _run("x = 2"), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e16"
    )
    # executed code carries a reset prefix; match on substring
    assert sum(1 for c in kernel.executed if c.endswith("\nx = 1")) == 1  # original ran once
    assert any("x = 2" in c for c in kernel.executed)  # real change ran
    assert not any("# a comment line" in c for c in kernel.executed)  # cosmetic repeat blocked


def test_same_error_breaker_escalates_when_one_error_recurs(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    err = "ValueError: could not convert string to float: 'Male'"
    # three DISTINCT cells (so the repeated-cell breaker stays silent) all hitting the
    # SAME error, then a clean write + finish. The escalation must fire after the 3rd.
    kernel = _FakeKernel(
        [
            CellResult("loaded", ""),
            CellResult("", "", error=err),
            CellResult("", "", error=err),
            CellResult("", "", error=err),
        ],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _FakeLLM([_run("a=1"), _run("b=2"), _run("c=3"), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=8, install=False).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="esame"
    )
    allmsgs = "\n".join(m.content or "" for call in fake.calls for m in call)
    assert "hit the SAME error repeatedly" in allmsgs  # escalated, naming the error
    assert "could not convert string to float" in allmsgs


def _names_error(column: str) -> CellResult:
    return CellResult(
        "",
        "",
        error="ValueError                       Traceback (most recent call last)\n"
        "ValueError: The feature names should match those that were passed during fit.\n"
        f"Feature names seen at fit time, yet now missing:\n- {column}\n",
    )


_NAMED_BY_TYPE = (
    "ValueError: The feature names should match those that were passed during fit. "
    "Feature names seen at fit time, yet now missing: - Value"
)


@pytest.mark.parametrize(
    ("columns", "nudged"), [(("Value",) * 3, True), (("Value", "Price", "Value"), False)]
)
def test_an_error_that_ends_in_a_column_name_is_counted_and_named_by_its_type(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, columns: tuple[str, ...], nudged: bool
) -> None:
    caplog.set_level("INFO", logger="iterate.core.coder")
    ds = _dataset(tmp_path)
    kernel = _FakeKernel(
        [CellResult("loaded", ""), *map(_names_error, columns)], predictions=b"0\n" * ds.n_test
    )
    fake = _FakeLLM([_run("a=1"), _run("b=2"), _run("c=3"), _finish(), _finish()])
    agent = CodingAgent(fake, kernel, metric="f1", max_cells=8)  # type: ignore[arg-type]
    agent.run(dataset=ds, brief="b", experiment_id="enames")
    heard = "\n".join(m.content or "" for call in fake.calls for m in call)

    assert ("You have hit the SAME error repeatedly" in heard) is nudged
    assert (f"SAME error repeatedly: {_NAMED_BY_TYPE}. Cosmetic changes" in heard) is nudged
    assert f"coder[enames]: cell 1 error: {_NAMED_BY_TYPE} (" in caplog.text


def test_the_record_of_a_lost_session_names_its_last_error_by_its_type() -> None:
    from iterate.core.coder import Cell, _failure_forensics

    lost = Cell("model.predict(X_ho)", "", "", _names_error("Value").error, "agent")

    assert _failure_forensics([lost]) == f"1 cell(s) errored; last: {_NAMED_BY_TYPE}"


def test_inputs_reset_to_pristine_before_each_cell(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)  # X_train has 2 feature columns (num, cat)
    # cell 1 mutates X_train in place (adds a column); cell 2 must see it gone, because
    # the harness restores the canonical inputs at the top of every cell.
    fake = _FakeLLM(
        [
            _run("X_train['injected'] = 1\nprint('in-cell cols:', X_train.shape[1])"),
            _run("print('next-cell cols:', X_train.shape[1])"),
        ]
    )
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=2).run(
        dataset=ds, brief="b", experiment_id="ereset"
    )
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert "in-cell cols: 3" in agent_cells[0].stdout  # mutation visible within its cell
    assert "next-cell cols: 2" in agent_cells[1].stdout  # but reset for the next cell


def test_thinking_is_attached_to_the_cell_it_produced(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    thought = ChatResponse(
        model="fake-model",
        thinking="Look at dtypes first, then build X_tr.",
        tool_calls=[ToolCall(id="c", name="run_cell", arguments={"code": "x = 1"})],
    )
    kernel = _FakeKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    fake = _FakeLLM([thought, _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=4).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="ethink"
    )
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert agent_cells[0].thinking == "Look at dtypes first, then build X_tr."
    preamble = [c for c in out.cells if c.source == "preamble"]
    assert preamble[0].thinking is None  # host cells never carry model reasoning


def test_session_without_predictions_banks_the_fallback_floor(tmp_path: Path) -> None:
    # The submission guarantee: the agent never writes predictions.csv and burns its
    # budget — the harness banks the canned baseline as a floor instead of a total loss.
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run("x = 1"), _run("y = 2")])
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=2).run(
        dataset=ds, brief="b", experiment_id="e3"
    )
    assert out.result.succeeded, out.result.error
    fallback = [c for c in out.cells if c.source == "fallback"]
    assert len(fallback) == 1
    assert "LogisticRegression" in fallback[0].code
    assert "fallback baseline banked" in fallback[0].stdout


def test_fallback_banks_the_carried_best_before_the_canned_baseline(tmp_path: Path) -> None:
    # With carried-forward best code available, a failed session degrades to roughly
    # the best score (re-run the carried code), not all the way down to the baseline.
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run("x = 1")])
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=1).run(
        dataset=ds,
        brief="b",
        experiment_id="e3b",
        starting_code=_FIT_AND_WRITE,
        starting_score=0.6,
    )
    assert out.result.succeeded, out.result.error
    fallback = [c for c in out.cells if c.source == "fallback"]
    assert len(fallback) == 1
    assert "LogisticRegression" in fallback[0].code  # the carried code, not the canned HGB


def test_fallback_falls_through_to_the_canned_baseline_when_carried_code_errors(
    tmp_path: Path,
) -> None:
    # the carried-forward best can itself be broken (e.g. it depended on session
    # state); the guarantee must then bank the canned baseline, not give up.
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run("x = 1")])
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=1).run(
        dataset=ds,
        brief="b",
        experiment_id="e3d",
        starting_code="raise RuntimeError('carried code broken')",
        starting_score=0.6,
    )
    assert out.result.succeeded, out.result.error
    fallback = [c for c in out.cells if c.source == "fallback"]
    assert len(fallback) == 2  # carried attempt (errored) + canned baseline (banked)
    assert fallback[0].error is not None
    assert "LogisticRegression" in fallback[1].code
    assert "fallback baseline banked" in fallback[1].stdout


def test_a_valid_submission_is_never_clobbered_by_the_floor(tmp_path: Path) -> None:
    # the session DID submit validly; the fallback must not run at all.
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run(_FIT_AND_WRITE), _finish()])
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=2).run(
        dataset=ds, brief="b", experiment_id="e3e"
    )
    assert out.result.succeeded, out.result.error
    assert not [c for c in out.cells if c.source == "fallback"]


def test_identical_submission_gets_one_corrective_nudge_then_accepts(tmp_path: Path) -> None:
    # live run: six byte-identical submissions in a row. A finish whose predictions
    # hash to ANY earlier experiment's digest gets ONE corrective message; the next
    # finish is accepted (a nudge, not a wall — a proven-worse lever may
    # legitimately end with the carried best re-submitted).
    import hashlib as _hashlib

    ds = _dataset(tmp_path)
    preds = b"0\n" * ds.n_test
    kernel = _FakeKernel([CellResult("loaded", ""), CellResult("ok", "")], predictions=preds)
    fake = _FakeLLM([_run("x = 1"), _finish(), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds,
        brief="b",
        experiment_id="g1",
        # the matching digest is a NON-best sibling's — the gate must still fire
        seen_digests={"unrelated-digest", _hashlib.sha256(preds).hexdigest()},
    )
    assert out.result.succeeded, out.result.error
    final_conversation = "\n".join(m.content or "" for m in fake.calls[-1])
    assert final_conversation.count("byte-identical to an earlier experiment") == 1  # fired once


def test_briefed_lever_missing_from_code_gets_one_corrective_nudge(tmp_path: Path) -> None:
    # live run: class_weight was briefed three times and never appeared in a single
    # cell. A finish without any lever marker in executed code gets ONE corrective.
    ds = _dataset(tmp_path)
    kernel = _FakeKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    fake = _FakeLLM([_run("x = 1"), _finish(), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds,
        brief="b",
        experiment_id="g2",
        brief_markers=("class_weight", "scale_pos_weight", "smote", "threshold"),
    )
    assert out.result.succeeded, out.result.error
    final_conversation = "\n".join(m.content or "" for m in fake.calls[-1])
    assert final_conversation.count("Not seen yet: the briefed change") == 1


def test_lever_gate_ignores_markers_inherited_from_the_carried_code(tmp_path: Path) -> None:
    # run-5 false-pass: 'imbalance-or-threshold' was briefed (class_weight), the coder
    # only rebuilt the carried pipeline — whose inherited line contains 'threshold' —
    # and the gate stayed silent. Markers must count on NEW lines only.
    ds = _dataset(tmp_path)
    carried = "model = HGB().fit(Xa, ya)\npreds = (proba >= 0.4)  # threshold write"
    kernel = _FakeKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    # the coder byte-copies the carried threshold line and adds nothing lever-shaped
    fake = _FakeLLM(
        [_run("preds = (proba >= 0.4)  # threshold write"), _finish(), _finish(), _finish()]
    )
    out = CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds,
        brief="b",
        experiment_id="g4",
        starting_code=carried,
        brief_markers=("class_weight", "scale_pos_weight", "smote", "threshold"),
    )
    assert out.result.succeeded, out.result.error
    final_conversation = "\n".join(m.content or "" for m in fake.calls[-1])
    assert final_conversation.count("Not seen yet: the briefed change") == 1  # gate FIRED


def test_lever_gate_accepts_a_new_line_bearing_the_marker(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    carried = "preds = (proba >= 0.4)  # threshold write"
    kernel = _FakeKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    # a genuinely NEW threshold sweep line — the lever was pulled this session
    fake = _FakeLLM([_run("best_threshold = sweep(0.2, 0.6)"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds,
        brief="b",
        experiment_id="g5",
        starting_code=carried,
        brief_markers=("class_weight", "scale_pos_weight", "smote", "threshold"),
    )
    assert out.result.succeeded, out.result.error
    final_conversation = "\n".join(m.content or "" for m in fake.calls[-1])
    assert "Not seen yet" not in final_conversation


@pytest.mark.parametrize(
    ("cell", "nudges"),
    [("p = np.mean([m.predict(Xb) for m in bags], axis=0)", 0), ("p = m.predict(Xb)", 1)],
    ids=["averaged by hand", "not done"],
)
def test_the_gate_takes_a_change_written_by_hand(tmp_path: Path, cell: str, nudges: int) -> None:
    from iterate.core.supervisor import lever_markers_for_brief

    ds = _dataset(tmp_path)
    kernel: Any = _FakeKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    fake = _FakeLLM([_run(cell), _finish(), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=8).run(
        dataset=ds,
        brief="b",
        experiment_id="g6",
        brief_markers=lever_markers_for_brief("next: ensembling: average the best over 15 bags."),
    )
    said = "\n".join(m.content or "" for m in fake.calls[-1])
    names = "votingclassifier, stackingclassifier, votingregressor"
    looked = (
        f"it looked for markers like {names} on the lines you added, in cells that ran to their "
        "end, and found none"
    )
    assert said.count(looked) == said.count("in another way and measured it, that counts") == nudges


def test_a_change_that_only_crashed_is_sent_back_with_its_error(tmp_path: Path) -> None:
    """A live try never got back to the model it was sent for, and the next one met its error."""
    from iterate.core.supervisor import lever_markers_for_brief

    ds = _dataset(tmp_path)
    names = "ValueError: feature_names must be string, and may not contain [, ] or <"
    kernel: Any = _FakeKernel(
        [CellResult("loaded", ""), CellResult("", "", error=names), CellResult("ok", "")],
        predictions=b"0\n" * ds.n_test,
    )
    cells = [_run("m = XGBRegressor().fit(Xa, ya)"), _run("m = HGB().fit(Xa, ya)")]
    fake = _FakeLLM([*cells, _finish(), _finish(), _finish()])
    order = "next: model-swap: replace HistGradientBoostingRegressor with XGBRegressor."
    CodingAgent(fake, kernel, metric="f1", max_cells=8).run(
        dataset=ds, brief="b", experiment_id="g7", brief_markers=lever_markers_for_brief(order)
    )
    told = [m.content or "" for m in fake.calls[-1] if "Not seen yet" in (m.content or "")]
    assert len(told) == 1
    assert "it looked for markers like xgb, " in told[0]
    assert told[0].endswith(f" The cell that held it stopped with: {names}")


def test_gates_stay_quiet_when_the_lever_landed_and_predictions_differ(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _FakeKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    fake = _FakeLLM([_run("model = HGB(class_weight='balanced')"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds,
        brief="b",
        experiment_id="g3",
        brief_markers=("class_weight",),
        seen_digests={"some-other-digest"},
    )
    assert out.result.succeeded, out.result.error
    sent = "\n".join(m.content or "" for call in fake.calls for m in call)
    assert "byte-identical" not in sent
    assert "Not seen yet" not in sent


def test_truncated_cell_is_rejected_unexecuted_and_the_retry_runs(tmp_path: Path) -> None:
    # live runs: cells arrived cut mid-token and died as 'unexpected EOF' — the
    # guard must reject them for free (no kernel time) and let the full cell run.
    ds = _dataset(tmp_path)
    kernel = _CountingKernel(
        [CellResult("loaded", ""), CellResult("ok", "")], predictions=b"0\n" * ds.n_test
    )
    truncated = "Xa_cat = pd.DataFrame(enc.fit_transform(Xa_raw[cat_cols]"  # never closed
    fake = _FakeLLM([_run(truncated), _run("x = 1"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="t1"
    )
    assert out.result.succeeded, out.result.error
    assert len(kernel.executed) == 2  # preamble + the retry; the chopped cell never ran
    sent = "\n".join(m.content or "" for m in fake.calls[-1])
    assert "arrived INCOMPLETE" in sent
    # the truncated cell is not recorded as an executed (errored) cell
    assert all("fit_transform(Xa_raw" not in c.code for c in out.cells)


def test_ordinary_syntax_errors_still_execute_for_the_real_traceback(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run("def broken(:\n    pass"), _run(_FIT_AND_WRITE), _finish(), _finish()])
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8).run(
        dataset=ds, brief="b", experiment_id="t2"
    )
    assert out.result.succeeded, out.result.error
    errored = [c for c in out.cells if c.error]
    assert len(errored) == 1  # the bad-syntax cell executed and its traceback was shown


def test_wall_clock_ceiling_ends_the_session_before_any_llm_call(tmp_path: Path) -> None:
    # The kernel-time deadline does not charge LLM latency, so a thrashing session
    # is otherwise unbounded in wall-clock. A spent ceiling ends it; the floor banks.
    ds = _dataset(tmp_path)
    fake = _FakeLLM([])  # any chat would raise IndexError — proves none happens
    out = CodingAgent(fake, LocalKernel(), metric="f1", wall_ceiling_seconds=0.0).run(
        dataset=ds, brief="b", experiment_id="e11"
    )
    assert fake.calls == []
    assert out.result.succeeded, out.result.error  # the floor was still banked
    assert [c.source for c in out.cells].count("fallback") == 1


def test_consecutive_distinct_errors_end_the_session_early(tmp_path: Path) -> None:
    # A different typo each cell evades the repeat and same-error breakers (live:
    # 'X_holdut', a truncated cell, a bad column name — 32 cells, 8s kernel time).
    # Six errored cells with no success in between must end the session.
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run(f"broken_name_{i}()") for i in range(6)])
    out = CodingAgent(fake, LocalKernel(), metric="f1").run(
        dataset=ds, brief="b", experiment_id="e12"
    )
    agent_cells = [c for c in out.cells if c.source == "agent"]
    assert len(agent_cells) == 6  # ended exactly at the breaker, no further turns
    assert all(c.error for c in agent_cells)
    assert out.result.succeeded, out.result.error  # floor banked by the guarantee
    assert [c.source for c in out.cells].count("fallback") == 1


def test_a_failed_fallback_stays_a_captured_failure(tmp_path: Path) -> None:
    # If even the fallback cannot produce predictions (kernel serves none), the
    # iteration is still a captured failure, never a crash.
    ds = _dataset(tmp_path)
    kernel = _FakeKernel([CellResult("loaded", "")], predictions=None)
    fake = _FakeLLM([_run("x = 1")])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=1).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e3c"
    )
    assert not out.result.succeeded
    assert "no predictions" in (out.result.error or "")
    # the fallback WAS attempted (canned baseline; no carried code) and recorded
    assert [c.source for c in out.cells].count("fallback") == 1


class _StopsAnswering(_FakeLLM):
    """Gives its replies, then ``error``, or the server's own."""

    def __init__(self, responses: list[ChatResponse], error: Exception | None = None) -> None:
        super().__init__(responses)
        self._error = error

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        if self._responses:
            return super().chat(messages, **kwargs)
        self.calls.append(list(messages))
        if self._error is not None:
            raise self._error
        request = httpx.Request("POST", "http://localhost:11434/api/chat")
        httpx.Response(500, request=request).raise_for_status()
        raise AssertionError


@pytest.mark.parametrize(
    ("error", "why"),
    [
        (
            None,
            "Server error '500 Internal Server Error' for url 'http://localhost:11434/api/chat'",
        ),
        (httpx.ReadTimeout(""), "ReadTimeout"),
    ],
    ids=["a server's error", "an error with no words"],
)
def test_a_model_that_stops_answering_leaves_a_scored_try_when_predictions_are_on_disk(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception | None, why: str
) -> None:
    fake = _StopsAnswering([_run(_FIT_AND_WRITE)], error)
    with caplog.at_level("WARNING", logger="iterate.core.coder"):
        out = CodingAgent(fake, LocalKernel(), metric="f1").run(
            dataset=_dataset(tmp_path), brief="b", experiment_id="iter-03"
        )
    assert out.result.succeeded, out.result.error
    assert out.predictions_sha256 is not None
    assert [c.source for c in out.cells] == ["preamble", "agent"]
    assert len(fake.calls) == 2
    assert caplog.messages == [
        f"coder[iter-03]: fake-model gave no reply ({why}); ending the session with what it has"
    ]


def _answered_with(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    return httpx.HTTPStatusError(
        f"HTTP {status}", request=request, response=httpx.Response(status, request=request)
    )


class _ApiError(Exception):
    """As the libraries of OpenAI and Anthropic raise one."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


@pytest.mark.parametrize(
    "error",
    [_answered_with(400), _answered_with(503), _ApiError(429), httpx.ReadTimeout("")],
    ids=["refused", "a server's error", "too many calls", "no answer in time"],
)
@pytest.mark.parametrize(
    "cell",
    ["x = 1", "open('predictions.csv', 'w').write('0.97\\n')"],
    ids=["nothing", "no valid answers"],
)
def test_a_model_that_stops_answering_with_nothing_handed_in_fails_the_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, cell: str
) -> None:
    """A floor in place of its answers would be credited to the brief, and could win under its
    name."""
    keep_import_hooks(monkeypatch)
    kernel: Any = InProcessKernel(tmp_path / "kernel")
    agent = CodingAgent(_StopsAnswering([_run(cell)], error), kernel, metric="f1 of 1")
    with pytest.raises(type(error)):
        agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="e")


def test_a_try_whose_answers_are_on_disk_is_scored_whatever_the_provider_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_import_hooks(monkeypatch)
    kernel: Any = InProcessKernel(tmp_path / "kernel")
    fake = _StopsAnswering([_run(_FIT_AND_WRITE)], _answered_with(400))
    out = CodingAgent(fake, kernel, metric="f1 of 1").run(
        dataset=_dataset(tmp_path), brief="b", experiment_id="e"
    )
    assert out.result.succeeded, out.result.error
    assert [c.source for c in out.cells] == ["preamble", "agent"]


@pytest.mark.parametrize("replies", [[], [_finish()]], ids=["not once", "before any cell ran"])
def test_a_model_that_answered_no_cell_still_fails_the_try(
    tmp_path: Path, replies: list[ChatResponse]
) -> None:
    kernel = _FakeKernel([CellResult("loaded", "")])
    agent = CodingAgent(_StopsAnswering(replies), kernel, metric="f1")  # type: ignore[arg-type]
    with pytest.raises(httpx.HTTPStatusError):
        agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="e")


class _Garbles(_FakeLLM):
    """Its replies in turn, an error among them raised."""

    def __init__(self, turns: list[ChatResponse | Exception]) -> None:
        super().__init__([])
        self._turns = turns

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        self.calls.append(list(messages))
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


@pytest.mark.parametrize("garbled", [*GARBLED_CELLS, GARBLED_ANSWER])
def test_a_model_whose_call_could_not_be_read_is_told_so_and_its_session_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, garbled: str
) -> None:
    keep_import_hooks(monkeypatch)
    kernel: Any = InProcessKernel(tmp_path / "kernel")
    unread = error_of(garbled)
    fake = _Garbles([_run("x = 1"), unread, unread, _run(_FIT_AND_WRITE), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1 of 1").run(
        dataset=_dataset(tmp_path), brief="b", experiment_id="e"
    )
    assert out.result.succeeded, out.result.error
    assert [c.source for c in out.cells] == ["preamble", "agent", "agent"]
    told = [[m.content for m in asked if m.role == "user"][1:] for asked in fake.calls]
    nudge = PROMPTS["coder"]["unreadable_nudge"]
    # A live session took it for the cell above, which had run, and sent that one again.
    assert "is not shown above. The last cell above is an earlier one" in nudge
    assert told[:4] == [[], [], [nudge], [nudge, nudge]]


def test_a_model_whose_calls_stay_unreadable_ends_the_session_with_what_it_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_import_hooks(monkeypatch)
    unread = error_of(GARBLED_ANSWER)
    for first, scored in ((_FIT_AND_WRITE, True), ("x = 1", False)):
        kernel: Any = InProcessKernel(tmp_path / f"kernel-{scored}")
        fake = _Garbles([_run(first), unread, unread, unread])
        agent = CodingAgent(fake, kernel, metric="f1 of 1")
        ask = partial(agent.run, dataset=_dataset(tmp_path), brief="b", experiment_id="e")
        if scored:
            assert ask().result.succeeded
        else:
            with pytest.raises(httpx.HTTPStatusError):
                ask()
        assert len(fake.calls) == 4


def test_a_reply_that_can_be_read_starts_the_count_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_import_hooks(monkeypatch)
    kernel: Any = InProcessKernel(tmp_path / "kernel")
    unread = error_of(GARBLED_ANSWER)
    stuck = [unread, unread]
    fake = _Garbles(
        [_run("x = 1"), *stuck, _run("y = 1"), *stuck, _run(_FIT_AND_WRITE), _finish(), _finish()]
    )
    out = CodingAgent(fake, kernel, metric="f1 of 1").run(
        dataset=_dataset(tmp_path), brief="b", experiment_id="e"
    )
    assert out.result.succeeded, out.result.error


def test_the_loop_gives_a_try_whose_model_stopped_answering_its_row(tmp_path: Path) -> None:
    class _Briefs:
        def decide(self, **kwargs: object) -> SupervisorDecision:
            return SupervisorDecision(False, "a", "try a")

    ds = _dataset(tmp_path)

    def make_coder() -> CodingAgent:
        kernel = _FakeKernel([], predictions=b"0\n" * ds.n_test)
        return CodingAgent(_StopsAnswering([_run("a = 1")]), kernel, metric="f1")  # type: ignore[arg-type]

    run = run_supervised(
        target=ModelTarget(ds, metric="f1"),
        dataset=ds,
        supervisor=_Briefs(),  # type: ignore[arg-type]
        make_coder=make_coder,
        terminator=MaxIterations(1),
        memory=InMemoryMemory(),
        data_summary="d",
    )

    assert [(e.iteration, e.status) for e in run.history] == [(1, "completed")]


@pytest.mark.parametrize(
    ("cell", "kept"),
    [("x = 1", 2), (_FIT_AND_WRITE, 3)],
    ids=["nothing handed in", "its answers on disk"],
)
def test_the_hint_of_a_session_whose_model_stopped_answering_comes_back_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: str, kept: int
) -> None:
    from iterate.core.interactive import RunController

    keep_import_hooks(monkeypatch)
    ds, read, said = _dataset(tmp_path), [], []
    ctrl = RunController(reply=said.append)
    ctrl.submit_line("try a spline on num")

    class _Hears:
        def decide(self, **given: Any) -> SupervisorDecision:
            read.append(given.get("user_guidance"))
            return SupervisorDecision(False, "a", "try a")

    whole = [_run(_FIT_AND_WRITE), _finish(), _finish(), _finish()]
    clients = iter([_StopsAnswering([_run(cell)]), _FakeLLM([*whole]), _FakeLLM([*whole])])
    folders = iter(tmp_path / f"kernel {n}" for n in range(3))

    def make_coder() -> CodingAgent:
        kernel: Any = InProcessKernel(next(folders))
        return CodingAgent(next(clients), kernel, metric="f1 of 1", controller=ctrl)

    run = run_supervised(
        target=ModelTarget(ds, metric="f1 of 1"),
        dataset=ds,
        supervisor=_Hears(),  # type: ignore[arg-type]
        make_coder=make_coder,
        terminator=MaxIterations(3),
        memory=InMemoryMemory(),
        data_summary="d",
        controller=ctrl,
    )

    assert len(run.history) == kept
    assert read == ["try a spline on num", "try a spline on num", None]
    assert [line for line in said if "broke" in line] == [
        "that session broke before it was done. This goes into the next brief again: "
        "try a spline on num"
    ]


# ─── Interactive controller: user notes, pause, stop (v0.3) ──────────────────


def test_user_note_is_injected_at_the_cell_boundary(tmp_path: Path) -> None:
    from iterate.core.interactive import RunController

    fake = _FakeLLM([_run(_FIT_AND_WRITE), _finish(), _finish()])
    ctrl = RunController()
    ctrl.add_session_note("try a smaller learning rate")
    agent = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8, controller=ctrl)
    coding = agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="note-test")
    assert coding.result.succeeded
    flat = "\n".join(m.content or "" for call in fake.calls for m in call)
    assert "USER NOTE" in flat
    assert "smaller learning rate" in flat


_RULES = ("never use lightgbm", "never drop {rows}")
_RULES_LINE = (
    "STANDING RULES from the person (they win over the brief): "
    "never use lightgbm; never drop {rows}"
)


def _wrote_zeros() -> _FakeKernel:
    return _FakeKernel([CellResult("loaded", "")], predictions=b"0\n" * 24)


@pytest.mark.parametrize("family", ["tabular", "vision", "prompt"])
def test_typed_rules_end_the_first_message_and_without_one_no_letter_of_it_changes(
    family: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import coder as coder_module
    from iterate.core.interactive import RunController

    built: list[list[Message]] = []
    build = coder_module._build_messages

    def kept(**kwargs: Any) -> list[Message]:
        built.append(build(**kwargs))
        return list(built[-1])

    monkeypatch.setattr(coder_module, "_build_messages", kept)

    def opening(controller: RunController | None) -> list[Message]:
        fake = _FakeLLM([_run("x = 1")])
        CodingAgent(
            fake,
            _wrote_zeros(),  # type: ignore[arg-type]
            metric="f1",
            max_cells=1,
            family=family,
            controller=controller,
        ).run(dataset=_dataset(tmp_path), brief="use lightgbm", experiment_id="r")
        return fake.calls[0]

    ruled = RunController()
    for rule in _RULES:
        ruled.add_rule(rule)

    assert opening(None) == built[-1]
    assert opening(RunController()) == built[-1]
    system, first = opening(ruled)
    assert system == built[-1][0]
    assert first.content == f"{built[-1][1].content}\n\n{_RULES_LINE}"


def test_a_look_at_the_data_reads_the_typed_rules_too(tmp_path: Path) -> None:
    from iterate.core.interactive import RunController

    first: list[str] = []
    for rules in ((), _RULES):
        ctrl = RunController()
        for rule in rules:
            ctrl.add_rule(rule)
        fake = _FakeLLM([_finish()])
        agent = CodingAgent(fake, _wrote_zeros(), metric="f1", controller=ctrl)  # type: ignore[arg-type]
        agent.inspect(dataset=_dataset(tmp_path))
        first.append(fake.calls[0][-1].content or "")

    assert first[1] == f"{first[0]}\n\n{_RULES_LINE}"


def test_a_rule_typed_while_a_session_runs_reaches_that_session_and_opens_the_next(
    tmp_path: Path,
) -> None:
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController(reply=said.append)

    class Typing(_FakeLLM):
        """The person types while the model writes the first cell."""

        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            if not self.calls:
                ctrl.submit_line("never use lightgbm")
            return super().chat(messages, **kwargs)

    class Supervisor:
        def __init__(self) -> None:
            self.rules: list[tuple[str, ...]] = []

        def decide(self, *, standing_rules: Any = (), **kwargs: Any) -> SupervisorDecision:
            self.rules.append(tuple(standing_rules))
            return SupervisorDecision(False, "t", "next: use lightgbm")

        def route_message(self, text: str, *, live_session: bool) -> str:
            assert live_session
            return "rule"

    fake = Typing([_run("x = 1"), _run("x = 2"), _run("x = 1")])
    cells = iter([2, 1])

    def coder() -> CodingAgent:
        kernel: Any = _wrote_zeros()
        return CodingAgent(fake, kernel, metric="f1", max_cells=next(cells), controller=ctrl)

    supervisor = Supervisor()
    run_supervised(
        target=ModelTarget(_dataset(tmp_path), metric="f1"),
        dataset=_dataset(tmp_path),
        supervisor=supervisor,  # type: ignore[arg-type]
        make_coder=coder,
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
        controller=ctrl,
    )

    running, at_its_next_cell, next_session = fake.calls
    assert "STANDING RULES" not in (running[1].content or "")
    assert at_its_next_cell[-1] == Message(
        role="user", content=PROMPTS["coder"]["user_note_prefix"] + "never use lightgbm"
    )
    assert (at_its_next_cell[1].content or "") == (running[1].content or "")
    assert (next_session[1].content or "").endswith(
        "\n\nSTANDING RULES from the person (they win over the brief): never use lightgbm"
    )
    assert not any("USER NOTE" in (m.content or "") for m in next_session)
    assert supervisor.rules == [(), ("never use lightgbm",)]
    assert (
        "standing rule added. Every brief and every coding session from here on carries it."
        in said
    )


def test_pause_suspends_the_wall_ceiling(tmp_path: Path) -> None:
    import threading

    from iterate.core.interactive import RunController

    write_floor = (
        "import pandas as pd\n"
        "pd.Series([0]*len(X_holdout)).to_csv('predictions.csv', index=False, header=False)\n"
        "print('ok')\n"
    )
    fake = _FakeLLM([_run(write_floor), _finish(), _finish()])
    ctrl = RunController()
    ctrl.submit_line("pause")
    threading.Timer(1.2, lambda: ctrl.submit_line("resume")).start()
    agent = CodingAgent(
        fake,
        LocalKernel(),
        metric="f1",
        max_cells=8,
        controller=ctrl,
        wall_ceiling_seconds=0.8,  # smaller than the pause: fires unless suspended
    )
    coding = agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="pause-test")
    # Without the pause credit, iteration 2's ceiling check sees the 1.2s pause and
    # ends the session before the finish turn; with it, the scripted finish runs.
    assert len(fake.calls) >= 2, "the ceiling fired during the pause — no credit applied"
    assert coding.result.succeeded


def test_stop_ends_the_session_before_any_llm_turn_and_banks_a_floor(tmp_path: Path) -> None:
    from iterate.core.interactive import RunController

    fake = _FakeLLM([])  # the model must never be consulted
    ctrl = RunController()
    ctrl.submit_line("stop")
    agent = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8, controller=ctrl)
    coding = agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="stop-test")
    assert fake.calls == []
    assert any(c.source == "fallback" for c in coding.cells)
    assert coding.result.succeeded  # the canned baseline floor was banked


def test_cell_events_carry_the_code_for_the_ui(tmp_path: Path) -> None:
    from iterate.core.interactive import RunController

    fake = _FakeLLM([_run(_FIT_AND_WRITE), _finish(), _finish()])
    ctrl = RunController()
    events: list[tuple[str, dict]] = []
    ctrl.on_event = lambda kind, payload: events.append((kind, payload))
    agent = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8, controller=ctrl)
    agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="ui-test")
    cell_events = [p for k, p in events if k == "cell"]
    assert len(cell_events) == 1
    assert "LogisticRegression" in str(cell_events[0]["code"])
    assert cell_events[0]["ok"] is True
    assert cell_events[0]["index"] == 1


def test_live_cells_are_shared_during_the_session_and_cleared_after(tmp_path: Path) -> None:
    from iterate.core.interactive import RunController

    fake = _FakeLLM([_run(_FIT_AND_WRITE), _finish(), _finish()])
    ctrl = RunController()
    seen_live: list[int] = []

    def _spy_interpreter(batch: list[str], live_session: bool) -> None:
        seen_live.append(len(ctrl.live_cells or []))

    ctrl.interpreter = _spy_interpreter
    ctrl.submit_line("what is happening?")
    agent = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8, controller=ctrl)
    agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="live-test")
    assert seen_live, "the interpreter never saw a checkpoint"
    assert seen_live[0] >= 1  # at least the preamble cell was visible live
    assert ctrl.live_cells is None  # cleared when the session ended


# ─── Timeout resilience (v0.3.1: a live run lost an iteration to a fit-timeout spiral) ─


class _TimeoutKernel:
    """Every cell times out — simulates a fit that can never finish in the cap."""

    def start(self, inputs: dict) -> None:
        pass

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        return CellResult("", "", error=None, timed_out=True)

    def install(self, packages: list) -> str:
        return ""

    def namespace_summary(self) -> str:
        return ""

    def read_output(self, name: str) -> bytes | None:
        return None

    def keepalive(self) -> None:
        pass

    def blocked(self, error: str | None) -> Blocked | None:
        return None

    def close(self) -> None:
        pass


def test_timeouts_get_a_nudge_count_toward_the_breaker_and_enrich_the_failure(
    tmp_path: Path,
) -> None:
    from iterate.core.coder import _MAX_CONSECUTIVE_ERRORS

    # Each turn's cell differs slightly (as a real model retries) so the
    # repeated-cell breaker does not swallow them before the timeout counter.
    fake = _FakeLLM(
        [
            _run(f"model_{i} = HistGradientBoostingClassifier(random_state=42).fit(Xa, ya)")
            for i in range(_MAX_CONSECUTIVE_ERRORS + 2)
        ]
    )
    agent = CodingAgent(fake, _TimeoutKernel(), metric="f1", max_cells=20)  # type: ignore[arg-type]
    coding = agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="to-test")
    # the breaker sees timeouts: the session ended after the cap, not max_cells
    assert len(fake.calls) == _MAX_CONSECUTIVE_ERRORS
    # the second turn carried the timeout nudge, naming the limit and the pivot
    second_turn = "\n".join(m.content or "" for m in fake.calls[1])
    assert "per-cell limit" in second_turn
    assert "faster model family" in second_turn
    # the failure record carries the WHY, not just the contract violation
    assert coding.result.error is not None
    assert "timed out" in coding.result.error
    assert "fit(" in coding.result.error


# ─── the probability contract at the finish gate (v0.4) ──────────────────────


def test_proba_requirement_is_only_added_for_probability_metrics() -> None:
    """Every line of the coder system prompt competes for a weak model's attention,
    so an f1 run must not carry an instruction about a file it should never write."""
    from iterate.core.coder import _proba_requirement

    assert _proba_requirement("f1") == ""
    assert _proba_requirement("rmse") == ""
    for metric in ("roc_auc", "average_precision", "log_loss", "brier"):
        text = _proba_requirement(metric)
        assert "probabilities.csv" in text
        assert "predict_proba" in text


def test_validate_probabilities_mirrors_the_parser() -> None:
    from iterate.core.coder import _validate_probabilities

    assert _validate_probabilities(b"0.1\n0.9\n", 2) is None
    assert _validate_probabilities(None, 2) is not None
    assert "expected 2" in (_validate_probabilities(b"0.1\n", 2) or "")
    assert _validate_probabilities(b"0.9,0.1\n0.2,0.8\n", 2) is None
    assert _validate_probabilities(b"0.9,0.1,0\n0.2,0.8,0\n", 2, 3) is None


def test_a_misspelled_name_gets_named_and_corrected() -> None:
    """Measured across two live runs: one variable was misspelled four different
    ways (BASEL_PROMPT, BASELINES_PROMPT, BASELIN_PROMPT), each costing a cell —
    while the live namespace was ALREADY appended to every observation. A listing
    the model has to scan is not the same as being told which name was wrong.
    """
    from iterate.core.coder import name_error_hint

    namespace = "X_train DataFrame (1200, 1)\nBASELINE_PROMPT Prompt\nBASE Prompt\n"

    hint = name_error_hint("NameError: name 'BASELIN_PROMPT' is not defined", namespace)

    assert "BASELIN_PROMPT" in hint
    assert "BASELINE_PROMPT" in hint


def test_the_hint_stays_quiet_when_it_has_nothing_useful() -> None:
    """A wrong suggestion is worse than none: it sends the next cell somewhere new."""
    from iterate.core.coder import name_error_hint

    assert name_error_hint("NameError: name 'zzzz' is not defined", "X_train DataFrame\n") == ""
    assert name_error_hint("ValueError: could not convert", "X_train DataFrame\n") == ""
    assert name_error_hint(None, "X_train DataFrame\n") == ""


def test_the_hint_is_not_prompt_specific() -> None:
    """A mistyped variable is an every-path mistake."""
    from iterate.core.coder import name_error_hint

    hint = name_error_hint(
        "NameError: name 'X_trian' is not defined", "X_train DataFrame (100, 5)\ny_train Series\n"
    )

    assert "X_train" in hint


# ─── the free inspect step (carry-in 5) ───────────────────────────────────────
# Cut from v0.4 for a blast radius it turned out not to have: modelling it as an
# experiment is what demanded a fourth AttemptOutcome and the patience carve-outs.
# It submits nothing, so it produces no experiment and touches no terminator.

_PRINT_FACTS = """
print("class balance:", y_train.value_counts(normalize=True).round(2).to_dict())
print("unique values in cat:", X_train['cat'].nunique())
print("fitting model")
"""


def test_an_inspection_returns_the_facts_its_cells_printed(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run(_PRINT_FACTS), _finish()])

    findings = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8).inspect(dataset=ds)

    assert "class balance" in findings
    assert "unique values in cat" in findings
    # Progress chatter is not a data fact; the dossier's extractor is what draws
    # that line, and the inspect step deliberately reuses it rather than redrawing.
    assert "fitting model" not in findings


def test_an_inspection_finishes_without_writing_predictions(tmp_path: Path) -> None:
    """Every gate on a finish asks a question about a SUBMISSION, and an inspection
    has none — so a finish is accepted on the model's word."""
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run("print('rows:', len(X_train))"), _finish()])

    agent = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8)
    findings = agent.inspect(dataset=ds)

    assert "rows:" in findings
    assert len(fake.calls) == 2  # not re-driven for a missing predictions.csv


def test_an_inspection_that_prints_nothing_useful_returns_empty(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    fake = _FakeLLM([_run("print('working on it')"), _finish()])

    assert CodingAgent(fake, LocalKernel(), metric="f1", max_cells=8).inspect(dataset=ds) == ""


def test_a_broken_inspection_costs_the_run_nothing(tmp_path: Path) -> None:
    """A free step must never be able to fail a run: the caller gets "" and moves on."""

    class _DeadKernel(_FakeKernel):
        def run_cell(self, code: str, *, timeout: float) -> CellResult:
            raise RuntimeError("kernel died")

    ds = _dataset(tmp_path)
    agent = CodingAgent(_FakeLLM([]), _DeadKernel([]), metric="f1")  # type: ignore[arg-type]

    assert agent.inspect(dataset=ds) == ""


def test_an_inspection_whose_model_stops_answering_still_ends_with_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = CodingAgent(_StopsAnswering([_run(_PRINT_FACTS)]), LocalKernel(), metric="f1")
    with caplog.at_level("WARNING", logger="iterate.core.coder"):
        assert agent.inspect(dataset=_dataset(tmp_path)) == ""
    assert "coder[inspect]: inspection failed: Server error '500" in caplog.text


def test_an_inspection_whose_kernel_does_not_start_costs_the_look_and_not_the_run(
    tmp_path: Path,
) -> None:
    """The real loop: an experiment, the look its supervisor asked for, an experiment."""

    class _Stillborn(_FakeKernel):
        def start(self, inputs: dict[str, bytes]) -> None:
            raise RuntimeError("the kernel did not start")

    class _Curious:
        def decide(self, **kwargs: object) -> SupervisorDecision:
            return SupervisorDecision(False, "a", "try a", want_inspect=True)

    ds = _dataset(tmp_path)
    kernels = iter(
        [
            _FakeKernel([], predictions=b"0\n" * ds.n_test),
            _Stillborn([]),
            _FakeKernel([], predictions=b"1\n" * ds.n_test),
        ]
    )

    def make_coder() -> CodingAgent:
        fake = _FakeLLM([_run("print(1)"), _finish(), _finish()])
        return CodingAgent(fake, next(kernels), metric="f1", max_cells=4)  # type: ignore[arg-type]

    run = run_supervised(
        target=ModelTarget(ds, metric="f1"),
        dataset=ds,
        supervisor=_Curious(),  # type: ignore[arg-type]
        make_coder=make_coder,
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
    )

    assert run.stopped_because == "max_iterations"
    assert [experiment.result.succeeded for experiment in run.history] == [True, True]
    assert next(kernels, None) is None


# ─── a confined cell refused something (Sprint 4 Day 5) ───────────────────────


class _BlockedKernel(_FakeKernel):
    def blocked(self, error: str | None) -> Blocked | None:
        if not error or "[Errno 1]" not in error:
            return None
        return Blocked(error.rsplit("'", 2)[-2], program=error.endswith("'uv'"))


def _observation_after(error: str, tmp_path: Path, family: str = "tabular") -> str:
    ds = _dataset(tmp_path)
    kernel = _BlockedKernel(
        [CellResult("loaded", ""), CellResult("", "", error=error)],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _FakeLLM([_run("pd.read_csv('/Users/someone/data.csv')"), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=2, family=family).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e"
    )
    return next(m.content or "" for m in fake.calls[1] if m.role == "tool")


def test_a_cell_refused_a_path_outside_its_folder_is_told_which(tmp_path: Path) -> None:
    denied = "PermissionError: [Errno 1] Operation not permitted: '/Users/someone/data.csv'"
    observation = _observation_after(denied, tmp_path)
    assert observation.startswith(
        "BLOCKED: /Users/someone/data.csv is outside this session's folder"
    )
    assert "Your data is already in X_train, y_train and X_holdout" in observation


def test_the_data_line_follows_the_family(tmp_path: Path) -> None:
    from iterate.prompts import PROMPTS

    lines = PROMPTS["coder"]["outside_folder_inputs"]
    assert set(lines) >= {"tabular", "prompt"}
    denied = "PermissionError: [Errno 1] Operation not permitted: '/Users/someone/data.csv'"
    prompt = _observation_after(denied, tmp_path, family="prompt")
    assert lines["prompt"] in prompt
    assert lines["tabular"] not in prompt


def test_a_refused_program_gets_its_own_note(tmp_path: Path) -> None:
    observation = _observation_after(
        "PermissionError: [Errno 1] Operation not permitted: 'uv'", tmp_path
    )
    assert observation.startswith("BLOCKED: uv is a program a cell may not run")
    assert "outside this session's folder" not in observation


def test_a_permission_error_naming_no_path_gets_no_folder_note(tmp_path: Path) -> None:
    assert "BLOCKED" not in _observation_after("RuntimeError: Operation not permitted", tmp_path)


# ─── cells never install; the harness routes a missing import (Sprint 4 Day 5) ───


class _RouteKernel(_FakeKernel):
    def __init__(self, results: list[CellResult], **kw: Any) -> None:
        super().__init__(results, **kw)
        self.executed: list[str] = []
        self.restarts = 0

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        self.executed.append(code)
        return super().run_cell(code, timeout=timeout)

    def loaded_modules(self) -> list[str]:
        return ["pandas", "narwhals"]

    def restart(self) -> None:
        self.restarts += 1


class _FakeInstaller:
    def __init__(self, plan: Plan, install_error: str = "") -> None:
        self._plan = plan
        self._error = install_error
        self.installed: list[Plan] = []
        self.saved: list[tuple[Plan, str]] = []
        self.asked: list[tuple[str, list[str] | None]] = []

    def plan(
        self, package: str, *, kernel_modules: list[str] | None, module: str | None = None
    ) -> Plan:
        self.asked.append((package, kernel_modules))
        return self._plan

    def install(self, plan: Plan) -> str:
        self.installed.append(plan)
        return self._error

    def save_for_next_run(self, plan: Plan, *, module: str) -> None:
        self.saved.append((plan, module))


def _missing(name: str) -> CellResult:
    return CellResult("", "", error=f"ModuleNotFoundError: No module named '{name}'")


def _tool_replies(fake: _FakeLLM) -> list[str]:
    return [m.content or "" for m in fake.calls[-1] if m.role == "tool"]


def _route_session(
    tmp_path: Path,
    plan: Plan,
    llm: list[ChatResponse],
    results: list[CellResult],
    install_error: str = "",
) -> tuple[Any, _RouteKernel, _FakeInstaller, _FakeLLM]:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel(results, predictions=b"0\n" * ds.n_test)
    installer = _FakeInstaller(plan, install_error)
    fake = _FakeLLM([*llm, _finish(), _finish()])
    agent = CodingAgent(fake, kernel, metric="f1", max_cells=len(llm) + 2, installer=installer)  # type: ignore[arg-type]
    out = agent.run(dataset=ds, brief="b", experiment_id="route")
    return out, kernel, installer, fake


@pytest.mark.parametrize(
    "cell",
    [
        "!pip install catboost",
        "%pip install -q catboost",
        "import subprocess, sys\nsubprocess.check_call(\n"
        "    [sys.executable, '-m', 'pip', 'install', 'catboost']\n)",
        "from pip._internal.cli.main import main\nmain(['install', 'catboost'])",
    ],
)
@pytest.mark.parametrize("install", [True, False])
def test_a_cell_that_installs_is_refused_unrun_and_free(
    tmp_path: Path, cell: str, install: bool
) -> None:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_run(cell), _finish(), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=4, install=install).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="inst"
    )
    assert not any("catboost" in code for code in kernel.executed)
    assert kernel.installed == []
    key = "installer_refused" if install else "installer_refused_no_install"
    assert _tool_replies(fake)[0] == PROMPTS["coder"][key]


def test_a_cell_that_only_asks_what_is_installed_is_pointed_at_importlib_metadata(
    tmp_path: Path,
) -> None:
    _, kernel, _, fake = _route_session(
        tmp_path, Plan("x", Route.INSTALL), [_run("!pip list")], [CellResult("loaded", "")]
    )
    assert not any("pip list" in code for code in kernel.executed)
    assert _tool_replies(fake)[0] == PROMPTS["coder"]["installer_query_refused"]
    assert "importlib.metadata" in PROMPTS["coder"]["installer_query_refused"]


def test_a_resent_installer_cell_is_refused_as_an_installer_not_as_a_repeat(
    tmp_path: Path,
) -> None:
    cell = "!pip install catboost"
    _, _, _, fake = _route_session(
        tmp_path, Plan("x", Route.INSTALL), [_run(cell), _run(cell)], [CellResult("loaded", "")]
    )
    assert _tool_replies(fake)[:2] == [PROMPTS["coder"]["installer_refused"]] * 2


def test_six_installer_cells_in_a_row_end_the_session(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    cells = [f"!pip install pkg{i}" for i in range(6)]
    fake = _FakeLLM([_run(c) for c in cells] + [_run("print('never')")])
    CodingAgent(fake, kernel, metric="f1", max_cells=20).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="inst6"
    )
    assert len(fake.calls) == 6
    assert not any("never" in code for code in kernel.executed)


def test_the_installer_rule_holds_on_an_e2b_kernel(tmp_path: Path) -> None:
    from iterate.adapters.compute.kernel import E2BKernel

    ds = _dataset(tmp_path)
    ran: list[str] = []

    class _Sandbox:
        files = type(
            "_Files",
            (),
            {
                "write": lambda self, path, content: None,
                "read": lambda self, path, format="bytes": b"0\n" * ds.n_test,
            },
        )()

        def run_code(self, code: str, timeout: float | None = None) -> Any:
            ran.append(code)
            logs = type("_Logs", (), {"stdout": ["ok\n"], "stderr": []})()
            return type("_Execution", (), {"logs": logs, "error": None})()

        def kill(self) -> None:
            pass

    fake = _FakeLLM([_run("!pip install catboost"), _finish(), _finish()])
    CodingAgent(fake, E2BKernel(sandbox_factory=_Sandbox), metric="f1", max_cells=3).run(
        dataset=ds, brief="b", experiment_id="e2b"
    )
    assert not any("catboost" in code for code in ran)
    assert PROMPTS["coder"]["installer_refused"] in "\n".join(_tool_replies(fake))


def test_a_missing_import_with_installs_off_says_so(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel(
        [CellResult("loaded", ""), _missing("catboost")], predictions=b"0\n" * ds.n_test
    )
    fake = _FakeLLM([_run("import catboost"), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=4, install=False).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="off"
    )
    assert _tool_replies(fake)[0].startswith(
        "('catboost' is not installed and installs are off for this run."
    )
    assert kernel.installed == []


def test_install_route_reruns_the_cell_with_fresh_import_caches(tmp_path: Path) -> None:
    plan = Plan("tabulate", Route.INSTALL, "0.10.0")
    _, kernel, installer, fake = _route_session(
        tmp_path,
        plan,
        [_run("import tabulate")],
        [CellResult("loaded", ""), _missing("tabulate"), CellResult("ok", "")],
    )
    assert installer.asked == [("tabulate", ["pandas", "narwhals"])]
    assert installer.installed == [plan]
    assert kernel.restarts == 0
    assert kernel.executed[-1].startswith("__import__('importlib').invalidate_caches()")
    assert _tool_replies(fake)[0].startswith(
        "('tabulate' 0.10.0 was installed and your cell re-ran.)"
    )


def test_restart_route_restarts_reruns_the_preamble_and_says_variables_are_gone(
    tmp_path: Path,
) -> None:
    plan = Plan("plotly", Route.RESTART, "7.1.0", {"narwhals": ("1.14.0", "2.26.0")})
    results = [
        CellResult("loaded", ""),
        _missing("plotly"),
        CellResult("loaded again", ""),
        CellResult("plotly ok", ""),
    ]
    out, kernel, _, fake = _route_session(tmp_path, plan, [_run("import plotly")], results)
    assert kernel.restarts == 1
    assert [c.source for c in out.cells[:3]] == ["preamble", "preamble", "agent"]
    assert out.cells[2].stdout == "plotly ok"
    reply = _tool_replies(fake)[0]
    for phrase in (
        "KERNEL RESTARTED",
        "narwhals 1.14.0 -> 2.26.0",
        "Every variable you made is GONE",
        "loaded again",
    ):
        assert phrase in reply


def test_a_cell_resent_after_a_restart_runs_again(tmp_path: Path) -> None:
    plan = Plan("plotly", Route.RESTART, "7.1.0", {"narwhals": ("1.14.0", "2.26.0")})
    build = "feats = X_train.assign(double=X_train['num'] * 2)"
    results = [
        CellResult("loaded", ""),
        CellResult("built", ""),
        _missing("plotly"),
        CellResult("loaded again", ""),
        CellResult("plotly ok", ""),
        CellResult("rebuilt", ""),
    ]
    _, kernel, _, fake = _route_session(
        tmp_path, plan, [_run(build), _run("import plotly"), _run(build)], results
    )
    assert sum(build in code for code in kernel.executed) == 2
    assert not any("already ran an identical cell" in reply for reply in _tool_replies(fake))


def test_a_restart_starts_the_error_breakers_afresh(tmp_path: Path) -> None:
    plan = Plan("plotly", Route.RESTART, "7.1.0", {"narwhals": ("1.14.0", "2.26.0")})
    boom = CellResult("", "", error="ValueError: boom")
    llm = [
        _run("a = boom()"),
        _run("b = boom()"),
        _run("c = x()"),
        _run("d = y()"),
        _run("import plotly"),
        _run("e = boom()"),
        _run("print('still here')"),
    ]
    results = [
        CellResult("loaded", ""),
        boom,
        boom,
        CellResult("", "", error="NameError: name 'x' is not defined"),
        CellResult("", "", error="NameError: name 'y' is not defined"),
        _missing("plotly"),
        CellResult("loaded again", ""),
        CellResult("", "", error="NameError: name 'z' is not defined"),
        boom,
        CellResult("still here", ""),
    ]
    _, kernel, _, fake = _route_session(tmp_path, plan, llm, results)
    assert any("still here" in code for code in kernel.executed)
    assert not any("hit the SAME error repeatedly" in reply for reply in _tool_replies(fake))


def test_next_run_route_saves_and_does_not_rerun(tmp_path: Path) -> None:
    plan = Plan("sktime", Route.NEXT_RUN, "1.1.0", {"pandas": ("3.0.3", "2.3.3")})
    _, kernel, installer, fake = _route_session(
        tmp_path, plan, [_run("import sktime")], [CellResult("loaded", ""), _missing("sktime")]
    )
    assert installer.saved == [(plan, "sktime")]
    assert installer.installed == []
    assert sum("import sktime" in code for code in kernel.executed) == 1
    assert "will be installed when the next run starts" in _tool_replies(fake)[0]


@pytest.mark.parametrize(
    ("reason", "phrase"),
    [
        ("not_found", "does not exist on the package index"),
        ("frozen", "never installed or changed during a run"),
        ("frozen_dep", "needs a different torch or torchvision"),
        ("needs_torch", "installed only at the start of an image run"),
        ("iterate", "beside the packages iterate runs on"),
        ("installed", "Nothing to install"),
        ("network", "the package index is unreachable"),
        ("no_installer", "the environment, not the package"),
        ("something_new", "cannot be installed in this environment"),
    ],
)
def test_refuse_route_names_its_reason_and_installs_nothing(
    tmp_path: Path, reason: str, phrase: str
) -> None:
    plan = Plan("x", Route.REFUSE, reason=reason, detail="d")
    _, kernel, installer, fake = _route_session(
        tmp_path, plan, [_run("import x")], [CellResult("loaded", ""), _missing("x")]
    )
    assert (installer.installed, installer.saved) == ([], [])
    assert kernel.restarts == 0
    assert phrase in _tool_replies(fake)[0]


def test_a_failed_route_install_keeps_the_original_error_and_never_restarts(
    tmp_path: Path,
) -> None:
    plan = Plan("plotly", Route.RESTART, "7.1.0", {"narwhals": ("1.14.0", "2.26.0")})
    out, kernel, _, fake = _route_session(
        tmp_path,
        plan,
        [_run("import plotly")],
        [CellResult("loaded", ""), _missing("plotly")],
        install_error="boom",
    )
    assert kernel.restarts == 0
    assert "No module named 'plotly'" in (out.cells[1].error or "")
    assert "auto-install of 'plotly' FAILED: boom" in _tool_replies(fake)[0]


# ─── an import a cell caught itself (sprint 4 Day 6) ───────────────────────────


class _WatchKernel(_RouteKernel):
    """A kernel with a working directory: what the watch recorded, and the predictions."""

    def __init__(self, results: list[CellResult], *, files: dict[str, bytes], **kw: Any) -> None:
        super().__init__(results, **kw)
        self.files = dict(files)
        self.reads: list[str] = []
        self.started: dict[str, bytes] = {}

    def start(self, inputs: dict[str, bytes]) -> None:
        self.started = dict(inputs)

    def read_output(self, name: str) -> bytes | None:
        self.reads.append(name)
        return self.files.get(name)


def _caught_session(
    tmp_path: Path,
    plan: Plan,
    results: list[CellResult],
    *,
    recorded: bytes = b"catboost\n",
    install: bool = True,
    installer: bool = True,
    code: str = "try:\n    import catboost\nexcept ImportError:\n    pass",
) -> tuple[Any, _WatchKernel, _FakeInstaller, _FakeLLM]:
    ds = _dataset(tmp_path)
    kernel = _WatchKernel(
        results,
        files={
            codegen.MISSING_IMPORTS: recorded,
            codegen.PREDICTIONS_CSV: b"0\n" * ds.n_test,
        },
    )
    fake_installer = _FakeInstaller(plan)
    fake = _FakeLLM([_run(code), _finish(), _finish()])
    agent = CodingAgent(
        fake,
        kernel,  # type: ignore[arg-type]
        metric="f1",
        max_cells=4,
        install=install,
        installer=fake_installer if installer else None,
    )
    out = agent.run(dataset=ds, brief="b", experiment_id="caught")
    return out, kernel, fake_installer, fake


def test_a_caught_import_is_installed_and_the_cell_is_not_rerun(tmp_path: Path) -> None:
    plan = Plan("catboost", Route.INSTALL, "1.2.10")
    _, kernel, installer, fake = _caught_session(
        tmp_path, plan, [CellResult("loaded", ""), CellResult("used the fallback", "")]
    )
    assert installer.installed == [plan]
    assert sum("import catboost" in code for code in kernel.executed) == 1
    note = _tool_replies(fake)[0]
    assert note.startswith(PROMPTS["coder"]["install_caught"].format(module="catboost"))
    assert PROMPTS["coder"]["install_caught_ran_without"].strip() in note
    assert "Import it plainly" in note


def test_a_caught_import_is_planned_once_a_session(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _WatchKernel(
        [CellResult("loaded", ""), CellResult("first", ""), CellResult("second", "")],
        files={
            codegen.MISSING_IMPORTS: b"catboost\n",
            codegen.PREDICTIONS_CSV: b"0\n" * ds.n_test,
        },
    )
    installer = _FakeInstaller(Plan("catboost", Route.INSTALL, "1.2.10"))
    fake = _FakeLLM([_run("import x"), _run("import y"), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=5, installer=installer).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="once"
    )
    assert len(installer.asked) == 1


@pytest.mark.parametrize(
    ("result", "finished"),
    [
        (CellResult("banked the fallback", ""), True),
        (CellResult("", "", error="ValueError: something else broke"), False),
        (CellResult("", "", timed_out=True), False),
    ],
)
def test_a_caught_import_never_reruns_the_cell_however_it_ended(
    tmp_path: Path, result: CellResult, finished: bool
) -> None:
    """An image cell is a fit of minutes: re-running one to reach an import it already
    worked around would spend the session's budget twice."""
    plan = Plan("timm", Route.INSTALL, "1.0.29")
    _, kernel, installer, fake = _caught_session(
        tmp_path, plan, [CellResult("loaded", ""), result], recorded=b"timm\n"
    )
    assert installer.installed == [plan]
    assert kernel.restarts == 0
    assert sum("import catboost" in code for code in kernel.executed) == 1
    note = _tool_replies(fake)[0]
    assert (PROMPTS["coder"]["install_caught_ran_without"].strip() in note) is finished


def test_a_caught_import_that_would_restart_the_kernel_does_not(tmp_path: Path) -> None:
    plan = Plan("plotly", Route.RESTART, "7.1.0", {"narwhals": ("1.14.0", "2.26.0")})
    _, kernel, installer, fake = _caught_session(
        tmp_path, plan, [CellResult("loaded", ""), CellResult("ok", "")], recorded=b"plotly\n"
    )
    assert (kernel.restarts, installer.installed) == (0, [])
    assert "in a cell of its own" in _tool_replies(fake)[0]


def test_a_caught_import_saved_for_the_next_run_is_saved(tmp_path: Path) -> None:
    plan = Plan("sktime", Route.NEXT_RUN, "1.1.0", {"pandas": ("3.0.3", "2.3.3")})
    _, _, installer, fake = _caught_session(
        tmp_path, plan, [CellResult("loaded", ""), CellResult("ok", "")], recorded=b"sktime\n"
    )
    assert installer.saved == [(plan, "sktime")]
    assert "will be installed when the next run starts" in _tool_replies(fake)[0]


def test_a_caught_import_that_is_refused_says_why(tmp_path: Path) -> None:
    plan = Plan("notathing", Route.REFUSE, reason="not_found", detail="d")
    _, _, installer, fake = _caught_session(
        tmp_path, plan, [CellResult("loaded", ""), CellResult("ok", "")], recorded=b"notathing\n"
    )
    assert installer.installed == []
    assert "does not exist on the package index" in _tool_replies(fake)[0]


def test_with_installs_off_a_caught_import_is_only_reported(tmp_path: Path) -> None:
    """The pair a local run without `--install` builds: no installer at all. The agent is
    still told the module was missing, as the raised-import path already tells it."""
    _, _, installer, fake = _caught_session(
        tmp_path,
        Plan("catboost", Route.INSTALL, "1.2.10"),
        [CellResult("loaded", ""), CellResult("ok", "")],
        install=False,
        installer=False,
    )
    assert installer.installed == []
    assert PROMPTS["coder"]["install_off_note"].format(module="catboost") in _tool_replies(fake)[0]


def test_on_e2b_a_caught_import_is_left_to_the_sandbox(tmp_path: Path) -> None:
    """Installs on with no installer of the harness's own is e2b, which installs through
    its own kernel: telling that session installs are off would be false."""
    _, _, installer, fake = _caught_session(
        tmp_path,
        Plan("catboost", Route.INSTALL, "1.2.10"),
        [CellResult("loaded", ""), CellResult("ok", "")],
        installer=False,
    )
    assert installer.asked == []
    reply = _tool_replies(fake)[0]
    assert PROMPTS["coder"]["install_caught"].format(module="catboost") not in reply


def test_an_environment_probe_a_cell_caught_is_never_planned(tmp_path: Path) -> None:
    """google.colab and the kaggle names are missing here by definition, and what PyPI
    holds under them is not what the cell was asking for. Where no installed package owns
    the `google` folder, the parent import fails first and the bare top name is the one
    the watch is asked for."""
    _, _, installer, fake = _caught_session(
        tmp_path,
        Plan("google", Route.INSTALL, "3.0.0"),
        [CellResult("loaded", ""), CellResult("ok", "")],
        recorded=b"google\ngoogle.colab\nkaggle_secrets\n",
    )
    assert installer.asked == []
    assert "was missing" not in _tool_replies(fake)[0]


def test_a_record_file_that_is_not_a_module_name_plans_nothing(tmp_path: Path) -> None:
    _, _, installer, _ = _caught_session(
        tmp_path,
        Plan("x", Route.INSTALL, "1.0"),
        [CellResult("loaded", ""), CellResult("ok", "")],
        recorded=b"0\n0\n0\n",
    )
    assert installer.asked == []


def test_a_sandbox_kernel_never_reads_the_record_file(tmp_path: Path) -> None:
    """e2b installs through the kernel itself and keeps main's behaviour."""
    _, kernel, _, _ = _caught_session(
        tmp_path,
        Plan("catboost", Route.INSTALL, "1.2.10"),
        [CellResult("loaded", ""), CellResult("ok", "")],
        installer=False,
    )
    assert codegen.MISSING_IMPORTS not in kernel.reads
    assert kernel.installed == []


def test_a_raised_missing_import_still_installs_and_reruns_the_cell(tmp_path: Path) -> None:
    """The plain path is unchanged: a traceback names the module, so the cell is worth
    re-running, and the watch must not handle it a second time."""
    plan = Plan("category_encoders", Route.INSTALL, "2.9.0")
    _, kernel, installer, _ = _caught_session(
        tmp_path,
        plan,
        [
            CellResult("loaded", ""),
            _missing("category_encoders"),
            CellResult("worked after install", ""),
        ],
        recorded=b"category_encoders\n",
        code="import category_encoders",
    )
    assert len(installer.asked) == 1
    assert sum("import category_encoders" in code for code in kernel.executed) == 2


# ─── the family's own cell prefix, floor and profile ──────────────────────────


def test_the_cell_prefix_is_the_familys_own(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_run("print(1)"), _finish(), _finish()])
    CodingAgent(
        fake,
        kernel,  # type: ignore[arg-type]
        metric="f1",
        max_cells=3,
        cell_prefix="PREFIX\n",
    ).run(dataset=ds, brief="b", experiment_id="prefix")
    assert kernel.executed[-1] == "PREFIX\nprint(1)"


def test_the_floor_runs_the_familys_prefix_and_may_skip_the_carried_code(
    tmp_path: Path,
) -> None:
    """The image floor writes predictions from the labels alone; re-running the carried
    best there would be a fit of minutes, at the moment the session has no budget left."""
    ds = _dataset(tmp_path)
    kernel = _RouteKernel([CellResult("loaded", "")], predictions=None)
    fake = _FakeLLM([_run("print('nothing submitted')"), _finish(), _finish(), _finish()])
    CodingAgent(
        fake,
        kernel,  # type: ignore[arg-type]
        metric="f1",
        max_cells=3,
        cell_prefix="PREFIX\n",
        floor_carries_code=False,
        floor_cell="FLOOR\n",
    ).run(dataset=ds, brief="b", experiment_id="floor", starting_code="CARRIED\n")
    assert any(c.startswith("PREFIX\nFLOOR") for c in kernel.executed)
    assert not any("CARRIED" in code for code in kernel.executed)


def test_the_carried_best_is_still_the_first_floor_on_a_table(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel([CellResult("loaded", "")], predictions=None)
    fake = _FakeLLM([_run("print('nothing submitted')"), _finish(), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=3).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="floor", starting_code="CARRIED\n"
    )
    assert any("CARRIED" in code for code in kernel.executed)


def test_a_carried_best_that_will_not_stop_leaves_the_floor_its_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    opened, stuck = CellResult("loaded", ""), CellResult("", "", timed_out=True, restarted=True)
    kernel = _CountingKernel([opened, CellResult("", ""), CellResult("", ""), opened, stuck])
    fake = _FakeLLM([_run("print('nothing submitted')"), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=1).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="floor", starting_code="# CARRIED\nwhile True: pass"
    )
    carried = next(i for i, code in enumerate(kernel.executed) if "CARRIED" in code)
    assert kernel.executed[carried + 1] == codegen.session_preamble()
    assert "LogisticRegression" in kernel.executed[carried + 2]


def test_a_carried_best_that_ends_python_leaves_the_floor_its_names(tmp_path: Path) -> None:
    fake = _FakeLLM([_run("print('nothing submitted')"), _finish(), _finish(), _finish()])
    out = CodingAgent(fake, LocalKernel(), metric="f1", max_cells=3).run(
        dataset=_dataset(tmp_path),
        brief="b",
        experiment_id="floor",
        starting_code="import os\nos._exit(1)",
    )
    assert out.result.succeeded, out.result.error
    assert [(c.source, c.ended, c.error) for c in out.cells[-2:]] == [
        ("fallback", True, None),
        ("fallback", False, None),
    ]


@pytest.mark.parametrize(
    ("marks", "ran"),
    [({}, True), ({"timed_out": True}, False), ({"error": "ValueError: no"}, False)],
    ids=["it ran", "it was stopped", "it failed"],
)
def test_a_briefed_change_counts_as_tried_only_where_its_cell_ran_through(
    marks: dict[str, Any], ran: bool
) -> None:
    from iterate.core.coder import Cell, lever_executed

    cell = replace(Cell("smote = SMOTE()", "", "", None, "agent"), **marks)
    assert lever_executed([cell], ("smote",), None) is ran


class _Stops(InProcessKernel):
    """A cell that raises TimeoutError was stopped at its limit, and tells at which line."""

    _behind = -1

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        if code == codegen.STOOD_AT:
            return CellResult(f"{self._behind}\n", "")
        got = super().run_cell(code, timeout=timeout)
        stopped = "TimeoutError" in (got.error or "")
        lines = [line.strip() for line in reversed(code.splitlines())]
        self._behind = lines.index("raise TimeoutError") if stopped else -1
        return replace(got, error=None, timed_out=True) if stopped else got


_PUT = ".to_csv('predictions.csv', index=False, header=False)"
_BALANCED = (
    "from sklearn.linear_model import LogisticRegression\n"
    "model = LogisticRegression(class_weight='balanced').fit(X_train[['num']], y_train)\n"
    f"pd.Series(model.predict(X_holdout[['num']])){_PUT}"
)
_THEN_SEARCHED = f"{_BALANCED}\nsearch = 'GridSearchCV'\nraise TimeoutError"
_THEN_FAILED = f"{_BALANCED}\nprint(pred_final.value_counts())"


@pytest.mark.parametrize(
    ("cells", "counts"),
    [
        ([_THEN_SEARCHED], [3]),
        ([_THEN_FAILED], [3]),
        ([_THEN_FAILED, "import os\nprint(os.path.exists('predictions.csv'))"], [3, 0]),
        ([_THEN_SEARCHED, "print(pd.read_csv('predictions.csv').shape)\n1 / 0"], [3, 0]),
        ([_THEN_SEARCHED, "pd.Series(1 - model.predict(X_holdout[['num']]))" + _PUT], [4, 0]),
        ([_THEN_FAILED, _BALANCED], [0, 0]),
        ([_THEN_FAILED, _BALANCED.replace("predict(", "predict(2 + ") + "\n1 / 0"], [0, 3]),
        ([_BALANCED, "search = 'GridSearchCV'\nraise TimeoutError"], [0, 0]),
        ([f"raise TimeoutError\n{_BALANCED}"], [0, 0]),
        (["pd.Series([1, 0]).to_csv('predictions.csv')\nraise TimeoutError"], [0, 0]),
    ],
    ids=[
        *("stopped behind it", "failed behind it", "looked at after", "a failed look after"),
        *("a later cell builds on it", "sent again once mended", "failed again behind others"),
        *("another cell wrote", "stopped before it", "too few answers"),
    ],
)
def test_a_cell_that_did_not_end_well_is_marked_where_it_wrote_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cells: list[str], counts: list[int]
) -> None:
    """With how many of its lines ran to their end. In the last two the floor hands them in."""
    keep_import_hooks(monkeypatch)
    fake = _FakeLLM([*map(_run, cells), *[_finish()] * 3])
    kernel: Any = _Stops(tmp_path / "kernel")
    out = CodingAgent(fake, kernel, metric="f1 of 1", max_cells=len(cells) + 2).run(
        dataset=_dataset(tmp_path), brief="b", experiment_id="e"
    )
    assert out.result.succeeded, out.result.error
    assert not any("GridSearchCV" in (c.error or "") for c in out.cells)
    assert [c.counts for c in out.cells if c.source != "preamble"] == counts


_LOOP = "best = None\nfor c in grid:\n    best = fit(c)\nprint(best)"
_EPOCHS = "for epoch in range(9):\n    loss = one_epoch(net)"


@pytest.mark.parametrize(
    ("family", "cells", "counts"),
    [
        # What a later cell reads and the mended cell did not make again.
        ("tabular", [("cols = pick(X_train)\nno()", 1, 2), "m = fit(cols)", "write(m)"], [1, 0, 0]),
        ("tabular", [("cols = 1\nno()", 1, 2), "cols = 2\nm = fit(cols)", "write(m)"], [0, 0, 0]),
        ("tabular", ["cols = 1", ("cols = 2\nno()", 1, 2), "write(fit(cols))"], [0, 1, 0]),
        # An assignment that failed set nothing.
        ("tabular", ["m = A()", ("x = 1\nm = no()", 1, 2), "write(m)"], [0, 0, 0]),
        # One failed cell builds on another.
        ("tabular", [("a = 1\nno()", 1, 2), ("b = a\nno()", 1, 2), "write(b)"], [1, 1, 0]),
        # Names the opening cell gives, and a kernel that was started again.
        ("tabular", [("import pandas as pd\nno()", 1, 2), "write(pd)"], [0, 0]),
        ("tabular", [("a = 1\nno()", 1, 2), None, "write(a)"], [0, 0, 0]),
        # A loop that was stopped had made some of it by then.
        ("tabular", [(_LOOP, 1, 3), "write(best)"], [3, 0]),
        ("tabular", [("m = A()\nsearch.fit(m)", 1, 2), "write(m)"], [1, 0]),
        # So had a training on photos, unless it failed, which leaves the network as it was.
        ("vision", [("net = A()\ntrain(net)", 1, 2), "submit(net)"], [1, 0]),
        ("vision", [("net = A()\ntrain(net)", 1, 2, "stopped"), "submit(net)"], [2, 0]),
        ("vision", [("f = fit(epochs=99)", 0, 1, "stopped"), "f = fit()", "submit(f)"], [0, 0, 0]),
        # What ran of a photo cell had trained it, whatever failed behind that.
        ("vision", ["net = A()", ("train(net)\nno()", 1, 2), "submit(net)"], [0, 1, 0]),
        ("vision", ["net = A()", (f"{_EPOCHS}\nno()", 2, 3), "submit(net)"], [0, 2, 0]),
        ("vision", ["net = A()", (_EPOCHS, 0, 2), "submit(net)"], [0, 2, 0]),
        ("vision", ["net = A()", ("train(net)", 0, 1), "submit(net)"], [0, 0, 0]),
        # Not one of another network, nor a look at this one: every cell reads DEVICE.
        ("vision", ["a = A()", ("b = B(DEVICE)\nno()", 1, 2), "submit(a.to(DEVICE))"], [0, 0, 0]),
        ("vision", ["net = A()", ("print(no)", 0, 1), "submit(net)"], [0, 0, 0]),
        ("vision", ["net = A()", ("n = 1\nprint(no)", 1, 2), "submit(net)"], [0, 0, 0]),
        ("tabular", [("net = A()\ntrain(net)", 1, 2, "stopped"), "write(net)"], [1, 0]),
        # best() goes by every rank() before it.
        ("prompt", [("A = P()\nrank(A)\nno()", 2, 3), "rank(B)", "submit(best())"], [2, 0, 0]),
        ("tabular", [("A = P()\nrank(A)\nno()", 2, 3), "best = 1", "write(best)"], [0, 0, 0]),
    ],
)
def test_the_lines_of_a_cell_that_did_not_end_count_where_a_later_one_needs_them(
    family: str, cells: list[Any], counts: list[int]
) -> None:
    from iterate.core.coder import Cell, _what_counts

    opening = Cell("import pandas as pd\nX_train = pd.read_csv('t')", "", "", None, "preamble")
    session = [opening]
    for each in cells:
        code, ran, stood, *stopped = each if isinstance(each, tuple) else (each, 0, 0)
        cell = Cell(code or "", "", "", None, "agent", ran=ran, stood=stood)
        how: dict[str, Any] = {"timed_out": True} if stopped else {"error": "NameError: no"}
        session.append(opening if each is None else replace(cell, **how) if stood else cell)
    assert [c.counts for c in _what_counts(session, family)[1:]] == counts


def test_nothing_before_the_floor_counts_for_its_answers() -> None:
    from iterate.core.coder import Cell, _what_counts

    write = f"m = 1\npd.Series(m){_PUT}\nno()"
    cut = Cell(write, "", "", None, "agent", timed_out=True, ran=2, stood=3, wrote=2)
    floor = Cell(f"pd.Series(0){_PUT}", "", "", None, "fallback")
    assert [c.counts for c in _what_counts([cut], "tabular")] == [2]
    assert [c.counts for c in _what_counts([cut, floor], "tabular")] == [0, 0]
    # The best's own code failed there, and the plain model behind it did not.
    failed = replace(floor, error="NameError: no")
    assert [c.counts for c in _what_counts([cut, failed, floor], "tabular")] == [0, 0, 0]


def test_the_kernel_tells_how_far_a_cell_ran_and_the_best_goes_on_with_what_counts(
    tmp_path: Path,
) -> None:
    from iterate.core.agent_loop import _run_experiment, _winning_code

    class _StopsTheSlowOne(LocalKernel):
        def run_cell(self, code: str, *, timeout: float) -> CellResult:
            return super().run_cell(code, timeout=3.0 if "sleep" in code else timeout)

    slow = "import time\nfor depth in range(999):\n    best = depth\n    time.sleep(0.1)\nc = 2"
    fails = "\n\ncols = ['num']\ndef e():\n    return no\n\nf = 2\ne()\ng = 3\n"
    uses = f"print(cols, best)\n{_FIT_AND_WRITE}"
    fake = _FakeLLM([_run(slow), _run(fails), _run(uses), _finish(), _finish()])
    agent = CodingAgent(fake, _StopsTheSlowOne(), metric="f1", max_cells=6)
    tried, *_ = _run_experiment(
        agent, _dataset(tmp_path), SupervisorDecision(False, "a", "b"), 1, "t", None, None
    )
    marks = ("timed_out", "counts", "half_done")
    cells = tried.candidate.changes["cells"]
    assert [tuple(cell[mark] for mark in marks) for cell in cells[1:]] == [
        (True, 4, True),
        (False, 7, False),
        (False, 0, False),
    ]
    cut = "\n".join(slow.splitlines()[:4])
    word = "# That did not run to its end. What it had made by then is used below."
    ran = "\n".join(fails.splitlines()[:7])
    assert _winning_code(tried) == f"{cut}\n{word}\n\n{ran}\n\n{uses}"


def test_a_cell_that_met_the_stop_itself_and_went_on_ran_to_its_end(tmp_path: Path) -> None:
    """A cell that failed before it left the kernel a line, which says nothing of this one."""
    from iterate.core.agent_loop import _run_experiment, _winning_code

    class _StopsTheSlowOne(LocalKernel):
        def run_cell(self, code: str, *, timeout: float) -> CellResult:
            return super().run_cell(code, timeout=3.0 if "sleep" in code else timeout)

    search = "try:\n    while True:\n        time.sleep(0.1)\nexcept KeyboardInterrupt:\n    depth = 2"
    slow = f"import time\n{search}\nleaves = 2**depth"
    uses = f"print(leaves)\n{_FIT_AND_WRITE}"
    fake = _FakeLLM([_run("a = 1\nno()"), _run(slow), _run(uses), _finish(), _finish()])
    agent = CodingAgent(fake, _StopsTheSlowOne(), metric="f1", max_cells=6)
    tried, *_ = _run_experiment(
        agent, _dataset(tmp_path), SupervisorDecision(False, "a", "b"), 1, "t", None, None
    )
    cells = tried.candidate.changes["cells"]
    assert [(c["timed_out"], c["counts"], c["half_done"]) for c in cells[1:]] == [
        (False, 0, False),
        (True, 7, False),
        (False, 0, False),
    ]
    assert _winning_code(tried) == f"{slow}\n\n{uses}"


def test_a_stopped_loop_that_writes_the_answers_itself_is_told_as_one_that_did_not_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.agent_loop import _run_experiment, _winning_code

    keep_import_hooks(monkeypatch)
    loop = "\n".join(["for depth in range(9):", *(f"    {ln}" for ln in _BALANCED.splitlines())])
    fake = _FakeLLM([_run(f"{loop}\n    raise TimeoutError\nmore = 1"), _finish(), _finish()])
    kernel: Any = _Stops(tmp_path / "kernel")
    tried, *_ = _run_experiment(
        CodingAgent(fake, kernel, metric="f1 of 1"),
        _dataset(tmp_path),
        SupervisorDecision(False, "a", "b"),
        1,
        "t",
        None,
        None,
    )
    word = "# That did not run to its end. What it had made by then is used below."
    assert _winning_code(tried) == f"{loop}\n    raise TimeoutError\n{word}"


def test_the_change_of_a_stopped_cell_ran_where_it_stands_before_the_write() -> None:
    from iterate.core.coder import Cell, lever_executed

    cell = Cell(_THEN_SEARCHED, "", "", None, "agent", timed_out=True, counts=3)
    assert lever_executed([cell], ("class_weight",), None)
    assert not lever_executed([cell], ("gridsearchcv",), None)
    assert not lever_executed([replace(cell, counts=0)], ("class_weight",), None)


def test_a_real_kernel_tells_which_of_the_writes_a_cell_had_reached() -> None:
    """Two of three, before the line that failed."""
    cell = "\n".join([_write("[0] * 100"), _write("[1] * 100"), "print(nope)", _write("[0] * 100")])
    fake = _FakeLLM([_run(cell), _finish(), _finish()])
    out = CodingAgent(fake, LocalKernel(), metric="f1 of 1").run(
        dataset=_noisy([0, 1]), brief="b", experiment_id="e"
    )
    assert json.loads(out.result.artifacts[codegen.ANSWERS_JSON]) == [1] * 100
    assert [c.wrote for c in out.cells] == [0, 2]


def test_a_stopped_cell_that_wrote_the_answers_goes_on_as_the_best_without_its_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first try is stopped in a search behind its write. The second reads the code that made
    the answers, breaks, and has that code replayed as its floor."""
    keep_import_hooks(monkeypatch)
    dataset, metric = _noisy([0, 1]), "f1 of 1"
    prepare = "Xt, Xh = X_train[['x']], X_holdout[['x']]"
    wrote = (
        "from sklearn.linear_model import LogisticRegression\n"
        "model = LogisticRegression(class_weight='balanced').fit(Xt, y_train)\n"
        "pd.Series(model.predict(Xh)).to_csv('predictions.csv', index=False, header=False)"
    )
    first = _FakeLLM([_run(prepare), _run(f"{wrote}\nraise TimeoutError"), _finish(), _finish()])
    second = _FakeLLM([_run("1 / 0")])
    sessions = iter([(first, 9), (second, 1)])

    class _Orders:
        def decide(self, **given: object) -> SupervisorDecision:
            return SupervisorDecision(False, "balance", "next: class_weight: balance the classes")

    def make_coder() -> CodingAgent:
        fake, most = next(sessions)
        kernel: Any = _Stops(tmp_path / f"kernel {most}")
        return CodingAgent(fake, kernel, metric=metric, max_cells=most)

    run = run_supervised(
        target=ModelTarget(dataset, metric=metric),
        dataset=dataset,
        supervisor=_Orders(),  # type: ignore[arg-type]
        make_coder=make_coder,
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
    )

    one, two = run.history
    assert run.best is one
    cells: Any = one.candidate.changes["cells"]
    assert [(c["timed_out"], c["counts"]) for c in cells] == [(False, 0), (False, 0), (True, 3)]
    assert "lever_unmeasured" not in one.candidate.changes
    assert one.result is not None
    assert one.result.metrics is not None
    assert "roc_auc" in one.result.metrics.values

    pipeline = f"{prepare}\n\n{wrote}"
    assert f"```python\n{pipeline}\n```" in (second.calls[0][1].content or "")
    floor: Any = two.candidate.changes["cells"]
    assert [(c["source"], c["code"]) for c in floor[-1:]] == [("fallback", pipeline)]
    assert two.result is not None
    assert two.result.metrics is not None
    assert two.result.metrics.values == one.result.metrics.values


def test_the_record_of_a_lost_session_tells_a_stopped_cell_from_one_that_ended_python() -> None:
    from iterate.core.coder import Cell, _failure_forensics

    def cell(code: str, **marks: Any) -> Cell:
        return Cell(code, "", "", None, "agent", timed_out=True, **marks)

    cells = [cell("a = 1\nsearch.fit(X, y)"), cell("svm.fit(X)", ended=True)]
    assert _failure_forensics(cells) == (
        "1 cell(s) timed out; last killed: 'search.fit(X, y)'; "
        "1 cell(s) ended Python; last: 'svm.fit(X)'"
    )


@pytest.mark.parametrize(
    ("family", "words"),
    [
        ("tabular", "write holdout predictions to 'predictions.csv' now"),
        ("prompt", "call submit(best()) in your next cell and read the line it prints"),
        ("vision", "call submit(f) on your best fit now"),
    ],
)
def test_a_session_short_of_time_is_told_its_own_way_to_hand_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, words: str
) -> None:
    ds = _dataset(tmp_path)
    runs = CodingAgent._run_with_installs

    def slow(self: CodingAgent, *args: Any) -> tuple[CellResult, str | None, float, bool]:
        result, note, _, restarted = runs(self, *args)
        return result, note, 90.0, restarted

    monkeypatch.setattr(CodingAgent, "_run_with_installs", slow)
    kernel: Any = _RouteKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_run("x = 1"), _finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", family=family, deadline_seconds=100.0).run(
        dataset=ds, brief="b", experiment_id="late"
    )
    told = [m.content or "" for m in fake.calls[1] if "Time is almost up" in (m.content or "")]
    assert [words in one for one in told] == [True]


def test_the_family_may_hand_the_coder_its_own_profile(tmp_path: Path) -> None:
    """A table profile of one column of file names says nothing about images."""
    ds = _dataset(tmp_path)
    kernel = _RouteKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_finish(), _finish()])
    CodingAgent(
        fake,
        kernel,  # type: ignore[arg-type]
        metric="f1",
        max_cells=2,
        data_summary="Images: 40 train / 10 holdout at 64px.",
    ).run(dataset=ds, brief="b", experiment_id="profile")
    assert any("Images: 40 train" in (m.content or "") for m in fake.calls[0])


def test_the_data_line_has_wording_for_every_family() -> None:
    """A BLOCKED cell reads this by family; a missing key would be a KeyError in the
    middle of a live session."""
    lines = PROMPTS["coder"]["outside_folder_inputs"]
    assert set(lines) == {"tabular", "prompt", "vision"}
    assert "train_px" in lines["vision"]


# ─── what the host carries in, and what it keeps ──────────────────────────────


def test_starting_files_reach_the_kernels_working_directory(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _WatchKernel(
        [CellResult("loaded", "")], files={codegen.PREDICTIONS_CSV: b"0\n" * ds.n_test}
    )
    fake = _FakeLLM([_finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=2).run(  # type: ignore[arg-type]
        dataset=ds,
        brief="b",
        experiment_id="carry",
        starting_files={codegen.INCUMBENT_JSON: b'{"backbone": "resnet18"}'},
    )
    assert kernel.started[codegen.INCUMBENT_JSON] == b'{"backbone": "resnet18"}'
    assert codegen.TRAIN_CSV in kernel.started


def test_the_notebook_copies_are_the_files_the_kernel_was_started_with(tmp_path: Path) -> None:
    """The delivered notebook re-reads these three by name from its own folder, and the
    host builds them from the same dataset object the session was run on."""
    from iterate.deliver.notebook import save_inputs

    ds = _dataset(tmp_path)
    meta = b'{"target": "y", "task": "classification", "features": ["f1"], "family": "vision"}'
    kernel = _WatchKernel(
        [CellResult("loaded", "")], files={codegen.PREDICTIONS_CSV: b"0\n" * ds.n_test}
    )
    CodingAgent(
        _FakeLLM([_finish(), _finish()]),
        kernel,  # type: ignore[arg-type]
        metric="f1",
        max_cells=2,
        extra_inputs={codegen.META_JSON: meta},
    ).run(
        dataset=ds,
        brief="b",
        experiment_id="copies",
        starting_files={codegen.INCUMBENT_JSON: b"{}"},
    )
    delivered = tmp_path / "runs" / "r1"
    inputs = codegen.build_inputs(ds)
    inputs[codegen.META_JSON] = meta
    save_inputs(delivered, inputs)
    for name in (codegen.TRAIN_CSV, codegen.HOLDOUT_CSV, codegen.META_JSON):
        assert (delivered / name).read_bytes() == kernel.started[name], name
    # incumbent.json is the one file the notebook writes for itself, in its setup cell.
    assert not (delivered / codegen.INCUMBENT_JSON).exists()


def test_the_recipe_is_kept_only_while_it_describes_the_predictions(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    predictions = b"0\n" * ds.n_test
    digest = hashlib.sha256(predictions).hexdigest()
    for recorded, kept in (
        (json.dumps({"backbone": "resnet18", "predictions_sha256": digest}).encode(), True),
        (json.dumps({"backbone": "resnet18", "predictions_sha256": "beef"}).encode(), False),
        (b"not json", False),
    ):
        kernel = _WatchKernel(
            [CellResult("loaded", "")],
            files={codegen.PREDICTIONS_CSV: predictions, codegen.RECIPE_JSON: recorded},
        )
        fake = _FakeLLM([_finish(), _finish()])
        out = CodingAgent(fake, kernel, metric="f1", max_cells=2).run(  # type: ignore[arg-type]
            dataset=ds, brief="b", experiment_id="recipe"
        )
        assert (codegen.RECIPE_JSON in out.result.artifacts) is kept


def _network_session(
    tmp_path: Path, *, recipe: dict[str, Any], network: bytes | None, keep: Path | None
) -> _WatchKernel:
    ds = _dataset(tmp_path)
    predictions = b"0\n" * ds.n_test
    recorded = {"predictions_sha256": hashlib.sha256(predictions).hexdigest(), **recipe}
    files = {codegen.PREDICTIONS_CSV: predictions, codegen.RECIPE_JSON: json.dumps(recorded)}
    if network is not None:
        files[codegen.NETWORK_PT] = network
    kernel = _WatchKernel(
        [CellResult("loaded", "")], files={k: _bytes(v) for k, v in files.items()}
    )
    fake = _FakeLLM([_finish(), _finish()])
    CodingAgent(fake, kernel, metric="f1", max_cells=2, keep_model=keep).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="keep"
    )
    return kernel


def _bytes(value: str | bytes) -> bytes:
    return value if isinstance(value, bytes) else value.encode()


def test_the_network_recipe_json_names_is_copied_out_before_the_kernel_closes(
    tmp_path: Path,
) -> None:
    slot = tmp_path / "slot" / "best_model.pt"
    slot.parent.mkdir()
    digest = hashlib.sha256(b"weights").hexdigest()
    _network_session(tmp_path, recipe={"model_sha256": digest}, network=b"weights", keep=slot)
    assert slot.read_bytes() == b"weights"


@pytest.mark.parametrize(
    ("recipe", "network"),
    [
        ({"model_sha256": "beef"}, b"weights"),
        ({"model_sha256": hashlib.sha256(b"weights").hexdigest()}, None),
        ({}, b"weights"),
        ({"model_sha256": hashlib.sha256(b"weights").hexdigest(), "predictions_sha256": "x"}, b"w"),
    ],
    ids=["another file's digest", "no file", "a recipe that names no network", "a floor submit"],
)
def test_a_network_the_recipe_does_not_vouch_for_is_never_copied(
    tmp_path: Path, recipe: dict[str, Any], network: bytes | None
) -> None:
    slot = tmp_path / "slot" / "best_model.pt"
    slot.parent.mkdir()
    _network_session(tmp_path, recipe=recipe, network=network, keep=slot)
    assert not slot.exists()


def test_a_slot_whose_folder_is_gone_is_not_recreated(tmp_path: Path) -> None:
    """A hard quit deletes the slot folder while the loop thread is still running."""
    slot = tmp_path / "gone" / "best_model.pt"
    digest = hashlib.sha256(b"weights").hexdigest()
    _network_session(tmp_path, recipe={"model_sha256": digest}, network=b"weights", keep=slot)
    assert not slot.parent.exists()


def test_the_slot_is_cleared_when_a_session_starts(tmp_path: Path) -> None:
    """A session that crashed must not leave its network for the next one to win with."""
    slot = tmp_path / "best_model.pt"
    slot.write_bytes(b"the last session's")
    _network_session(tmp_path, recipe={}, network=None, keep=slot)
    assert not slot.exists()


def test_a_copy_that_fails_costs_the_network_and_not_the_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pathlib

    slot = tmp_path / "slot" / "best_model.pt"
    slot.parent.mkdir()
    ds = _dataset(tmp_path)
    predictions = b"0\n" * ds.n_test
    recorded = {
        "predictions_sha256": hashlib.sha256(predictions).hexdigest(),
        "model_sha256": hashlib.sha256(b"weights").hexdigest(),
    }
    kernel = _WatchKernel(
        [CellResult("loaded", "")],
        files={
            codegen.PREDICTIONS_CSV: predictions,
            codegen.RECIPE_JSON: json.dumps(recorded).encode(),
            codegen.NETWORK_PT: b"weights",
        },
    )

    def full(self: pathlib.Path, data: bytes) -> int:
        self.touch()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pathlib.Path, "write_bytes", full)
    fake = _FakeLLM([_finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=2, keep_model=slot).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="keep"
    )
    assert out.result.succeeded
    assert codegen.RECIPE_JSON in out.result.artifacts
    assert not slot.exists()


def test_a_run_with_no_slot_never_asks_the_kernel_for_a_network(tmp_path: Path) -> None:
    """Every table and prompt run: `keep_model` is None and the session is today's."""
    digest = hashlib.sha256(b"weights").hexdigest()
    kernel = _network_session(
        tmp_path, recipe={"model_sha256": digest}, network=b"weights", keep=None
    )
    assert codegen.NETWORK_PT not in kernel.reads


# ─── a cell that would not stop ───────────────────────────────────────────────


def test_a_cell_the_kernel_had_to_be_restarted_for_re_runs_the_preamble(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel(
        [
            CellResult("loaded", ""),
            CellResult("", "", timed_out=True, restarted=True),
            CellResult("session ready again", ""),
        ],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _FakeLLM([_run("while True: pass"), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="f1", max_cells=4).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="stuck"
    )
    assert [c.source for c in out.cells] == ["preamble", "preamble", "agent"]
    note = _tool_replies(fake)[0]
    assert "kernel was RESTARTED" in note
    assert "session ready again" in note


def test_a_cell_that_would_not_stop_still_counts_towards_ending_the_session(
    tmp_path: Path,
) -> None:
    """Resetting the breaker on every restart would let one runaway cell repeat forever."""
    ds = _dataset(tmp_path)
    stuck = CellResult("", "", timed_out=True, restarted=True)
    kernel = _RouteKernel(
        [CellResult("loaded", ""), *[x for _ in range(6) for x in (stuck, CellResult("ok", ""))]],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _FakeLLM([_run(f"while True: pass  # {i}") for i in range(7)])
    CodingAgent(fake, kernel, metric="f1", max_cells=10).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="stuck6"
    )
    assert len(fake.calls) == 6


_PYTHON_ENDED = (
    "Python itself ended before that cell was done: a library crashed, the memory ran out, or a "
    "cell called exit(). It was started again, and every variable you made is GONE. The session's "
    "own names are back, from the opening cell below. Do not run that cell again as it is: use "
    "fewer rows, a smaller fit or another library, never call exit(), and rebuild only what you "
    "still need."
)
_PROMPT_PYTHON_ENDED = (
    "Python itself ended before that cell was done: the memory ran out, or a cell called exit(). "
    "It was started again, and every variable you made is GONE. The session's own names are back, "
    "from the opening cell below. What you ranked still counts, and every answer that landed is "
    "cached. Do not run that cell again as it is: ask fewer records in one cell, never call "
    "exit(), and write again only the prompts you still need."
)
_PHOTO_PYTHON_ENDED = (
    "Python itself ended before that cell was done: the memory ran out, a library crashed, or a "
    "cell called exit(). It was started again, and every variable you made is GONE. The session's "
    "own names are back, from the opening cell below. Do not run that cell again as it is: lower "
    "image_size or batch_size, do without the library that crashed, never call exit(), and fit "
    "again only what you still need."
)


@pytest.mark.parametrize(
    ("family", "words"),
    [
        ("tabular", _PYTHON_ENDED),
        ("prompt", _PROMPT_PYTHON_ENDED),
        ("vision", _PHOTO_PYTHON_ENDED),
    ],
)
def test_a_cell_that_ended_python_is_told_so_and_not_that_it_ran_too_long(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, family: str, words: str
) -> None:
    ds = _dataset(tmp_path)
    kernel = _RouteKernel(
        [
            CellResult("loaded", ""),
            CellResult("step 1", "", timed_out=True, restarted=True, ended=True),
            CellResult("session ready again", ""),
        ],
        predictions=b"0\n" * ds.n_test,
    )
    fake = _FakeLLM([_run("import os; os._exit(1)"), _finish(), _finish()])
    with caplog.at_level("INFO", logger="iterate.core.coder"):
        CodingAgent(fake, kernel, metric="f1", max_cells=4, family=family).run(  # type: ignore[arg-type]
            dataset=ds, brief="b", experiment_id="gone"
        )
    assert _tool_replies(fake)[0] == f"{words}\n\nsession ready again\n\nstep 1"
    assert "coder[gone]: cell 1 Python ended (" in caplog.text


def test_a_session_goes_on_after_a_cell_that_ended_python(tmp_path: Path) -> None:
    fake = _FakeLLM(
        [
            _run("kept = 1"),
            _run("import os\nos._exit(1)"),
            _run(_FIT_AND_WRITE + "\nprint('kept' in dir())"),
            _finish(),
            _finish(),
        ]
    )
    out = CodingAgent(fake, LocalKernel(), metric="f1").run(
        dataset=_dataset(tmp_path), brief="b", experiment_id="gone"
    )
    assert out.result.succeeded, out.result.error
    first, second, third = _tool_replies(fake)[:3]
    assert first == "(no output)"
    assert second.startswith(f"{_PYTHON_ENDED}\n\nloaded: (96, 2) train / (24, 2) holdout")
    assert third.startswith("wrote 24 predictions\nFalse\n\nVariables defined now")
    assert "kept" not in third


def test_what_was_made_before_an_exit_may_be_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cell itself ended well: only the list of variables finds Python gone behind it."""

    def left(self: _CountingKernel) -> str | None:
        return None if self.executed[-1].endswith("exit()") else ""

    monkeypatch.setattr(_CountingKernel, "namespace_summary", left)
    assert _ran(tmp_path, "kept = 1", "exit()", "kept = 1", "exit()") == "ooox"


@pytest.mark.parametrize("ended", [True, False], ids=["Python ended", "it would not stop"])
def test_a_cell_that_loses_the_kernel_when_it_is_run_again_after_an_install_is_told_so(
    tmp_path: Path, ended: bool
) -> None:
    out, _, _, fake = _route_session(
        tmp_path,
        Plan("catboost", Route.INSTALL, "1.2.8"),
        [_run("feats = 1"), _run("import catboost"), _run("feats = 1")],
        [
            CellResult("loaded", ""),
            CellResult("built", ""),
            _missing("catboost"),
            CellResult("", "", timed_out=True, restarted=True, ended=ended),
            CellResult("session ready again", ""),
            CellResult("built again", ""),
        ],
    )
    assert [c.source for c in out.cells] == ["preamble", "agent", "preamble", "agent", "agent"]
    _, lost, again = _tool_replies(fake)[:3]
    said = _PYTHON_ENDED if ended else "Your cell did not stop when it was killed"
    assert f"('catboost' 1.2.8 was installed and your cell re-ran.)\n\n{said}" in lost
    assert "session ready again" in lost
    assert again == "built again"


# ─── a prompt session and the tuning budget (v0.7 Day 7) ──────────────────────


def _budget_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cells: tuple[str, ...],
    *,
    cap: float | None = None,
    counted: bool = True,
    starting_code: str | None = None,
    max_cells: int = 8,
    fail: Exception | None = None,
    stopped: str | None = None,
    call_usd: float = 1.0,
    silent: Collection[str] = (),
    unusable: dict[str, int] | None = None,
) -> tuple[Any, TargetUnderTest, SpendLedger, InProcessKernel]:
    """A prompt session run in this process whose coder runs ``cells`` and then calls
    finish, against a model under test at $1 a call, weighed at ``call_usd`` before any
    is counted, that never answers the records in ``silent`` and gives each record in
    ``unusable`` that many unusable replies first. The host has opened a run capped at
    ``cap``, and stopped it for ``stopped`` before the session; with ``counted`` False
    the kernel is not handed it."""
    dataset = comments(tmp_path)
    cache = tmp_path / "answers.db"
    ledger = open_ledger(cache, cap=cap, call_usd=call_usd)
    if stopped is not None:
        ledger.stop("tuning_budget", stopped)
    under_test = TargetUnderTest(truth_of(dataset), unusable=unusable, fail=fail, silent=silent)
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: under_test)
    if counted:
        monkeypatch.setenv(TUNING_RUN_ENV, ledger.run)
    else:
        monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    keep_import_hooks(monkeypatch)
    kernel = InProcessKernel(tmp_path / "kernel")
    coder = _FakeLLM([*(_run(code) for code in cells), _finish(), _finish(), _finish()])
    agent = CodingAgent(
        coder,
        kernel,  # type: ignore[arg-type]
        metric="accuracy",
        preamble=codegen.prompt_session_preamble(),
        extra_inputs={codegen.META_JSON: meta_json(dataset, cache)},
        floor_cell=codegen.prompt_fallback_baseline(),
        family="prompt",
        install=False,
        max_cells=max_cells,
    )
    out = agent.run(dataset=dataset, brief="b", experiment_id="it-1", starting_code=starting_code)
    return out, under_test, ledger, kernel


def test_a_session_the_budget_stops_ends_at_the_next_cell_and_is_not_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Three sample calls, then the submit is cut after its first: $68 pays four $1
    calls beside the next one's $64 worst case. The cell after the stop never runs, no
    floor is banked in the submit's place, and the model under test is never asked
    again."""
    cells = ("ask(BASE, X_train.head(3))", "submit(BASE)", "print('after the stop')")

    with caplog.at_level("INFO", logger="iterate.core.coder"):
        out, under_test, ledger, kernel = _budget_session(tmp_path, monkeypatch, cells, cap=68.0)

    why = "the tuning budget of $68 cannot pay for another call: $4.00 spent so far"
    assert out.result.metrics is None
    assert out.result.error == f"not scored: {why}"
    assert out.predictions_sha256 is None
    assert [c.code for c in out.cells if c.source == "agent"] == list(cells[:2])
    assert not any(c.source == "fallback" for c in out.cells)
    assert "call the finish tool now" in str(out.cells[-1].error)
    assert under_test.calls == 4
    assert kernel.read_output(codegen.TUNING_BUDGET_TXT) == why.encode()
    assert ledger.stopped() == ("tuning_budget", why)
    assert "coder[it-1]: the tuning spend stopped a pass; ending the session" in caplog.text


def test_a_submit_complete_before_the_budget_stopped_the_session_is_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The submit's eight calls fit under $75; the sample after it is cut after three."""
    cells = ("submit(BASE)", "ask(BASE, X_train.head(20))", "print('after the stop')")

    out, under_test, _, kernel = _budget_session(tmp_path, monkeypatch, cells, cap=75.0)

    assert out.result.error is None
    assert out.result.metrics is not None
    assert out.result.metrics.primary_value == 1.0
    assert codegen.PROMPT_JSON in out.result.artifacts
    assert [c.code for c in out.cells if c.source == "agent"] == list(cells[:2])
    assert not any(c.source == "fallback" for c in out.cells)
    assert under_test.calls == 11
    assert kernel.read_output(codegen.TUNING_BUDGET_TXT) is not None


_WRITE_OWN = (
    "    pd.Series(['toxic'] * len(X_holdout)).to_csv('predictions.csv', index=False, "
    "header=False)\n"
)


@pytest.mark.parametrize(
    ("cells", "cap"),
    [
        # The stopped submit wrote nothing; the cell writes predictions of its own.
        ((f"try:\n    submit(BASE)\nexcept Exception:\n{_WRITE_OWN}",), 68.0),
        # A complete submit first, then a cell writes over it once a sample is stopped.
        (
            (
                "submit(BASE)",
                f"try:\n    ask(BASE, X_train.head(20))\nexcept Exception:\n{_WRITE_OWN}",
            ),
            75.0,
        ),
    ],
    ids=["no-submit", "over-a-submit"],
)
def test_predictions_a_cell_wrote_after_catching_the_stop_are_not_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cells: tuple[str, ...], cap: float
) -> None:
    out, _, _, _ = _budget_session(tmp_path, monkeypatch, cells, cap=cap)

    assert out.result.metrics is None
    assert str(out.result.error).startswith("not scored: the tuning budget of ")
    assert not any(c.source == "fallback" for c in out.cells)


def test_a_submit_whose_predictions_a_cell_removed_is_not_scored_from_the_carried_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The carried code's answers are in the cache, so after the stop it would still
    write predictions, and they would be scored in the session's place."""
    cells = (
        "submit(BASE)",
        "import os\nos.remove('predictions.csv')\n"
        "try:\n    ask(BASE, X_train.head(20))\nexcept Exception:\n    pass",
    )

    out, under_test, _, _ = _budget_session(
        tmp_path, monkeypatch, cells, cap=75.0, starting_code="submit(BASE)"
    )

    why = "the tuning budget of $75 cannot pay for another call: $11.00 spent so far"
    assert out.result.metrics is None
    assert out.result.error == f"not scored: {why}"
    assert not any(c.source == "fallback" for c in out.cells)
    assert under_test.calls == 11


def test_the_board_a_session_ranked_on_is_kept_with_its_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live path reads its outputs here, as it reads prompt.json: what the session
    tried, beside what it submitted."""
    cells = ("rank(BASE)", "submit(best())")

    out, under_test, _, _ = _budget_session(tmp_path, monkeypatch, cells)

    assert out.result.error is None
    board = [json.loads(line) for line in out.result.artifacts[codegen.BOARD_JSONL].splitlines()]
    assert [(row["kind"], row["name"], row["n"], row["score"]) for row in board] == [
        ("rank", "BASE", 32, 1.0)
    ]
    assert under_test.calls == 32 + 8


def test_a_sample_too_big_for_what_is_left_leaves_the_session_its_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weighed at $3 a call before any is counted, the 32-record sample does not fit
    $75 and is refused before its first call; the 8-record submit fits, and is scored."""
    cells = ("ask(BASE, X_train)", "submit(BASE)")

    out, under_test, ledger, kernel = _budget_session(
        tmp_path, monkeypatch, cells, cap=75.0, call_usd=3.0
    )

    assert out.result.error is None
    assert out.result.metrics is not None
    sample = next(c for c in out.cells if c.code == cells[0])
    assert "PassTooBig" in str(sample.error)
    assert "; sample at most about 25 records, or submit now" in str(sample.error)
    assert under_test.calls == 8
    assert kernel.read_output(codegen.TUNING_BUDGET_TXT) is None
    assert ledger.stopped() is None


def test_a_floor_the_budget_stops_is_not_banked_in_the_sessions_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session submitted nothing, and the run was already stopped: the carried code
    is refused before it calls anyone, and the canned answer is not credited to the
    brief."""
    why = "the tuning budget of $100 cannot pay for another experiment of about 8 calls"

    out, under_test, _, kernel = _budget_session(
        tmp_path,
        monkeypatch,
        ("print('looking')",),
        cap=100.0,
        stopped=why,
        starting_code="submit(BASE)",
        max_cells=3,
    )

    assert out.result.metrics is None
    assert out.result.error == f"not scored: {why}"
    assert [c.source for c in out.cells].count("fallback") == 2
    assert under_test.calls == 0
    assert kernel.read_output(codegen.PREDICTIONS_CSV) == b"not toxic\n" * 8


def test_a_providers_spend_limit_ends_the_session_unscored_with_no_run_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnpaidError(Exception):
        status_code = 402

    out, under_test, _, _ = _budget_session(
        tmp_path,
        monkeypatch,
        ("submit(BASE)", "print('after the stop')"),
        counted=False,
        fail=UnpaidError("payment required"),
    )

    assert out.result.metrics is None
    assert out.result.error == (
        "not scored: the provider says this account's spend limit is reached "
        "(HTTP 402: payment required)"
    )
    assert len([c for c in out.cells if c.source == "agent"]) == 1
    assert not any(c.source == "fallback" for c in out.cells)
    assert under_test.calls == 1


def test_a_session_whose_sample_missed_a_record_and_never_submitted_banks_its_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C1 on c23f0fe: the provider left a few of a rank's records unanswered, the same ones
    each time they were asked, and a session that then ended with no predictions was
    failed as the provider's. 1 record of 32 is not why: the floor is banked and scored."""
    dataset = comments(tmp_path / "data")
    silent = {str(dataset.train_features["text"].iloc[0])}
    cells = ("rank(BASE)", "print(rank(BASE))")

    out, under_test, _, kernel = _budget_session(
        tmp_path, monkeypatch, cells, silent=silent, max_cells=len(cells)
    )

    ranked = "sample score 1.0000 for BASE on 31 records (1 the provider never answered)"
    assert [c.stdout.startswith(ranked) for c in out.cells if c.source == "agent"] == [True] * 2
    # 6 calls are the record's 3 tries, asked twice: the second rank asked it alone.
    assert under_test.calls == 31 + 6 + 6
    floor = [c for c in out.cells if c.source == "fallback"]
    assert [c.stdout.split(" for ")[0] for c in floor] == [
        "fallback banked the majority answer 'not toxic'"
    ]
    assert out.result.error is None
    assert out.result.metrics is not None
    assert out.result.metrics.primary_value == pytest.approx(
        sum(str(label) == "not toxic" for label in dataset.test_target) / dataset.n_test
    )
    assert kernel.read_output(codegen.NO_REPLY_TXT) is None


def test_a_session_the_provider_left_mostly_unanswered_is_still_not_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """20 of the sample's 32 records unanswered is past one in five: the provider is why
    the session has no predictions, and no floor is banked in the prompts' place."""
    dataset = comments(tmp_path / "data")
    silent = {str(text) for text in dataset.train_features["text"].iloc[:20]}

    out, _, _, _ = _budget_session(
        tmp_path, monkeypatch, ("rank(BASE)",), silent=silent, max_cells=1
    )

    assert out.result.metrics is None
    assert out.result.error == (
        "not scored: the provider did not answer 20 of 32 records, each asked twice"
    )
    assert not any(c.source == "fallback" for c in out.cells)


def test_a_floor_that_replays_a_submit_with_a_record_unanswered_is_scored_on_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The carried code's submit is held to the same line as any submit: 1 of the 8 held
    out unanswered leaves it standing, scored on the other 7."""
    dataset = comments(tmp_path / "data")
    silent = {str(dataset.test_features["text"].iloc[0])}

    out, _, _, kernel = _budget_session(
        tmp_path,
        monkeypatch,
        ("print('looking')",),
        silent=silent,
        starting_code="submit(BASE)",
        max_cells=1,
    )

    floor = [c for c in out.cells if c.source == "fallback"]
    assert [c.code for c in floor] == ["submit(BASE)"]
    assert out.result.error is None
    assert out.result.metrics is not None
    assert (out.result.metrics.primary_value, out.result.metrics.n_samples) == (1.0, 7)
    assert json.loads(out.result.artifacts[codegen.PROMPT_JSON])["no_reply_rows"] == [0]
    assert kernel.read_output(codegen.NO_REPLY_TXT) is None


@pytest.mark.parametrize(
    ("carried", "silent", "missed"),
    [
        ("answers = ask(BASE, X_train.head(3))\nsubmit(BASE)", 1, "1 of 3"),
        (
            "answers = ask(BASE, SAMPLE)\n"
            "again = ask(BASE, SAMPLE[[a == NO_REPLY for a in answers]])\n"
            "submit(BASE)",
            1,
            "1 of 1",
        ),
        ("rank(BASE)\nsubmit(BASE)", 8, "8 of 32"),
    ],
    ids=["three-rows", "asked-again-alone", "rank-past-the-line"],
)
def test_a_floor_whose_carried_submit_answered_every_record_is_scored_whatever_came_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, carried: str, silent: int, missed: str
) -> None:
    """A pass of the carried code left the note, and its submit then answered all 8 held
    out. A finished submit stands in the floor as it does in the session; read whatever
    the floor banked, the note failed it as the provider's."""
    dataset = comments(tmp_path / "data")
    texts = {str(text) for text in dataset.train_features["text"].iloc[:silent]}

    out, _, _, kernel = _budget_session(
        tmp_path,
        monkeypatch,
        ("print('looking')",),
        silent=texts,
        starting_code=carried,
        max_cells=1,
    )

    floor = [c for c in out.cells if c.source == "fallback"]
    assert [c.code for c in floor] == [carried]
    assert kernel.read_output(codegen.NO_REPLY_TXT) == (
        f"the provider did not answer {missed} records, each asked twice".encode()
    )
    assert out.result.error is None
    assert out.result.metrics is not None
    assert (out.result.metrics.primary_value, out.result.metrics.n_samples) == (1.0, 8)
    assert json.loads(out.result.artifacts[codegen.PROMPT_JSON])["no_reply_rows"] == []


class _ReadsKernel(_RouteKernel):
    """Writes the tuning budget's marker after ``spent_after`` agent cells, and keeps
    every name read."""

    def __init__(self, results: list[CellResult], spent_after: int, **kw: Any) -> None:
        super().__init__(results, **kw)
        self.spent_after = spent_after
        self.reads: list[str] = []

    def read_output(self, name: str) -> bytes | None:
        self.reads.append(name)
        if name == codegen.TUNING_BUDGET_TXT:
            ran = len(self.executed) - 1
            return b"the tuning budget is spent" if ran >= self.spent_after else None
        return super().read_output(name)


def test_a_table_session_never_looks_for_the_marker(tmp_path: Path) -> None:
    """Only a prompt session calls a model it pays for."""
    ds = _dataset(tmp_path)
    kernel = _ReadsKernel([CellResult("loaded", "")], 0, predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_run("print(1)"), _finish(), _finish()])

    out = CodingAgent(fake, kernel, metric="f1", max_cells=4).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="table"
    )

    assert out.result.error is None
    assert codegen.TUNING_BUDGET_TXT not in kernel.reads


def test_an_inspection_the_budget_stops_ends_at_the_next_cell(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kernel = _ReadsKernel([CellResult("loaded", "")], 1)
    fake = _FakeLLM([_run("print('rows:', 1)"), _run("print('never run')"), _finish()])

    CodingAgent(fake, kernel, metric="f1", family="prompt").inspect(  # type: ignore[arg-type]
        dataset=ds
    )

    assert len(fake.calls) == 1
    assert not any("never run" in code for code in kernel.executed)


# ─── probabilities where the labels belong ────────────────────────────────────

_CANNED = codegen.fallback_baseline("classification")
_ALL_ONES = "pd.Series([1] * 24).to_csv('predictions.csv', index=False, header=False)"
_PROBABILITIES = """said = pd.Series([0.04485973244276219, 0.97] * 12)
for name in ('predictions.csv', 'probabilities.csv'):
    said.to_csv(name, index=False, header=False)"""


def _scripted_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    responses: list[ChatResponse],
    *,
    metric: str = "f1 of 1",
    dataset: TabularDataset | None = None,
    starting_code: str | None = None,
    **family: Any,
) -> tuple[CodingResult, list[str]]:
    """A session whose cells run in this process, on `_dataset` unless another is given,
    and what it was told."""
    keep_import_hooks(monkeypatch)
    fake = _FakeLLM(responses)
    agent = CodingAgent(
        fake,
        InProcessKernel(tmp_path / "kernel"),  # type: ignore[arg-type]
        metric=metric,
        install=False,
        max_cells=len(responses),
        **family,
    )
    out = agent.run(
        dataset=dataset or _dataset(tmp_path),
        brief="b",
        experiment_id="it-1",
        starting_code=starting_code,
    )
    return out, _tool_replies(fake)


@pytest.mark.parametrize("metric", ["f1 of 1", "average_precision of 1"])
def test_a_finish_with_probabilities_is_sent_back_with_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str
) -> None:
    out, told = _scripted_session(
        tmp_path,
        monkeypatch,
        [_run(_PROBABILITIES), _finish(), _run(_ALL_ONES), _finish(), _finish()],
        metric=metric,
    )

    sent_back = [reply for reply in told if reply.startswith("Not done")]
    assert len(sent_back) == 1
    assert sent_back[0].startswith(
        "Not done: predictions.csv holds probabilities, not labels: line 1 is "
        "0.04485973244276219. Write the label itself on every line, one of 0, 1, as "
        "model.predict gives it; probabilities go in probabilities.csv. A validation score is "
        "NOT a submission. Do NOT call finish again until the file exists. "
    )
    assert out.result.error is None
    assert json.loads(out.result.artifacts[codegen.ANSWERS_JSON]) == [1] * 24
    assert not [c for c in out.cells if c.source == "fallback"]


# ─── what the model behind the answers gives each label ───────────────────────

_FIT_ONE = (
    "from sklearn.linear_model import LogisticRegression\n"
    "model = LogisticRegression().fit(X_train, y_train)"
)


def _write(said: str) -> str:
    return f"pd.Series({said}).to_csv('predictions.csv', index=False, header=False)"


def _noisy(labels: list[Any], *, held: list[Any] | None = None) -> TabularDataset:
    """300 rows to learn and 100 to answer. ``x`` tells the label, and is often wrong.
    ``held``: the labels of the holdout, where it has others."""
    rng = np.random.default_rng(0)

    def side(rows: int, these: list[Any]) -> pd.DataFrame:
        which = rng.integers(len(these), size=rows)
        x, z = which + rng.normal(0, 1, rows), rng.normal(0, 1, rows)
        return pd.DataFrame({"x": x, "z": z, "y": [these[i] for i in which]})

    return dataset_from_frames(side(300, labels), side(100, held or labels), "y")


def _asks_of(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The cells that ask for the probabilities, as they are run."""
    asked, run_cell = [], InProcessKernel.run_cell

    def run(self: InProcessKernel, code: str, *, timeout: float) -> CellResult:
        if codegen.ASKED_PROBABILITIES_CSV in code:
            asked.append(code)
        return run_cell(self, code, timeout=timeout)

    monkeypatch.setattr(InProcessKernel, "run_cell", run)
    return asked


def _handed_in(out: CodingResult, dataset: TabularDataset, metric: str) -> dict[str, float]:
    """The scores of these answers alone."""
    answers = json.loads(out.result.artifacts[codegen.ANSWERS_JSON])
    lines = "\n".join(map(str, answers)).encode()
    alone = codegen.score_predictions(dataset, lines, metric=metric, experiment_id="it-1")
    assert alone.metrics is not None
    return alone.metrics.values


@pytest.mark.parametrize(
    ("labels", "metric", "cells"),
    [
        ([0, 1], "f1 of 1", [f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}"]),
        ([0, 1], "f1 of 0", [_FIT_ONE, _write("(model.predict_proba(X_holdout)[:, 1] > .3) * 1")]),
        (
            ["yes", "no"],
            "precision of yes",
            [
                f"{_FIT_ONE}\np = model.predict_proba(X_holdout)[:, 1]",
                "print(model.predict(X_train)[:5])",
                _write("np.where(p >= 0.7, 'yes', 'no')"),
                "print(model.predict(X_train)[:9])",
            ],
        ),
        (["c", "a", "b"], "f1_macro", [_FIT_ONE, _write("model.predict(X_holdout)")]),
        (
            [0, 1],
            "f1 of 1",
            [
                f"{_FIT_ONE}\nfrom sklearn.linear_model import RidgeClassifier\n"
                "ridge = RidgeClassifier().fit(X_train, y_train)",
                "said = model.predict(X_holdout)\nprint(ridge.predict(X_holdout)[:5])\n"
                + _write("said"),
            ],
        ),
        (
            [0, 1],
            "f1 of 1",
            [
                f"{_FIT_ONE}\nsaid = model.predict(X_holdout)",
                "from sklearn.linear_model import RidgeClassifier\n"
                "ridge = RidgeClassifier().fit(X_train, y_train)\nridge.predict(X_holdout)",
                "odds = model.predict_proba(X_holdout)[:, 1]\nprint(nope)",
                "cut = model.predict_proba(X_train)[:, 1].mean()",
                _write("(odds > cut) * 1"),
            ],
        ),
    ],
    ids=[
        *("its own answers", "a cut-off", "from an earlier cell", "three labels"),
        *("a model without any in between", "from a cell that failed"),
    ],
)
def test_a_table_try_has_the_scores_that_read_probabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    labels: list[Any],
    metric: str,
    cells: list[str],
) -> None:
    dataset = _noisy(labels)
    responses = [*map(_run, cells), _finish(), _finish()]
    out, _ = _scripted_session(tmp_path, monkeypatch, responses, metric=metric, dataset=dataset)
    model = LogisticRegression().fit(dataset.train_features, dataset.train_target)
    odds = model.predict_proba(dataset.test_features)
    names = {"roc_auc", "average_precision", "log_loss"}
    if len(labels) == 2:
        names, odds = names | {"brier"}, odds[:, 1]
    right = roc_auc_score(dataset.test_target, odds, multi_class="ovr")

    assert out.result.metrics is not None
    values, alone = out.result.metrics.values, _handed_in(out, dataset, metric)
    assert values["roc_auc"] == pytest.approx(right, abs=1e-12)
    assert values["log_loss"] == pytest.approx(log_loss(dataset.test_target, odds), abs=1e-12)
    assert {name: values[name] for name in alone} == alone
    assert {name.partition(" of ")[0] for name in values.keys() - alone.keys()} == names


@pytest.mark.parametrize(
    "cells",
    [
        [f"{_FIT_ONE}\nsaid = model.predict(X_holdout)\nsaid[7] = 1 - said[7]", _write("said")],
        [
            f"{_FIT_ONE}\nother = LogisticRegression().fit(X_train[['z']], y_train)",
            "p = model.predict_proba(X_holdout) + other.predict_proba(X_holdout[['z']]) * 9",
            _write("(p[:, 1] > 4.9) * 1"),
        ],
        [
            "from sklearn.ensemble import VotingClassifier\n"
            f"{_FIT_ONE}\nvote = VotingClassifier([('one', model)]).fit(X_train, y_train)",
            _write("vote.predict(X_holdout)"),
        ],
        [
            f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}",
            "model = LogisticRegression().fit(X_train[['z', 'x']] * [9, 0], y_train)",
        ],
        [_write("(X_holdout['x'] > 0.4) * 1")],
        [
            _write("(X_holdout['x'] > 0.4) * 1")
            + "\npd.Series([.5] * 100).to_csv('probabilities.csv', index=False, header=False)"
        ],
    ],
    ids=[
        *("one answer changed", "a blend", "a vote", "another model since", "no model"),
        "a file of its own that says others",
    ],
)
def test_probabilities_that_do_not_give_the_answers_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cells: list[str]
) -> None:
    dataset, metric = _noisy([0, 1]), "f1 of 1"
    responses = [*map(_run, cells), _finish(), _finish()]
    out, _ = _scripted_session(tmp_path, monkeypatch, responses, dataset=dataset)
    assert out.result.metrics is not None
    assert out.result.metrics.values == _handed_in(out, dataset, metric)


@pytest.mark.parametrize(
    ("labels", "taught", "said", "has"),
    [
        ("abc", "", "{}", True),
        ("abc", ".map({'a': 0, 'c': 1, 'b': 2})", "['acb'[i] for i in {}]", False),
        ("ab", ".map({'a': 0, 'b': 1})", "['ab'[i] for i in {}]", True),
    ],
    ids=["it learned the labels", "it learned numbers", "one label is left out"],
)
def test_a_model_that_never_says_two_labels_has_to_tell_their_columns_apart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    labels: str,
    taught: str,
    said: str,
    has: bool,
) -> None:
    """Every answer is "a". From numbers nobody can tell which column is of "b"."""
    dataset = _noisy(["a"] * 18 + [*labels[1:]])
    fit = _FIT_ONE.replace("()", "(C=1e-5)").replace("y_train", f"y_train{taught}")
    write = _write(said.format("model.predict(X_holdout)"))
    responses = [_run(fit), _run(write), _finish(), _finish()]
    out, _ = _scripted_session(
        tmp_path, monkeypatch, responses, metric="f1_macro", dataset=dataset
    )
    model = LogisticRegression(C=1e-5).fit(dataset.train_features, dataset.train_target)
    odds = model.predict_proba(dataset.test_features)
    odds = odds if len(labels) > 2 else odds[:, 1]
    right = pytest.approx(roc_auc_score(dataset.test_target, odds, multi_class="ovr"))

    assert {*json.loads(out.result.artifacts[codegen.ANSWERS_JSON])} == {"a"}
    assert out.result.metrics is not None
    assert out.result.metrics.values.get("roc_auc") == (right if has else None)


def test_a_check_behind_the_write_is_not_taken_for_the_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model says "no" of every row, of the holdout and of as many rows it looks at after."""
    dataset = _noisy(["no"] * 9 + ["yes"])
    fit, look = _FIT_ONE.replace("()", "(C=1e-5)"), "print(model.predict(X_train[200:])[:5])"
    cells = [fit, f"{_write('model.predict(X_holdout)')}\n{look}"]
    responses = [*map(_run, cells), _finish(), _finish()]
    out, _ = _scripted_session(
        tmp_path, monkeypatch, responses, metric="f1 of yes", dataset=dataset
    )
    model = LogisticRegression(C=1e-5).fit(dataset.train_features, dataset.train_target)
    odds = model.predict_proba(dataset.test_features)[:, 1]

    assert {*json.loads(out.result.artifacts[codegen.ANSWERS_JSON])} == {"no"}
    assert out.result.metrics is not None
    right = roc_auc_score(dataset.test_target, odds)
    assert out.result.metrics.values["roc_auc"] == pytest.approx(right)


def test_asking_the_model_moves_nothing_but_the_scores_beside_the_main_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not the answers, not the cells of the notebook, no word to the model that codes. The
    last cell broke before it wrote, so its model is not asked."""
    broke = "said = LogisticRegression(C=1e-3).fit(X_train, y_train).predict(X_holdout)\n1 / 0"
    cells = [
        _FIT_ONE,
        _write("(model.predict_proba(X_holdout)[:, 1] > .3) * 1"),
        f"{broke}\n{_write('said')}",
    ]
    both = []
    for name, asks in (("asked", True), ("not", False)):
        with monkeypatch.context() as patch:
            if not asks:
                patch.setattr(CodingAgent, "_ask_for_probabilities", lambda *_: None)
            asked = _asks_of(patch)
            responses = [*map(_run, cells), _finish(), _finish()]
            (tmp_path / name).mkdir()
            both.append(
                _scripted_session(tmp_path / name, patch, responses, dataset=_noisy([0, 1]))
            )
            assert len(asked) == asks

    (one, told), (other, told_other) = both
    assert (one.cells, one.predictions_sha256) == (other.cells, other.predictions_sha256)
    assert told == told_other
    assert one.result.artifacts == other.result.artifacts
    assert one.result.logs == other.result.logs
    assert one.result.metrics is not None
    assert other.result.metrics is not None
    more = one.result.metrics.values.keys() - other.result.metrics.values.keys()
    assert more == {"roc_auc", "average_precision of 1", "log_loss", "brier"}
    kept = {k: v for k, v in one.result.metrics.values.items() if k not in more}
    assert one.result.metrics.model_copy(update={"values": kept}) == other.result.metrics


def test_a_model_that_rounds_its_probabilities_is_scored_without_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scikit-learn warns of rows that do not add up to one, on the user's own screen."""
    rounds = (
        f"{_FIT_ONE}\n"
        "class Rounds:\n"
        "    def predict(self, X): return model.predict(X)\n"
        "    def predict_proba(self, X): return model.predict_proba(X).astype('float32')"
    )
    cells = [rounds, _write("Rounds().predict(X_holdout)")]
    responses = [*map(_run, cells), _finish(), _finish()]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out, _ = _scripted_session(
            tmp_path, monkeypatch, responses, metric="f1_macro", dataset=_noisy([0, 1, 2])
        )
    assert out.result.metrics is not None
    assert "log_loss" in out.result.metrics.values


def test_the_floor_has_these_scores_and_its_cell_is_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _noisy([0, 1])
    out, _ = _scripted_session(tmp_path, monkeypatch, [_run("1 / 0")], dataset=dataset)
    assert [(c.source, c.code) for c in out.cells[-1:]] == [("fallback", _CANNED)]
    assert out.result.metrics is not None
    assert out.result.metrics.values.keys() > {"roc_auc", "average_precision of 1", "log_loss"}


def test_the_table_and_the_file_at_the_end_fill_in_by_themselves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of three tries: one that hands in its model's answers, a floor, and a rule of its own."""
    keep_import_hooks(monkeypatch)
    dataset, metric = _noisy([0, 1]), "f1 of 1"
    sessions = iter(
        [
            [_run(f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}"), _finish(), _finish()],
            [_run("1 / 0")],
            [_run(_write("(X_holdout['x'] > 0.4) * 1")), _finish(), _finish()],
        ]
    )
    folders = iter(tmp_path / f"kernel {n}" for n in (1, 2, 3))

    class _Any:
        def decide(self, **kwargs: object) -> SupervisorDecision:
            return SupervisorDecision(False, "a try", "try it")

    def make_coder() -> CodingAgent:
        responses, kernel = next(sessions), InProcessKernel(next(folders))
        return CodingAgent(
            _FakeLLM(responses),
            kernel,  # type: ignore[arg-type]
            metric=metric,
            install=False,
            max_cells=len(responses),
        )

    run = run_supervised(
        target=ModelTarget(dataset, metric=metric),
        dataset=dataset,
        supervisor=_Any(),  # type: ignore[arg-type]
        make_coder=make_coder,
        terminator=MaxIterations(3),
        memory=InMemoryMemory(),
        data_summary="d",
    )
    names = ["roc_auc", "average_precision of 1", "log_loss", "brier"]
    board = leaderboard.build(run, dataset, metric, tried=[("a try", "")] * 3)
    others, only_the_base = leaderboard.measured(board)
    assert only_the_base == []
    assert [name for name in others if name in names] == names
    leaderboard.write(board, tmp_path)
    rows = pd.read_csv(tmp_path / "leaderboard.csv").set_index("iter")[names]
    assert rows.notna().all(axis=1).to_dict() == {"base": True, "1": True, "2": True, "3": False}
    assert rows.loc["3"].isna().all()


_OWN = "\npd.Series({}).to_csv('probabilities.csv', index=False, header=False)"
_OWN_ODDS = _OWN.format("model.predict_proba(X_holdout)[:, 1]")


def test_a_main_score_that_reads_probabilities_never_has_them_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session has to hand them in, and is told so. This one, and its floor, did not."""
    asked = _asks_of(monkeypatch)
    cell = f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}"
    out, _ = _scripted_session(
        tmp_path,
        monkeypatch,
        [_run(cell), _finish()],
        metric="roc_auc",
        dataset=_noisy([0, 1]),
        floor_cell=cell,
    )
    assert "roc_auc needs probabilities" in (out.result.error or "")
    assert asked == []


@pytest.mark.parametrize(
    ("dataset", "metric", "family", "own", "roc_auc"),
    [
        (_noisy([0, 1]), "f1 of 1", "tabular", _OWN_ODDS, 0.8389),
        (_noisy([0, 1]), "f1 of 1", "vision", "", None),
        (_noisy([0, 1, 2], held=[0, 1]), "accuracy", "tabular", "", None),
        (_noisy([0.5, 1.5]), "mae", "tabular", "", None),
    ],
    ids=["its own file", "pictures", "a label the holdout lacks", "a number"],
)
def test_a_session_is_not_asked_where_there_is_nothing_to_ask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: TabularDataset,
    metric: str,
    family: str,
    own: str,
    roc_auc: float | None,
) -> None:
    asked = _asks_of(monkeypatch)
    fit = _FIT_ONE.replace("LogisticRegression", "Ridge") if metric == "mae" else _FIT_ONE
    cell = _run(f"{fit}\n{_write('model.predict(X_holdout)')}{own}")
    out, _ = _scripted_session(
        tmp_path,
        monkeypatch,
        [cell, _finish(), _finish()],
        metric=metric,
        dataset=dataset,
        family=family,
    )
    assert out.result.metrics is not None, out.result.error
    found = out.result.metrics.values.get("roc_auc")
    assert (found if found is None else round(found, 4)) == roc_auc
    assert asked == []


def test_a_file_of_an_earlier_models_probabilities_is_not_taken_for_the_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first model writes both files, the second one only its answers."""
    held = "X_holdout[['z']]"
    weak = _FIT_ONE.replace("X_train", "X_train[['z']]") + "\n" + _write(f"model.predict({held})")
    cells = [
        weak + _OWN.format(f"model.predict_proba({held})[:, 1]"),
        f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}",
    ]
    asked, dataset = _asks_of(monkeypatch), _noisy([0, 1])
    responses = [*map(_run, cells), _finish(), _finish()]
    out, _ = _scripted_session(tmp_path, monkeypatch, responses, dataset=dataset)
    model = LogisticRegression().fit(dataset.train_features, dataset.train_target)
    odds = model.predict_proba(dataset.test_features)[:, 1]

    assert len(asked) == 1
    assert out.result.metrics is not None
    right = pytest.approx(roc_auc_score(dataset.test_target, odds))
    assert out.result.metrics.values["roc_auc"] == right


def test_a_model_with_no_probabilities_does_not_get_those_of_another_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On an easy table every model of the session gives the same answers."""

    def side(rows: int) -> pd.DataFrame:
        labels = np.arange(rows) % 2
        x = np.where(labels, 5.0, -5.0) + np.arange(rows) / rows
        return pd.DataFrame({"x": x, "y": labels})

    ridge = "from sklearn.linear_model import RidgeClassifier\nridge = RidgeClassifier()"
    cells = [
        f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}",
        f"{ridge}.fit(X_train, y_train)\n{_write('ridge.predict(X_holdout)')}",
    ]
    dataset, has = dataset_from_frames(side(80), side(36), "y"), []
    for n in (1, 2):
        (tmp_path / str(n)).mkdir()
        responses = [*map(_run, cells[:n]), _finish(), _finish()]
        out, _ = _scripted_session(tmp_path / str(n), monkeypatch, responses, dataset=dataset)
        assert out.result.metrics is not None
        assert out.result.metrics.primary_value == 1.0
        has.append("roc_auc" in out.result.metrics.values)
    assert has == [True, False]


@pytest.mark.parametrize(("better", "has"), [("True", True), ("False", False)])
def test_a_model_whose_write_stood_under_an_if_that_was_not_met_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, better: str, has: bool
) -> None:
    """The model that was handed in stands for another one by then."""
    write = _write("model.predict(X_holdout)")
    again = f"model = LogisticRegression(class_weight='balanced').fit(X_train, y_train)\nif {better}:"
    responses = [_run(f"{_FIT_ONE}\n{write}"), _run(f"{again}\n    {write}"), _finish(), _finish()]
    out, _ = _scripted_session(tmp_path, monkeypatch, responses, dataset=_noisy([0, 1]))
    assert out.result.metrics is not None
    assert [bool(cell.wrote) for cell in out.cells[1:]] == [True, has]
    assert ("roc_auc" in out.result.metrics.values) is has


def test_a_try_whose_model_nobody_asks_closes_its_kernel_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise each such try of a run would leave one more Python open."""
    keep_import_hooks(monkeypatch)
    frame = pd.DataFrame({"x": np.arange(40.0), "y": np.arange(40.0) * 1.5})
    dataset = dataset_from_frames(frame[:30], frame[30:], "y")
    kernel: Any = _Interrupted(tmp_path / "kernel")
    fake = _FakeLLM([_run(_write("X_holdout['x']")), _finish(), _finish()])
    out = CodingAgent(fake, kernel, metric="mae").run(dataset=dataset, brief="b", experiment_id="e")
    assert out.result.succeeded, out.result.error
    assert kernel.closed == 1


def test_the_floor_behind_answers_that_cannot_be_used_has_these_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coder's own file is a row short, so the harness hands in answers of its own."""
    short = f"{_FIT_ONE}\n{_write('model.predict(X_holdout[1:])')}"
    responses = [_run(short), *[_finish()] * 9]
    out, _ = _scripted_session(tmp_path, monkeypatch, responses, dataset=_noisy([0, 1]))
    assert out.cells[-1].source == "fallback"
    assert out.result.metrics is not None
    assert "roc_auc" in out.result.metrics.values


@pytest.mark.parametrize("behind", ["print(pred_final.value_counts())", "raise TimeoutError"])
def test_a_cell_that_wrote_the_answers_and_did_not_end_well_has_these_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, behind: str
) -> None:
    keep_import_hooks(monkeypatch)
    cell = f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}\n{behind}"
    kernel: Any = _Stops(tmp_path / "kernel")
    out = CodingAgent(_FakeLLM([_run(cell), _finish(), _finish()]), kernel, metric="f1 of 1").run(
        dataset=_noisy([0, 1]), brief="b", experiment_id="e"
    )
    assert out.result.metrics is not None
    assert "roc_auc" in out.result.metrics.values


class _Interrupted(InProcessKernel):
    """The question for probabilities is stopped by a Ctrl-C, or ``meanwhile`` comes first."""

    def __init__(self, folder: Path, meanwhile: Callable[[], None] | None = None) -> None:
        super().__init__(folder)
        self.meanwhile, self.closed = meanwhile, 0

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        if codegen.ASKED_PROBABILITIES_CSV in code:
            if self.meanwhile is None:
                raise KeyboardInterrupt
            self.meanwhile()
        return super().run_cell(code, timeout=timeout)

    def close(self) -> None:
        self.closed += 1


def _tries(kernels: list[Any], memory: Memory, **run: Any) -> RunResult:
    """A run of a try in each kernel, whose model can be asked for probabilities."""
    dataset, metric, left = _noisy([0, 1]), "f1 of 1", [*kernels]
    cell = f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}"

    class _Any:
        def decide(self, **kwargs: object) -> SupervisorDecision:
            return SupervisorDecision(False, "a try", "try it")

    def make_coder() -> CodingAgent:
        assert all(kernel.closed for kernel in kernels[: len(kernels) - len(left)])
        client = _FakeLLM([_run(cell), _finish(), _finish(), _finish()])
        return CodingAgent(client, left.pop(0), metric=metric)

    return run_supervised(
        target=ModelTarget(dataset, metric=metric),
        dataset=dataset,
        supervisor=_Any(),  # type: ignore[arg-type]
        make_coder=make_coder,
        terminator=MaxIterations(len(kernels)),
        memory=memory,
        data_summary="d",
        **run,
    )


def _has(one: Experiment | None) -> tuple[float, bool]:
    """A try's main score, and whether it has one that reads probabilities."""
    assert one is not None
    assert one.result is not None
    assert one.result.metrics is not None
    return round(one.result.metrics.primary_value, 4), "roc_auc" in one.result.metrics.values


def test_a_try_is_on_every_record_before_its_model_is_asked_for_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So a typed stop or a second Ctrl-C, which ends the run at once from what stands there,
    finds it as the best."""
    from iterate.core.interactive import RunController

    keep_import_hooks(monkeypatch)
    memory, ctrl = SqliteMemory(tmp_path / "memory.db"), RunController()
    at_the_stop: list[tuple[float, bool]] = []

    def stop() -> None:
        assert ctrl.snapshot is not None
        found: Any = ctrl.snapshot()
        at_the_stop.append(_has(found.best))
        at_the_stop.extend(map(_has, [*found.history, *memory.history("tabular-model")]))

    first, second = (_Interrupted(tmp_path / name, stop) for name in ("one", "two"))
    second.meanwhile = lambda: None
    run = _tries([first, second], memory, controller=ctrl)

    assert at_the_stop == [(0.7579, False)] * 3
    assert _has(run.best) == _has(memory.history("tabular-model")[0]) == (0.7579, True)
    assert second.closed


def test_a_ctrl_c_while_the_model_is_asked_costs_these_scores_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_import_hooks(monkeypatch)
    memory, kernel = SqliteMemory(tmp_path / "memory.db"), _Interrupted(tmp_path / "kernel")
    run = _tries([kernel], memory)

    assert run.stopped_because == "interrupted"
    assert _has(run.best) == (0.7579, False)
    assert [_has(one) for one in memory.history("tabular-model")] == [(0.7579, False)]
    assert kernel.closed


def test_a_run_stopped_between_a_session_and_that_question_leaves_no_kernel_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Stopped:
        def review(self, experiment: object, **given: object) -> object:
            raise KeyboardInterrupt

    keep_import_hooks(monkeypatch)
    kernel = _Interrupted(tmp_path / "kernel", lambda: None)
    run = _tries([kernel], InMemoryMemory(), critic=_Stopped())

    assert run.stopped_because == "interrupted"
    assert kernel.closed == 1


def test_a_try_that_is_lost_behind_its_session_leaves_no_kernel_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lost(*given: object, **more: object) -> None:
        raise RuntimeError("it cannot be written down")

    keep_import_hooks(monkeypatch)
    monkeypatch.setattr(agent_loop, "credited", lost)
    kernels = [_Interrupted(tmp_path / f"kernel {n}", lambda: None) for n in (1, 2)]
    run = _tries(kernels, InMemoryMemory())

    assert run.history == []
    assert all(kernel.closed for kernel in kernels)


def test_a_kernel_that_dies_when_it_is_asked_costs_the_try_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, run_cell = _noisy([0, 1]), InProcessKernel.run_cell

    def run(self: InProcessKernel, code: str, *, timeout: float) -> CellResult:
        if codegen.ASKED_PROBABILITIES_CSV in code:
            raise RuntimeError("the kernel did not start")
        return run_cell(self, code, timeout=timeout)

    monkeypatch.setattr(InProcessKernel, "run_cell", run)
    cell = _run(f"{_FIT_ONE}\n{_write('model.predict(X_holdout)')}")
    out, _ = _scripted_session(
        tmp_path, monkeypatch, [cell, _finish(), _finish()], dataset=dataset
    )
    assert out.result.metrics is not None
    assert out.result.metrics.values == _handed_in(out, dataset, "f1 of 1")


def test_a_model_too_slow_to_ask_costs_the_limit_and_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a real kernel. Behind the slow call stands a quick one that would give the answers,
    but the time is up."""
    assert codegen.PROBABILITY_SECONDS <= 5
    monkeypatch.setattr(codegen, "PROBABILITY_SECONDS", 0.5)
    limits: list[float] = []

    class _Asked(LocalKernel):
        def run_cell(self, code: str, *, timeout: float) -> CellResult:
            limits.extend([timeout] * (codegen.ASKED_PROBABILITIES_CSV in code))
            return super().run_cell(code, timeout=timeout)

    slow = (
        f"{_FIT_ONE}\nimport time\n"
        "class Slow:\n"
        "    def predict(self, X): return model.predict(X)\n"
        "    def predict_proba(self, X): time.sleep(60)"
    )
    write = f"model.predict(X_holdout)\n{_write('Slow().predict(X_holdout)')}"
    dataset = _noisy([0, 1])
    fake = _FakeLLM([_run(slow), _run(write), _finish(), _finish()])
    out = CodingAgent(fake, _Asked(), metric="f1 of 1").run(
        dataset=dataset, brief="b", experiment_id="slow"
    )
    (limit,) = limits
    assert 0 < limit <= 0.5
    assert out.result.metrics is not None
    assert out.result.metrics.values == _handed_in(out, dataset, "f1 of 1")


@pytest.mark.parametrize(
    ("labels", "wrong"), [(["a", "b", "c"], 1), (["a", "b", "c"], 2), (["a", "b"], 3)]
)
@pytest.mark.parametrize("metric", ["average_precision of b", "log_loss"])
def test_probabilities_with_the_wrong_number_of_columns_are_sent_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, labels: list[str], wrong: int, metric: str
) -> None:
    """The scorer reads one value per label there, so the whole try would be lost."""
    dataset = _labelled(tmp_path, labels)
    n = dataset.n_test

    def write(columns: int) -> ChatResponse:
        line = ",".join(["0.5", "0.25", "0.25"][:columns] if columns != 2 else ["0.5", "0.5"])
        return _run(
            f"open('predictions.csv', 'w').write('b\\n' * {n})\n"
            f"open('probabilities.csv', 'w').write('{line}\\n' * {n})"
        )

    out, told = _scripted_session(
        tmp_path,
        monkeypatch,
        [write(wrong), _finish(), write(len(labels)), _finish(), _finish()],
        metric=metric,
        dataset=dataset,
    )

    assert [reply.split(". ")[0] for reply in told if reply.startswith("Not done")] == [
        f"Not done: {metric} is scored from probabilities, so probabilities.csv is required as "
        f"well: probabilities.csv has {wrong} value(s) a line and the target has {len(labels)} "
        "labels; write predict_proba whole, one value per label on every line"
    ]
    assert out.result.error is None
    assert out.result.metrics is not None
    assert not [c for c in out.cells if c.source == "fallback"]


@pytest.mark.parametrize(
    ("family", "metric", "labels", "wrong", "why", "right"),
    [
        (
            "tabular",
            "rmse",
            [200.5 + 3.25 * i for i in range(120)],
            "nan",
            "24 of 24 lines in predictions.csv are not a number: line 1 is 'nan'. Every line must "
            "be one number",
            310.0,
        ),
        (
            "vision",
            "accuracy",
            [0, 1],
            "0.97",
            "predictions.csv holds probabilities, not labels: line 1 is 0.97. Write the label "
            "itself on every line, one of 0, 1, as model.predict gives it; probabilities go in "
            "probabilities.csv",
            1,
        ),
    ],
    ids=["a number", "pictures"],
)
def test_the_finish_reads_the_file_as_the_scorer_does(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    metric: str,
    labels: list[Any],
    wrong: str,
    why: str,
    right: float,
) -> None:
    """A number no training row holds is an answer; on classes only a label is one."""
    dataset = _labelled(tmp_path, labels)

    def write(line: object) -> ChatResponse:
        return _run(f"open('predictions.csv', 'w').write('{line}\\n' * {dataset.n_test})")

    out, told = _scripted_session(
        tmp_path,
        monkeypatch,
        [write(wrong), _finish(), write(right), _finish(), _finish()],
        metric=metric,
        dataset=dataset,
        family=family,
        preamble="",
        cell_prefix="",
        data_summary="",
    )

    assert [reply for reply in told if reply.startswith(f"Not done: {why}. ")] == told[1:2]
    assert not [c for c in out.cells if c.source == "fallback"]
    assert out.result.error is None
    assert json.loads(out.result.artifacts[codegen.ANSWERS_JSON]) == [right] * dataset.n_test


@pytest.mark.parametrize(
    ("carried", "banked"),
    [
        (None, [_CANNED]),
        (_ALL_ONES, [_ALL_ONES]),
        (_PROBABILITIES, [_PROBABILITIES, _CANNED]),
    ],
    ids=["nothing carried", "code that worked", "code with the same mistake"],
)
def test_a_session_that_never_fixes_it_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, carried: str | None, banked: list[str]
) -> None:
    out, told = _scripted_session(
        tmp_path,
        monkeypatch,
        [_run(_PROBABILITIES), _finish(), _finish(), _finish()],
        starting_code=carried,
    )

    assert [reply.startswith("Not done: predictions.csv holds") for reply in told[1:]] == [True] * 2
    assert [c.code for c in out.cells if c.source == "fallback"] == banked
    assert out.result.error is None
    # `num` tells the label, so the canned baseline has every row right.
    right = _dataset(tmp_path).test_target.tolist()
    kept = json.loads(out.result.artifacts[codegen.ANSWERS_JSON])
    assert kept == ([1] * 24 if banked == [_ALL_ONES] else right)


def test_an_earlier_cell_sent_again_after_a_refused_finish_is_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It may be the one that puts the file right. The cell that ran last left the file as
    it is, so sent again it is still a repeat."""
    out, told = _scripted_session(
        tmp_path,
        monkeypatch,
        [
            _run(_ALL_ONES),
            _run(_PROBABILITIES),
            _finish(),
            _run(_PROBABILITIES),
            _run(_ALL_ONES),
            _finish(),
        ],
    )

    assert [("Not done" in reply, "identical cell" in reply) for reply in told] == [
        (False, False),
        (False, False),
        (True, False),
        (False, True),
        (False, False),
    ]
    assert json.loads(out.result.artifacts[codegen.ANSWERS_JSON]) == [1] * 24
    assert not [c for c in out.cells if c.source == "fallback"]


def test_a_finish_may_say_a_training_label_no_holdout_row_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, held = tmp_path / "fit.csv", tmp_path / "held.csv"
    pd.DataFrame({"num": range(30), "target": ["a", "b", "c"] * 10}).to_csv(train, index=False)
    pd.DataFrame({"num": range(6), "target": ["a", "b"] * 3}).to_csv(held, index=False)
    said = ["c", "b", "a", "b", "a", "b"]

    out, told = _scripted_session(
        tmp_path,
        monkeypatch,
        [
            _run(f"pd.Series({said}).to_csv('predictions.csv', index=False, header=False)"),
            _finish(),
        ],
        metric="f1 of b",
        dataset=load_split(train, held, target="target"),
    )

    assert not [reply for reply in told if "Not done" in reply]
    assert not [c for c in out.cells if c.source == "fallback"]
    assert json.loads(out.result.artifacts[codegen.ANSWERS_JSON]) == said


def test_a_prompt_sessions_answers_are_only_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record the model never answers with a label is written down under a marker, which
    is no label of the column: it counts as a wrong answer, and the finish stands."""
    dataset = comments(tmp_path / "data")
    unusable = {str(dataset.test_features["text"].iloc[0]): 99}

    out, _, _, kernel = _budget_session(
        tmp_path / "whole", monkeypatch, ("submit(BASE)",), unusable=unusable, max_cells=3
    )

    written = (kernel.read_output(codegen.PREDICTIONS_CSV) or b"").decode().split("\n")
    assert written[0] == UNPARSEABLE
    assert not any(c.source == "fallback" for c in out.cells)
    assert out.result.metrics is not None
    assert (out.result.metrics.primary_value, out.result.metrics.n_samples) == (7 / 8, 8)

    one_line_gone = (
        "lines = open('predictions.csv').readlines()\n"
        "open('predictions.csv', 'w').writelines(lines[1:])"
    )
    out, _, _, _ = _budget_session(
        tmp_path / "short", monkeypatch, ("submit(BASE)", one_line_gone), max_cells=3
    )

    assert [c.source for c in out.cells].count("fallback") == 1


@pytest.mark.parametrize(
    ("cell", "why", "submitted"),
    [
        (
            "open('predictions.csv', 'w').write('fine\\n' * 8)",
            "predictions.csv does not match the answers submit() produced",
            True,
        ),
        (
            "import os\nos.remove('prompt.json')\n"
            "lines = open('predictions.csv').read().split('\\n')\n"
            "open('predictions.csv', 'w').write('\\n'.join([NO_REPLY, *lines[1:]]))",
            "1 records as never answered that submit() did not report",
            False,
        ),
    ],
    ids=["other answers", "a record marked by hand"],
)
def test_a_prompt_try_that_is_thrown_out_keeps_no_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: str, why: str, submitted: bool
) -> None:
    """Its answers are not the model's, so no table may score them."""
    out, _, _, _ = _budget_session(tmp_path, monkeypatch, ("submit(BASE)", cell), max_cells=3)

    assert why in str(out.result.error)
    assert out.result.metrics is None
    assert codegen.ANSWERS_JSON not in out.result.artifacts
    assert (codegen.PROMPT_JSON in out.result.artifacts) == submitted


# ─── what the opening message says is scored ──────────────────────────────────


def _labelled(tmp_path: Path, labels: list[Any]) -> TabularDataset:
    """120 rows that take the labels in turn, and one column that tells them."""
    n = 120
    frame = pd.DataFrame(
        {"num": range(n), "turn": [i % len(labels) for i in range(n)]}
        | {"target": [labels[i % len(labels)] for i in range(n)]}
    )
    path = tmp_path / "labelled.csv"
    frame.to_csv(path, index=False)
    return load_csv(path, target="target")


def _opening(
    dataset: TabularDataset, metric: str, *, family: str = "tabular", **best: Any
) -> list[str]:
    """The system message and the task message a session starts from."""
    fake = _FakeLLM([_finish()])
    CodingAgent(
        fake,
        _FakeKernel([CellResult("loaded", "")]),  # type: ignore[arg-type]
        metric=metric,
        family=family,
        max_cells=1,
        data_summary="Images: 96 train / 24 holdout at 64px." if family == "vision" else None,
    ).run(dataset=dataset, brief="b", experiment_id="it-1", **best)
    return [message.content or "" for message in fake.calls[0]]


@pytest.mark.parametrize(
    ("family", "labels", "metric", "best", "lines"),
    [
        (
            "tabular",
            [0, 1],
            "f1 of 1",
            {"starting_code": "model = 1"},
            [
                "optimizing 'f1 of 1' (maximize)",
                "the metric NAME 'f1 of 1' is not importable. It is about ONE label, '1', against "
                "all the rest: a score that does not name that label is another number.",
                "Cell F fits one model and prints validation 'f1 of 1'.",
                "print('val', f1_score(yb, model.predict(Xb), pos_label=1))",
                "BEST APPROACH SO FAR (scored f1 of 1 = 0.5676 on the sealed holdout)",
            ],
        ),
        (
            "prompt",
            ["ironic", "not ironic"],
            "f1 of not ironic",
            {"starting_code": "submit(BASE)"},
            [
                "optimizing 'f1 of not ironic' (maximize)",
                "`evaluate(answers, truth)` returns the 'f1 of not ironic' score.",
                "the metric NAME 'f1 of not ironic' is not importable. It is about ONE label, "
                "'not ironic', against all the rest: a score that does not name that label is "
                "another number.",
                "BEST APPROACH SO FAR (scored f1 of not ironic = 0.5676)",
            ],
        ),
        (
            "vision",
            [0, 1],
            "f1 of 1",
            {"starting_recipe": {"backbone": "resnet18"}},
            [
                "optimizing 'f1 of 1' (maximize)",
                "the metric NAME 'f1 of 1' is not importable. It is about ONE label, '1', against "
                "all the rest: a score that does not name that label is another number.",
                "BEST RECIPE SO FAR (holdout f1 of 1 = 0.5676): resnet18",
            ],
        ),
        (
            "tabular",
            [0, 1],
            "average_precision of 1",
            {"starting_code": "model = 1"},
            [
                "optimizing 'average_precision of 1' (maximize)",
                "'average_precision of 1' is scored from PROBABILITIES, not labels.",
                "for two classes one probability of '1' per line, for more one comma-separated",
                "Cell F fits one model and prints validation 'average_precision of 1'.",
                "BEST APPROACH SO FAR (scored average_precision of 1 = 0.5676 on the sealed "
                "holdout)",
            ],
        ),
    ],
    ids=["a table", "a prompt", "pictures", "from probabilities"],
)
def test_the_opening_message_names_the_label(
    tmp_path: Path,
    family: str,
    labels: list[Any],
    metric: str,
    best: dict[str, Any],
    lines: list[str],
) -> None:
    dataset = _labelled(tmp_path, labels)

    sent = "\n".join(_opening(dataset, metric, family=family, starting_score=0.5676, **best))

    for line in lines:
        assert sent.count(line) == 1, line
    assert f"'{metric.split(' of ')[0]}'" not in sent


@pytest.mark.parametrize(
    ("labels", "metric", "call"),
    [
        ([0, 1], "f1 of 1", "f1_score(yb, model.predict(Xb), pos_label=1)"),
        (
            ["ironic", "not ironic"],
            "f1 of not ironic",
            "f1_score(yb, model.predict(Xb), pos_label='not ironic')",
        ),
        ([0, 1], "accuracy", "accuracy_score(yb, model.predict(Xb))"),
        ([0, 1], "roc_auc", "roc_auc_score(yb, model.predict_proba(Xb)[:, 1])"),
        (
            ["hate", "neither", "offensive"],
            "f1_macro",
            "f1_score(yb, model.predict(Xb), average='macro')",
        ),
        (
            ["hate", "neither", "offensive"],
            "f1 of offensive",
            "f1_score(yb == 'offensive', model.predict(Xb) == 'offensive')",
        ),
        (
            [0, 1],
            "average_precision of 1",
            "average_precision_score(yb == 1, "
            "model.predict_proba(Xb)[:, list(model.classes_).index(1)])",
        ),
    ],
    ids=["0/1", "text", "accuracy", "roc_auc", "average of 3", "one of 3", "average_precision"],
)
def test_the_example_cell_calls_the_runs_own_score(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    labels: list[Any],
    metric: str,
    call: str,
) -> None:
    dataset = _labelled(tmp_path, labels)

    system = _opening(dataset, metric)[0]

    head = f"Cell F fits one model and prints validation '{metric}'.\n"
    cell = system.split(head)[1].split("\n\n")[0]
    assert cell.endswith(f"    print('val', {call})")
    exec(
        textwrap.dedent(cell),
        {
            "Xa": dataset.train_features,
            "ya": dataset.train_target,
            "Xb": dataset.test_features,
            "yb": dataset.test_target,
        },
    )
    # `turn` tells the label, so the model has every row right.
    assert capsys.readouterr().out == "val 1.0\n"


@pytest.mark.parametrize(
    ("train", "metric"),
    [([0, 1], "f1 of 1"), ([False, True], "f1 of True"), ([0, 1, 2], "f1 of 2")],
    ids=["numbers", "true/false", "one of 3"],
)
def test_the_example_cell_names_the_label_as_the_session_holds_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], train: list[Any], metric: str
) -> None:
    """The holdout holds a word too, so the host holds both sides as text, while the
    session's train.csv reads back as numbers or true and false."""
    for name, labels in (("fit", train), ("held", [*train, "unknown"])):
        turns = [i % len(labels) for i in range(60)]
        rows = {"turn": turns, "target": [labels[i] for i in turns]}
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.csv", index=False)
    dataset = load_split(tmp_path / "fit.csv", tmp_path / "held.csv", target="target")
    session = pd.read_csv(tmp_path / "fit.csv")

    system = _opening(dataset, metric)[0]

    cell = system.split(f"Cell F fits one model and prints validation '{metric}'.\n")[1]
    x, y = session[["turn"]], session["target"]
    exec(textwrap.dedent(cell.split("\n\n")[0]), {"Xa": x, "ya": y, "Xb": x, "yb": y})
    assert capsys.readouterr().out == "val 1.0\n"


_RESNET18 = {
    "backbone": "resnet18",
    "image_size": 128,
    "unfreeze": "all",
    "epochs": 3,
    "augment": "flip",
    "lr": 0.001,
}


@pytest.mark.parametrize(
    ("family", "metric", "best", "lines", "whole"),
    [
        (
            "vision",
            "accuracy",
            {},
            [
                "optimizing 'accuracy' (maximize)",
                "the metric NAME 'accuracy' is not importable. Score every try",
            ],
            "a3a87bdf49e4736c8b7d0d7e9382b21008407a8cc78e93e570afd06fd39a737d",
        ),
        (
            "vision",
            "accuracy",
            {"starting_recipe": _RESNET18, "starting_score": 0.9496},
            ["BEST RECIPE SO FAR (holdout accuracy 0.9496): resnet18 128px all layers, 3 epochs"],
            "816ece45f0d5220546cb000beb125d4dfdf467f30717ebdb27771ab22a3ac2eb",
        ),
        (
            "vision",
            "accuracy",
            {
                "starting_recipe": {"model": "vit_tiny", "image_size": 224},
                "starting_score": 0.9496,
                "starting_code": "model = 1",
            },
            ["BEST SO FAR (holdout accuracy 0.9496): own code: vit_tiny, 224px, trained by this"],
            "63b07a8042f76803a49f9154f0d1f843b1ec0523e06a79fa9fcac588f2ef0349",
        ),
    ],
    ids=["pictures", "pictures later", "pictures own network"],
)
def test_picture_accuracy_runs_read_the_words_they_read_before(
    tmp_path: Path, family: str, metric: str, best: dict[str, Any], lines: list[str], whole: str
) -> None:
    """`whole` is the sha256 of both opening messages as 0.7.1 wrote them. The lines that
    name the score are spelled out, so a change in one of them can be read."""
    sent = "\n".join(_opening(_labelled(tmp_path, [0, 1]), metric, family=family, **best))

    for line in lines:
        assert sent.count(line) == 1, line
    assert hashlib.sha256(sent.encode()).hexdigest() == whole


_NUMBERS = [200.5 + 3.25 * i for i in range(120)]
# What a table's opening message says now, and what it said in its place.
_NOW = {
    "Set random_state=42 on every estimator that has it (not PowerTransformer, "
    "PolynomialFeatures, VotingClassifier).": "Set random_state=42 on EVERY estimator and search "
    "you construct, so the rendered notebook re-executes to the same numbers.",
    "TargetEncoder (needs y)": "TargetEncoder",
}
_NOW_ON_A_NUMBER = {
    "y_train, test_size=0.2, random_state=0)": "y_train, test_size=0.2, stratify=y_train, "
    "random_state=0)",
    "Cell F fits one model and prints validation 'rmse', where lower is better.\n"
    "    from sklearn.ensemble import HistGradientBoostingRegressor\n"
    "    from sklearn.metrics import root_mean_squared_error\n"
    "    model = HistGradientBoostingRegressor().fit(Xa, ya)\n"
    "    print('val', root_mean_squared_error(yb, model.predict(Xb)))\n": "Cell F fits one model "
    "and prints validation 'rmse'.\n"
    "    from sklearn.ensemble import HistGradientBoostingClassifier\n"
    "    from sklearn.metrics import f1_score\n"
    "    model = HistGradientBoostingClassifier().fit(Xa, ya)\n"
    "    print('val', f1_score(yb, model.predict(Xb)))\n",
}


@pytest.mark.parametrize(
    ("labels", "metric", "best", "whole"),
    [
        (
            [0, 1],
            "f1 of 1",
            {},
            "d2d362c55490f16a932362a05dbe69c61ecbb8ae6184b92b37fe428d514115ef",
        ),
        (
            ["ironic", "not ironic"],
            "f1 of not ironic",
            {"starting_code": "model = 1", "starting_score": 0.5676},
            "a41c0b30dc5d444ae715c1f97cd7a42b591cd5abdab5461530b5dffa81467488",
        ),
        (
            [0, 1],
            "roc_auc",
            {},
            "6965fcc1f8dd3e660b1f98581c227c7a86b0464f1b9bb553c261e846b74d4ec8",
        ),
        (
            ["hate", "neither", "offensive"],
            "f1_macro",
            {},
            "c9e35fd7c72d84f569190cf7a8f17a74a08284bf9e93cd07e4e12d94df087971",
        ),
        (
            ["hate", "neither", "offensive"],
            "average_precision of hate",
            {},
            "84474cbd1ba7f19e29602b50d1f75f2ca51284328c7dc450ca721d95790aeff8",
        ),
        (
            _NUMBERS,
            "rmse",
            {},
            "ce3a6d6ae1b5794ced919a0ac6661d0b38b140e3e888b1f6dd1a82361ee741a1",
        ),
        (
            _NUMBERS,
            "rmse",
            {"starting_code": "model = 1", "starting_score": 412.25},
            "8550af8f04d9d834003c1b69d043f3f0dcda75527f1e53257702337ca86424cb",
        ),
    ],
    ids=["0/1", "text, later", "roc_auc", "3 labels", "one of 3", "a number", "a number, later"],
)
def test_a_table_run_reads_the_words_it_read_before_but_for_the_ones_put_right(
    tmp_path: Path, labels: list[Any], metric: str, best: dict[str, Any], whole: str
) -> None:
    """`whole` is the sha256 of both opening messages with the words of before in them. On
    labels only two phrases of the rules moved, and the example not by a letter."""
    sent = "\n".join(_opening(_labelled(tmp_path, labels), metric, **best))

    put_right = _NOW | (_NOW_ON_A_NUMBER if metric == "rmse" else {})
    if best:
        put_right |= {" on the sealed holdout) — start from this": ") — start from this"}
    for now, before in put_right.items():
        assert sent.count(now) == 1, now
        sent = sent.replace(now, before)
    assert hashlib.sha256(sent.encode()).hexdigest() == whole


@pytest.mark.parametrize(
    ("metric", "side"),
    [("rmse", "lower"), ("mae", "lower"), ("r2", "higher"), ("spearman", "higher")],
)
def test_the_worked_example_on_a_number_runs_and_prints_the_runs_own_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    metric: str,
    side: str,
) -> None:
    from iterate.core.scoring import score

    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {"num": range(120), "cat": ["a", "b", "c"] * 40, "price": _NUMBERS}
    ).to_csv(path, index=False)
    dataset = load_csv(path, target="price")
    system = _opening(dataset, metric)[0]
    capsys.readouterr()

    assert f"prints validation '{metric}', where {side} is better.\n" in system
    example = system.split("THE READ-DECIDE RHYTHM")[1].split("None bundled impute")[0]
    cells = [line for line in example.splitlines() if line.startswith("    ")]
    session: dict[str, Any] = {
        "pd": pd,
        "X_train": dataset.train_features,
        "y_train": dataset.train_target,
        "X_holdout": dataset.test_features,
    }
    monkeypatch.chdir(tmp_path)
    exec(textwrap.dedent("\n".join(cells)), session)

    said = session["model"].predict(session["Xb"])
    harness = score("regression", session["yb"], said, include=(metric,))[metric]
    assert capsys.readouterr().out.splitlines()[-1] == f"val {harness}"
    assert len((tmp_path / codegen.PREDICTIONS_CSV).read_text().split()) == dataset.n_test


def test_the_rules_name_what_takes_no_random_state_and_what_needs_y(tmp_path: Path) -> None:
    from sklearn import ensemble, preprocessing

    system = _opening(_labelled(tmp_path, [0, 1]), "f1 of 1")[0]

    named = "PowerTransformer, PolynomialFeatures, VotingClassifier"
    assert f"Set random_state=42 on every estimator that has it (not {named})." in system
    for name in named.split(", "):
        estimator = getattr(preprocessing, name, None) or getattr(ensemble, name)
        with pytest.raises(TypeError, match="random_state"):
            estimator(random_state=42)
    assert "OrdinalEncoder, TargetEncoder (needs y), StandardScaler" in system
    with pytest.raises(TypeError, match="'y'"):
        preprocessing.TargetEncoder().fit_transform(pd.DataFrame({"cat": ["a", "b"] * 20}))


class _WritingKernel(_CountingKernel):
    """The answers' file holds what the last cell that writes it wrote."""

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        if "predictions.csv" in code and "to_csv" in code:
            self._predictions = code.encode()
        return super().run_cell(code, timeout=timeout)

    def read_output(self, name: str) -> bytes | None:
        return getattr(self, "_predictions", None) if name == "predictions.csv" else None


def test_a_cell_that_writes_the_answers_runs_again_once_another_wrote_them(tmp_path: Path) -> None:
    """A live session put its better answers back so, and was told that nothing would change."""
    ds = _dataset(tmp_path)
    first = "pd.Series(ph3).to_csv('predictions.csv')"
    other = "pd.Series(pht).to_csv('predictions.csv')"
    kernel = _WritingKernel([CellResult("loaded", "")], predictions=b"0\n" * ds.n_test)
    fake = _FakeLLM([_run(first), _run(first), _run(other), _run(first), *[_finish()] * 6])
    CodingAgent(fake, kernel, metric="f1", max_cells=8).run(  # type: ignore[arg-type]
        dataset=ds, brief="b", experiment_id="e"
    )
    refused = ["already ran an identical cell" in reply for reply in _tool_replies(fake)]
    assert refused[:4] == [False, True, False, False]


def test_a_table_with_numbers_stored_as_text_ends_in_the_cell_to_start_with(tmp_path: Path) -> None:
    plain = _dataset(tmp_path)
    bills = [" ", *(f"{n}.50" for n in range(len(plain.train_features) - 1))]
    text = replace(plain, train_features=plain.train_features.assign(bill=bills))
    said = []
    for data in (plain, text):
        fake = _FakeLLM([_run("x = 1")])
        coder = CodingAgent(fake, _wrote_zeros(), metric="f1", max_cells=1)  # type: ignore[arg-type]
        coder.run(dataset=data, brief="b", experiment_id="x")
        said.append(str(fake.calls[0][1].content))
    assert "first cell" not in said[0]
    assert said[1].endswith(
        "copied as it stands, so that they count as numbers from then on:\n"
        "for X in (X_train, X_holdout):\n"
        "    X['bill'] = pd.to_numeric(X['bill'], errors='coerce')"
    )
