"""A prompt session run in this process: the data, the model under test and a run's
tuning spend. No provider is ever called.

Every counted reply costs exactly $1 (its one token out at $1 a token, tokens in free)
and a call's worst case is the 64-token answer cap, $64, so a cap trips at a call count
a test can work out by hand."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import uuid
from typing import TYPE_CHECKING, Any

from iterate.adapters.compute.kernel import CellResult
from iterate.adapters.data.tabular import load_csv
from iterate.core import codegen
from iterate.core.prompt_runtime import AnswerCache
from iterate.core.prompting import baseline_prompt
from iterate.core.spend import SpendLedger
from iterate.schemas.llm import ChatResponse, ToolCall, Usage

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

    import pytest

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.schemas.llm import Message, ToolSpec

TASK = "Say whether the comment is toxic."
LABELS = ["not toxic", "toxic"]
MODEL = "fake-12b"


def comments(tmp_path: Path) -> TabularDataset:
    """40 comments: 32 to train on and 8 held out, split the same way every time."""
    lines = ["text,label"] + [
        f"comment number {i},{'toxic' if i % 4 == 0 else 'not toxic'}" for i in range(40)
    ]
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "comments.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    return load_csv(path, target="label")


def truth_of(dataset: TabularDataset) -> dict[str, str]:
    """Every record's right answer, train and holdout, by its text."""
    pairs = [
        *zip(dataset.train_features["text"], dataset.train_target, strict=True),
        *zip(dataset.test_features["text"], dataset.test_target, strict=True),
    ]
    return {str(text): str(label) for text, label in pairs}


def meta_json(dataset: TabularDataset, cache_path: Path) -> bytes:
    """What the in-kernel `ask` reads, with one worker so every pass asks in order."""
    return json.dumps(
        {
            "target": dataset.target,
            "task": TASK,
            "features": list(dataset.features),
            "labels": LABELS,
            "metric": "accuracy",
            "family": "prompt",
            "task_kind": "classification",
            "numeric_range": None,
            "median": None,
            "target_backend": "ollama",
            "target_model": MODEL,
            "target_base_url": None,
            "cache_path": str(cache_path),
            "max_workers": 1,
            "baseline_prompt": baseline_prompt(TASK, LABELS).as_dict(),
        }
    ).encode()


class TargetUnderTest:
    """The model under test. A record named in ``unusable`` gets that many unusable
    replies, 30 tokens out each, before its right answer; a record named in ``silent``
    gets no reply on any try, as Ollama's 500 left a few of gemma4's records at
    temperature 0; every other reply is the right answer. ``fail`` is raised on every
    call instead."""

    def __init__(
        self,
        truth: dict[str, str],
        *,
        unusable: dict[str, int] | None = None,
        fail: Exception | None = None,
        tokens: tuple[int, int] = (100, 1),
        silent: Collection[str] = (),
    ) -> None:
        self._truth = truth
        self._unusable = dict(unusable or {})
        self._fail = fail
        self._tokens = tokens
        self._silent = frozenset(silent)
        self.calls = 0

    @property
    def model(self) -> str:
        return MODEL

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.calls += 1
        if self._fail is not None:
            raise self._fail
        text = str(messages[-1].content)
        if text in self._silent:
            raise RuntimeError("500: expected '{' in tool call")
        prompt_tokens, completion_tokens = self._tokens
        answer = self._truth.get(text, "toxic")
        if self._unusable.get(text, 0) > 0:
            self._unusable[text] -= 1
            answer, completion_tokens = "maybe", 30
        return ChatResponse(
            model=MODEL,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": answer})],
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        )


def open_ledger(cache_path: Path, *, cap: float | None, call_usd: float = 1.0) -> SpendLedger:
    """The host's ledger for a new run: $1 a token out, tokens in free."""
    return SpendLedger.open(
        AnswerCache(cache_path),
        uuid.uuid4().hex,
        provider="ollama",
        model=MODEL,
        usd_per_1m_in=0.0,
        usd_per_1m_out=1_000_000.0,
        prices_read_on="2026-10-01",
        budget_usd=cap,
        cap_usd=cap,
        reserve_usd=0.0,
        call_usd=call_usd,
    )


class InProcessKernel:
    """Cells run in this process, in a folder of their own."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir()
        self.dir = folder
        self.ns: dict[str, Any] = {}

    def start(self, inputs: dict[str, bytes]) -> None:
        for name, blob in inputs.items():
            (self.dir / name).write_bytes(blob)

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        if code.strip() == "%reset -f":
            self.ns = {}
            return CellResult("", "")
        out, before = io.StringIO(), os.getcwd()
        os.chdir(self.dir)
        try:
            with contextlib.redirect_stdout(out):
                exec(code, self.ns)
            return CellResult(out.getvalue(), "")
        except Exception as exc:
            said = f"{type(exc).__name__}: {exc}"
            return CellResult(out.getvalue(), said, error=said)
        finally:
            os.chdir(before)

    def read_output(self, name: str) -> bytes | None:
        path = self.dir / name
        return path.read_bytes() if path.exists() else None

    def install(self, packages: list[str]) -> str:
        return ""

    def loaded_modules(self) -> None:
        return None

    def restart(self) -> None:
        self.ns = {}

    def blocked(self, error: str | None) -> None:
        return None

    def namespace_summary(self) -> str:
        return ""

    def keepalive(self) -> None:
        pass

    def close(self) -> None:
        pass


def keep_import_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The preamble adds its import watch to this process's `sys.meta_path`; put back
    the list as it was when the test ends, so no later test finds a watch there."""
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))


def prompt_folder(folder: Path, dataset: TabularDataset, cache_path: Path) -> Path:
    """A kernel's working folder for a prompt session: the data and meta.json."""
    folder.mkdir()
    for name, blob in codegen.build_inputs(dataset).items():
        (folder / name).write_bytes(blob)
    (folder / codegen.META_JSON).write_bytes(meta_json(dataset, cache_path))
    return folder
