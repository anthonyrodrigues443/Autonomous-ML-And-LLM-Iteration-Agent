"""`PromptTarget` at another (model, setting) pair, for the switch: its answers filed under
that pair's key, a host pass that keeps prompt.json with its tokens, the holdout rendered
as a session reads holdout.csv, and training rows in the session's order whose cached
answers cost no call."""

from __future__ import annotations

import json
import os
import sys
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from iterate.adapters.data.tabular import load_csv
from iterate.core import codegen
from iterate.core.call_settings import CallSettings
from iterate.core.prompt_runtime import NO_REPLY, AnswerCache, _answer_cap
from iterate.core.prompting import Prompt
from iterate.schemas.experiment import Candidate
from iterate.schemas.llm import ChatResponse, ToolCall, Usage
from iterate.targets.prompt import PromptTarget, answer_keys

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.schemas.llm import Message

pytestmark = pytest.mark.unit

MEDIUM = CallSettings(max_tokens=1024, temperature=None, effort="medium", thinking="adaptive")
PROMPT = Prompt(system="Say whether the comment is toxic.", user_template="{text} costs {price}")


@pytest.fixture
def dataset(tmp_path: Path) -> TabularDataset:
    lines = ["text,price,label"]
    for i in range(80):
        lines.append(f"comment number {i},{i}.50,{'toxic' if i % 4 == 0 else 'not toxic'}")
    path = tmp_path / "eval.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    return load_csv(path, target="label")


class Client:
    """Answers every record, counting each call by the model it was built for."""

    calls: ClassVar[dict[str, int]] = {}

    def __init__(self, model: str) -> None:
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        Client.calls[self._model] = Client.calls.get(self._model, 0) + 1
        text = str(messages[-1].content)
        answer = "toxic" if "number 4" in text else "not toxic"
        return ChatResponse(
            model=self._model,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": answer})],
            usage=Usage(prompt_tokens=40, completion_tokens=3),
        )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> type[Client]:
    Client.calls = {}
    monkeypatch.setattr(
        "iterate.llm.factory.build_client", lambda backend, *a, model, **k: Client(model)
    )
    return Client


def _target(dataset: TabularDataset, tmp_path: Path, run: str = "run-token") -> PromptTarget:
    return PromptTarget(
        dataset,
        metric="accuracy",
        task="Say whether the comment is toxic.",
        target_backend="ollama",
        target_model="fake-12b",
        cache_path=tmp_path / "answers.db",
        run=run,
        starting_prompt=PROMPT,
    )


def _kept_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """An opening cell run here installs the session's missing-import watch and sets the
    thread counts, which must not outlive the test."""
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.setenv(name, os.environ.get(name, "1"))


def _at_other(target: PromptTarget, opening: str | None = None) -> PromptTarget:
    return target.at(
        backend="ollama",
        model="other-7b",
        base_url=None,
        api_key=None,
        settings=MEDIUM,
        opening=opening,
    )


def test_a_target_at_another_pair_files_its_answers_under_that_pairs_key(
    dataset: TabularDataset, tmp_path: Path, client: type[Client]
) -> None:
    target = _target(dataset, tmp_path)
    twin = _at_other(target)
    twin.switch_pass(PROMPT)
    rows = codegen.kernel_holdout_frame(dataset).to_dict(orient="records")
    rendered = [PROMPT.rendered_for(row, list(dataset.features)) for row in rows]
    cap = _answer_cap(target.labels, None)
    theirs = answer_keys(
        PROMPT,
        rendered,
        backend="ollama",
        model="other-7b",
        base_url=None,
        settings=MEDIUM,
        default_cap=cap,
    )
    mine = answer_keys(PROMPT, rendered, backend="ollama", model="fake-12b", base_url=None)
    cache = AnswerCache(tmp_path / "answers.db")
    assert all(cache.get(key) is not None for key in theirs)
    assert all(cache.get(key) is None for key in mine)
    assert client.calls == {"other-7b": dataset.n_test}
    assert twin._run == target._run == "run-token"
    meta = json.loads(twin.meta_json())
    assert (meta["target_model"], meta["target_settings"]) == ("other-7b", MEDIUM.as_dict())
    assert json.loads(target.meta_json())["target_model"] == "fake-12b"
    assert twin.model_under_test == "other-7b"


def test_a_switch_pass_keeps_prompt_json_with_its_tokens_and_the_baseline_stays_as_it_was(
    dataset: TabularDataset, tmp_path: Path, client: type[Client]
) -> None:
    target = _target(dataset, tmp_path)
    switched = _at_other(target).switch_pass(PROMPT, experiment_id="switch-02")
    record = json.loads(switched.artifacts[codegen.PROMPT_JSON])
    assert Prompt.from_dict(record) == PROMPT
    assert record["records_measured"] == dataset.n_test
    assert (record["tokens_in_per_record"], record["tokens_out_per_record"]) == (40.0, 3.0)
    assert record["no_reply_rows"] == []
    answers = json.loads(switched.artifacts[codegen.ANSWERS_JSON])
    assert record["answers_sha256"] == _sha(answers)
    assert switched.metrics is not None
    baseline = target.baseline()
    assert set(baseline.artifacts) == {codegen.ANSWERS_JSON}


def _sha(answers: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(answers).encode()).hexdigest()


def test_a_switch_pass_renders_the_holdout_as_a_session_reads_it_so_a_submit_there_is_free(
    dataset: TabularDataset, tmp_path: Path, client: type[Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A price column the host holds as text ("4.50") reads back from holdout.csv as a
    number (4.5): the switch's pass renders what the session reads, so the notebook's one
    submit at the pair answers every record from the cache."""
    texts = dataset.test_features.assign(price=dataset.test_features["price"].map("{:.2f}".format))
    dataset = replace(dataset, test_features=texts.astype({"price": object}))
    host = PROMPT.rendered_for(dataset.test_features.iloc[0].to_dict(), ["text", "price"])
    kernel = PROMPT.rendered_for(
        codegen.kernel_holdout_frame(dataset).iloc[0].to_dict(), ["text", "price"]
    )
    assert host != kernel
    twin = _at_other(_target(dataset, tmp_path))
    twin.switch_pass(PROMPT)
    before = dict(client.calls)

    job = twin.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in job.inputs.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    _kept_apart(monkeypatch)
    namespace: dict[str, Any] = {}
    exec(twin.session_preamble(), namespace)
    for cell in codegen.switch_cells(PROMPT.as_dict()):
        exec(cell, namespace)
    assert client.calls == before
    assert len(namespace["answers"]) == dataset.n_test
    assert (folder / codegen.PROMPT_JSON).exists()


def test_the_training_chunks_are_the_sessions_rows_in_its_order(
    dataset: TabularDataset, tmp_path: Path, client: type[Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _target(dataset, tmp_path)
    chunks = target.training_chunks()
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in job.inputs.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    _kept_apart(monkeypatch)
    namespace: dict[str, Any] = {}
    exec(target.session_preamble(), namespace)
    assert chunks.base == namespace["_base_n"]
    assert chunks.check == namespace["_check_n"]
    assert chunks.rows[: chunks.base] == namespace["SAMPLE"].to_dict(orient="records")
    assert chunks.truth[: chunks.base] == namespace["SAMPLE_TRUTH"].tolist()
    assert len(chunks.rows) == dataset.n_train


def test_the_incumbents_cached_training_answers_cost_no_call(
    dataset: TabularDataset, tmp_path: Path, client: type[Client]
) -> None:
    target = _target(dataset, tmp_path)
    chunks = target.training_chunks()
    rows = chunks.rows[: chunks.base]
    first = target.chunk_answers(PROMPT, rows)
    calls = dict(client.calls)
    again = target.chunk_answers(PROMPT, rows, call_usd=0.001)
    assert again == first
    assert client.calls == calls
    assert target.uncached_for(PROMPT, rows) == 0
    assert _at_other(target).uncached_for(PROMPT, rows) == len(rows)
    assert target.uncached_for(PROMPT) == dataset.n_test


def test_a_training_record_the_provider_never_answered_is_no_reply(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down(Client):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            if "number 1 " in str(messages[-1].content):
                raise RuntimeError("APIConnectionError: Connection error.")
            return super().chat(messages, **kwargs)

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, model, **k: Down(model))
    target = _target(dataset, tmp_path)
    rows = [{"text": "comment number 1", "price": 1.5}, {"text": "comment number 2", "price": 2.5}]
    assert target.chunk_answers(PROMPT, rows) == [NO_REPLY, "not toxic"]


def test_the_opening_line_names_the_pair_in_place_of_the_settings_search(
    dataset: TabularDataset, tmp_path: Path
) -> None:
    target = _target(dataset, tmp_path)
    line = "model: ollama other-7b; settings: thinks first at effort medium (the loop ...)"
    assert target.session_preamble() == codegen.prompt_session_preamble()
    assert _at_other(target).session_preamble() == codegen.prompt_session_preamble()
    assert _at_other(target, line).session_preamble() == codegen.prompt_session_preamble(line)
    compile(codegen.prompt_session_preamble(line), "<preamble>", "exec")


def test_a_switch_pass_the_tuning_budget_refuses_loses_the_switch_and_stops_nothing(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.spend import SpendLedger

    monkeypatch.setattr(
        "iterate.llm.factory.build_target_client", lambda *a, model, **k: Client(model)
    )
    path, run = tmp_path / "answers.db", uuid.uuid4().hex
    ledger = SpendLedger.open(
        AnswerCache(path),
        run,
        provider="openai",
        model="gpt-4.1-mini",
        usd_per_1m_in=0.4,
        usd_per_1m_out=1.6,
        prices_read_on="2026-12-10",
        budget_usd=0.000001,
        cap_usd=0.000001,
        reserve_usd=0.0,
        call_usd=0.001,
    )
    twin = _target(dataset, tmp_path, run).at(
        backend="openai", model="gpt-4.1-mini", base_url=None, api_key="k", settings=None
    )
    refused = twin.switch_pass(PROMPT, call_usd=0.001)
    assert refused.error is not None
    assert "cannot pay for this pass" in refused.error
    assert ledger.stopped() is None
    baseline = twin.baseline()
    assert baseline.error is not None
    assert ledger.stopped() is not None
    ledger.close()
