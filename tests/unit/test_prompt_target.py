"""`PromptTarget`: the label set, the safety net, and what a dead endpoint means."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from sklearn.metrics import f1_score

from iterate.adapters.data.tabular import load_csv, load_split
from iterate.core import codegen
from iterate.core import setup as run_setup
from iterate.core.scoring import full_name
from iterate.schemas.experiment import Candidate
from iterate.schemas.llm import ChatResponse, ToolCall, Usage
from iterate.targets.base import BenchmarkTarget
from iterate.targets.prompt import PromptTarget, label_set, majority_answer
from tests.unit.prompt_fixtures import keep_import_hooks

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.schemas.llm import Message, ToolSpec

pytestmark = pytest.mark.unit

_ROWS = 40


@pytest.fixture
def dataset(tmp_path: Path) -> TabularDataset:
    lines = ["text,label"]
    for i in range(_ROWS):
        lines.append(f"comment number {i},{'toxic' if i % 4 == 0 else 'not toxic'}")
    path = tmp_path / "eval.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    return load_csv(path, target="label")


class ScriptedClient:
    def __init__(self, answer: str | Exception) -> None:
        self._answer = answer
        self.calls = 0

    @property
    def model(self) -> str:
        return "fake-12b"

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.calls += 1
        if isinstance(self._answer, Exception):
            raise self._answer
        return ChatResponse(
            model="fake-12b",
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": self._answer})],
            usage=Usage(prompt_tokens=5, completion_tokens=1),
        )


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Any:
    def install(answer: str | Exception) -> ScriptedClient:
        client = ScriptedClient(answer)
        monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: client)
        return client

    return install


def _target(dataset: TabularDataset, **kwargs: Any) -> PromptTarget:
    defaults: dict[str, Any] = {
        "metric": "accuracy",
        "task": "Say whether the comment is toxic.",
        "target_backend": "ollama",
        "target_model": "fake-12b",
        "run": None,
    }
    return PromptTarget(dataset, **{**defaults, **kwargs})


def test_it_satisfies_the_benchmark_target_contract(dataset: TabularDataset) -> None:
    assert isinstance(_target(dataset), BenchmarkTarget)


def test_labels_come_from_the_training_column_only(dataset: TabularDataset) -> None:
    """Reading the holdout column would put labels the agent has no way to know
    about into every call."""
    assert label_set(dataset) == ["not toxic", "toxic"]


def test_a_high_cardinality_target_is_treated_as_free_text(tmp_path: Path) -> None:
    lines = ["text,answer"] + [f"row {i},answer number {i}" for i in range(120)]
    path = tmp_path / "free.csv"
    path.write_text("\n".join(lines), encoding="utf-8")

    assert label_set(load_csv(path, target="answer", stratify=False)) is None


@pytest.mark.parametrize("metric", ["accuracy", "f1"])
def test_no_score_is_named_after_a_free_text_answer(
    tmp_path: Path, scripted: Any, metric: str
) -> None:
    """Two holdout rows look like two labels, and each label is one row's sealed answer."""
    for name, rows in (("train", 40), ("sealed", 2)):
        lines = ["text,answer", *(f"question {i},{name} answer {i}" for i in range(rows))]
        (tmp_path / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    data = load_split(tmp_path / "train.csv", tmp_path / "sealed.csv", target="answer")
    scripted("no idea")

    result = _target(data, metric=metric).baseline()

    assert result.metrics is not None
    assert sorted(result.metrics.values) == ["accuracy", "f1", "precision", "recall"]


def test_the_baseline_prompt_is_built_from_the_task(dataset: TabularDataset) -> None:
    target = _target(dataset)

    assert "Say whether the comment is toxic." in target.baseline_prompt.system


def test_a_supplied_production_prompt_becomes_the_baseline(dataset: TabularDataset) -> None:
    """The user's current prompt is measured, not assumed — it runs like any other
    candidate so the improvement is against what they actually have today."""
    from iterate.core.prompting import Prompt

    mine = Prompt(system="you are a moderator", user_template="{text}")

    assert _target(dataset, starting_prompt=mine).baseline_prompt == mine


def test_the_baseline_scores_against_the_sealed_holdout(
    dataset: TabularDataset, scripted: Any
) -> None:
    scripted("not toxic")
    result = _target(dataset).baseline()

    assert result.succeeded
    assert result.metrics is not None
    assert result.metrics.n_samples == dataset.n_test
    assert result.metrics.primary == "accuracy"


def test_a_dead_endpoint_is_an_error_not_a_score_of_zero(
    dataset: TabularDataset, scripted: Any
) -> None:
    """Reporting 0.0 would bank a number and teach the next iteration a lie."""
    scripted(RuntimeError("connection refused"))

    result = _target(dataset).baseline()

    assert not result.succeeded
    assert result.metrics is None
    assert str(result.error) == (
        f"not scored: the provider did not answer {dataset.n_test} of {dataset.n_test} "
        "records, each asked twice (RuntimeError: connection refused); more than one in "
        "five is too many to score"
    )
    assert "not answered by the provider" in str(result.logs)


def test_one_record_the_provider_never_answered_is_left_out_of_the_score(
    dataset: TabularDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scored as wrong, a rate limit on a hard record would read as a worse prompt. Left
    out, and kept in order so a comparison leaves it out of the other side too."""
    asked: dict[str, int] = {}
    truth = dict(zip(dataset.test_features["text"], dataset.test_target, strict=True))

    class OneMissed(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            text = str(messages[-1].content)
            asked[text] = asked.get(text, 0) + 1
            if len(asked) == 1 or asked.get(text, 0) > 1:
                raise RuntimeError("RateLimitError: 429")
            return ChatResponse(
                model="fake-12b",
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": truth[text]})],
            )

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: OneMissed("toxic"))

    result = _target(dataset).baseline()

    assert result.error is None
    assert result.metrics is not None
    assert result.metrics.n_samples == dataset.n_test - 1
    assert result.metrics.primary_value == 1.0
    answers = json.loads(result.artifacts["answers.json"])
    assert answers.count("__no_reply__") == 1
    assert "1 not answered by the provider" in str(result.logs)


def test_a_typed_prompt_candidate_runs(dataset: TabularDataset, scripted: Any) -> None:
    scripted("toxic")
    candidate = Candidate(
        description="blunter instruction",
        changes={"prompt": {"system": "toxic or not toxic?", "user_template": "{text}"}},
        rationale="test",
    )

    assert _target(dataset).run(candidate).succeeded


def test_the_majority_answer_is_the_safety_net(dataset: TabularDataset) -> None:
    """The floor must not be an LLM pass: it would be slowest in exactly the
    situation that triggers it."""
    assert majority_answer(dataset) == "not toxic"


def test_the_floor_cell_calls_no_model() -> None:
    cell = codegen.prompt_fallback_baseline()

    assert cell.count("ask(") == cell.count("cached_only=True") == 1
    assert "value_counts" in cell
    assert codegen.PROMPT_JSON in cell


def test_the_holdout_answers_never_reach_the_session(dataset: TabularDataset) -> None:
    """The prompt-path version of fitting on the test set is not prevented, it is
    invisible: the answers are simply not in the working directory."""
    target = _target(dataset)
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))

    holdout = job.inputs[codegen.HOLDOUT_CSV].decode()

    assert dataset.target not in holdout.splitlines()[0]


def test_the_api_key_is_not_written_beside_the_data(dataset: TabularDataset) -> None:
    target = _target(dataset)
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))

    meta = json.loads(job.inputs[codegen.META_JSON])

    assert "api_key" not in json.dumps(meta).casefold()
    assert meta["target_model"] == "fake-12b"
    assert meta["labels"] == ["not toxic", "toxic"]


def test_the_submitted_prompt_is_captured_as_an_artifact(dataset: TabularDataset) -> None:
    from iterate.adapters.compute.runner import RunResult

    target = _target(dataset)
    preds = "\n".join(["not toxic"] * dataset.n_test).encode()
    run_result = RunResult(
        stdout="",
        stderr="",
        exit_code=0,
        outputs={
            codegen.PREDICTIONS_CSV: preds,
            codegen.PROMPT_JSON: b'{"system": "be terse", "user_template": "{text}"}',
        },
    )

    result = target.score_code_job(run_result, "iter-01")

    assert result.succeeded
    assert "be terse" in result.artifacts[codegen.PROMPT_JSON]


def test_a_one_shot_job_that_marks_rows_submit_did_not_report_is_not_scored(
    dataset: TabularDataset,
) -> None:
    from iterate.adapters.compute.runner import RunResult

    preds = "\n".join(["__no_reply__"] + ["not toxic"] * (dataset.n_test - 1)).encode()
    run_result = RunResult(
        stdout="",
        stderr="",
        exit_code=0,
        outputs={
            codegen.PREDICTIONS_CSV: preds,
            codegen.PROMPT_JSON: b'{"system": "s", "user_template": "{text}", "no_reply_rows": []}',
        },
    )

    result = _target(dataset).score_code_job(run_result, "iter-01")

    assert result.metrics is None
    assert "submit() did not report" in str(result.error)
    assert codegen.ANSWERS_JSON not in result.artifacts
    assert codegen.PROMPT_JSON in result.artifacts


@pytest.mark.parametrize("average", [None, "macro", "weighted"])
def test_a_one_shot_job_is_scored_under_the_names_the_baseline_has(
    dataset: TabularDataset, scripted: Any, average: str | None
) -> None:
    """The same answers get the same scores under the same names, so the run's table has one
    column for each."""
    from iterate.adapters.compute.runner import RunResult

    scripted("toxic")
    metric = full_name("f1", dataset.test_target, average)
    target = _target(dataset, metric=metric, average=average)
    preds = "\n".join(["toxic"] * dataset.n_test).encode()
    outputs = {codegen.PREDICTIONS_CSV: preds}

    base = target.baseline().metrics
    coded = target.score_code_job(RunResult("", "", 0, outputs=outputs), "iter-01").metrics

    assert base is not None
    assert coded is not None
    assert len(base.values) == 4
    assert (coded.primary, coded.values) == (metric, base.values)


def test_the_session_preamble_exposes_the_three_helpers(dataset: TabularDataset) -> None:
    preamble = _target(dataset).session_preamble()

    for helper in ("def ask(", "def evaluate(", "def submit("):
        assert helper in preamble


def test_the_preamble_is_valid_python() -> None:
    """It is a large generated code string; a syntax error would only surface in a
    live run, several minutes into a session."""
    compile(codegen.prompt_session_preamble(), "<preamble>", "exec")
    compile(codegen.prompt_fallback_baseline(), "<floor>", "exec")


def test_the_session_runs_end_to_end_in_a_real_directory(
    dataset: TabularDataset, scripted: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Executes the preamble the way a kernel would, then submits.

    The preamble, `ask`, `evaluate` and `submit` are only ever exercised together
    inside a live session, so this is the one test that proves the contract holds:
    predictions and prompt.json land together, with one answer per holdout row.
    """
    scripted("not toxic")
    target = _target(dataset)
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    for name, blob in job.inputs.items():
        (tmp_path / name).write_bytes(blob)
    monkeypatch.chdir(tmp_path)

    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)

    assert namespace["BASELINE_PROMPT"].system == target.baseline_prompt.system
    assert namespace["TASK"] == "Say whether the comment is toxic."

    train_rows = namespace["X_train"].head(3)
    answers = namespace["ask"](namespace["BASELINE_PROMPT"], train_rows)
    assert answers == ["not toxic"] * 3

    scored = namespace["evaluate"](answers, namespace["y_train"].head(3))
    assert 0.0 <= scored <= 1.0

    namespace["submit"](namespace["BASELINE_PROMPT"])

    predictions = (tmp_path / codegen.PREDICTIONS_CSV).read_text().strip().splitlines()
    submitted = json.loads((tmp_path / codegen.PROMPT_JSON).read_text())
    assert len(predictions) == dataset.n_test
    assert submitted["system"] == target.baseline_prompt.system


def test_the_floor_cell_runs_and_submits(
    dataset: TabularDataset, scripted: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The safety net has to work in the situation that triggers it, so it is
    executed rather than merely inspected."""
    scripted(RuntimeError("the endpoint is down"))
    target = _target(dataset)
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    for name, blob in job.inputs.items():
        (tmp_path / name).write_bytes(blob)
    monkeypatch.chdir(tmp_path)

    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)
    exec(codegen.prompt_fallback_baseline(), namespace)

    predictions = (tmp_path / codegen.PREDICTIONS_CSV).read_text().strip().splitlines()
    assert predictions == ["not toxic"] * dataset.n_test
    assert (tmp_path / codegen.PROMPT_JSON).exists()


def test_a_session_that_submits_nothing_banks_the_baseline_answers_at_no_call(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The floor answered the most common training label for every row, which scores
    exactly 0.0 under f1 when the positive class is not the majority: the contended
    irony run banked 'ironic' for all 100 rows, where f1's positive class is 'not
    ironic', against a baseline of 0.7652. `baseline()` left the baseline prompt's
    answers in the answer cache, so the floor submits them again."""
    from iterate.core.coder import CodingAgent

    truth = dict(zip(dataset.test_features["text"], dataset.test_target.astype(str), strict=True))

    class Truthful(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            self.calls += 1
            answer = truth.get(str(messages[-1].content), "not toxic")
            return ChatResponse(
                model="fake-12b",
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": answer})],
                usage=Usage(prompt_tokens=5, completion_tokens=1),
            )

    class Coder:
        model = "coder"

        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            return ChatResponse(
                model="coder", tool_calls=[ToolCall(id="f", name="finish", arguments={})]
            )

    under_test = Truthful("toxic")
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: under_test)
    keep_import_hooks(monkeypatch)
    target = _target(dataset, metric="f1", cache_path=tmp_path / "answers.db")
    baseline = target.baseline()
    asked = under_test.calls
    agent = CodingAgent(
        Coder(),  # type: ignore[arg-type]
        _InProcessKernel(tmp_path / "kernel"),  # type: ignore[arg-type]
        metric="f1",
        preamble=target.session_preamble(),
        extra_inputs={codegen.META_JSON: target.meta_json()},
        floor_cell=codegen.prompt_fallback_baseline(),
        family="prompt",
        install=False,
        max_cells=1,
    )

    out = agent.run(dataset=dataset, brief="b", experiment_id="it-1")

    assert baseline.metrics is not None
    assert baseline.metrics.primary_value == pytest.approx(1.0)
    assert out.result.metrics is not None
    assert out.result.metrics.primary_value == baseline.metrics.primary_value
    assert under_test.calls == asked
    floor = [cell for cell in out.cells if cell.source == "fallback"]
    assert len(floor) == 1
    assert floor[0].stdout.strip() == (
        f"fallback banked what the baseline prompt answered for {dataset.n_test} holdout "
        "rows, from the answer cache, at no model call"
    )


def test_a_floor_short_of_one_baseline_answer_banks_the_majority_and_says_why(
    dataset: TabularDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A record the provider never answered at baseline is not in the cache, and the
    baseline's answers with one row made up would score neither the baseline's number
    nor the majority's."""
    missed = str(dataset.test_features["text"].iloc[0])

    class OneNeverAnswered(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            if str(messages[-1].content) == missed:
                raise RuntimeError("APIConnectionError: Connection error.")
            return super().chat(messages, **kwargs)

    monkeypatch.setattr(
        "iterate.llm.factory.build_client", lambda *a, **k: OneNeverAnswered("toxic")
    )
    keep_import_hooks(monkeypatch)
    target = _target(dataset, cache_path=tmp_path / "answers.db")
    assert target.baseline().metrics is not None
    folder = tmp_path / "kernel"
    folder.mkdir()
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    for name, blob in job.inputs.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)

    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)
    capsys.readouterr()
    exec(codegen.prompt_fallback_baseline(), namespace)

    predictions = (folder / codegen.PREDICTIONS_CSV).read_text().strip().splitlines()
    assert predictions == ["not toxic"] * dataset.n_test
    assert capsys.readouterr().out.strip() == (
        f"fallback banked the majority answer 'not toxic' for {dataset.n_test} rows, since 1 "
        f"of the {dataset.n_test} answers the baseline prompt gave are not in the answer cache"
    )


def test_the_prompt_family_gets_its_own_instructions() -> None:
    """The tabular system message is dense with advice about dtype splits and
    encoders. On a floor model that advice is not merely irrelevant to prompt work,
    it gets followed."""
    from iterate.core.coder import _build_messages

    common = {
        "data_summary": "40 rows",
        "metric": "accuracy",
        "direction": "maximize",
        "brief": "next: sharpen the instruction",
        "preamble_output": "loaded",
    }
    prompt_system = _build_messages(**common, family="prompt")[0].content or ""
    tabular_system = _build_messages(**common)[0].content or ""

    assert "prompt engineer" in prompt_system
    assert "submit(prompt)" in prompt_system
    assert "num_cols" not in prompt_system
    assert "num_cols" in tabular_system


def test_the_prompt_instructions_survive_placeholder_rendering() -> None:
    """The system message documents {input} to the agent, which has to survive the
    .format() pass that fills in the metric."""
    from iterate.core.coder import _build_messages

    system = (
        _build_messages(
            data_summary="x",
            metric="f1",
            direction="maximize",
            brief="b",
            preamble_output="o",
            family="prompt",
        )[0].content
        or ""
    )

    assert "{input}" in system
    assert "{{input}}" not in system
    assert "'f1'" in system


def test_a_single_unusable_answer_does_not_break_scoring(
    dataset: TabularDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live-run bug, as a regression test.

    Two unparseable answers out of 300 made y_pred carry a third value, sklearn read
    the union of true and predicted as multiclass, average='binary' raised, and the
    whole run aborted at the baseline. One bad answer must cost one row, not the run.
    """
    calls = {"n": 0}

    class Flaky(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            calls["n"] += 1
            if calls["n"] == 1:  # the first row answers with unusable prose
                return ChatResponse(model="fake-12b", content="hmm, could be either")
            return ChatResponse(
                model="fake-12b",
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "not toxic"})],
            )

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: Flaky("not toxic"))

    result = _target(dataset, metric="f1").baseline()

    assert result.succeeded, result.error
    assert result.metrics is not None
    assert 0.0 <= result.metrics.primary_value <= 1.0


def test_an_unusable_answer_can_never_improve_the_score() -> None:
    """Measured before choosing the fix: mapping the sentinel to the POSITIVE class
    scored 0.857 where the honest answer is 0.800, so garbage would have paid."""
    from iterate.core.scoring import score

    truth = ["not toxic", "toxic", "not toxic", "toxic", "toxic", "not toxic"]
    perfect = list(truth)
    with_junk = ["not toxic", "toxic", "__unparseable__", "__unparseable__", "toxic", "not toxic"]

    clean = score("classification", truth, perfect, include=("f1",), open_vocabulary=True)["f1"]
    junked = score("classification", truth, with_junk, include=("f1",), open_vocabulary=True)["f1"]

    assert clean == pytest.approx(1.0)
    assert junked == pytest.approx(0.8)
    assert junked < clean


def test_open_vocabulary_leaves_clean_predictions_identical() -> None:
    """The flag must be a no-op when every prediction is in the label set, or it
    would silently re-rule every tabular score."""
    from iterate.core.scoring import score

    truth = ["a", "b", "a", "b", "b"]
    preds = ["a", "b", "b", "b", "a"]

    assert score("classification", truth, preds, include=("f1",)) == pytest.approx(
        score("classification", truth, preds, include=("f1",), open_vocabulary=True)
    )


def test_a_sentinel_does_not_pollute_a_macro_average() -> None:
    """Without naming the labels the sentinel becomes a class with an f1 of zero and
    drags macro down, penalising the run twice for one bad answer."""
    from sklearn.metrics import f1_score

    from iterate.core.scoring import score

    truth = ["a", "b", "c", "a", "b", "c"]
    preds = ["a", "b", "c", "a", "b", "__unparseable__"]

    naive = f1_score(truth, preds, average="macro")
    fixed = score(
        "classification", truth, preds, average="macro", include=("f1",), open_vocabulary=True
    )["f1"]

    # Only class "c" is hurt, and only by the one row it lost: a=1.0, b=1.0,
    # c=0.667 (one false negative), macro 0.889. The naive number is 0.667 because
    # the sentinel is averaged in as a fourth class scoring zero.
    assert naive == pytest.approx(0.6667, abs=1e-4)
    assert fixed == pytest.approx(0.8889, abs=1e-4)


def test_the_supervisor_walks_a_prompt_ladder_not_a_tabular_one() -> None:
    """The first live run's actual failure: the tabular supervisor read a column of
    comment text as a high-cardinality categorical and briefed "one-hot encode
    categorical 'comment', fit HistGradientBoostingClassifier". The coder obeyed and
    never submitted a prompt."""
    from iterate.core.supervisor import _build_messages

    common = {
        "data_summary": "1200 rows, one input column 'comment'",
        "metric": "f1",
        "direction": "maximize",
        "score": 0.8611,
        "history": [],
    }
    prompt_side = _build_messages(**common, family="prompt")[0].content or ""
    tabular_side = _build_messages(**common)[0].content or ""

    assert "THERE IS NO MODEL TO TRAIN" in prompt_side
    for tabular_move in ("HistGradientBoosting", "one-hot", "median-impute", "class_weight"):
        assert tabular_move not in prompt_side, f"{tabular_move} leaked into the prompt ladder"
    assert "HistGradientBoosting" in tabular_side


def test_the_prompt_ladder_names_moves_that_exist() -> None:
    from iterate.core.supervisor import _build_messages

    system = (
        _build_messages(
            data_summary="x",
            metric="f1",
            direction="maximize",
            score=0.5,
            history=[],
            family="prompt",
        )[0].content
        or ""
    )

    for rung in ("READ THE MISTAKES", "DEFINE THE HARD CASE", "FEW-SHOT", "OUTPUT DISCIPLINE"):
        assert rung in system
    assert "RANK, DO NOT SWEEP" in system
    assert "100 to 150" not in system  # the sample is fixed now, not briefed
    assert "drawn from EXAMPLES" in system


def test_both_prompt_ladders_and_the_coder_rank_then_submit_the_best() -> None:
    """Day 8: every variant is ranked on the fixed SAMPLE, and few-shot comes only from
    the rows never measured."""
    from iterate.core.coder import _build_messages as coder_messages
    from iterate.core.supervisor import _build_messages

    common = {"data_summary": "x", "metric": "pearson", "direction": "maximize"}
    scoring = _build_messages(**common, score=0.5, history=[], family="prompt")
    coder = coder_messages(**common, brief="b", preamble_output="o", family="prompt")
    texts = [m.content or "" for m in (*scoring, *coder)]
    joined = "\n".join(texts)

    for name in ("rank(", "SAMPLE", "EXAMPLES", "submit(best())", "best()"):
        assert name in joined, name
    for old in ("100-200", "100 to 150", "SAME sample", "head(120)"):
        assert old not in joined, old


@pytest.mark.parametrize(
    ("metric", "side"),
    [("mae", "lower"), ("rmse", "lower"), ("pearson", "higher"), ("f1", "higher")],
)
def test_the_prompt_coder_is_told_best_keeps_the_better_side_of_its_metric(
    metric: str, side: str
) -> None:
    """best() keeps the lower score on an error metric; told it keeps the higher one, a
    model reading "v2 0.40, BASE 0.50; v2 wins" has reason to distrust the check."""
    from iterate.core.coder import _build_messages
    from iterate.core.scoring import direction

    system = (
        _build_messages(
            data_summary="x",
            metric=metric,
            direction=direction(metric),
            brief="b",
            preamble_output="o",
            family="prompt",
        )[0].content
        or ""
    )
    assert f"returns the one that scores {side} on all of them" in system


# The prompt coder's system message on an accuracy run on main c23f0fe.
_ACCURACY_CODER_ON_MAIN = "735990ae10da75752bbb4dc92858f2d967a0b73fbac9cb2c007f2ea02b71cecc"


def test_where_higher_is_better_the_prompt_coder_is_sent_what_main_sent() -> None:
    import hashlib

    from iterate.core.coder import _build_messages

    system = _build_messages(
        data_summary="x",
        metric="accuracy",
        direction="maximize",
        brief="b",
        preamble_output="o",
        family="prompt",
    )[0].content
    assert hashlib.sha256((system or "").encode()).hexdigest() == _ACCURACY_CODER_ON_MAIN


def test_the_preamble_shows_a_worked_example() -> None:
    """Describing the objects was not enough: the live session called .split() on a
    Prompt and passed one to re.sub. Since Day 8 the shape is rank each variant on
    SAMPLE, then submit(best()), which checks the top 2 on more rows."""
    preamble = codegen.prompt_session_preamble()

    assert "HOW TO WORK" in preamble
    for step in ("rank(BASE)", "ask(BASE, SAMPLE)", "rank(better)", "submit(best())"):
        assert step in preamble, step
    assert "Few-shot examples come from EXAMPLES" in preamble
    assert "BASE = BASELINE_PROMPT" in preamble  # the alias the example leans on
    assert "is an OBJECT, not a string" in preamble
    assert "head(120)" not in preamble


def test_the_coder_captures_the_submitted_prompt_from_the_kernel() -> None:
    """The live path reads its outputs in `CodingAgent.run`, not through
    `score_code_job`. Without reading prompt.json there, a run that improved f1
    three times shipped a prompts.yaml containing only the baseline — measured.
    """
    import inspect

    from iterate.core import coder

    source = inspect.getsource(coder.CodingAgent.run)

    assert "PROMPT_JSON" in source, "the live path never reads the submitted prompt"
    assert "artifacts" in source


def test_the_record_carries_a_prompt_the_coder_captured() -> None:
    """End to end from a captured artifact to the delivered file."""
    from iterate.core.prompting import Prompt
    from iterate.deliver import prompt_record
    from iterate.schemas.experiment import Experiment, ExperimentResult, Metrics

    winner = Experiment(
        candidate=Candidate(
            description="define the hard case", changes={"code": "..."}, rationale="r"
        ),
        target="prompt",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id="iter-01",
            metrics=Metrics(values={"f1": 0.8822}, primary="f1", direction="maximize"),
            artifacts={
                codegen.PROMPT_JSON: json.dumps(
                    {"system": "toxicity is personal attacks", "user_template": "{input}"}
                )
            },
        ),
    )

    document = prompt_record.build(
        task="decide whether this comment is toxic",
        metric="f1",
        direction="maximize",
        model_under_test="gemma4:12b",
        baseline_prompt=Prompt(system="decide", user_template="{input}"),
        baseline_score=0.8611,
        history=[winner],
    )

    assert "toxicity is personal attacks" in document
    assert "v1" in document


def test_the_prompt_fallback_never_reaches_for_a_tabular_lever() -> None:
    """A live prompt run was handed "untried lever: categorical-encoding" as its
    third experiment. The fallback exists to be novel BY CONSTRUCTION; novel
    nonsense is not the deal. It scored only because the coder ignored the name."""
    from iterate.core.supervisor import _prompt_fallback_move

    result = _prompt_fallback_move([])

    assert result is not None
    title, move = result
    for tabular in ("categorical-encoding", "imbalance", "model-swap", "hyperparameter"):
        assert tabular not in title, f"{tabular} leaked into a prompt fallback"
        assert tabular not in move


def test_the_prompt_fallback_skips_moves_already_briefed() -> None:
    from iterate.core.supervisor import _prompt_fallback_move
    from iterate.schemas.experiment import Experiment

    already = Experiment(
        candidate=Candidate(
            description="define-the-hard-case: quoted insults",
            changes={"code": "..."},
            rationale="r",
        ),
        target="prompt",
        hypothesis="next: define-the-hard-case: ...",
    )

    result = _prompt_fallback_move([already])

    assert result is not None
    assert "define-the-hard-case" not in result[0]


def test_the_prompt_fallbacks_few_shot_takes_its_examples_from_the_rows_never_measured() -> None:
    """A few-shot of measured rows lifts its own sample score: the brief says EXAMPLES,
    as the ladder and the coder's prompt do."""
    from iterate.core.supervisor import _prompt_fallback_move
    from iterate.schemas.experiment import Experiment

    already = Experiment(
        candidate=Candidate(
            description="define-the-hard-case: sarcasm", changes={"code": "..."}, rationale="r"
        ),
        target="prompt",
        hypothesis="h",
    )

    result = _prompt_fallback_move([already])

    assert result is not None
    assert result[0] == "untried move: few-shot"
    assert "drawn from EXAMPLES, the training rows never measured" in result[1]
    assert "TRAINING" not in result[1]


def test_the_rebrief_nudge_points_at_the_prompt_ladder() -> None:
    """The tabular wording sends the supervisor to "Levers NOT yet tried" and asks
    it to name a lever class, neither of which exists on this path."""
    from iterate.prompts import PROMPTS

    nudge = PROMPTS["supervisor"]["prompt_baseline_rebrief_nudge"]

    assert "READ THE MISTAKES" in nudge
    assert "lever" not in nudge.casefold()
    assert "few-shot" in nudge


# ─── Day 4: what the second example broke ──────────────────────────────────


def test_a_label_containing_another_label_still_resolves() -> None:
    """Measured on the real CLINC intents: "time" is a substring of "timer", so the
    clear reply "the intent is timer" matched two labels and was thrown away. Two
    answers were binary-only luck — no two-label set collides, so this could not
    surface until the second example."""
    from iterate.core.prompt_runtime import coerce

    labels = ["time", "timer", "transfer", "balance"]

    assert coerce("the intent is timer", labels) == "timer"
    assert coerce("this is a time question", labels) == "time"


def test_a_reply_naming_two_different_labels_is_still_ambiguous() -> None:
    """The longest-match rule must not turn genuine ambiguity into a confident
    answer — that would be worse than unparseable, because it is invisible."""
    from iterate.core.prompt_runtime import UNPARSEABLE, coerce

    labels = ["time", "timer", "transfer", "balance"]

    assert coerce("either transfer or timer", labels) == UNPARSEABLE
    assert coerce("balance or transfer, unclear", labels) == UNPARSEABLE


def test_a_label_inside_a_longer_word_does_not_match() -> None:
    from iterate.core.prompt_runtime import UNPARSEABLE, coerce

    assert coerce("timers", ["time", "timer"]) == UNPARSEABLE
    assert coerce("the timekeeper", ["time"]) == UNPARSEABLE


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["toxic", "clean"] * 30, "closed_set"),
        ([f"intent_{i % 20}" for i in range(200)], "closed_set"),
        ([i % 10 + 1 for i in range(60)], "closed_set"),
        ([i * 0.37 for i in range(60)], "numeric"),
        ([f"a unique summary {i}" for i in range(60)], "free_text"),
        ([f"intent_{i % 150}" for i in range(3000)], "closed_set"),
    ],
    ids=["binary", "20-intents", "rating-1-10", "continuous", "free-text", "150-intents"],
)
def test_the_answer_column_is_read_correctly(
    answers: list[Any], expected: str, tmp_path: Path
) -> None:
    """A count alone cannot separate 48 intents from 48 one-off sentences, so the
    share of rows carrying their own answer decides it too."""
    import pandas as pd

    from iterate.targets.prompt import target_kind

    path = tmp_path / "d.csv"
    pd.DataFrame({"t": [f"c{i}" for i in range(len(answers))], "y": answers}).to_csv(
        path, index=False
    )

    assert target_kind(load_csv(path, target="y", stratify=False)) == expected


def test_a_rating_column_leaves_the_task_to_the_metric() -> None:
    """A 1-to-10 rating is honestly ten ordered classes or a score, depending on how
    you measure it. Deciding from the dtype here would overrule the user — and for a
    rating, classification scores 9-vs-10 the same as 1-vs-10."""
    from iterate.core.scoring import task_for_metric

    assert task_for_metric("f1_macro") == "classification"
    assert task_for_metric("rmse") == "regression"


def test_labels_as_decides_whether_whole_numbers_are_a_closed_set_or_numeric(
    tmp_path: Path,
) -> None:
    import pandas as pd

    from iterate.targets.prompt import target_kind

    ids, speeds = tmp_path / "ids.csv", tmp_path / "speeds.csv"
    for path, answers in (
        (ids, [i % 25 for i in range(125)]),
        (speeds, [5 * (i % 15) for i in range(75)]),
    ):
        pd.DataFrame({"t": [f"c{i}" for i in range(len(answers))], "y": answers}).to_csv(
            path, index=False
        )
    assert target_kind(load_csv(ids, target="y")) == "numeric"
    classes = load_csv(ids, target="y", labels_as="classes")
    assert target_kind(classes) == "closed_set"
    assert label_set(classes) == sorted(str(i) for i in range(25))
    assert target_kind(load_csv(speeds, target="y")) == "closed_set"
    assert target_kind(load_csv(speeds, target="y", labels_as="numbers")) == "numeric"


def test_the_submission_must_come_from_the_model_under_test() -> None:
    """Nothing stopped a later cell overwriting predictions.csv with a hardcoded
    rule while prompt.json still sat there. That would score well and would not be
    prompt engineering at all. Verifiable, so it is a hard rejection rather than a
    Critic opinion — the same rule as "a leak vetoes, a mirage only flags".
    """
    import hashlib

    answers = ["toxic", "not toxic", "toxic"]
    honest = "\n".join(answers).encode()
    digest = hashlib.sha256("\n".join(answers).encode()).hexdigest()
    prompt_json = json.dumps(
        {"system": "s", "user_template": "{input}", "answers_sha256": digest}
    ).encode()

    assert codegen.submission_was_swapped(prompt_json, honest) is None
    swapped = "\n".join(["toxic"] * 3).encode()
    assert codegen.submission_was_swapped(prompt_json, swapped) is not None


def test_a_submission_with_no_fingerprint_is_not_accused() -> None:
    """Absence of evidence is not evidence. An older run, or a hand-written
    submission, must pass rather than be rejected on a missing field."""
    plain = json.dumps({"system": "s", "user_template": "{input}"}).encode()

    assert codegen.submission_was_swapped(plain, b"toxic\nnot toxic") is None
    assert codegen.submission_was_swapped(None, b"toxic") is None
    assert codegen.submission_was_swapped(b"not json at all", b"toxic") is None


def test_submit_records_what_the_model_answered() -> None:
    preamble = codegen.prompt_session_preamble()

    assert "answers_sha256" in preamble
    assert "sha256" in preamble


def test_the_critic_asks_prompt_questions_on_a_prompt_run() -> None:
    """It ran on all three experiments of a live run and returned clean verdicts —
    correctly, but while asking about scalers and target encoding, which cannot
    happen on this path."""
    from iterate.prompts import PROMPTS

    prompt_side = PROMPTS["critic"]["prompt_system"]
    tabular_side = PROMPTS["critic"]["system"]

    assert "lookup" in prompt_side
    assert "keyword match" in prompt_side
    for tabular_only in ("scaler", "target encoding", "fit_transform"):
        assert tabular_only not in prompt_side
    assert "scaler" in tabular_side


def test_the_researcher_searches_for_prompting_literature() -> None:
    from iterate.prompts import PROMPTS

    queries = PROMPTS["researcher"]["prompt_queries_system"]

    assert "TABULAR" not in queries
    assert "few-shot" in queries
    assert "fine-tuning" in queries  # named as a NON-lever, so it is not searched for


def test_a_large_closed_set_keeps_its_kind_but_loses_the_enum(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The bug my own check found: conflating "too many for an enum" with "not a
    closed set" refused full CLINC150 — 150 intents in 2400 rows — as free text.
    The ratio decides the kind; the cap only decides whether an enum is feasible,
    and dropping the enum has to be said out loud because it removes the guarantee
    that an answer is in the set.
    """
    import pandas as pd

    from iterate.targets.prompt import label_set, target_kind

    path = tmp_path / "many.csv"
    pd.DataFrame(
        {"t": [f"c{i}" for i in range(3000)], "y": [f"intent_{i % 150}" for i in range(3000)]}
    ).to_csv(path, index=False)
    dataset = load_csv(path, target="y", stratify=False)

    assert target_kind(dataset) == "closed_set"
    with caplog.at_level("WARNING"):
        assert label_set(dataset) is None
    assert "more than the 50-item answer tool" in caplog.text


def test_submit_keeps_the_tokens_the_model_under_test_spent_per_record(
    dataset: TabularDataset,
    scripted: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The serving price needs tokens per record. The runtime already counts them; the
    kernel's submit() writes them into prompt.json, and the printed ask line is the
    one the model has always seen."""
    scripted("not toxic")
    target = _target(dataset)
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    for name, blob in job.inputs.items():
        (tmp_path / name).write_bytes(blob)
    monkeypatch.chdir(tmp_path)

    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)
    namespace["submit"](namespace["BASELINE_PROMPT"])

    submitted = json.loads((tmp_path / codegen.PROMPT_JSON).read_text())
    assert submitted["records_measured"] == dataset.n_test
    assert submitted["tokens_in_per_record"] == 5.0
    assert submitted["tokens_out_per_record"] == 1.0
    assert f"ask: {dataset.n_test} calls, 0 cached" in capsys.readouterr().out


def test_a_backend_that_reports_no_usage_is_named_as_the_reason_for_the_estimate(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh answers with no usage are not answers from the cache, and a second pass the
    cache serves whole still is."""
    from iterate.core import serving

    class Unmetered(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            reply = super().chat(messages, **kwargs)
            return reply.model_copy(update={"usage": Usage()})

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: Unmetered("toxic"))
    target = _target(dataset, cache_path=tmp_path / "answers.db")
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    for name, blob in job.inputs.items():
        (tmp_path / name).write_bytes(blob)
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), namespace)

    def basis() -> str:
        namespace["submit"](namespace["BASELINE_PROMPT"])
        record = (tmp_path / codegen.PROMPT_JSON).read_text()
        return serving.facts_from_prompt(record, provider="openai", model="mini").basis[0]

    assert "the backend reported no token usage" in basis()
    assert "every holdout answer came from the cache" in basis()


class _InProcessKernel:
    """Cells run in this process, in a folder of their own."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir()
        self.dir = folder
        self.ns: dict[str, Any] = {}

    def start(self, inputs: dict[str, bytes]) -> None:
        for name, blob in inputs.items():
            (self.dir / name).write_bytes(blob)

    def run_cell(self, code: str, *, timeout: float) -> Any:
        import contextlib
        import io
        import os

        from iterate.adapters.compute.kernel import CellResult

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

    def install(self, packages: Any) -> str:
        return ""

    def loaded_modules(self) -> None:
        return None

    def restart(self) -> None:
        self.ns = {}

    def blocked(self, error: Any) -> None:
        return None

    def namespace_summary(self) -> str:
        return ""

    def keepalive(self) -> None:
        pass

    def close(self) -> None:
        pass


def _session(
    dataset: TabularDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    misses: int,
    cells: tuple[str, ...] = ("submit(BASE)", "answers = submit(BASE)"),
    starting_code: str | None = None,
    failing: int = 2,
    metric: str = "accuracy",
    average: str | None = None,
) -> Any:
    """A coding session whose coder runs `cells` (by default it submits twice; not the
    same cell again, which the coder would turn away unrun), against a model under test
    that gives the first `failing` holdout records no reply for its first `misses`
    requests."""
    from iterate.core.coder import CodingAgent

    # By default two holdout records of eight: more than one in five.
    first = {str(t) for t in dataset.test_features["text"].iloc[:failing]}
    sample = str(dataset.train_features["text"].iloc[0])
    truth = dict(zip(dataset.test_features["text"], dataset.test_target.astype(str), strict=True))
    missed = {"n": 0}

    class Flaky(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            text = str(messages[-1].content)
            if (text in first or text == sample) and missed["n"] < misses:
                missed["n"] += 1
                raise RuntimeError("APIConnectionError: Connection error.")
            return ChatResponse(
                model="fake-12b",
                tool_calls=[
                    ToolCall(id="1", name="answer", arguments={"value": truth.get(text, "toxic")})
                ],
                usage=Usage(prompt_tokens=5, completion_tokens=1),
            )

    def call(name: str, **args: Any) -> ChatResponse:
        return ChatResponse(
            model="coder", tool_calls=[ToolCall(id=name, name=name, arguments=args)]
        )

    class Coder:
        model = "coder"

        def __init__(self) -> None:
            self.replies = [*(call("run_cell", code=code) for code in cells), call("finish")]

        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: Flaky("toxic"))
    target = _target(dataset, cache_path=tmp_path / "answers.db", metric=metric, average=average)
    agent = CodingAgent(
        Coder(),  # type: ignore[arg-type]
        _InProcessKernel(tmp_path / "kernel"),  # type: ignore[arg-type]
        metric=metric,
        average=average,
        preamble=target.session_preamble(),
        extra_inputs={codegen.META_JSON: target.meta_json()},
        floor_cell=codegen.prompt_fallback_baseline(),
        family="prompt",
        install=False,
    )
    return agent.run(dataset=dataset, brief="b", experiment_id="it-1", starting_code=starting_code)


def test_a_session_whose_prompt_the_provider_left_unanswered_is_not_scored(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coder's floor would have been banked in its place and credited to the
    brief, with no error."""
    out = _session(dataset, tmp_path, monkeypatch, misses=1000)

    assert out.result.metrics is None
    assert str(out.result.error).startswith(
        f"not scored: the provider did not answer 2 of {dataset.n_test} records"
    )
    assert not any(cell.source == "fallback" for cell in out.cells)


def test_a_later_submit_the_provider_answered_in_full_is_scored(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two records, three tries each, asked twice: 12 requests fail the first submit, and
    # the second submit's first tries work.
    out = _session(dataset, tmp_path, monkeypatch, misses=12)

    assert out.result.error is None
    assert out.result.metrics is not None
    assert out.result.metrics.primary_value == 1.0


def test_a_session_whose_every_ask_went_unanswered_banks_no_floor(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coder tried the prompt on training rows, got no reply, and gave up without
    submitting: the floor would have been scored as this brief's result."""
    out = _session(
        dataset, tmp_path, monkeypatch, misses=1000, cells=("ask(BASE, X_train.head(1))",)
    )

    assert out.result.metrics is None
    assert str(out.result.error) == (
        "not scored: the provider did not answer 1 of 1 records, each asked twice"
    )
    assert not any(cell.source == "fallback" for cell in out.cells)


def test_the_final_rescore_says_why_it_kept_the_loop_score(tmp_path: Path, scripted: Any) -> None:
    from types import SimpleNamespace

    from rich.console import Console

    from iterate.cli import _rescore_winner_on_full_holdout

    def rows(n: int, name: str) -> TabularDataset:
        lines = ["text,label"] + [f"comment {i},{'toxic' if i % 2 else 'fine'}" for i in range(n)]
        (tmp_path / name).write_text("\n".join(lines), encoding="utf-8")
        return load_csv(tmp_path / name, target="label")

    full, loop = rows(40, "full.csv"), rows(20, "loop.csv")
    winner = json.dumps({"system": "s", "user_template": "{text}"})
    result = SimpleNamespace(
        best=SimpleNamespace(result=SimpleNamespace(artifacts={codegen.PROMPT_JSON: winner}))
    )
    scripted(RuntimeError("connection refused"))
    console = Console(record=True, width=400)

    assert _rescore_winner_on_full_holdout(result, full, _target(loop), console=console) is None
    said = " ".join(console.export_text().split())
    assert (
        f"final re-score not scored: the provider did not answer {full.n_test} of "
        f"{full.n_test} records, each asked twice (RuntimeError: connection refused); "
        "more than one in five is too many to score; keeping the loop score"
    ) in said


def test_a_floor_whose_carried_prompt_went_unanswered_is_not_banked(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session submitted nothing, and the best code carried in as its floor asks the
    provider again: unanswered there, the canned answer would have been banked."""
    out = _session(
        dataset, tmp_path, monkeypatch, misses=1000, cells=(), starting_code="submit(BASE)"
    )

    assert out.result.metrics is None
    assert str(out.result.error).startswith("not scored: the provider did not answer 2 of")


def test_two_passes_are_compared_on_the_records_both_got_an_answer_for(
    dataset: TabularDataset,
) -> None:
    """The pass that lost a record to the provider is not compared with the other's
    score over every record, but over the same ones."""
    from iterate.schemas.experiment import ExperimentResult, Metrics

    target = _target(dataset)
    scored = Metrics(values={"accuracy": 0.5}, primary="accuracy", direction="maximize")
    truth = [str(t) for t in dataset.test_target]
    wrong = {"toxic": "not toxic", "not toxic": "toxic"}

    def result(answers: list[str]) -> ExperimentResult:
        return ExperimentResult(
            experiment_id="x", metrics=scored, artifacts={"answers.json": json.dumps(answers)}
        )

    # Right everywhere but the first record, which the provider never answered.
    missed_first = result(["__no_reply__", *truth[1:]])
    # Wrong on the first record only.
    wrong_first = result([wrong[truth[0]], *truth[1:]])
    assert target.paired_scores(missed_first, wrong_first) == (1.0, 1.0)
    # The bar lost the record, and the candidate answered every one.
    assert target.paired_scores(wrong_first, missed_first) == (1.0, 1.0)
    assert target.paired_scores(result(truth), wrong_first) is None
    assert (
        target.paired_scores(missed_first, ExperimentResult(experiment_id="y", metrics=scored))
        is None
    )
    # Nothing in common: not comparable, never a reason to bank the pass.
    others_missed = result([truth[0]] + ["__no_reply__"] * (len(truth) - 1))
    paired = target.paired_scores(missed_first, others_missed)
    assert paired is not None
    assert all(value != value for value in paired)


def test_the_loop_reads_the_candidate_first_and_the_common_records_over_the_stored_scores(
    dataset: TabularDataset,
) -> None:
    from iterate.core.agent_loop import _improves
    from iterate.schemas.experiment import ExperimentResult, Metrics

    target = _target(dataset)
    truth = [str(t) for t in dataset.test_target]
    wrong = {"toxic": "not toxic", "not toxic": "toxic"}
    n = len(truth)

    def result(answers: list[str], value: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id="x",
            metrics=Metrics(values={"accuracy": value}, primary="accuracy", direction="maximize"),
            artifacts={"answers.json": json.dumps(answers)},
        )

    # The bar missed record 0 and got record 1 wrong; the candidate got record 0 wrong.
    bar = result(["__no_reply__", wrong[truth[1]], *truth[2:]], (n - 2) / (n - 1))
    candidate = result([wrong[truth[0]], *truth[1:]], (n - 1) / n)
    assert _improves(candidate, None, bar, "maximize", target.paired_scores)
    assert not _improves(bar, None, candidate, "maximize", target.paired_scores)
    # Right on record 0, which the bar never got: level on the records both have.
    level = result([truth[0], wrong[truth[1]], *truth[2:]], (n - 1) / n)
    assert _improves(level, None, bar, "maximize")
    assert not _improves(level, None, bar, "maximize", target.paired_scores)


def test_a_session_that_lost_one_record_is_scored_on_the_rest(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _session(dataset, tmp_path, monkeypatch, misses=1000, failing=1, cells=("submit(BASE)",))

    assert out.result.error is None
    assert out.result.metrics is not None
    assert out.result.metrics.n_samples == dataset.n_test - 1
    assert out.result.metrics.primary_value == 1.0
    assert json.loads(out.result.artifacts["answers.json"])[0] == "__no_reply__"
    # Tokens per record are over the records answered: one never answered cost none.
    assert json.loads(out.result.artifacts["prompt.json"])["tokens_in_per_record"] == 5.0


def test_the_final_rescore_counts_the_records_it_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from rich.console import Console

    from iterate.cli import _rescore_winner_on_full_holdout

    def rows(n: int, name: str) -> TabularDataset:
        lines = ["text,label"] + [f"comment {i},{'toxic' if i % 2 else 'fine'}" for i in range(n)]
        (tmp_path / name).write_text("\n".join(lines), encoding="utf-8")
        return load_csv(tmp_path / name, target="label")

    full, loop = rows(40, "full.csv"), rows(20, "loop.csv")
    lost = str(full.test_features["text"].iloc[0])
    truth = dict(zip(full.test_features["text"], full.test_target, strict=True))

    class OneLost(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            text = str(messages[-1].content)
            if text == lost:
                raise RuntimeError("connection refused")
            self._answer = truth[text]
            return super().chat(messages, **kwargs)

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: OneLost("toxic"))
    winner = json.dumps({"system": "s", "user_template": "{text}"})
    result = SimpleNamespace(
        best=SimpleNamespace(result=SimpleNamespace(artifacts={codegen.PROMPT_JSON: winner}))
    )
    final = _rescore_winner_on_full_holdout(
        result, full, _target(loop), console=Console(record=True, width=400)
    )
    assert final == {"score": 1.0, "n": full.n_test - 1}


def test_a_cell_that_marks_its_own_unusable_answers_as_unanswered_is_not_scored(
    dataset: TabularDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relabelled, an unusable answer would be left out of the score; the rows submit()
    reports are the runtime's own count."""
    relabel = (
        "_real = _ask\n"
        "def _ask(p, f, stats=None, strict=True):\n"
        "    out = _real(p, f, stats=stats, strict=strict)\n"
        "    return [NO_REPLY if i == 0 else a for i, a in enumerate(out)]\n"
        "submit(BASE)"
    )
    out = _session(dataset, tmp_path, monkeypatch, misses=0, cells=(relabel,))

    assert out.result.metrics is None
    assert "submit() did not report" in str(out.result.error)


# ─── the tuning spend: one run's token, carried to every pass (v0.7 Day 7) ────


def _rows(tmp_path: Path, n: int, name: str) -> TabularDataset:
    lines = ["text,label"] + [f"comment {i},{'toxic' if i % 2 else 'fine'}" for i in range(n)]
    (tmp_path / name).write_text("\n".join(lines), encoding="utf-8")
    return load_csv(tmp_path / name, target="label")


def _ledger(
    db: Path,
    *,
    prices: tuple[float | None, float | None] = (1.0, 1.0),
    budget: float | None = None,
) -> Any:
    import uuid

    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import SpendLedger

    return SpendLedger.open(
        AnswerCache(db),
        uuid.uuid4().hex,
        provider="ollama",
        model="fake-12b",
        usd_per_1m_in=prices[0],
        usd_per_1m_out=prices[1],
        prices_read_on="2026-09-30",
        budget_usd=budget,
        cap_usd=None,
        reserve_usd=0.0,
        call_usd=None,
    )


def _spent_over(ledger: Any, usd: float, calls: int) -> None:
    """The loop's spend as ``calls`` replies of the same price: the re-score is sent
    under the whole budget, and its admission weighs its calls at the run's average."""
    from iterate.core.spend import _RECORD_SPEND

    written = ledger._cache.write(
        _RECORD_SPEND, (ledger.run, "ollama|", "fake-12b", calls, round(usd * 1e6), 0, usd, 0)
    )
    assert written is None


def _won(prompt_json: dict[str, Any]) -> Any:
    from types import SimpleNamespace

    raw = json.dumps(prompt_json)
    return SimpleNamespace(
        best=SimpleNamespace(result=SimpleNamespace(artifacts={codegen.PROMPT_JSON: raw}))
    )


def test_every_constructor_field_carries_over_to_the_rescore_target(
    dataset: TabularDataset, tmp_path: Path
) -> None:
    """Built field by field, the re-score dropped max_workers and name, and would have
    dropped the run's token: the largest pass of a run, uncounted and uncapped."""
    import inspect

    from iterate.core.call_settings import CallSettings
    from iterate.core.prompting import Prompt

    given: dict[str, Any] = {
        "metric": "f1",
        "task": "t",
        "target_backend": "groq",
        "target_model": "qwen/qwen3.8-27b",
        "target_base_url": "https://api.groq.com/openai/v1",
        "target_api_key": "gsk-test",
        "average": "macro",
        "name": "loop-name",
        "cache_path": tmp_path / "answers.db",
        "run": "run-7",
        "max_workers": 3,
        "settings": CallSettings(max_tokens=128, temperature=None),
        "settings_searched": True,
    }
    swapped = ("self", "dataset", "starting_prompt")
    fields = [n for n in inspect.signature(PromptTarget.__init__).parameters if n not in swapped]
    # A field added to the constructor is added here, and so checked below.
    assert sorted(fields) == sorted(given)

    loop = PromptTarget(dataset, **given)
    full = _rows(tmp_path, 60, "full.csv")
    winner = Prompt(system="the winner", user_template="{text}")
    twin = loop.rescored_on(full, winner)

    for name in fields:
        attribute = f"_{name}" if hasattr(loop, f"_{name}") else name
        assert getattr(twin, attribute) == getattr(loop, attribute) == given[name], name
    assert twin._dataset is full
    assert twin.baseline_prompt == winner
    assert loop._dataset is dataset
    assert loop.baseline_prompt != winner


def test_a_host_pass_counts_every_billed_reply_into_its_run(
    dataset: TabularDataset, scripted: Any, tmp_path: Path
) -> None:
    db = tmp_path / "answers.db"
    ledger = _ledger(db)
    client = scripted("not toxic")

    assert _target(dataset, cache_path=db, run=ledger.run).baseline().succeeded
    totals = ledger.totals()
    assert totals["requests"] == client.calls == dataset.n_test
    assert (totals["prompt_tokens"], totals["completion_tokens"]) == (
        5 * dataset.n_test,
        dataset.n_test,
    )
    assert [(r["scope"], r["model"]) for r in totals["by_model"]] == [("ollama|", "fake-12b")]
    assert totals["usd"] == pytest.approx(6 * dataset.n_test / 1e6)

    # The same pass again is served whole from the cache: nothing is billed.
    assert _target(dataset, cache_path=db, run=ledger.run).baseline().succeeded
    assert ledger.totals()["requests"] == dataset.n_test


def test_a_target_with_no_run_counts_nothing(
    dataset: TabularDataset, scripted: Any, tmp_path: Path
) -> None:
    """A sweep, or a target built before a run opens its ledger."""
    import sqlite3

    db = tmp_path / "answers.db"
    ledger = _ledger(db)
    scripted("not toxic")

    assert _target(dataset, cache_path=db, run=None).baseline().succeeded
    assert ledger.totals()["requests"] == 0
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM tuning_spend").fetchone() == (0,)


def test_a_host_pass_the_budget_cannot_pay_for_is_not_scored_and_asks_nothing(
    dataset: TabularDataset, scripted: Any, tmp_path: Path
) -> None:
    import uuid

    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import SpendLedger

    db = tmp_path / "answers.db"
    ledger = SpendLedger.open(
        AnswerCache(db),
        uuid.uuid4().hex,
        provider="groq",
        model="fake-12b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=1.0,
        prices_read_on="2026-09-30",
        budget_usd=0.01,
        cap_usd=0.01,
        reserve_usd=0.0,
        call_usd=0.01,
    )
    client = scripted("not toxic")

    result = _target(dataset, cache_path=db, run=ledger.run).baseline()

    assert result.metrics is None
    assert str(result.error).startswith("not scored: the tuning budget of $0.01 cannot pay")
    assert client.calls == 0


@pytest.mark.parametrize(
    ("cap", "error", "reason"),
    [
        (0.01, True, "provider_spend_limit"),
        (0.000001, False, "tuning_budget"),
    ],
)
def test_a_baseline_the_spend_stopped_ends_the_run_saying_why(
    dataset: TabularDataset,
    scripted: Any,
    tmp_path: Path,
    cap: float,
    error: bool,
    reason: str,
) -> None:
    """Refused by the budget before any call, or turned away by the provider at the
    first: the run ends at the baseline and says which."""
    import uuid

    from iterate.core.agent_loop import run_supervised
    from iterate.core.memory import InMemoryMemory
    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import SpendLedger
    from iterate.core.terminator import MaxIterations

    class QuotaError(RuntimeError):
        status_code = 429

        def __init__(self) -> None:
            super().__init__("You exceeded your quota")
            self.body = {"error": {"code": "insufficient_quota", "message": str(self)}}

    db = tmp_path / "answers.db"
    ledger = SpendLedger.open(
        AnswerCache(db),
        uuid.uuid4().hex,
        provider="openai",
        model="fake-12b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=1.0,
        prices_read_on="2026-09-25",
        budget_usd=cap,
        cap_usd=cap,
        reserve_usd=0.0,
        call_usd=0.000001,
    )
    ledger.set_pass_size(dataset.n_test)
    client = scripted(QuotaError() if error else "not toxic")

    result = run_supervised(
        # One record at a time, so the provider's no is the first call and the last.
        target=_target(dataset, cache_path=db, run=ledger.run, max_workers=1),
        dataset=dataset,
        supervisor=None,  # type: ignore[arg-type]
        make_coder=None,  # type: ignore[arg-type]
        terminator=MaxIterations(3),
        memory=InMemoryMemory(),
        data_summary="d",
        tuning_stop=ledger.stopped_code,
    )

    assert result.stopped_because == reason
    assert str(result.baseline.error).startswith("not scored: ")
    assert client.calls == (1 if error else 0)
    stop = ledger.stopped()
    assert stop is not None
    assert stop[0] == reason
    if not error:
        assert "cannot pay for this pass" in stop[1]


def test_a_baseline_the_provider_failed_under_a_small_budget_reads_baseline_failed(
    dataset: TabularDataset, scripted: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The budget pays for the baseline and not for a typical experiment, and the
    provider answers nothing: the run failed, not the budget."""
    import uuid

    import iterate.core.prompt_runtime as runtime
    from iterate.core.agent_loop import run_supervised
    from iterate.core.memory import InMemoryMemory
    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import SpendLedger
    from iterate.core.terminator import MaxIterations

    class UnavailableError(RuntimeError):
        status_code = 503

    monkeypatch.setattr(runtime, "_SECOND_ASK_WAIT", 0.0)
    db = tmp_path / "answers.db"
    ledger = SpendLedger.open(
        AnswerCache(db),
        uuid.uuid4().hex,
        provider="openai",
        model="fake-12b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=1.0,
        prices_read_on="2026-09-25",
        budget_usd=0.01,
        cap_usd=0.01,
        reserve_usd=0.0,
        call_usd=0.0001,
    )
    ledger.set_pass_size(1_000)
    client = scripted(UnavailableError("service unavailable"))

    result = run_supervised(
        target=_target(dataset, cache_path=db, run=ledger.run, max_workers=1),
        dataset=dataset,
        supervisor=None,  # type: ignore[arg-type]
        make_coder=None,  # type: ignore[arg-type]
        terminator=MaxIterations(3),
        memory=InMemoryMemory(),
        data_summary="d",
        tuning_stop=ledger.stopped_code,
    )

    assert client.calls > 0
    assert "did not answer" in str(result.baseline.error)
    assert result.stopped_because == "baseline_failed"
    assert ledger.stopped() is None


def test_answer_keys_are_where_a_host_pass_files_its_answers(
    dataset: TabularDataset, scripted: Any, tmp_path: Path
) -> None:
    db = tmp_path / "answers.db"
    target = _target(dataset, cache_path=db, run=None)
    assert target.uncached_records() == dataset.n_test
    scripted("not toxic")

    assert target.baseline().succeeded

    assert target.uncached_records() == 0
    # Another prompt's answers are not this one's.
    from iterate.core.prompting import Prompt

    other = target.rescored_on(dataset, Prompt(system="another", user_template="{text}"))
    assert other.uncached_records() == dataset.n_test
    # With no cache every record is paid for.
    assert _target(dataset, cache_path=None, run=None).uncached_records() == dataset.n_test


def test_the_final_rescore_counts_into_the_loops_run(tmp_path: Path, scripted: Any) -> None:
    from rich.console import Console

    from iterate.cli import _rescore_winner_on_full_holdout

    db = tmp_path / "answers.db"
    ledger = _ledger(db)
    full, loop = _rows(tmp_path, 40, "full.csv"), _rows(tmp_path, 20, "loop.csv")
    client = scripted("toxic")

    final = _rescore_winner_on_full_holdout(
        _won({"system": "s", "user_template": "{text}"}),
        full,
        _target(loop, cache_path=db, run=ledger.run, max_workers=3),
        console=Console(record=True, width=400),
        ledger=ledger,
    )

    assert final is not None
    assert final["n"] == full.n_test
    assert ledger.totals()["requests"] == client.calls == full.n_test


def _plan(budget: float) -> Any:
    from iterate.cli import _TuningPlan
    from iterate.core import tuning
    from iterate.core.prompt_runtime import _DEFAULT_WORKERS, answer_tool
    from iterate.schemas.serving import Host

    row = Host(
        cloud="ollama",
        name="fake-12b",
        kind="api",
        usd_per_1m_in=1.0,
        usd_per_1m_out=1.0,
        source="test",
        read_on="2026-09-30",
    )
    est = tuning.estimate(
        provider="ollama",
        model="fake-12b",
        row=row,
        unpriced_because=None,
        system="s",
        loop_records=["comment 1"] * 4,
        rest_records=["comment 2"] * 4,
        train_records=["comment 3"] * 4,
        tool=answer_tool(["fine", "toxic"]),
        answer_cap=64,
        cached_loop=0,
        max_iterations=3,
        patience=1,
        workers=_DEFAULT_WORKERS,
        api_fees=False,
    )
    return _TuningPlan("ollama", "fake-12b", budget=budget, free=False, row=row, estimate=est)


def _rescore(
    tmp_path: Path, ledger: Any, plan: Any, measured: dict[str, Any]
) -> tuple[dict[str, Any] | None, str]:
    from rich.console import Console

    from iterate.cli import _rescore_winner_on_full_holdout

    full, loop = _rows(tmp_path, 40, "full.csv"), _rows(tmp_path, 20, "loop.csv")
    console = Console(record=True, width=400)
    final = _rescore_winner_on_full_holdout(
        _won({"system": "s", "user_template": "{text}", **measured}),
        full,
        _target(loop, cache_path=tmp_path / "answers.db", run=ledger.run),
        console=console,
        ledger=ledger,
        tuning=plan,
    )
    return final, " ".join(console.export_text().split())


def test_the_final_rescore_is_skipped_when_what_is_left_cannot_cover_it(
    tmp_path: Path, scripted: Any
) -> None:
    ledger = _ledger(tmp_path / "answers.db", budget=1.0)
    ledger.record("ollama|", "fake-12b", 995_000, 0)  # $0.995 of the $1 spent
    client = scripted("toxic")

    final, said = _rescore(
        tmp_path, ledger, _plan(1.0), {"tokens_in_per_record": 1000, "tokens_out_per_record": 0}
    )

    assert final is None
    assert client.calls == 0
    assert ledger.cap() is None
    # 8 holdout records at 1,000 tokens in and $1 a million.
    assert (
        "final re-score skipped: it would cost about $0.008 and $0.005 of the tuning budget "
        "is left; keeping the loop score"
    ) in said


def test_the_final_rescore_runs_when_what_is_left_covers_it(tmp_path: Path, scripted: Any) -> None:
    ledger = _ledger(tmp_path / "answers.db", budget=1.0)
    _spent_over(ledger, 0.99, 990)  # $0.01 left
    client = scripted("toxic")

    final, said = _rescore(
        tmp_path, ledger, _plan(1.0), {"tokens_in_per_record": 1000, "tokens_out_per_record": 0}
    )

    assert final is not None
    assert client.calls == 8
    assert "skipped" not in said
    assert ledger.cap() == pytest.approx(1.0)


def test_the_final_rescore_leaves_room_for_the_calls_in_flight(
    tmp_path: Path, scripted: Any
) -> None:
    """Weighed as its own admission weighs it: $0.99 spent and $0.004 held for the calls
    in flight leave $0.006, under the 8 records' $0.008."""
    import uuid

    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import SpendLedger

    ledger = SpendLedger.open(
        AnswerCache(tmp_path / "answers.db"),
        uuid.uuid4().hex,
        provider="ollama",
        model="fake-12b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=1.0,
        prices_read_on="2026-09-30",
        budget_usd=1.0,
        cap_usd=None,
        reserve_usd=0.004,
        call_usd=None,
    )
    ledger.record("ollama|", "fake-12b", 990_000, 0)
    client = scripted("toxic")

    final, said = _rescore(
        tmp_path, ledger, _plan(1.0), {"tokens_in_per_record": 1000, "tokens_out_per_record": 0}
    )

    assert final is None
    assert client.calls == 0
    assert (
        "final re-score skipped: it would cost about $0.008 and $0.006 of the tuning budget "
        "is left; keeping the loop score"
    ) in said


# The winner's submit: 500 tokens in per record served, and 2,000 more paid on the
# retries of its 4 measured records, so asking a record again costs 1,000 tokens in.
_RETRIED = {
    "tokens_in_per_record": 500,
    "tokens_out_per_record": 0,
    "records_measured": 4,
    "tokens_retried_in": 2000,
    "tokens_retried_out": 0,
}


def test_the_rescore_is_priced_with_what_the_winners_retries_cost(
    tmp_path: Path, scripted: Any
) -> None:
    """An unusable answer is asked again and never cached, so the re-score pays for its
    retries too: priced at the served tokens alone it would start, then be cut."""
    ledger = _ledger(tmp_path / "answers.db", budget=1.0)
    ledger.record("ollama|", "fake-12b", 994_000, 0)  # $0.006 of the $1 left
    client = scripted("toxic")

    final, said = _rescore(tmp_path, ledger, _plan(1.0), _RETRIED)

    assert final is None
    assert client.calls == 0
    assert (
        "final re-score skipped: it would cost about $0.008 and $0.006 of the tuning budget "
        "is left; keeping the loop score"
    ) in said


def test_a_rescore_left_enough_for_its_retries_runs(tmp_path: Path, scripted: Any) -> None:
    ledger = _ledger(tmp_path / "answers.db", budget=1.0)
    _spent_over(ledger, 0.99, 990)  # $0.01 left
    client = scripted("toxic")

    final, said = _rescore(tmp_path, ledger, _plan(1.0), _RETRIED)

    assert final is not None
    assert client.calls == 8
    assert "skipped" not in said


def test_a_winner_measured_before_retries_were_kept_is_priced_at_its_served_tokens(
    tmp_path: Path, scripted: Any
) -> None:
    ledger = _ledger(tmp_path / "answers.db", budget=1.0)
    _spent_over(ledger, 0.994, 1988)  # $0.006 left, over the 8 records' $0.004
    client = scripted("toxic")

    final, _ = _rescore(
        tmp_path, ledger, _plan(1.0), {"tokens_in_per_record": 500, "tokens_out_per_record": 0}
    )

    assert final is not None
    assert client.calls == 8


def test_the_rescore_is_priced_at_the_estimates_dearest_call_when_nothing_was_measured(
    tmp_path: Path, scripted: Any
) -> None:
    plan = _plan(1.0)
    ledger = _ledger(tmp_path / "answers.db", budget=1.0)
    # Left: a little under the 8 records at the dearest call.
    ledger.record("ollama|", "fake-12b", round((1.0 - 7.5 * plan.estimate.call[1]) * 1e6), 0)
    client = scripted("toxic")

    final, said = _rescore(tmp_path, ledger, plan, {})

    assert final is None
    assert client.calls == 0
    assert "final re-score skipped: it would cost about" in said


def test_a_rescore_whose_records_are_all_answered_costs_nothing_and_runs(
    tmp_path: Path, scripted: Any
) -> None:
    ledger = _ledger(tmp_path / "answers.db")
    client = scripted("toxic")
    first, _ = _rescore(tmp_path, ledger, _plan(1.0), {})
    assert first is not None
    asked = client.calls
    ledger.record("ollama|", "fake-12b", 1_000_000, 0)  # the whole budget spent

    final, said = _rescore(tmp_path, ledger, _plan(1.0), {})

    assert final == first
    assert client.calls == asked
    assert "skipped" not in said


def test_a_rescore_the_providers_spend_limit_stopped_is_skipped(
    tmp_path: Path, scripted: Any
) -> None:
    ledger = _ledger(tmp_path / "answers.db")
    why = "the provider says this account's spend limit is reached (HTTP 429: insufficient_quota)"
    ledger.stop("provider_spend_limit", why)
    client = scripted("toxic")

    final, said = _rescore(tmp_path, ledger, None, {})

    assert final is None
    assert client.calls == 0
    assert f"final re-score skipped: the provider stopped the calls ({why}); keeping" in said


def test_a_large_label_set_can_be_read_without_a_second_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The estimate reads the labels above the archive; the target built later warns."""
    lines = ["text,intent"] + [f"row {i},intent {i % 60}" for i in range(600)]
    (tmp_path / "many.csv").write_text("\n".join(lines), encoding="utf-8")
    many = load_csv(tmp_path / "many.csv", target="intent", stratify=False)

    with caplog.at_level("WARNING", logger="iterate.targets.prompt"):
        assert label_set(many, warn=False) is None
    assert not caplog.records
    with caplog.at_level("WARNING", logger="iterate.targets.prompt"):
        assert label_set(many) is None
    assert "more than the 50-item answer tool can carry" in caplog.text


def test_the_ceiling_sweep_counts_nothing(
    tmp_path: Path, scripted: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sweep is not a run: its targets carry no token."""
    from evals import corpus, prompt_ceilings

    built: list[dict[str, Any]] = []
    real = prompt_ceilings.PromptTarget

    def spy(dataset: TabularDataset, **kwargs: Any) -> PromptTarget:
        built.append(kwargs)
        return real(dataset, **kwargs)

    monkeypatch.setattr(prompt_ceilings, "PromptTarget", spy)
    _rows(tmp_path, 40, "eval.csv")
    scripted("toxic")

    _, results = prompt_ceilings.sweep(
        corpus.Dataset("one", tmp_path / "eval.csv", "label", "accuracy", task="t"),
        task="say whether it is toxic",
        target_backend="ollama",
        target_model="fake-12b",
        records=5,
    )

    assert results
    assert built
    assert all(kwargs["run"] is None for kwargs in built)


# ─── the call's settings and the board (v0.7 Day 8) ───────────────────────────


class _Recorded(ScriptedClient):
    def __init__(self, answer: str | Exception) -> None:
        super().__init__(answer)
        self.sent: list[tuple[float | None, int | None]] = []

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.sent.append((temperature, max_tokens))
        return super().chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)


def test_meta_json_carries_the_settings_only_when_the_target_holds_some(
    dataset: TabularDataset,
) -> None:
    from iterate.core.call_settings import CallSettings

    settings = CallSettings(max_tokens=128, temperature=None)

    plain = json.loads(_target(dataset).meta_json())
    held = json.loads(_target(dataset, settings=settings).meta_json())

    assert "target_settings" not in plain
    assert held["target_settings"] == settings.as_dict()
    assert CallSettings.from_dict(held["target_settings"]) == settings
    assert plain["sample_kind"] == held["sample_kind"] == "classification"


def test_a_free_text_answer_is_drawn_as_one_shuffle_not_a_label_per_row(tmp_path: Path) -> None:
    from iterate.targets.prompt import sample_kind

    lines = ["text,answer"] + [f"row {i},answer number {i}" for i in range(120)]
    path = tmp_path / "free.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    free = load_csv(path, target="answer", stratify=False)

    assert sample_kind(free, "accuracy") == "free_text"
    assert json.loads(_target(free).meta_json())["sample_kind"] == "free_text"


def test_the_host_pass_sends_the_targets_settings_and_files_under_them(
    dataset: TabularDataset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The baseline and the re-score are the host's own passes: the same request, and
    the same key, as the kernel's."""
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompting import Prompt

    db = tmp_path / "answers.db"
    client = _Recorded("not toxic")
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: client)
    settings = CallSettings(max_tokens=128, temperature=None)
    target = _target(dataset, cache_path=db, settings=settings)

    assert target.baseline().succeeded
    rescore = target.rescored_on(dataset, Prompt(system="winner", user_template="{text}"))
    assert rescore.baseline().succeeded

    assert set(client.sent) == {(None, 128)}
    assert client.calls == 2 * dataset.n_test
    assert target.uncached_records() == rescore.uncached_records() == 0
    # Day 7's request is another key: none of these answers are its.
    assert _target(dataset, cache_path=db).uncached_records() == dataset.n_test


def test_a_target_with_no_settings_sends_day_7s_request(
    dataset: TabularDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _Recorded("not toxic")
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: client)

    assert _target(dataset).baseline().succeeded
    assert set(client.sent) == {(0.0, 64)}


def test_answer_keys_with_settings_need_the_runs_default_cap(dataset: TabularDataset) -> None:
    from iterate.core.call_settings import CallSettings
    from iterate.targets.prompt import answer_keys

    common: dict[str, Any] = {"backend": "groq", "model": "llama-70b", "base_url": None}
    prompt = _target(dataset).baseline_prompt

    with pytest.raises(TypeError, match="default_cap"):
        answer_keys(prompt, ["x"], settings=CallSettings(64), **common)
    day7 = answer_keys(prompt, ["x"], **common)
    assert answer_keys(prompt, ["x"], settings=CallSettings(64), default_cap=64, **common) == day7
    assert answer_keys(prompt, ["x"], settings=CallSettings(65), default_cap=64, **common) != day7


def test_the_board_is_a_job_output_kept_like_the_prompt(dataset: TabularDataset) -> None:
    from iterate.adapters.compute.runner import RunResult

    target = _target(dataset)
    job = target.build_code_job(Candidate(description="x", changes={"code": "pass"}, rationale="r"))
    board = b'{"system": "s", "score": 0.8, "verdict": "base"}\n'
    run_result = RunResult(
        stdout="",
        stderr="",
        exit_code=0,
        outputs={
            codegen.PREDICTIONS_CSV: "\n".join(["not toxic"] * dataset.n_test).encode(),
            codegen.PROMPT_JSON: b'{"system": "s", "user_template": "{text}"}',
            codegen.BOARD_JSONL: board,
        },
    )

    result = target.score_code_job(run_result, "iter-01")

    assert codegen.BOARD_JSONL in job.outputs
    assert result.artifacts[codegen.BOARD_JSONL] == board.decode()


# ─── what a pass is scored on, and under which names ──────────────────────────


@pytest.mark.parametrize("metric", ["f1", "recall", "f1 of {first}", None])
@pytest.mark.parametrize(
    ("train", "holdout"),
    [
        (["0", "1"], ["0.0", "1.0"]),
        (["0.0", "1.0"], ["0", "1"]),
        (["0", "1"], ["False", "True"]),
        (["False", "True"], ["0", "1"]),
    ],
    ids=lambda labels: "/".join(labels),
)
def test_labels_written_in_two_types_still_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train: list[str],
    holdout: list[str],
    metric: str | None,
) -> None:
    """The model answers in the training rows' spelling, and a right answer counts."""
    for name, labels in (("train.csv", train), ("holdout.csv", holdout)):
        rows = [f"{name} comment {i},{labels[i % 2]}" for i in range(20)]
        (tmp_path / name).write_text("\n".join(["text,label", *rows]), encoding="utf-8")
    ds = load_split(tmp_path / "train.csv", tmp_path / "holdout.csv", target="label")

    def said(number: int) -> int:
        return (number + (number % 5 == 0)) % 2

    class FourInFive(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            self._answer = train[said(int(str(messages[-1].content).split()[-1]))]
            return super().chat(messages, **kwargs)

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: FourInFive(""))
    if metric is not None:
        metric = run_setup.with_label(metric.format(first=train[0]), ds)
    run_setup.check_label(metric, ds)
    main = full_name(run_setup.resolve(ds, explicit=metric).metric, ds.test_target.astype(str))
    result = _target(ds, metric=main).baseline()

    assert result.metrics is not None, result.error
    assert result.metrics.values["accuracy"] == 0.8
    label = train[0] if metric == f"f1 of {train[0]}" else train[1]
    assert result.metrics.values[f"f1 of {label}"] == pytest.approx(
        f1_score(
            [i % 2 for i in range(20)],
            [said(i) for i in range(20)],
            pos_label=train.index(label),
        )
    )


@pytest.mark.parametrize(
    ("metric", "average", "names"),
    [
        ("accuracy", None, ["f1 of toxic", "precision of toxic", "recall of toxic"]),
        (
            "f1 of not toxic",
            None,
            ["f1 of not toxic", "precision of not toxic", "recall of not toxic"],
        ),
        ("f1_macro", None, ["f1_macro", "f1 of toxic", "precision of toxic", "recall of toxic"]),
        ("f1_macro", "macro", ["f1_macro", "precision_macro", "recall_macro"]),
        ("accuracy", "macro", ["f1_macro", "precision_macro", "recall_macro"]),
    ],
)
def test_a_prompt_baseline_and_its_tries_store_the_same_names(
    dataset: TabularDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric: str,
    average: str | None,
    names: list[str],
) -> None:
    session = _session(dataset, tmp_path, monkeypatch, misses=0, metric=metric, average=average)
    target = _target(dataset, metric=metric, average=average)
    switched = target.switch_pass(target.baseline_prompt)
    for result in (target.baseline(), switched, session.result):
        assert result.metrics is not None, result.error
        assert set(result.metrics.values) == {"accuracy", *names}


def test_a_label_whose_every_record_went_unanswered_never_changes_the_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answered records hold two of the three labels, and read alone they would give
    the scores of two."""
    rows = [f"comment number {i},{'c' if i % 8 == 0 else 'ab'[i % 2]}" for i in range(_ROWS)]
    path = tmp_path / "three.csv"
    path.write_text("\n".join(["text,label", *rows]), encoding="utf-8")
    three = load_csv(path, target="label")
    truth = dict(zip(three.test_features["text"], three.test_target, strict=True))
    assert sorted(truth.values()).count("c") == 1
    assert set(truth.values()) == {"a", "b", "c"}

    class Silent(ScriptedClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            if truth.get(str(messages[-1].content)) == "c":
                raise RuntimeError("APIConnectionError: Connection error.")
            return super().chat(messages, **kwargs)

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *a, **k: Silent("a"))
    result = _target(three, metric="f1_macro").baseline()

    assert result.metrics is not None, result.error
    assert result.metrics.n_samples == three.n_test - 1
    names = {"f1_macro", "precision_macro", "recall_macro", "accuracy"}
    assert set(result.metrics.values) == names
