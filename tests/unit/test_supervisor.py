"""Tests for the Supervisor — briefs the coder from run history (fake LLM)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from iterate.core.evals import STAMP
from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.supervisor import (
    Supervisor,
    SupervisorError,
    its_move,
    lever_markers_for_brief,
)
from iterate.schemas.experiment import (
    Candidate,
    Experiment,
    ExperimentDigest,
    ExperimentResult,
    Metrics,
)
from iterate.schemas.llm import ChatResponse, Message, ToolCall
from tests.unit.test_agent_loop import _finds, _judged_loop, _one_bar

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.core.supervisor import SupervisorDecision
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


def _plan(stop: bool, title: str, brief: str) -> ChatResponse:
    return ChatResponse(
        model="fake-model",
        tool_calls=[ToolCall(id="p", name="plan_next", arguments={"stop": stop, "title": title, "brief": brief})],
    )


def _text() -> ChatResponse:
    return ChatResponse(model="fake-model", content="let me think")


def _baseline() -> ExperimentResult:
    return ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"f1": 0.57}, primary="f1", direction="maximize", n_samples=100),
    )


def test_decide_returns_a_brief() -> None:
    fake = _FakeLLM([_plan(False, "target-encode", "so far: only one-hot tried. Try target encoding.")])
    d = Supervisor(fake, metric="f1").decide(data_summary="120 rows", baseline=_baseline(), history=[])
    assert not d.stop
    assert d.title == "target-encode"
    assert "target encoding" in d.brief


def test_a_reply_with_only_stop_is_malformed_not_a_stop() -> None:
    # The model has no say in when the run ends, so a plan_next with a stop and no brief
    # holds no plan: a SupervisorError after that one call, which the loop records as a
    # supervisor failure that patience counts.
    fake = _FakeLLM([_plan(True, "", ""), _plan(False, "spare", "next: never asked")])
    with pytest.raises(SupervisorError, match="plan_next returned no brief"):
        Supervisor(fake, metric="f1", max_retries=1).decide(
            data_summary="d", baseline=_baseline(), history=[]
        )
    assert len(fake.calls) == 1


@pytest.mark.parametrize("stop", [True, "true", "yes"])
def test_a_stop_beside_a_brief_runs_the_brief(stop: object) -> None:
    prior = _scored_experiment("baseline", 0.57, "x = 1")
    fake = _FakeLLM(
        [
            ChatResponse(
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="p",
                        name="plan_next",
                        arguments={
                            "stop": stop,
                            "title": "encode",
                            "brief": "next: target-encoding: the 41-level plan column.",
                        },
                    )
                ],
            )
        ]
    )
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.stop is False
    assert d.stopped_because == ""
    assert d.title == "encode"
    assert d.brief.startswith("so far: best f1=0.5700")
    assert d.brief.endswith("next: target-encoding: the 41-level plan column.")


@pytest.mark.parametrize("family", ["tabular", "prompt", "vision"])
@pytest.mark.parametrize("reads", [False, True])
def test_the_plan_next_tool_has_no_stop_field(family: str, reads: bool) -> None:
    from iterate.core.supervisor import _build_tool

    tool = _build_tool(family, read_runs=reads)
    assert "stop" not in tool.parameters["properties"]
    assert tool.parameters["required"] == ["brief"]
    assert "stop" not in tool.description.lower()
    assert "stopping" not in tool.parameters["properties"]["brief"]["description"]


def test_the_tool_the_model_is_handed_has_no_stop_field() -> None:
    seen: list[ToolSpec] = []

    class _Seeing(_FakeLLM):
        def chat(self, messages, *, tools=None, temperature=None, max_tokens=None):  # type: ignore[no-untyped-def]
            seen.extend(tools or [])
            return super().chat(
                messages, tools=tools, temperature=temperature, max_tokens=max_tokens
            )

    Supervisor(_Seeing([_plan(False, "b", "next: baseline")]), metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[]
    )
    (tool,) = seen
    assert sorted(tool.parameters["properties"]) == [
        "brief",
        "title",
        "want_inspect",
        "want_research",
    ]
    assert tool.parameters["required"] == ["brief"]


def _strings(node: object) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for key, value in node.items() for s in [str(key), *_strings(value)]]
    if isinstance(node, list):
        return [s for value in node for s in _strings(value)]
    return []


@pytest.mark.parametrize(
    "ladder", ["system", "prompt_system", "prompt_scoring_system", "vision_system"]
)
def test_no_supervisor_system_prompt_carries_a_stop_rule(ladder: str) -> None:
    from iterate.prompts import PROMPTS

    text = PROMPTS["supervisor"][ladder]
    assert "STOP." not in text
    assert "stop=" not in text
    assert "meaningful margin" not in text
    assert text.endswith("Call plan_next.")


def test_nothing_the_supervisor_is_sent_tells_it_when_to_stop() -> None:
    from iterate.prompts import PROMPTS

    told = [s for s in _strings(PROMPTS["supervisor"]) if s != "stop"]
    for phrase in (
        "stop=",
        "'stop'",
        "whether to stop",
        "end the run",
        "plateau",
        "unless stopping",
    ):
        assert not [s for s in told if phrase in s.lower()], phrase
    for tool in ("tool", "vision_tool"):
        assert "stop" not in PROMPTS["supervisor"][tool]["fields"]


def test_no_tool_call_retries_then_raises() -> None:
    fake = _FakeLLM([_text(), _text()])
    with pytest.raises(SupervisorError, match="no plan"):
        Supervisor(fake, metric="f1", max_retries=1).decide(
            data_summary="d", baseline=_baseline(), history=[]
        )
    assert len(fake.calls) == 2


class _ErroringThenPlanLLM:
    """First chat() raises a backend reject (like groq's tool_use_failed 400); the
    retry returns a valid plan."""

    def __init__(self, plan: ChatResponse) -> None:
        self._plan = plan
        self.calls = 0

    @property
    def model(self) -> str:
        return "fake-model"

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("400 tool_use_failed: /stop expected boolean, got string")
        return self._plan


def test_backend_reject_is_retried_not_fatal() -> None:
    # a malformed-tool-call 400 must not crash the run: nudge, retry, recover.
    fake = _ErroringThenPlanLLM(_plan(False, "ok", "so far: x. next: y"))
    d = Supervisor(fake, metric="f1", max_retries=1).decide(
        data_summary="d", baseline=_baseline(), history=[]
    )
    assert fake.calls == 2  # first errored, second succeeded
    assert d.brief == "so far: x. next: y"


def test_persistent_backend_error_degrades_to_supervisor_error() -> None:
    class _AlwaysErrors:
        @property
        def model(self) -> str:
            return "fake-model"

        def chat(self, messages, *, tools=None, temperature=None, max_tokens=None):  # type: ignore[no-untyped-def]
            raise RuntimeError("400 tool_use_failed")

    with pytest.raises(SupervisorError, match="backend error"):
        Supervisor(_AlwaysErrors(), metric="f1", max_retries=1).decide(
            data_summary="d", baseline=_baseline(), history=[]
        )


def test_stop_as_the_string_false_does_not_stop_the_run() -> None:
    # bool("false") is True — a weak model emitting the STRING "false" must not be read
    # as a request to stop. The brief is what matters; coerce by meaning.
    fake = _FakeLLM([
        ChatResponse(
            model="fake-model",
            tool_calls=[ToolCall(id="p", name="plan_next",
                                 arguments={"stop": "false", "title": "go", "brief": "next: try x"})],
        )
    ])
    d = Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[])
    assert d.stop is False
    assert d.brief == "next: try x"


def _scored_experiment(desc: str, score: float, code: str) -> Experiment:
    return Experiment(
        candidate=Candidate(description=desc, changes={"code": code}, rationale="r"),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id=desc,
            metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize"),
        ),
    )


@pytest.mark.parametrize(
    ("metric", "said"), [("f1", "f1=0.6132 via"), ("f1 of 1", "f1 of 1 = 0.6132 via")]
)
def test_brief_so_far_is_composed_from_the_carried_best_not_the_llm(metric: str, said: str) -> None:
    # a live run's supervisor claimed "PowerTransformer + threshold scored 0.6437"
    # when the real best was 0.6132 — the so-far slot must come from the record.
    prior = _scored_experiment(
        "imbalance weighting",
        0.6132,
        "from sklearn.preprocessing import OneHotEncoder\nenc = OneHotEncoder()",
    )
    fake = _FakeLLM([
        _plan(False, "tune", "so far: PowerTransformer scored 0.6437. next: hyperparameter-search: tune max_iter.")
    ])
    d = Supervisor(fake, metric=metric).decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.brief.startswith(f"so far: best {said}")
    assert "0.6437" not in d.brief  # the hallucinated score is discarded
    assert "OneHotEncoder" in d.brief  # the real carried components are stated
    assert d.brief.endswith("next: hyperparameter-search: tune max_iter.")


def test_brief_without_a_next_marker_is_wrapped_not_lost() -> None:
    prior = _scored_experiment("baseline", 0.57, "x = 1")
    fake = _FakeLLM([_plan(False, "encode", "target-encode the PaymentMethod column")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert "next: target-encode the PaymentMethod column" in d.brief
    assert d.brief.startswith("so far:")


def test_no_marker_with_a_hallucinated_so_far_is_stripped() -> None:
    # the model disobeys twice: no "next:" marker AND a hallucinated so-far claim.
    # The claim must not ride into the grounded brief inside the wrapped move.
    prior = _scored_experiment("baseline", 0.57, "x = 1")
    fake = _FakeLLM([_plan(False, "tune", "so far: PowerTransformer scored 0.99. tune max_iter")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert "0.99" not in d.brief
    assert d.brief.endswith("next: tune max_iter")
    assert d.brief.count("so far:") == 1  # only the harness-composed slot survives


def test_next_marker_matches_regardless_of_casing_and_spacing() -> None:
    prior = _scored_experiment("baseline", 0.57, "x = 1")
    for brief in ("SO FAR: junk 0.99. NEXT: tune max_iter.", "Next : tune max_iter."):
        fake = _FakeLLM([_plan(False, "t", brief)])
        d = Supervisor(fake, metric="f1").decide(
            data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
        )
        assert "0.99" not in d.brief
        assert "tune max_iter." in d.brief


def test_first_experiment_brief_passes_through_ungrounded() -> None:
    # experiment 1 has no history to ground against; the baseline brief is verbatim.
    fake = _FakeLLM([_plan(False, "baseline", "one-hot encode, median-impute, fit HGB.")])
    d = Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[])
    assert d.brief == "one-hot encode, median-impute, fit HGB."


def test_so_far_states_the_banked_config_and_searched_grid() -> None:
    # 4 of 5 residual duplicates came from re-briefing levers already embodied in
    # the best: the brief must state the incumbent's exact config and searched grid.
    code = (
        "param_grid = {'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]}\n"
        "search = GridSearchCV(HistGradientBoostingClassifier(random_state=42), param_grid)\n"
        "model = HistGradientBoostingClassifier(learning_rate=0.1, max_depth=3, max_iter=100)\n"
        "model.fit(Xa, ya)\n"
        "preds = (model.predict_proba(Xb)[:, 1] >= 0.43).astype(int)\n"
    )
    prior = _scored_experiment("grid winner", 0.626, code)
    fake = _FakeLLM([_plan(False, "next", "next: ensembling: stack the top models.")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert "final model: HistGradientBoostingClassifier(learning_rate=0.1, max_depth=3, max_iter=100)" in d.brief
    assert "decision threshold 0.43 already applied" in d.brief
    assert "already grid-searched: learning_rate/max_depth" in d.brief


def test_so_far_names_the_carried_decision_threshold_last_match_wins() -> None:
    # a stale initializer early in the code loses to the threshold actually applied
    # in the submit cell (last by construction).
    code = (
        "threshold = 0.5\n"
        "model = HistGradientBoostingClassifier().fit(Xa, ya)\n"
        "preds = (model.predict_proba(Xb)[:, 1] >= 0.35).astype(int)\n"
    )
    prior = _scored_experiment("threshold tuning", 0.61, code)
    fake = _FakeLLM([_plan(False, "next", "next: feature-selection: drop noisy one-hots.")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert "decision threshold 0.35" in d.brief
    assert "threshold 0.5" not in d.brief  # the stale initializer lost


def test_carried_threshold_resolves_the_applied_variable_not_a_sweep_literal() -> None:
    # run 16: briefs carried "0.4 already applied" scraped from sweep code while the
    # banked threshold was 0.2802 — the corrupted fact poisoned the whole run.
    from iterate.core.supervisor import _carried_threshold

    code = (
        "for t in [0.2, 0.4, 0.6]:\n"
        "    scores.append(f1_score(yb, (proba_b >= t).astype(int)))\n"
        "best_threshold = 0.2802\n"
        "preds = (model.predict_proba(Xh)[:, 1] >= best_threshold).astype(int)\n"
    )
    assert _carried_threshold(code) == "0.2802"


def test_carried_threshold_is_none_when_unresolvable() -> None:
    # a sweep-derived variable cannot be resolved statically: no fact > wrong fact.
    from iterate.core.supervisor import _carried_threshold

    code = (
        "best_threshold = thresholds[np.argmax(scores)]\n"
        "preds = (model.predict_proba(Xh)[:, 1] >= best_threshold).astype(int)\n"
    )
    assert _carried_threshold(code) is None


_RETUNE = "next: imbalance-or-threshold: tune the decision threshold on validation."


@pytest.mark.parametrize("cut", ["> 0.5", ">= 0.50", "> cut"])
def test_answers_cut_at_a_plain_half_hold_no_tuned_threshold(cut: str) -> None:
    """That is where predict() cuts, so tuning it is a new step."""
    from iterate.core.supervisor import _carried_threshold, _recommissions_banked_work

    code = (
        f"cut = 0.5\npreds = (model.predict_proba(Xh)[:, 1] {cut}).astype(int)\n"
        "pd.Series(preds).to_csv('predictions.csv', index=False, header=False)\n"
    )
    assert _carried_threshold(code) is None
    assert _recommissions_banked_work(_RETUNE, _scored_experiment("plain", 0.61, code)) is None


_WEIGHTED = (
    "model = HistGradientBoostingClassifier(class_weight='balanced').fit(Xa, ya)\n"
    "pd.Series(model.predict(Xh)).to_csv('predictions.csv', index=False, header=False)\n"
)
_WEIGHTED_AND_CUT = _WEIGHTED.replace("model.predict(Xh)", "model.predict_proba(Xh)[:, 1] > 0.31")


@pytest.mark.parametrize(
    "order",
    [
        "with class_weight='balanced' in place, tune the decision threshold on validation.",
        "class_weight='balanced' helped (0.4902 -> 0.7105), so now tune the decision threshold.",
        "tune the decision threshold of the class_weight='balanced' model.",
    ],
)
def test_a_threshold_on_top_of_the_bests_class_weights_is_a_new_step(order: str) -> None:
    """It is the other half of that lever. Once the best has both, the order is a repeat."""
    from iterate.core.supervisor import _recommissions_banked_work

    brief = f"next: imbalance-or-threshold: {order}"
    weighted = _scored_experiment("weights", 0.61, _WEIGHTED)
    assert _recommissions_banked_work(brief, weighted) is None
    both = _scored_experiment("weights and a threshold", 0.62, _WEIGHTED_AND_CUT)
    assert _recommissions_banked_work(brief, both) is not None
    again = "next: imbalance-or-threshold: train with class_weight='balanced'."
    assert "class_weight is already set" in str(_recommissions_banked_work(again, weighted))


@pytest.mark.parametrize(
    ("order", "again"),
    [
        ("use a tuned decision threshold instead of the default 0.5.", True),
        ("apply a validation-tuned threshold to the predicted probabilities.", True),
        ("replace the 0.5 cutoff with a decision threshold tuned on validation.", True),
        ("search the cut-off that gives the best f1.", True),
        ("search the threshold between 0.2 and 0.6 for the best f1.", True),
        ("wrap the model in TunedThresholdClassifierCV.", True),
        ("tune the decision threshold on a separate validation set.", True),
        ("optimize the threshold by the f1 for each threshold from 0.1 to 0.9.", True),
        ("tune the decision threshold, scoring f1 for each candidate on validation.", True),
        ("tune the decision threshold: compute f1 for every possible value.", True),
        ("tune the threshold by the f1 for each candidate.", True),
        ("tune the decision threshold on a separate, held-out part of the rows.", True),
        ("optimize the decision threshold per the precision-recall curve.", True),
        ("the last try was a duplicate, so re-tune the decision threshold on a finer grid.", True),
        ("tune the decision threshold with 5-fold CV, for each split take the best cutoff.", True),
        ("tune the per-split threshold and average it.", True),
        ("tune the decision threshold: for each of the 5 folds take the best cutoff.", True),
        ("duplicate the last try but re-tune the decision threshold.", True),
        ("duplicate minority rows, then tune the decision threshold.", False),
        ("train on duplicated churn rows, then re-tune the decision threshold.", False),
        ("the last try was a duplicate submission, so re-tune the decision threshold.", True),
        ("there are no duplicate rows, so re-tune the decision threshold.", True),
        ("duplicate every churner in the training folds, then tune the threshold.", False),
        ("lower the decision threshold to 0.2 to find more of the leavers.", False),
        ("fit with a focal loss and apply the same cutoff.", False),
        ("weight the leavers 3 to 1 and use the tuned threshold.", False),
        ("weight the leavers three times in the loss, using the same threshold rule.", False),
        ("set the weights to 1:4 instead of balanced.", False),
        ("calibrate the probabilities, then tune the threshold on them.", False),
        ("tune a separate threshold for each contract type.", False),
        ("tune one threshold per contract type.", False),
        ("tune one threshold for each value of Contract.", False),
        ("for each contract type, tune the decision threshold on its rows.", False),
        ("tune the decision threshold separately for each contract type.", False),
        ("fit a separate model for monthly contracts and tune its threshold.", False),
        ("train with a focal loss and apply the tuned threshold as before.", False),
        ("duplicate the leavers in the training part, then find the best threshold.", False),
        ("oversample the leavers and tune the threshold again.", False),
        ("train on a 1:1 sample of both labels, then use the best cutoff for it.", False),
        ("weight the leavers by sample_weight and tune the threshold anew.", False),
    ],
)
def test_an_order_to_find_the_best_threshold_again_is_a_repeat_and_another_one_is_not(
    order: str, again: bool
) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    best = _scored_experiment("weights and a threshold", 0.62, _WEIGHTED_AND_CUT)
    said = _recommissions_banked_work(f"next: imbalance-or-threshold: {order}", best)
    assert ("a tuned decision threshold (0.31)" in str(said)) is again
    assert (said is None) is not again


_MEASURES_A_THRESHOLD = (
    "probs = model.predict_proba(Xb)[:, 1]\n"
    "best_t = 0.5\n"
    "for t in np.arange(0.1, 0.9, 0.05):\n"
    "    if f1_score(yb, (probs > t).astype(int)) > best_f: best_t = t\n"
    "print(best_t, f1_score(yb, (probs > best_t).astype(int)))\n"
)


@pytest.mark.parametrize(
    ("answers", "applied"),
    [
        ("preds = model.predict(Xh)\n", None),
        ("preds = (model.predict_proba(Xh)[:, 1] > best_t).astype(int)\n", "tuned"),
        ("preds = with_threshold(model, Xh, best_t)\n", "tuned"),
        ("preds = FixedThresholdClassifier(model, threshold=best_t).predict(Xh)\n", "tuned"),
        ("Xh = Xh[Xh['tenure'] > 0]\npreds = model.predict(Xh)\n", None),
    ],
    ids=["plain predict", "the threshold", "a function", "a class", "another comparison"],
)
def test_a_threshold_that_the_answers_do_not_use_is_not_applied(
    answers: str, applied: str | None
) -> None:
    """It was found and printed, before or behind the answers, so applying it is a new step."""
    from iterate.core.supervisor import _carried_threshold, _recommissions_banked_work

    written = answers + "pd.Series(preds).to_csv('predictions.csv', index=False, header=False)\n"
    for code in (_MEASURES_A_THRESHOLD + written, written + _MEASURES_A_THRESHOLD):
        prior = _scored_experiment("weights", 0.61, code)
        assert _carried_threshold(code) == applied
        assert (_recommissions_banked_work(_RETUNE, prior) is None) is (applied is None)


_WRITES = "pd.Series({}).to_csv('predictions.csv', index=False, header=False)\n"


@pytest.mark.parametrize(
    ("code", "applied"),
    [
        (
            "cv = {t: f1_score(ya, oof >= t) for t in ths}\nbest_t = max(cv, key=cv.get)\n"
            "ph = m.predict_proba(Xh)[:, 1]\n" + _WRITES.format("(ph >= best_t).astype(int)"),
            "tuned",
        ),
        (
            "ph = m.predict_proba(Xh)[:, 1]\nout = (ph >= 0.4).astype(int)\n"
            + _WRITES.format("out")
            + "pl = lr.predict_proba(Xh)[:, 1]\nboth = (ph + pl) / 2\n"
            "out = (both >= 0.5).astype(int)\n" + _WRITES.format("out"),
            None,
        ),
        (
            "ph = m.predict_proba(Xh)[:, 1]\npl = lr.predict_proba(Xh)[:, 1]\n"
            "both = (ph + pl) / 2\n" + _WRITES.format("(both >= 0.45).astype(int)"),
            "0.45",
        ),
    ],
    ids=["code picked it", "the usual one, behind another", "of two models"],
)
def test_the_cutoff_told_is_the_one_the_answers_were_cut_at(code: str, applied: str | None) -> None:
    """A live run's best was told with 0.4, which belonged to a file it had written before, and
    another's was not told at all, for no line of the code holds the number."""
    from iterate.core.supervisor import _carried_threshold

    assert _carried_threshold(code) == applied


_WEIGHTED_FIT = "m = HGB(class_weight='balanced').fit(Xa, ya)\nph = m.predict_proba(Xh)[:, 1]\n"
_ON_ONE_SPLIT = "best_t = max(ths, key=lambda t: f1_score(yb, pb >= t))\n"
_ON_FOLDS = "best_t = max(ths, key=lambda t: f1_score(y, oof >= t))\n"
_BY_CODE = _WRITES.format("(ph >= best_t).astype(int)")
_TYPED = _WRITES.format("(ph >= 0.34).astype(int)")


@pytest.mark.parametrize(
    ("code", "order", "again"),
    [
        (_ON_ONE_SPLIT + _BY_CODE, "the threshold on out-of-fold probabilities", False),
        (_ON_ONE_SPLIT + _BY_CODE, "the threshold of the balanced model on OOF scores", False),
        (_ON_ONE_SPLIT + _BY_CODE, "the threshold on the validation rows", True),
        (_ON_ONE_SPLIT + _TYPED, "the threshold on out-of-fold probabilities", False),
        (_ON_FOLDS + _TYPED, "the threshold on out-of-fold probabilities", True),
        (_ON_FOLDS + _BY_CODE, "the threshold on out-of-fold probabilities", True),
    ],
)
def test_a_cutoff_picked_out_of_fold_is_a_new_step_unless_the_best_has_one(
    code: str, order: str, again: bool
) -> None:
    """Other rows give another number. Three live sessions found theirs so and typed it."""
    from iterate.core.supervisor import _recommissions_banked_work

    best = _scored_experiment("Balanced trees", 0.62, _WEIGHTED_FIT + code)
    said = _recommissions_banked_work(f"next: imbalance-or-threshold: tune {order}.", best)
    assert (said is not None) is again


@pytest.mark.parametrize("name", ["t", "pred", "thr"])
def test_a_threshold_with_a_short_name_is_looked_up_as_a_word(name: str) -> None:
    """Its name stands inside "predict" or "threshold" too."""
    from iterate.core.supervisor import _carried_threshold

    measured = f"{name} = 0.35\nprint(f1_score(yb, model.predict_proba(Xb)[:, 1] > {name}))\n"
    write = "pd.Series(answers).to_csv('predictions.csv', index=False, header=False)\n"
    plain = f"{measured}answers = model.predict(Xh)\n{write}"
    assert _carried_threshold(plain) is None
    cut = f"FixedThresholdClassifier(model, threshold={name}).predict"
    applied = plain.replace("model.predict(Xh)", f"{cut}(Xh)")
    probe = f"print((model.predict_proba(Xb)[:, 1] > 0.5).mean() > {name})\n"
    assert _carried_threshold(applied) == _carried_threshold(applied + probe) == "0.35"


@pytest.mark.parametrize(
    "answers",
    [
        "preds = (model.predict_proba(Xh)[:, 1] > best_t).astype(int)\n",
        "preds = FixedThresholdClassifier(model, threshold=best_t).predict(Xh)\n",
    ],
)
def test_a_threshold_probed_behind_the_answers_is_not_theirs(answers: str) -> None:
    from iterate.core.supervisor import _carried_threshold

    written = answers + "pd.Series(preds).to_csv('predictions.csv', index=False, header=False)\n"
    probe = "p2 = m2.predict_proba(Xb)[:, 1]\nprint(f1_score(yb, (p2 > 0.5).astype(int)))\n"
    assert _carried_threshold(_MEASURES_A_THRESHOLD + written + probe) == "tuned"


def _searches(*sets: str) -> str:
    """A best try's code whose threshold starts at 0.5 and is then set by these lines."""
    return "\n".join(
        [
            "best_f1 = 0",
            "best_t = 0.5",
            "for t in np.arange(0.1, 0.9, 0.05):",
            "    f1 = f1_score(yb, (probs >= t).astype(int))",
            *sets,
            "h_probs = model.predict_proba(Xh)[:, 1]",
            "h_preds = (h_probs >= best_t).astype(int)",
        ]
    )


@pytest.mark.parametrize(
    "sets",
    [
        ("    if f1 > best_f1:", "        best_f1 = f1", "        best_t = t"),
        ("    if f1 > best_f1: best_f1, best_t = f1, t",),
        ("    if f1 > best_f1: best_f1 = f1; best_t = t",),
        ("best_t, best_f1 = max(found, key=lambda pair: pair[1])",),
        ("best_t = float(grid[np.argmax(scores)])  # not 0.5",),
    ],
    ids=["a loop", "a pair on one line", "two on one line", "a pair from a list", "an argmax"],
)
def test_a_threshold_a_search_found_is_called_tuned_and_not_by_its_start_value(
    sets: tuple[str, ...],
) -> None:
    prior = _scored_experiment("threshold search", 0.61, _searches(*sets))
    fake = _FakeLLM(
        [
            _plan(False, "again", _RETUNE),
            _plan(False, "select", "next: feature-selection: drop noisy one-hots."),
        ]
    )

    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )

    assert d.brief == (
        "so far: best f1=0.6100 via 'threshold search' (a tuned decision threshold is already "
        "applied). next: feature-selection: drop noisy one-hots."
    )
    assert (
        "a tuned decision threshold is already applied in the carried best; re-tuning it "
        "re-produces the incumbent — name a different technique"
    ) in str(fake.calls[1][-1].content)


@pytest.mark.parametrize(
    "last", ["best_t = 0.2859", "best_t = 0.2859  # the loop's best"], ids=["plain", "a comment"]
)
def test_a_plain_threshold_written_after_a_search_keeps_its_number(last: str) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    code = _searches("    if f1 > best_f1:", "        best_t = t", last)
    prior = _scored_experiment("threshold search", 0.61, code)
    fake = _FakeLLM([_plan(False, "select", "next: feature-selection: drop noisy one-hots.")])

    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )

    assert "(decision threshold 0.2859 already applied)" in d.brief
    assert _recommissions_banked_work(_RETUNE, prior) == (
        "a tuned decision threshold (0.2859) is already applied in the carried best; re-tuning it "
        "re-produces the incumbent — name a different technique"
    )


def test_a_persistent_guard_violation_falls_back_to_an_untried_lever() -> None:
    # run 16 i7: the measured-lost guard fired, the model re-emitted the same lever
    # on the retry, and the known re-commission was accepted. Now the harness
    # composes a deterministic move from an untried class instead.
    best = _scored_experiment("baseline", 0.6254, "model = HGB().fit(Xa, ya)")
    lost = Experiment(
        candidate=Candidate(description="imbalance", changes={"code": "y"}, rationale="r"),
        target="t",
        hypothesis="so far: x. next: imbalance-or-threshold: set class_weight balanced.",
        status="completed",
        result=ExperimentResult(
            experiment_id="l",
            metrics=Metrics(values={"f1": 0.5965}, primary="f1", direction="maximize"),
        ),
    )
    same = "next: imbalance-or-threshold: apply class_weight balanced weighting."
    fake = _FakeLLM([_plan(False, "again", same), _plan(False, "again", same)])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[best, lost], carried_best=best
    )
    assert d.title.startswith("untried lever:")
    assert "class_weight" not in d.brief.split("next:", 1)[1].split("Known dead ends")[0]
    assert d.brief.startswith("so far:")  # the fallback move is grounded like any other


@pytest.mark.parametrize(
    ("metric", "said"), [("f1", "f1=0.5700 is"), ("f1 of 1", "f1 of 1 = 0.5700 is")]
)
def test_so_far_without_a_carried_best_states_the_bar_only(metric: str, said: str) -> None:
    # failures so far (or a cross-run history the coder does not hold): the so-far
    # slot must not claim a best the coder was never given.
    failed = Experiment(
        candidate=Candidate(description="broken", changes={"code": "x"}, rationale="r"),
        target="t",
        hypothesis="h",
        status="failed",
        result=ExperimentResult(experiment_id="f", error="boom"),
    )
    fake = _FakeLLM([_plan(False, "retry", "next: repair the NameError.")])
    d = Supervisor(fake, metric=metric).decide(
        data_summary="d", baseline=_baseline(), history=[failed]
    )
    assert d.brief.startswith(f"so far: baseline {said} the bar to beat; no carried best yet.")
    assert d.brief.endswith("next: repair the NameError.")


def test_history_marks_a_floor_banked_score_so_the_lever_is_not_credited() -> None:
    banked = Experiment(
        candidate=Candidate(
            description="gridsearch tuning",
            changes={
                "code": "GridSearchCV(HistGradientBoostingClassifier(), grid)",
                "cells": [
                    {"code": "GridSearchCV(...)", "source": "agent", "error": "timeout"},
                    {"code": "floor_submit()", "source": "fallback", "error": None},
                ],
            },
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": 0.61}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([_plan(False, "next", "next: try x")])
    Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[banked])
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "[floor: harness fallback submission" in sent


@pytest.mark.parametrize(
    "why",
    [
        "1 cell(s) ended Python; last: 'svm.fit(Xa, ya)'",
        "2 cell(s) timed out; last killed: 'search.fit(Xa, ya)'",
        "1 cell(s) errored; last: ValueError: could not convert string to float: 'Yes'",
    ],
)
def test_the_history_says_why_a_session_was_lost(why: str) -> None:
    from iterate.core.supervisor import _format_history

    error = f"code-gen contract: no predictions file produced ({why})"
    lost = _scored_experiment("svm", 0.5, "x = 1").model_copy(
        update={"result": ExperimentResult(experiment_id="f", error=f"{error}\nmore")}
    )
    assert _format_history([lost], "f1") == [f"- svm -> FAILED ({error})"]


def test_history_shows_components_to_the_supervisor() -> None:
    prior = Experiment(
        candidate=Candidate(
            description="logreg one-hot",
            changes={"code": "from sklearn.preprocessing import OneHotEncoder\nOneHotEncoder()"},
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": 0.55}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([_plan(False, "next", "try interactions")])
    Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[prior])
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "used: OneHotEncoder" in sent
    assert "f1=0.5500" in sent


def test_history_renders_digests_and_a_technique_scoreboard() -> None:
    from iterate.schemas.experiment import ExperimentDigest

    def _exp(desc: str, score: float, techs: list[str], digest: ExperimentDigest) -> Experiment:
        return Experiment(
            candidate=Candidate(description=desc, changes={"code": "x=1"}, rationale="r"),
            target="t", hypothesis="h", status="completed",
            result=ExperimentResult(
                experiment_id=desc,
                metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize"),
            ),
            digest=digest,
        )

    hist = [
        _exp("one-hot baseline", 0.55, ["OneHotEncoder"], ExperimentDigest(
            techniques=["OneHotEncoder", "HistGradientBoosting"], score=0.55,
            data_insights=["27% positive class"], what_helped=[], what_hurt=[],
            takeaway="Try target encoding on PaymentMethod.")),
        _exp("target encoding", 0.61, ["TargetEncoder"], ExperimentDigest(
            techniques=["TargetEncoder", "HistGradientBoosting"], score=0.61,
            what_helped=["target encoding: 0.55 -> 0.61"], what_hurt=[],
            data_insights=[], takeaway="Add an interaction feature.")),
    ]
    fake = _FakeLLM([_plan(False, "next", "build on target encoding")])
    Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=hist)
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    # the digests' insight reaches the supervisor
    assert "target encoding: 0.55 -> 0.61" in sent
    assert "next-idea: Add an interaction feature." in sent
    assert "27% positive class" in sent
    # the technique scoreboard surfaces the best score per technique
    assert "Technique scoreboard" in sent
    assert "TargetEncoder 0.6100" in sent


def test_lever_ledger_lists_tried_and_untried_classes() -> None:
    # one experiment used one-hot + class_weight + an interaction column; the ledger
    # must mark those classes tried and surface the rest as NOT yet tried.
    prior = Experiment(
        candidate=Candidate(
            description="baseline plus imbalance",
            changes={
                "code": (
                    "enc = OneHotEncoder()\n"
                    "model = RandomForestClassifier(class_weight='balanced')\n"
                    "X['tenure_per_charge'] = X['tenure'] / X['MonthlyCharges']\n"
                )
            },
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": 0.6}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([_plan(False, "next", "pull an untried lever")])
    Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[prior])
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "Levers tried:" in sent
    tried_line = next(ln for ln in sent.splitlines() if ln.startswith("Levers tried:"))
    tried, untried = tried_line.split("| Levers NOT yet tried:")
    assert "categorical-encoding" in tried
    assert "imbalance-or-threshold" in tried
    assert "interactions-or-ratios" in tried
    assert "numeric-transform" in untried  # never touched -> explicitly surfaced
    assert "ensembling" in untried


def test_baseline_rebrief_with_history_is_rejected_once_and_retried() -> None:
    # rung 1's trigger is "no history"; with experiments on record a baseline
    # rebuild duplicates a scored experiment (wasted an iteration in every live run).
    prior = _scored_experiment("first", 0.58, "x = 1")
    fake = _FakeLLM([
        _plan(False, "Baseline Model",
              "next: Baseline: one-hot encode categoricals, median-impute, fit HGB."),
        _plan(False, "tune", "next: hyperparameter-search: tune the learning rate."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "tune"  # the corrected second plan won
    assert len(fake.calls) == 2
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "BASELINE rung must NOT fire" in sent


@pytest.mark.parametrize(
    ("scored", "brief", "runs"),
    [
        (True, "next: baseline: one-hot, median-impute, HGB.", False),
        (True, "next: rebuild the baseline with a fixed seed.", False),
        (True, "next: preprocessing: encode the text columns and fit HGB.", False),
        (True, "next: refine-best: it beats the baseline by 0.06, so lower learning_rate.", True),
        (False, "next: repair: the baseline failed on the text columns, so encode them.", True),
        (False, "next: baseline: encode the text columns first, then fit HGB.", True),
    ],
    ids=[
        *("a rebuild", "with no tag", "by its title", "only named"),
        *("the repair of one that failed", "a second go"),
    ],
)
def test_only_a_baseline_that_was_scored_is_refused_a_second_time(
    scored: bool, brief: str, runs: bool
) -> None:
    prior = _scored_experiment("first", 0.58, "x = 1")
    if not scored:
        prior.result = ExperimentResult(experiment_id="f", error="could not convert 'Yes'")
    title = "Baseline Model" if "preprocessing" in brief else "Plan"
    plans = [_plan(False, title, brief), _plan(False, "tune", "next: tune the learning rate.")]
    fake = _FakeLLM(plans)
    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior]
    )
    assert decision.title == ("Plan" if runs else "tune")


def test_baseline_rebrief_on_the_last_attempt_falls_back_to_an_untried_lever() -> None:
    # with no retry budget left, a violating brief is not accepted anymore — the
    # harness composes a deterministic move from an untried class instead.
    prior = _scored_experiment("first", 0.58, "x = 1")
    fake = _FakeLLM([
        _plan(False, "Baseline Model", "next: Baseline: one-hot, median-impute, HGB.")
    ])
    d = Supervisor(fake, metric="f1", max_retries=0).decide(
        data_summary="d", baseline=_baseline(), history=[prior]
    )
    assert d.title.startswith("untried lever:")
    assert d.brief.startswith("so far:")


def test_a_lever_brief_that_mentions_the_baseline_is_not_rejected() -> None:
    prior = _scored_experiment("first", 0.58, "x = 1")
    fake = _FakeLLM([
        _plan(False, "weights",
              "next: imbalance-or-threshold: set class_weight balanced to beat the baseline.")
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior]
    )
    assert d.title == "weights"
    assert len(fake.calls) == 1  # accepted on the first attempt


def test_history_marks_a_duplicate_submission_so_the_lever_is_not_recredited() -> None:
    dup = Experiment(
        candidate=Candidate(
            description="threshold re-tune",
            changes={"code": "x = 1", "duplicate_submission": True},
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": 0.6173}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([_plan(False, "next", "next: try x")])
    Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[dup])
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "[duplicate submission of an earlier experiment" in sent


def _no_lines_on_earlier_tries(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Coder reads the dead ends in its brief, as every family does that is not on."""
    monkeypatch.setattr("iterate.core.earlier_tries.ON", frozenset())


def test_dead_ends_from_digests_reach_the_brief(monkeypatch: pytest.MonkeyPatch) -> None:
    # failure knowledge must reach the CODER: without it, sessions re-probed the
    # same rejected feature in 8 of 10 notebooks of a live run.
    from iterate.schemas.experiment import ExperimentDigest

    _no_lines_on_earlier_tries(monkeypatch)
    prior = _scored_experiment("imbalance", 0.61, "x = 1")
    with_digest = prior.model_copy(update={
        "digest": ExperimentDigest(
            techniques=["HistGradientBoosting"], score=0.61,
            what_hurt=["tenure*MonthlyCharges interaction: 0.62 -> 0.53",
                       "PowerTransformer on numerics: no change"],
            what_helped=[], data_insights=[], takeaway="t",
        ),
    })
    fake = _FakeLLM([_plan(False, "next", "next: feature-selection: drop noisy one-hots.")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[with_digest], carried_best=with_digest
    )
    assert "Known dead ends this run (do NOT retry):" in d.brief
    assert "tenure*MonthlyCharges" in d.brief
    assert "PowerTransformer" in d.brief


def test_dead_ends_are_capped_and_deduped() -> None:
    from iterate.core.supervisor import _dead_ends
    from iterate.schemas.experiment import ExperimentDigest

    def _with(hurts: list[str]) -> Experiment:
        e = _scored_experiment("e", 0.6, "x = 1")
        return e.model_copy(update={"digest": ExperimentDigest(
            techniques=[], score=0.6, what_hurt=hurts, what_helped=[],
            data_insights=[], takeaway="t")})

    hist = [_with(["alpha encoding trick: hurt"]),
            _with(["alpha encoding variant: hurt too", "bravo scaling probe: hurt"]),
            _with(["charlie binning probe: hurt", "delta stacking probe: hurt"])]
    line = _dead_ends(hist)
    assert line.count(";") == 2  # capped at 3 items
    # the RECURRING idea (alpha encoding, 2 occurrences via shared tokens) leads
    # and shows its latest phrasing; one-off ideas fill the remaining slots
    assert "alpha encoding variant" in line
    assert line.lower().count("alpha") == 1  # grouped, not listed twice


def test_recurring_dead_end_outlives_a_flood_of_one_offs() -> None:
    # live run: the pet dead idea was recorded early, then evicted by newer one-off
    # failures under a most-recent policy — and the re-probing resumed immediately.
    # Recurrence ranking must keep it on the list.
    from iterate.core.supervisor import _dead_ends
    from iterate.schemas.experiment import ExperimentDigest

    def _with(hurts: list[str]) -> Experiment:
        e = _scored_experiment("e", 0.6, "x = 1")
        return e.model_copy(update={"digest": ExperimentDigest(
            techniques=[], score=0.6, what_hurt=hurts, what_helped=[],
            data_insights=[], takeaway="t")})

    hist = [
        _with(["tenure_monthly interaction: 0.628 -> 0.623"]),
        _with(["gridsearch max_iter bump: lowered the val"]),
        _with(["polynomial expansion on tenure_monthly interaction: no gain"]),
        _with(["highcharge manual flag: 0.638 -> 0.603"]),
        _with(["usageintensity engineered column: NameErrors"]),
        _with(["robustscaler pass: no change"]),
    ]
    line = _dead_ends(hist)
    assert "tenure_monthly interaction" in line  # 2 occurrences -> sticks despite the flood


def _said_to_hurt(*notes: str) -> Experiment:
    return _scored_experiment("a try", 0.6, "x = 1").model_copy(
        update={"digest": ExperimentDigest(what_hurt=list(notes))}
    )


_ONLY_CRASHED = [
    "num_impuer variable: NameError during transition to log-transformed data.",
    "Cell 11 and 12: NameErrors due to inconsistent variable naming during holdout update.",
    "PowerTransformer (initial): Failed due to NotFittedError on a non-fitted instance",
    "XGBClassifier: XGBoostError on the text columns",
    "TargetEncoder (cell 15): Failed due to missing 'y' argument in fit_transform.",
    "PowerTransformer: failed due to unsupported 'random_state' argument in constructor",
    "VotingClassifier(predict_proba=True): Error due to incorrect parameter name.",
    "GradientBoostingClassifier: error due to unexpected keyword argument 'class_weight'",
    "TargetEncoder (cell 10): Failed due to 'target_col' argument error.",
    "using min_samples_leaf with uniform(0.1, 0.5): invalid parameter",
    "quantile binning: the wrong argument for n_bins",
    "Missing 'y' argument in TargetEncoder.fit_transform.",
    "Unexpected keyword argument 'cv_folds' in TargetEncoder.",
    "TargetEncoder.fit_transform() missing 1 required positional argument: 'y'",
    "TargetEncoder: failed, missing the 'y' argument in fit_transform",
]
_MEASURED_OR_UNSAID = [
    "TargetEncoder on city, once its TypeError was fixed: f1 0.61",
    "TargetEncoder on city, once its TypeError was fixed: rmse 426.7",
    "TargetEncoder on city, once its TypeError was fixed: 24310 -> 25120",
    "BaggingRegressor: 307.94 -> 324.25 (increased variance/error)",
    "a deeper grid: MeanSquaredError went up",
    "three instructions in the prompt failed to improve on the baseline",
    "SelectFromModel: Failed due to missing feature_importances_ attribute",
    "None of the ratio features helped",
    "Imputing missing values with the strategy='mean' parameter: worse than the median.",
    "An incorrect class weight parameter made recall worse.",
    "max_depth 12: worse, unexpected for this parameter",
]


@pytest.mark.parametrize("note", _ONLY_CRASHED)
def test_an_idea_that_only_crashed_is_no_dead_end(note: str) -> None:
    """It broke in the code and was never measured, so nothing says that it does not help."""
    from iterate.core.supervisor import _dead_ends

    assert _dead_ends([_said_to_hurt(note)]) == ""
    assert _dead_ends([_said_to_hurt("robustscaler pass: no change", note)]) == (
        "Known dead ends this run (do NOT retry): robustscaler pass: no change."
    )


@pytest.mark.parametrize("note", _MEASURED_OR_UNSAID)
def test_a_measured_loss_and_a_bare_failed_are_still_dead_ends(note: str) -> None:
    from iterate.core.supervisor import _dead_ends

    assert _dead_ends([_said_to_hurt(note)]) == (
        f"Known dead ends this run (do NOT retry): {note}."
    )


def test_a_note_tells_of_a_crash_only_with_an_error_and_no_score() -> None:
    from iterate.core.supervisor import crashed_never_measured

    assert [note for note in _ONLY_CRASHED if not crashed_never_measured(note)] == []
    assert [note for note in _MEASURED_OR_UNSAID if crashed_never_measured(note)] == []


@pytest.mark.parametrize(
    "note",
    [
        "None identified; PowerTransform successfully improved the score.",
        "None (Baseline run)",
        "none, every change raised f1 from 0.55 to 0.61",
    ],
)
def test_a_note_that_says_none_is_no_dead_end(note: str) -> None:
    from iterate.core.supervisor import _dead_ends

    assert _dead_ends([_said_to_hurt(note)]) == ""


def test_an_idea_that_crashed_and_also_lost_is_told_by_its_loss() -> None:
    """The crash still counts for the idea, so it stays ahead of ideas that lost once."""
    from iterate.core.supervisor import _dead_ends

    run = [
        _said_to_hurt("TargetEncoder on the city column: 0.62 -> 0.60"),
        _said_to_hurt("TargetEncoder on the city column: TypeError, missing argument 'y'"),
        _said_to_hurt("robustscaler pass: no change"),
        _said_to_hurt("polynomial expansion: no gain"),
        _said_to_hurt("quantile binning: no gain"),
    ]

    assert _dead_ends(run) == (
        "Known dead ends this run (do NOT retry): TargetEncoder on the city column: 0.62 -> 0.60; "
        "quantile binning: no gain; polynomial expansion: no gain."
    )


def test_no_digests_means_no_dead_ends_line(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_lines_on_earlier_tries(monkeypatch)
    prior = _scored_experiment("first", 0.58, "x = 1")
    fake = _FakeLLM([_plan(False, "next", "next: try x")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert "dead ends" not in d.brief


def _dup_experiment(brief_class: str) -> Experiment:
    return Experiment(
        candidate=Candidate(
            description="dup",
            changes={"code": "x = 1", "duplicate_submission": True},
            rationale="r",
        ),
        target="t",
        hypothesis=f"so far: x. next: {brief_class}: push it further.",
        status="completed",
        result=ExperimentResult(
            experiment_id="d",
            metrics=Metrics(values={"f1": 0.6}, primary="f1", direction="maximize"),
        ),
    )


def test_rebriefing_the_class_that_just_duplicated_is_rejected_once() -> None:
    # observed in two runs: the family that just no-opped got briefed again and
    # no-opped again. One corrective retry toward a different class.
    prev = _dup_experiment("hyperparameter-search")
    fake = _FakeLLM([
        _plan(False, "again", "next: hyperparameter-search: tune depth once more."),
        _plan(False, "encode", "next: categorical-encoding: target-encode PaymentMethod."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prev], carried_best=prev
    )
    assert d.title == "encode"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "DUPLICATE" in sent


def test_same_class_rebrief_is_fine_when_the_previous_was_not_a_duplicate() -> None:
    prev = _dup_experiment("hyperparameter-search")
    prev.candidate.changes.pop("duplicate_submission")  # a real, novel result
    fake = _FakeLLM([_plan(False, "again", "next: hyperparameter-search: tune depth once more.")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prev], carried_best=prev
    )
    assert d.title == "again"
    assert len(fake.calls) == 1  # accepted first time — refinement is legitimate


def test_different_class_after_a_duplicate_is_accepted() -> None:
    prev = _dup_experiment("hyperparameter-search")
    fake = _FakeLLM([_plan(False, "sel", "next: feature-selection: drop weak one-hots.")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prev], carried_best=prev
    )
    assert d.title == "sel"
    assert len(fake.calls) == 1


_BANKED_CODE = (
    "X_fe['Tenure_Monthly'] = X_fe['tenure'] * X_fe['MonthlyCharges']\n"
    "param_grid = {'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]}\n"
    "model = HistGradientBoostingClassifier(class_weight='balanced', learning_rate=0.1, max_depth=3)\n"
    "model.fit(Xa, ya)\n"
)


def test_briefing_class_weight_already_in_the_banked_model_is_rejected() -> None:
    # run 11 i3: the so-far line SAID class_weight was set; the move briefed it anyway.
    prior = _scored_experiment("best", 0.6264, _BANKED_CODE)
    fake = _FakeLLM([
        _plan(False, "again", "next: imbalance-or-threshold: set class_weight balanced on the model."),
        _plan(False, "encode", "next: categorical-encoding: target-encode PaymentMethod."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "encode"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "already set in the carried best" in sent


def test_rebriefing_the_already_searched_grid_is_rejected_but_a_new_dimension_passes() -> None:
    prior = _scored_experiment("best", 0.6264, _BANKED_CODE)
    # same grid re-briefed -> rejected, corrected plan wins
    fake = _FakeLLM([
        _plan(False, "again", "next: hyperparameter-search: tune learning_rate and max_depth."),
        _plan(False, "l2", "next: hyperparameter-search: search l2_regularization, a new dimension."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "l2"
    # a NEW dimension named up front -> accepted first time
    fake2 = _FakeLLM([_plan(False, "l2", "next: hyperparameter-search: search l2_regularization values.")])
    d2 = Supervisor(fake2, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d2.title == "l2"
    assert len(fake2.calls) == 1


def test_rung_labeled_grid_rebriefs_are_rejected_without_the_class_name() -> None:
    # run 12 i8/i9: the moves opened "refine-best:" (a ladder rung, not a lever
    # class) and sailed past a class-gated check while re-commissioning the
    # already-searched grid — one vaguely, one naming the exact searched params.
    prior = _scored_experiment("best", 0.6333, _BANKED_CODE)
    for move in (
        "next: refine-best: perform a deeper search on the GridSearchCV winner.",
        "next: refine-best: refine the search space for learning_rate and max_depth.",
    ):
        fake = _FakeLLM([
            _plan(False, "again", move),
            _plan(False, "enc", "next: categorical-encoding: frequency-encode PaymentMethod."),
        ])
        d = Supervisor(fake, metric="f1").decide(
            data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
        )
        assert d.title == "enc", move
        sent = "\n".join(m.content or "" for m in fake.calls[1])
        assert "already searched" in sent


_GRID = "param_grid = {'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]}\n"
_SEARCH = "search = GridSearchCV(HGB(), param_grid, cv=5).fit(Xa, ya)\n"
_CORRECTED = "param_grid_2 = {'max_iter': [100]}\nGridSearchCV(HGB(), param_grid_2).fit(Xa, ya)"
_RANDOM = "search = RandomizedSearchCV(HGB(), dists).fit(Xa, ya)"
_INLINE = f"search = GridSearchCV(\n    HGB(),\n    {_GRID.strip()},\n)\n"
_ANSWERS = "pd.Series(model.predict(Xh)).to_csv('predictions.csv', index=False)\n"


@pytest.mark.parametrize(
    ("cells", "searched"),
    [
        ([(_GRID + _SEARCH, {})], "learning_rate/max_depth"),
        ([(_GRID, {}), (_SEARCH, {})], "learning_rate/max_depth"),
        (
            [
                (_GRID + _SEARCH + "print(search.best_score)", {"error": "AttributeError: no"}),
                ("print(search.best_score_)", {}),
            ],
            "learning_rate/max_depth",
        ),
        ([(_GRID + "for n in param_grid['max_depth']: fit(n)", {})], "learning_rate/max_depth"),
        ([(_GRID + _SEARCH, {"timed_out": True})], None),
        ([(_GRID + _SEARCH, {"timed_out": True, "ended": True})], None),
        ([(_GRID + _SEARCH, {"error": "ValueError: Invalid parameter"})], None),
        ([(_GRID, {}), (_SEARCH, {"timed_out": True})], None),
        (
            [
                (_GRID + "search = GridSearchCV(HGB(), param_grid)", {}),
                ("search.fit(Xa, ya)", {"timed_out": True}),
                ("model = HGB().fit(Xa, ya)", {}),
            ],
            None,
        ),
        (
            [
                (_GRID + _SEARCH, {"error": "ValueError: Invalid parameter"}),
                (_CORRECTED, {}),
            ],
            "max_iter",
        ),
        (
            [(_GRID + _SEARCH, {"error": "ValueError: a word"}), ("Xa = coded\n" + _SEARCH, {})],
            "learning_rate/max_depth",
        ),
        (
            [
                (_RANDOM, {}),
                (_GRID + _SEARCH, {"timed_out": True}),
                ("print(search.best_params_)", {}),
            ],
            None,
        ),
        (
            [
                (_RANDOM, {}),
                (_GRID + "grid" + _SEARCH.removeprefix("search"), {"timed_out": True}),
                ("print(search.best_params_)", {}),
            ],
            None,
        ),
        (
            [(_GRID + "search = GridSearchCV(HGB(), param_grid)", {}), ("search.fit(Xa, ya)", {})],
            "learning_rate/max_depth",
        ),
        (
            [
                ("search = RandomizedSearchCV(HGB(), dists)", {}),
                ("search.fit(Xa, ya)", {}),
                (_GRID + _SEARCH, {"timed_out": True}),
            ],
            None,
        ),
        ([(_INLINE + "search.fit(Xa, ya)", {})], "learning_rate/max_depth"),
        ([(_INLINE.replace("\n", "") + ".fit(Xa, ya)", {})], "learning_rate/max_depth"),
        ([(_INLINE, {}), ("search.fit(Xa, ya)", {"timed_out": True})], None),
        ([(_INLINE + "search.fit(Xa, ya)", {"timed_out": True})], None),
        ([(_RANDOM, {}), (_GRID, {}), (_SEARCH, {"timed_out": True})], None),
        (
            [
                ("other" + _RANDOM.removeprefix("search"), {}),
                (_GRID + _SEARCH + "print(oops)", {"error": "NameError: oops"}),
                ("print(search.best_score_)", {}),
            ],
            "learning_rate/max_depth",
        ),
        (
            [
                (_GRID + "search = GridSearchCV(HGB(), param_grid)", {}),
                ("search.fit(Xa, ya)", {"timed_out": True}),
                (_RANDOM, {}),
                ("print(search.best_params_)", {}),
            ],
            None,
        ),
    ],
    ids=[
        *("it ran", "it ran in two cells", "its cell failed behind it", "a loop"),
        *("stopped", "Python ended", "it failed", "the grid stands, its search was stopped"),
        *("the search stands, its fit was stopped", "a second one ran"),
        *("its grid stands in a cell that failed", "another of its name ran", "another ran"),
        *("its fit in a cell of its own", "another one's fit in a cell of its own"),
        *("in the call, ran", "in the call on one line, ran"),
        *("in the call, its fit was stopped", "in the call, stopped"),
        *("another ran, the grid stands", "another ran, its cell failed behind it"),
        "another took its name",
    ],
)
def test_only_a_search_that_ran_to_its_end_counts_as_searched(
    cells: list[tuple[str, dict[str, Any]]], searched: str | None
) -> None:
    from iterate.core.supervisor import _so_far

    submit = "pd.Series(model.predict(Xh)).to_csv('predictions.csv', index=False)"
    prior = _scored_experiment("best", 0.62, "\n\n".join([*(c for c, _ in cells), submit]))
    prior.candidate.changes["cells"] = [
        {"code": code, "source": "agent", "error": None, "stdout": "", "timed_out": False, **how}
        for code, how in [*cells, (submit, {})]
    ]
    told = _so_far("f1", 0.57, prior).partition("already grid-searched: ")[2]
    assert told == (f"{searched})." if searched else "")
    names = (searched or "learning_rate/max_depth").replace("/", " and ")
    fake = _FakeLLM(
        [
            _plan(False, "search", f"next: hyperparameter-search: grid-search {names}, all of it."),
            _plan(False, "enc", "next: categorical-encoding: frequency-encode PaymentMethod."),
        ]
    )
    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert decision.title == ("enc" if searched else "search")


@pytest.mark.parametrize(
    ("grid", "order", "again"),
    [
        ("'max_iter': [100, 300], 'max_depth': [3, 5]", "n_estimators and max_depth", True),
        ("'n_estimators': [100, 300], 'max_depth': [3, 5]", "max_iter and max_depth", True),
        ("'max_iter': [100, 300], 'max_depth': [3, 5]", "n_estimators and max_bins", False),
        ("'max_bins': [63, 255], 'max_depth': [3, 5]", "n_estimators and max_depth", False),
    ],
)
def test_the_rounds_of_a_searched_grid_go_by_either_name(
    grid: str, order: str, again: bool
) -> None:
    """HistGradientBoosting has max_iter where the other boosters have n_estimators."""
    from iterate.core.supervisor import _recommissions_banked_work

    prior = _scored_experiment("best", 0.62, f"param_grid = {{{grid}}}\n{_SEARCH}")
    said = _recommissions_banked_work(f"next: hyperparameter-search: tune {order}.", prior)
    assert (said is not None) is again


@pytest.mark.parametrize("how", [{"timed_out": True}, {"error": "NameError: x"}])
@pytest.mark.parametrize(
    ("code", "counts", "ran"),
    [
        (_GRID + _SEARCH + _ANSWERS + "x", _GRID + _SEARCH + _ANSWERS, True),
        (_ANSWERS + _GRID + _SEARCH, _ANSWERS, False),
        (_GRID + _SEARCH, "", False),
    ],
    ids=["the search before the answers", "the answers before the search", "no answers"],
)
def test_a_search_in_the_lines_that_count_of_a_cut_cell_ran(
    how: dict[str, Any], code: str, counts: str, ran: bool
) -> None:
    from iterate.core.supervisor import _so_far

    prior = _scored_experiment("best", 0.62, code)
    lines = len(counts.splitlines())
    cut = {"code": code, "source": "agent", "error": None, "counts": lines, **how}
    prior.candidate.changes["cells"] = [{"code": "import numpy as np", "source": "agent"}, cut]
    told = "already grid-searched: learning_rate/max_depth" in _so_far("f1", 0.57, prior)
    assert told is ran


def test_a_threshold_refine_move_is_not_mistaken_for_a_grid_re_search() -> None:
    prior = _scored_experiment("best", 0.6333, _BANKED_CODE)
    fake = _FakeLLM([
        _plan(False, "thr", "next: refine-best: tune the decision threshold to finer values around 0.4.")
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "thr"
    assert len(fake.calls) == 1  # accepted first time


def test_carried_threshold_resolves_the_split_proba_idiom() -> None:
    # run 20 i2's actual carried code: predict_proba assigned to a variable, the
    # comparison on a LATER line — the same-line-only check returned None, dropped
    # the fact from the brief, and disarmed the re-tune guard.
    from iterate.core.supervisor import _carried_threshold

    code = (
        "probs_h = model.predict_proba(Xh_final)[:, 1]\n"
        "preds_h = (probs_h > 0.4).astype(int)\n"
        "pd.Series(preds_h).to_csv('predictions.csv', index=False, header=False)\n"
    )
    assert _carried_threshold(code) == "0.4"


def test_submit_components_exclude_null_probes_left_in_the_code() -> None:
    # run 20: PowerTransformer was probed, measured a no-op, excluded from the
    # submission — but the whole-code fingerprint still credited it and the next
    # brief said "keep ... with PowerTransformer".
    from iterate.core.supervisor import _submit_components

    code = (
        "num_imputer = SimpleImputer(strategy='median')\n"
        "Xa_num = pd.DataFrame(num_imputer.fit_transform(Xa_raw[num_cols]))\n"
        "pt = PowerTransformer()\n"
        "Xa_pt = pd.DataFrame(pt.fit_transform(Xa_num))  # probe: measured a no-op\n"
        "enc = OneHotEncoder(handle_unknown='ignore')\n"
        "Xa_cat = pd.DataFrame(enc.fit_transform(Xa_raw[cat_cols]))\n"
        "Xa = pd.concat([Xa_num, Xa_cat], axis=1)\n"
        "model = HistGradientBoostingClassifier(random_state=42)\n"
        "model.fit(Xa, ya)\n"
        "Xh_num = pd.DataFrame(num_imputer.transform(X_holdout[num_cols]))\n"
        "Xh_cat = pd.DataFrame(enc.transform(X_holdout[cat_cols]))\n"
        "Xh = pd.concat([Xh_num, Xh_cat], axis=1)\n"
        "pd.Series(model.predict(Xh)).to_csv('predictions.csv', index=False, header=False)\n"
    )
    components = _submit_components(code)
    assert "PowerTransformer" not in components
    assert "SimpleImputer" in components
    assert "OneHotEncoder" in components
    assert "HistGradientBoostingClassifier" in components


def test_the_fact_on_the_best_names_the_model_behind_its_answers() -> None:
    """A live run: the answers were a plain model's at a cut-off of 0.3, and each brief said that
    the classes were weighted, which a probe behind the answers had tried."""
    from iterate.core.supervisor import _recommissions_banked_work, _so_far

    code = (
        "model = HistGradientBoostingClassifier(random_state=42).fit(Xa, ya)\n"
        "ph = model.predict_proba(Xh)[:, 1]\n"
        "pd.Series((ph > 0.3).astype(int)).to_csv('predictions.csv', index=False)\n"
        "m2 = HistGradientBoostingClassifier(class_weight='balanced', random_state=42)\n"
        "print(f1_score(yb, m2.fit(Xa, ya).predict(Xb)))"
    )
    best = _scored_experiment("Plain baseline", 0.604, code)
    fact = _so_far("f1", 0.57, best)
    assert "final model: HistGradientBoostingClassifier(random_state=42);" in fact
    assert "class_weight" not in fact
    order = "next: imbalance-or-threshold: train with class_weight='balanced'."
    assert _recommissions_banked_work(order, best) is None


@pytest.mark.parametrize(
    "joined",
    [
        "v = VotingClassifier([('a', a), ('b', b)]).fit(Xa, ya)\np = v.predict(Xh)",
        "b.fit(Xa, ya)\np = (a.predict_proba(Xh) + b.predict_proba(Xh))[:, 1] > 1",
    ],
    ids=["a vote", "a blend by hand"],
)
def test_a_model_that_was_only_part_of_a_lost_vote_can_still_be_tried_alone(joined: str) -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    writes = "\npd.Series(p).to_csv('predictions.csv', index=False)"
    plain = "a = HistGradientBoostingClassifier(random_state=42).fit(Xa, ya)\n"
    best = _scored_experiment("Plain", 0.60, plain + "p = a.predict(Xh)" + writes)
    forest = "b = RandomForestClassifier(n_estimators=300)\n"
    lost = _scored_experiment("Together", 0.58, plain + forest + joined + writes)
    alone = _scored_experiment("Forest", 0.58, forest + "p = b.fit(Xa, ya).predict(Xh)" + writes)
    order = "next: model-swap: fit a RandomForestClassifier on the same features."
    assert _recommissions_a_measured_lost_technique(order, [best, lost], best) is None
    refused = _recommissions_a_measured_lost_technique(order, [best, alone], best)
    assert "'randomforest' was already measured" in str(refused)


def test_a_final_model_with_many_arguments_is_cut_in_the_brief_and_whole_for_the_guard() -> None:
    from iterate.core.supervisor import _recommissions_banked_work, _so_far

    many = "n_estimators=300, min_samples_leaf=2, max_features='sqrt', criterion='log_loss'"
    code = (
        f"model = RandomForestClassifier({many}, class_weight='balanced').fit(Xa, ya)\n"
        "pd.Series(model.predict(Xh)).to_csv('predictions.csv', index=False)"
    )
    best = _scored_experiment("Forest", 0.6, code)
    order = "next: imbalance-or-threshold: train with class_weight='balanced'."
    # Out of a dict no line says which model it is, so it is the last one made.
    picked = code.replace("model = Random", "models = {'forest': Random", 1)
    picked = picked.replace(").fit(Xa, ya)", ")}\nmodel = models['forest'].fit(Xa, ya)", 1)
    for each in (best, _scored_experiment("Forest", 0.6, picked)):
        fact = _so_far("f1", 0.57, each)
        assert f"final model: RandomForestClassifier({many}, ...)" in fact
        assert "class_weight is already set" in str(_recommissions_banked_work(order, each))


_BALANCED = (
    "a = HistGradientBoostingClassifier(class_weight='balanced').fit(Xa, ya)\n"
    "b = RandomForestClassifier(class_weight='balanced').fit(Xa, ya)\n"
)


@pytest.mark.parametrize(
    "answers",
    [
        "p = VotingClassifier([('a', a), ('b', b)], voting='soft').fit(Xa, ya).predict(X_holdout)",
        "p = BaggingClassifier(estimator=a, n_estimators=9).fit(Xa, ya).predict(X_holdout)",
        "p = CalibratedClassifierCV(a, cv=3).fit(Xa, ya).predict(X_holdout)",
        "pa = a.predict(X_holdout)\npb = b.predict(X_holdout)\np = (pa + pb) / 2",
        "s = {'class_weight': 'balanced'}\n"
        "p = ExtraTreesClassifier(**s).fit(Xa, ya).predict(X_holdout)",
    ],
    ids=["a vote", "a bag", "calibrated", "a blend on two lines", "settings by name"],
)
def test_the_weights_inside_a_best_are_not_ordered_again(answers: str) -> None:
    code = f"{_BALANCED}{answers}\npd.Series(p).to_csv('predictions.csv', index=False)"
    best = _scored_experiment("Joined", 0.64, code)
    order = "next: imbalance-or-threshold: train with class_weight='balanced' on the best pipeline."
    fake = _FakeLLM([_plan(False, "again", order), _plan(False, "encode", "next: target-encode x.")])
    decided = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[best], carried_best=best
    )
    assert decided.title == "encode"


@pytest.mark.parametrize("weights", ["class_weight='balanced'", "class_weight=None"])
def test_weights_that_the_best_does_not_have_can_be_ordered(weights: str) -> None:
    """The session tried them under the same name and left them again, or named none."""
    from iterate.core.supervisor import _recommissions_banked_work

    last = "max_iter=300" if "balanced" in weights else weights
    code = (
        f"model = HistGradientBoostingClassifier({weights}).fit(Xa, ya)\n"
        "print(f1_score(yb, model.predict(Xb)))\n"
        f"model = HistGradientBoostingClassifier({last}).fit(Xa, ya)\n"
        "pd.Series(model.predict(X_holdout)).to_csv('predictions.csv', index=False)"
    )
    order = "next: imbalance-or-threshold: train with class_weight='balanced' on the best pipeline."
    assert _recommissions_banked_work(order, _scored_experiment("Plain", 0.6, code)) is None


@pytest.mark.parametrize("behind", ["", ", with the settings its search found", ", then Isotonic"])
def test_a_long_final_model_keeps_what_stands_behind_it(behind: str) -> None:
    from iterate.core.supervisor import _named_model

    many = "n_estimators=500, max_features='sqrt', class_weight='balanced_subsample', "
    forest = f"RandomForestClassifier({many}random_state=42, n_jobs=-1){behind}"
    short = f"RandomForestClassifier({many}...){behind}"
    assert _named_model(forest) == short
    assert _named_model(f"{forest} or {forest}") == f"{short} or {short}"


@pytest.mark.parametrize(
    "answers",
    [
        "pa = a.predict(X_holdout)\npb = b.predict(X_holdout)\np = (pa + pb) / 2",
        "p = RandomForestClassifier().fit(a.predict(Xb), yb).predict(a.predict(X_holdout))",
        "p = (a if better else b).predict(X_holdout)",
    ],
    ids=["one of a blend", "a step behind a model", "one of two"],
)
def test_a_model_that_wrote_no_answers_alone_was_not_measured(answers: str) -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    write = "pd.Series(p).to_csv('predictions.csv', index=False)"
    best = _scored_experiment("Boosted", 0.62, "model = HistGradientBoostingClassifier()")
    lost = _scored_experiment("Both", 0.60, f"{_BALANCED}{answers}\n{write}")
    order = "next: model-swap: swap the estimator for a RandomForestClassifier."
    assert _recommissions_a_measured_lost_technique(order, [best, lost], best) is None


def test_carried_config_resolves_the_submit_path_estimator_not_the_last_constructor() -> None:
    # run 19 i3: the banked model was class_weight='balanced' but the LAST
    # constructor in the code was a plain probe — the corrupted so-far fact let the
    # brief re-commission the already-applied lever.
    from iterate.core.supervisor import _carried_config

    code = (
        "model = HistGradientBoostingClassifier(class_weight='balanced', random_state=42)\n"
        "model.fit(Xa, ya)\n"
        "probe = HistGradientBoostingClassifier(random_state=42)  # a later losing probe\n"
        "probe.fit(Xa, ya)\n"
        "preds = model.predict_proba(Xh)[:, 1]\n"
        "pd.Series((preds >= 0.28).astype(int)).to_csv('predictions.csv', index=False, header=False)\n"
    )
    config = _carried_config(code)
    assert config is not None
    assert "class_weight='balanced'" in config


def test_rebriefing_class_weight_is_rejected_even_when_a_probe_constructor_comes_last() -> None:
    # end-to-end: with the submit-path resolution, the class_weight guard fires.
    code = (
        "model = HistGradientBoostingClassifier(class_weight='balanced', random_state=42)\n"
        "model.fit(Xa, ya)\n"
        "probe = HistGradientBoostingClassifier(random_state=42)\n"
        "preds = model.predict_proba(Xh)[:, 1]\n"
    )
    prior = _scored_experiment("imbalance", 0.6140, code)
    fake = _FakeLLM([
        _plan(False, "again", "next: imbalance-or-threshold: train with class_weight balanced."),
        _plan(False, "enc", "next: categorical-encoding: frequency-encode PaymentMethod."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "enc"


def test_settled_dead_end_reasons_are_never_truncated() -> None:
    # run 19 i6's brief shipped "settled: its;" — the suffix must survive whole.
    from iterate.core.supervisor import _dead_ends
    from iterate.schemas.experiment import ExperimentDigest

    best = _scored_experiment("best", 0.6254, "x = 1")
    long_claim = (
        "HistGradientBoostingClassifier with class_weight balanced and a long tail "
        "of extra explanatory detail that overflows the per-item cap easily"
    )
    loser = _scored_experiment("lost", 0.6140, "x = 1").model_copy(update={
        "digest": ExperimentDigest(
            techniques=[], score=0.6140, what_helped=[long_claim],
            what_hurt=[], data_insights=[], takeaway="t"),
    })
    line = _dead_ends([best, loser])
    assert "settled: its holdout was 0.6140, not the best" in line  # intact suffix


def test_retuning_an_already_applied_threshold_is_rejected() -> None:
    # run 17 i2/i4: the banked best already applied a tuned threshold (0.2790); two
    # iterations burned on re-tuning it, each reproducing the incumbent exactly.
    code = (
        "best_threshold = 0.279\n"
        "preds = (model.predict_proba(Xh)[:, 1] >= best_threshold).astype(int)\n"
    )
    prior = _scored_experiment("baseline", 0.6247, code)
    fake = _FakeLLM([
        _plan(False, "again", "next: imbalance-or-threshold: refine the threshold sweep to finer steps."),
        _plan(False, "enc", "next: categorical-encoding: frequency-encode PaymentMethod."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "enc"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "already applied in the carried best" in sent


def test_keeping_the_threshold_as_context_does_not_trip_the_guard() -> None:
    # the like-for-like rule makes briefs SAY "keep the threshold" — context
    # mentions must pass (the run-14 over-blocking lesson).
    code = (
        "best_threshold = 0.279\n"
        "preds = (model.predict_proba(Xh)[:, 1] >= best_threshold).astype(int)\n"
    )
    prior = _scored_experiment("baseline", 0.6247, code)
    fake = _FakeLLM([
        _plan(False, "grid", "next: hyperparameter-search: search l2_regularization, keeping the 0.279 threshold.")
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "grid"
    assert len(fake.calls) == 1


def test_technique_scoreboard_skips_stamped_experiments() -> None:
    # run 17 i9: a duplicate's digest credited its techniques with the incumbent's
    # score — the scoreboard must not absorb stamped experiments.
    from iterate.schemas.experiment import ExperimentDigest

    real = _scored_experiment("winner", 0.6311, "x = 1").model_copy(update={
        "digest": ExperimentDigest(techniques=["GridSearchCV"], score=0.6311,
                                   what_helped=[], what_hurt=[], data_insights=[], takeaway="t"),
    })
    dup = _scored_experiment("dup", 0.6311, "x = 1")
    dup.candidate.changes["duplicate_submission"] = True
    dup = dup.model_copy(update={
        "digest": ExperimentDigest(techniques=["RandomForest"], score=0.6311,
                                   what_helped=[], what_hurt=[], data_insights=[], takeaway="t"),
    })
    fake = _FakeLLM([_plan(False, "next", "next: try x")])
    Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[real, dup], carried_best=real
    )
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "GridSearchCV 0.6311" in sent
    assert "RandomForest" not in sent.split("Technique scoreboard")[1].splitlines()[0]


def _digested(score: float, techniques: list[str], *, rmse: bool = False) -> Experiment:
    from iterate.schemas.experiment import ExperimentDigest

    exp = _rmse_experiment("e", score) if rmse else _scored_experiment("e", score, "x = 1")
    return exp.model_copy(update={"digest": ExperimentDigest(techniques=techniques, score=score)})


def test_on_a_lower_is_better_metric_the_scoreboard_keeps_each_techniques_lowest_score() -> None:
    from iterate.core.supervisor import _technique_table

    table = _technique_table(
        [_digested(5.30, ["HGB"], rmse=True), _digested(4.10, ["HGB"], rmse=True)], "rmse"
    )
    assert "HGB 4.1000 (x2)" in table
    assert "5.3000" not in table


def test_on_a_lower_is_better_metric_the_scoreboard_ranks_the_lowest_score_first() -> None:
    from iterate.core.supervisor import _technique_table

    table = _technique_table(
        [
            _digested(4.10, ["HGB"], rmse=True),
            _digested(3.80, ["RandomForest"], rmse=True),
            _digested(4.90, ["Ridge"], rmse=True),
        ],
        "rmse",
    )
    assert table.index("RandomForest") < table.index("HGB") < table.index("Ridge")


def test_on_a_higher_is_better_metric_the_scoreboard_keeps_and_ranks_the_highest() -> None:
    from iterate.core.supervisor import _technique_table

    table = _technique_table(
        [_digested(0.55, ["HGB"]), _digested(0.61, ["HGB"]), _digested(0.64, ["RandomForest"])],
        "f1",
    )
    assert "HGB 0.6100 (x2)" in table
    assert table.index("RandomForest") < table.index("HGB")


def test_rebriefing_an_engineered_feature_the_best_already_builds_is_rejected() -> None:
    # run 11 i6: the config compression dropped the feature set, so the supervisor
    # re-commissioned the incumbent's own Tenure_Monthly win.
    prior = _scored_experiment("best", 0.6264, _BANKED_CODE)
    fake = _FakeLLM([
        _plan(False, "again", "next: interactions-or-ratios: add the Tenure_Monthly interaction feature."),
        _plan(False, "sel", "next: feature-selection: drop weak one-hot columns."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "sel"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "'Tenure_Monthly' already exists" in sent


_LAPTOP_COLUMNS = (
    "out['Ram_GB'] = frame['Ram'].str.extract(r'(\\d+)').astype(float)\n"
    "out['Weight_kg'] = frame['Weight'].str.extract(r'([0-9.]+)').astype(float)\n"
    "out['Pixel_Count'] = out['Width'] * out['Height']\n"
    "touch = frame['Touchscreen'] == 'yes'\n"
    "param_grid = {'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]}\n"
    "model = HistGradientBoostingClassifier(class_weight='balanced').fit(Xa, ya)\n"
    "preds = (model.predict_proba(Xh)[:, 1] >= 0.28).astype(int)\n"
)


@pytest.mark.parametrize(
    "order",
    [
        "add a Ram_GB to Weight_kg ratio.",
        "add a Ram_GB-to-Weight_kg ratio.",
        "add a Ram_GB over Weight_kg ratio.",
        "add a Ram_GB-per-Weight_kg feature.",
        "add a Ram_GB × Weight_kg interaction.",  # noqa: RUF001
        "add Ram_GB x Weight_kg.",
        "add Ram_GB * Weight_kg.",
        "add `Ram_GB` / `Weight_kg`.",
        "add Ram_GB times Weight_kg.",
        "add Ram_GB divided by Weight_kg.",
        "add the ratio of Ram_GB to Weight_kg.",
        "add the ratio of Ram_GB over the weight.",
        "add the difference between Ram_GB and its median.",
        "add the interaction of Ram_GB with Weight_kg.",
        "add a Ram_GB and Weight_kg interaction.",
        "add Ram_GB per inch.",
        "add a Ram_GB_per_Inch column.",
        "add a Ram_GB_x_Inch column.",
        "add a Ram_GB_times_Inch column.",
        "add a Ram_GB_to_Weight_kg_ratio column.",
        "add a Ram_GB_x_Weight_kg_interaction.",
        "divide Ram_GB by Weight_kg.",
        "combine Ram_GB with Weight_kg.",
        "parsed Ram_GB helped, so keep the best pipeline and add a Ram_GB-to-Weight_kg ratio.",
        "target-encode Touchscreen.",
    ],
)
def test_a_feature_made_from_a_column_the_best_has_is_new(order: str) -> None:
    prior = _scored_experiment("best", 0.6264, _LAPTOP_COLUMNS)
    fake = _FakeLLM([_plan(False, "new", f"next: interactions-or-ratios: {order}")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "new"
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "order",
    [
        "add the Pixel_Count interaction feature.",
        "add Pixel_Count to capture interaction effects.",
        "add Pixel_Count = Width × Height.",  # noqa: RUF001
        "add Pixel_Count, width times height.",
        "create 'Pixel_Count' by multiplying Width and Height.",
        "add Cpu_Speed, Pixel_Count and Disk_Size.",
        "add Pixel_Count and another ratio.",
        "add the interaction of Pixel_Count to the best pipeline.",
        "Pixel_Count tells screens apart; add it to the best pipeline.",
        "keep the best pipeline (one-hot, boosting) and add Pixel_Count.",
        "keep the best pipeline with the Pixel_Count interaction added.",
        "keep the best pipeline + Pixel_Count.",
        "keep the best pipeline + Pixel_Count as an input of the model.",
        "the best model uses boosting. Add Pixel_Count to it; measure on validation.",
        "keep the best pipeline, adding Pixel_Count.",
        "keep adding Pixel_Count and its square.",
    ],
)
def test_a_feature_the_best_builds_is_refused_however_it_is_asked_for(order: str) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    prior = _scored_experiment("best", 0.6264, _LAPTOP_COLUMNS)
    assert _recommissions_banked_work(f"next: interactions-or-ratios: {order}", prior) == (
        "the engineered feature 'Pixel_Count' already exists in the carried best"
    )


@pytest.mark.parametrize(
    "order",
    [
        "add a Ram_GB to Weight_kg ratio.",
        "add the ratio of Ram_GB to the Weight_kg.",
        "add the interaction of Ram_GB with the Weight_kg.",
        "add a Ram_GB_per_Weight_kg_ratio.",
        "add Weight_kg × Ram_GB.",  # noqa: RUF001
    ],
)
def test_a_feature_made_from_two_columns_is_refused_once_the_best_builds_it(order: str) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    brief = f"next: interactions-or-ratios: {order}"
    without = _scored_experiment("best", 0.6264, _LAPTOP_COLUMNS)
    built = _LAPTOP_COLUMNS + "out['Power'] = out['Ram_GB'] / (out['Weight_kg'] + 0.1)\n"
    assert _recommissions_banked_work(brief, without) is None
    assert _recommissions_banked_work(brief, _scored_experiment("best", 0.6264, built)) == (
        "the engineered feature 'Power' already exists in the carried best"
    )


@pytest.mark.parametrize(
    "order",
    [
        "keep the best pipeline (Ram_GB, Pixel_Count) and target-encode Company.",
        "keep the Ram_GB + Pixel_Count pipeline and bag it.",
        "keep existing features (Ram_GB, Pixel_Count) and bag the model.",
        "keep everything else (Ram_GB, Pixel_Count) and bag the model.",
        "keep remaining columns (Ram_GB, Pixel_Count) and bag the model.",
        "keep the best pipeline (boosting with class_weight='balanced') and target-encode Company.",
        "keep the tuned threshold and target-encode Company.",
        "keep the best pipeline (grid-searched learning_rate, max_depth) and bag it.",
        "hyperparameter-search: keep the best pipeline (max_leaf_nodes=31) and raise the rounds.",
        "the current best model uses boosting with the 'Pixel_Count' feature; bag it.",
    ],
)
def test_what_a_brief_keeps_is_no_order_to_do_it_again(order: str) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    prior = _scored_experiment("best", 0.6264, _LAPTOP_COLUMNS)
    assert _recommissions_banked_work(f"next: refine-best: {order}", prior) is None


@pytest.mark.parametrize(
    ("order", "again"),
    [
        ("keep the best pipeline and train with class_weight balanced.", "class_weight is already"),
        ("keep the best pipeline + class_weight='balanced'.", "class_weight is already"),
        ("keep the best pipeline + class_weight='balanced' on the final model.", "class_weight is"),
        ("keep everything the same except set class_weight='balanced'.", "class_weight is already"),
        ("keep the best pipeline and refine the threshold sweep.", "a tuned decision threshold"),
        ("tune the decision threshold on validation.", "a tuned decision threshold"),
        ("re-tune the threshold in finer steps.", "a tuned decision threshold"),
        ("fine-tune the decision threshold.", "a tuned decision threshold"),
        ("keep the best pipeline and tune learning_rate and max_depth.", "a learning_rate/max"),
        ("keep grid-searching learning_rate.", "a learning_rate/max"),
    ],
)
def test_work_the_best_has_is_refused_after_a_word_on_what_stays(order: str, again: str) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    prior = _scored_experiment("best", 0.6264, _LAPTOP_COLUMNS)
    said = _recommissions_banked_work(f"next: refine-best: {order}", prior)
    assert said is not None
    assert said.startswith(again)


_CHANGE_BEGINS = (
    *(" and ", " but ", " then ", " so ", " while ", " with ", " plus ", " by ", " except "),
    *(" add ", " use "),
    *(" adding ", " applying ", " swapping ", " training ", " tuning ", " using "),
    *(", ", "; ", ": ", ". ", "\n", " + ", " - ", " \u2014 ", " \u2013 "),
)


@pytest.mark.parametrize(
    ("stays", "then"),
    [
        *(("keep", then) for then in _CHANGE_BEGINS),
        *((stays, " and ") for stays in ("keeping", "retain", "preserving", "maintain")),
    ],
)
def test_what_stays_ends_where_the_change_begins(stays: str, then: str) -> None:
    from iterate.core.supervisor import _ordered

    said = f"tune it, {stays} the best pipeline (boosting(lr=0.05), a ratio) at 0.35 cutoff"
    assert _ordered(f"{said}{then}the forest.") == f"tune it,  {then}the forest."


@pytest.mark.parametrize("then", [". ", ": ", "\n", " but ", " then ", " so ", " add ", " use "])
def test_what_the_best_uses_ends_where_the_change_begins(then: str) -> None:
    from iterate.core.supervisor import _ordered

    said = f"the best model uses np.log1p, a forest{then}the ratio; bag it."
    assert _ordered(said) == said


@pytest.mark.parametrize("word", ["a", "an", "the", "in", "on", "of", "to", "for", "as"])
def test_a_plus_behind_what_stays_begins_the_change_though_the_model_is_named(word: str) -> None:
    from iterate.core.supervisor import _ordered

    said = f"keep the best pipeline + price ratio {word} model"
    assert _ordered(said) == f"  + price ratio {word} model"


@pytest.mark.parametrize(
    ("move", "ordered"),
    [
        ("keep the log target and 0.35 threshold; bag it.", " ; bag it."),
        ("keep the log target and the 0.35 threshold; bag it.", " ; bag it."),
        ("keep the log target + forest pipeline; bag it.", " ; bag it."),
        ("bag it, keeping the log target", "bag it,  "),
        ("the best model uses the log, a forest; bag it.", "the  ; bag it."),
        ("the best model uses np.log1p; bag it.", "the  ; bag it."),
        ("the best model uses the log, a forest", "the best model uses the log, a forest"),
        ("keep the best pipeline (one-hot and bag it.", "keep the best pipeline (one-hot and bag it."),
    ],
    ids=[
        *("a number after and", "the number after and", "a plus before the noun", "at the end"),
        *("the best uses", "a dot in a name", "the best uses, no end told", "a bracket left open"),
    ],
)
def test_only_what_a_brief_says_stays_is_left_out_of_its_order(move: str, ordered: str) -> None:
    from iterate.core.supervisor import _ordered

    assert _ordered(move) == ordered


_BUILT = (
    "out['FamilySize'] = out['SibSp'] + out['Parch']\n"
    "param_grid = {'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]}\n"
    "model = HistGradientBoostingClassifier(class_weight='balanced').fit(Xa, ya)\n"
)
_TUNED_BEST = _BUILT + _searches("    if f1 > best_f1: best_f1, best_t = f1, t")


@pytest.mark.parametrize(
    "move",
    [
        "feature-selection: keep the best pipeline with its tuned decision threshold, drop gender.",
        "numeric-transform: keep the tuned threshold with the weights and take the log of tenure.",
        "model-swap: swap in a CatBoost model and tune the decision threshold for it.",
        "feature-selection: the target is imbalanced (73/27), so drop the weakest columns.",
        "ensembling: weigh the balanced booster at 0.7 against a RandomForest.",
        "categorical-encoding: use TargetEncoder on City to improve balanced_accuracy.",
        "feature-selection: learning_rate and max_depth were searched, so drop gender.",
        "categorical-encoding: a grid over the smoothing of a TargetEncoder on City.",
        "hyperparameter-search: tune max_leaf_nodes on the pipeline that has FamilySize.",
        "categorical-encoding: target-encode FamilySize instead of leaving it a number.",
        "refine-best: the target is imbalanced, so calibrate the model for balanced accuracy.",
    ],
)
def test_a_guard_on_repeats_judges_only_a_brief_on_its_own_lever(move: str) -> None:
    """The best has class weights, a tuned threshold, a searched grid and FamilySize."""
    from iterate.core.supervisor import _recommissions_banked_work

    prior = _scored_experiment("best", 0.62, _TUNED_BEST)
    assert _recommissions_banked_work(f"next: {move}", prior) is None


@pytest.mark.parametrize(
    ("move", "again"),
    [
        ("train with class_weight balanced.", "class_weight is already set"),
        ("weigh the classes, balanced by their share.", "class_weight is already set"),
        ("tune the decision threshold on validation.", "a tuned decision threshold is already"),
        ("search learning_rate and max_depth once more.", "a learning_rate/max_depth grid was"),
        ("add FamilySize.", "the engineered feature 'FamilySize' already exists"),
        ("add FamilySize to the already encoded table.", "the engineered feature 'FamilySize'"),
        ("add FamilySize since SibSp is already there.", "the engineered feature 'FamilySize'"),
        ("tune the decision threshold that is already applied.", "a tuned decision threshold is"),
    ],
)
def test_a_guard_on_repeats_judges_a_brief_that_names_no_lever(move: str, again: str) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    said = _recommissions_banked_work(
        f"next: refine-best: {move}", _scored_experiment("best", 0.62, _TUNED_BEST)
    )
    assert said is not None
    assert said.startswith(again)


@pytest.mark.parametrize(
    "move",
    [
        "keep the best pipeline with its tuned decision threshold and oversample the churners.",
        "the best applies a tuned decision threshold, so undersample the majority class.",
        "the best has its threshold tuned on validation, so undersample the majority class.",
        "instead of re-tuning the threshold, raise the sample_weight of the churners to 3.",
        "the target is imbalanced (73/27), so oversample the churners.",
        "swap in a BalancedRandomForestClassifier, which samples each tree evenly.",
    ],
)
def test_what_the_best_has_is_no_order_to_do_it_again_on_the_same_lever(move: str) -> None:
    from iterate.core.supervisor import _recommissions_banked_work

    prior = _scored_experiment("best", 0.62, _TUNED_BEST)
    assert _recommissions_banked_work(f"next: imbalance-or-threshold: {move}", prior) is None


_WEIGHTED_BEST = _BUILT + (
    "pd.Series(model.predict(Xh)).to_csv('predictions.csv', index=False, header=False)\n"
)
_AGAIN_WEIGHTS = "next: imbalance-or-threshold: train with class_weight balanced."


@pytest.mark.parametrize(
    ("best", "first", "second"),
    [
        (
            _WEIGHTED_BEST,
            _AGAIN_WEIGHTS,
            "imbalance-or-threshold: class_weight is already set, so tune the decision threshold.",
        ),
        (
            _TUNED_BEST,
            _RETUNE,
            "feature-selection: the carried best already applies a tuned decision threshold, so "
            "keep it and drop gender.",
        ),
        (
            _TUNED_BEST,
            _AGAIN_WEIGHTS,
            "numeric-transform: class_weight is already set in the carried best, so keep it and "
            "take the log of tenure.",
        ),
        (
            _TUNED_BEST,
            "next: hyperparameter-search: grid-search learning_rate and max_depth.",
            "hyperparameter-search: learning_rate and max_depth were already grid-searched, so "
            "search l2_regularization.",
        ),
        (
            _TUNED_BEST,
            "next: interactions-or-ratios: add FamilySize.",
            "interactions-or-ratios: FamilySize already exists (SibSp, Parch), so add an Age bin.",
        ),
        (
            _TUNED_BEST,
            "next: model-swap: try a RandomForest.",
            "model-swap: RandomForest was already measured (0.5800), so try an ExtraTrees forest.",
        ),
    ],
    ids=["weights", "a threshold", "weights, another lever", "a grid", "a column", "a lost model"],
)
def test_a_second_plan_may_give_the_reason_the_first_was_sent_back_for(
    best: str, first: str, second: str
) -> None:
    prior = _scored_experiment("best", 0.62, best)
    lost = _scored_experiment("forest", 0.58, "x = 1").model_copy(
        update={"hypothesis": "so far: x. next: model-swap: swap in a RandomForest."}
    )
    fake = _FakeLLM([_plan(False, "again", first), _plan(False, "new", f"next: {second}")])
    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior, lost], carried_best=prior
    )
    assert len(fake.calls) == 2
    assert decision.title == "new"


def test_novel_moves_pass_the_banked_guard_untouched() -> None:
    prior = _scored_experiment("best", 0.6264, _BANKED_CODE)
    fake = _FakeLLM([_plan(False, "enc", "next: categorical-encoding: frequency-encode PaymentMethod.")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "enc"
    assert len(fake.calls) == 1


def test_a_measured_lost_technique_is_not_silently_recommissioned() -> None:
    # run 13 i3: class_weight was measured fairly in i2 (0.6002, lost to 0.6251)
    # and re-briefed verbatim — the loss was invisible to the so-far facts.
    best = _scored_experiment("baseline", 0.6251, "model = HGB().fit(Xa, ya)")
    lost = Experiment(
        candidate=Candidate(description="imbalance", changes={"code": "x"}, rationale="r"),
        target="t",
        hypothesis="so far: x. next: imbalance-or-threshold: set class_weight balanced.",
        status="completed",
        result=ExperimentResult(
            experiment_id="l",
            metrics=Metrics(values={"f1": 0.6002}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([
        _plan(False, "again", "next: imbalance-or-threshold: use class_weight balanced weighting."),
        _plan(False, "enc", "next: categorical-encoding: frequency-encode PaymentMethod."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[best, lost], carried_best=best
    )
    assert d.title == "enc"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "already measured this run" in sent
    assert "0.6002" in sent


def test_class_names_and_so_far_facts_do_not_trip_the_lost_guard() -> None:
    # run 14 over-fire: 'imbalance-or-threshold' (the class name the prompt requires)
    # and the so-far's "decision threshold 0.4 already applied" both contain the
    # 'threshold' marker — only TECHNIQUE mentions in the move part may count.
    best = _scored_experiment("baseline", 0.6251, "model = HGB().fit(Xa, ya)")
    lost = Experiment(
        candidate=Candidate(description="enc", changes={"code": "x"}, rationale="r"),
        target="t",
        # a grounded hypothesis whose SO-FAR mentions threshold, but whose move is
        # target encoding — this experiment never measured a threshold technique
        hypothesis=(
            "so far: best f1=0.6251 via 'b' (decision threshold 0.4 already applied). "
            "next: categorical-encoding: target-encode PaymentMethod."
        ),
        status="completed",
        result=ExperimentResult(
            experiment_id="l",
            metrics=Metrics(values={"f1": 0.60}, primary="f1", direction="maximize"),
        ),
    )
    # the new move names the CLASS (containing 'threshold') but its technique is
    # class_weight — no prior class_weight loss exists, so no rejection
    fake = _FakeLLM([
        _plan(False, "w", "next: imbalance-or-threshold: set class_weight balanced on the model.")
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[best, lost], carried_best=best
    )
    assert d.title == "w"
    assert len(fake.calls) == 1  # accepted first time


def test_refining_the_winning_technique_is_not_blocked_by_the_lost_guard() -> None:
    # only strictly-losing priors count: re-refining the winner stays legitimate.
    best = Experiment(
        candidate=Candidate(description="thr", changes={"code": "x"}, rationale="r"),
        target="t",
        hypothesis="so far: x. next: imbalance-or-threshold: tune the threshold.",
        status="completed",
        result=ExperimentResult(
            experiment_id="b",
            metrics=Metrics(values={"f1": 0.62}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([_plan(False, "finer", "next: imbalance-or-threshold: tune the threshold finer.")])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[best], carried_best=best
    )
    assert d.title == "finer"
    assert len(fake.calls) == 1


def _rmse_experiment(desc: str, score: float, hypothesis: str = "h", code: str = "x") -> Experiment:
    return Experiment(
        candidate=Candidate(description=desc, changes={"code": code}, rationale="r"),
        target="t",
        hypothesis=hypothesis,
        status="completed",
        result=ExperimentResult(
            experiment_id=desc,
            metrics=Metrics(values={"rmse": score}, primary="rmse", direction="minimize"),
        ),
    )


_FOREST_HYPOTHESIS = "so far: x. next: model-swap: swap the estimator for RandomForestRegressor."
_FOREST_REBRIEF = "next: model-swap: try a RandomForest with 500 trees."


def test_on_a_lower_is_better_metric_a_technique_that_lost_is_refused() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    best = _rmse_experiment("best", 4.10)
    lost = _rmse_experiment("rf", 4.90, _FOREST_HYPOTHESIS)
    reason = _recommissions_a_measured_lost_technique(_FOREST_REBRIEF, [best, lost], best)
    assert reason is not None
    assert "4.9000" in reason
    assert "4.1000" in reason


def test_on_a_lower_is_better_metric_a_technique_that_won_is_not_called_a_loser() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    best = _rmse_experiment("best", 4.10)
    earlier_win = _rmse_experiment("rf", 3.80, _FOREST_HYPOTHESIS)
    assert (
        _recommissions_a_measured_lost_technique(_FOREST_REBRIEF, [earlier_win, best], best) is None
    )


def test_an_rmse_run_refuses_a_rebrief_of_the_technique_that_lost() -> None:
    best = _rmse_experiment("best", 4.10)
    lost = _rmse_experiment("rf", 4.90, _FOREST_HYPOTHESIS)
    fake = _FakeLLM(
        [
            _plan(False, "again", _FOREST_REBRIEF),
            _plan(False, "enc", "next: categorical-encoding: frequency-encode the brand column."),
        ]
    )
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"rmse": 5.20}, primary="rmse", direction="minimize"),
    )
    d = Supervisor(fake, metric="rmse").decide(
        data_summary="d", baseline=baseline, history=[best, lost], carried_best=best
    )
    assert d.title == "enc"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "already measured this run" in sent
    assert "4.9000" in sent


_BOOSTING_HYPOTHESIS = (
    "so far: x. next: model-swap: swap the estimator for GradientBoostingRegressor."
)
_BOOSTING_REBRIEF = (
    "next: model-swap: keep GradientBoostingRegressor and raise n_estimators to 600."
)


def test_a_technique_the_best_itself_submitted_is_not_refused_as_a_lost_one() -> None:
    lost = _rmse_experiment(
        "gb", 318.33, _BOOSTING_HYPOTHESIS, "model = GradientBoostingRegressor().fit(Xa, ya)"
    )
    best = _rmse_experiment(
        "gb tuned", 298.23, code="model = GradientBoostingRegressor(n_estimators=300).fit(Xa, ya)"
    )
    fake = _FakeLLM(
        [
            _plan(False, "more trees", _BOOSTING_REBRIEF),
            _plan(False, "enc", "next: categorical-encoding: frequency-encode the brand column."),
        ]
    )
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"rmse": 411.89}, primary="rmse", direction="minimize"),
    )
    d = Supervisor(fake, metric="rmse").decide(
        data_summary="d", baseline=baseline, history=[lost, best], carried_best=best
    )
    assert d.title == "more trees"
    assert len(fake.calls) == 1


def test_a_lost_technique_the_best_only_probed_is_still_refused() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    best = _rmse_experiment(
        "gb",
        4.10,
        code=(
            "probe = RandomForestRegressor(n_estimators=50).fit(Xa, ya)\n"
            "model = GradientBoostingRegressor(n_estimators=300)\n"
            "model.fit(Xa, ya)\n"
            "preds = model.predict(Xh)\n"
        ),
    )
    lost = _rmse_experiment("rf", 4.90, _FOREST_HYPOTHESIS)
    reason = _recommissions_a_measured_lost_technique(_FOREST_REBRIEF, [best, lost], best)
    assert reason is not None
    assert "'randomforest'" in reason


_LAPTOP_BEST = (
    'ct = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats)])\n'
    "model = make_pipeline(ct, GradientBoostingRegressor(n_estimators=300))\n"
    "model.fit(Xa, ya)\n"
    'pd.DataFrame({"pred": model.predict(Xh)}).to_csv("predictions.csv", index=False)\n'
)


def test_an_encoder_the_best_submitted_is_not_refused_as_a_lost_one() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    lost = _rmse_experiment(
        "ohe", 426.74, "so far: x. next: categorical-encoding: one-hot with OneHotEncoder."
    )
    best = _rmse_experiment("gb", 298.23, code=_LAPTOP_BEST)
    brief = "next: categorical-encoding: keep the OneHotEncoder and set min_frequency=20."
    assert _recommissions_a_measured_lost_technique(brief, [lost, best], best) is None


def test_a_lost_technique_probed_beside_the_submission_is_still_refused() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    probe = "probe = RandomForestRegressor(n_estimators=50).fit(Xa, ya)\n"
    best = _rmse_experiment("gb", 4.10, code=probe + _LAPTOP_BEST)
    lost = _rmse_experiment("rf", 4.90, _FOREST_HYPOTHESIS)
    reason = _recommissions_a_measured_lost_technique(_FOREST_REBRIEF, [best, lost], best)
    assert reason is not None
    assert "'randomforest'" in reason


def test_a_closing_print_does_not_hide_the_encoder_the_best_submitted() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    lost = _rmse_experiment(
        "ohe", 426.74, "so far: x. next: categorical-encoding: one-hot with OneHotEncoder."
    )
    code = _LAPTOP_BEST + 'print("Predictions saved to predictions.csv")\n'
    best = _rmse_experiment("gb", 298.23, code=code)
    brief = "next: categorical-encoding: keep the OneHotEncoder and set min_frequency=20."
    assert _recommissions_a_measured_lost_technique(brief, [lost, best], best) is None


def test_a_probe_whose_variable_is_named_predictions_is_not_held() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    probe = (
        "probe = RandomForestRegressor(n_estimators=50).fit(Xa, ya)\n"
        "predictions = probe.predict(Xv)\n"
    )
    best = _rmse_experiment("gb", 4.10, code=probe + _LAPTOP_BEST)
    lost = _rmse_experiment("rf", 4.90, _FOREST_HYPOTHESIS)
    reason = _recommissions_a_measured_lost_technique(_FOREST_REBRIEF, [best, lost], best)
    assert reason is not None
    assert "'randomforest'" in reason


_LOG_BEST = (
    "probe = RandomForestRegressor(n_estimators=50).fit(Xa, ya)\n"
    "scaled = PowerTransformer().fit_transform(Xa)\n"
    "Xa['kg_ratio'] = Xa['weight'] / Xa['inches']\n"
    "threshold = 0.35\n"
    "model = GradientBoostingRegressor(n_estimators=300).fit(Xa, np.log1p(ya))\n"
    "pd.Series(np.expm1(model.predict(Xh))).to_csv('predictions.csv', index=False)\n"
)


def _lost_to_the_log_best(*orders: str) -> tuple[list[Experiment], Experiment]:
    """The tries that ran these orders and lost, and the best they lost to: boosting on the log
    of the price, with a forest and a power transform it only probed."""
    best = _rmse_experiment("log", 169.05, code=_LOG_BEST)
    lost = [_rmse_experiment(o, 178.08, f"so far: x. next: {o}") for o in orders]
    return [*lost, best], best


@pytest.mark.parametrize(
    "order",
    [
        "ensembling: keep the best pipeline (boosting, log1p target) and average 5 bootstrap fits.",
        "ensembling: bag 7 boosting models, averaging their log1p predictions before expm1.",
        "feature-selection: keep the best pipeline (kg ratio, log1p target) and drop laptop_ID.",
        "feature-selection: drop laptop_ID, keeping the best features and 0.35 threshold.",
    ],
)
def test_what_the_best_does_or_a_brief_keeps_is_no_retry_of_a_lost_try(order: str) -> None:
    """The three lost tries named the log, the cutoff and the ratio."""
    history, best = _lost_to_the_log_best(
        "numeric-transform: apply a log1p transformation to the price.",
        "imbalance-or-threshold: tune the decision threshold.",
        "interactions-or-ratios: add a price ratio.",
    )
    fake = _FakeLLM([_plan(False, "goes on", f"next: {order}")])
    d = Supervisor(fake, metric="rmse").decide(
        data_summary="d",
        baseline=ExperimentResult(
            experiment_id="b",
            metrics=Metrics(values={"rmse": 220.62}, primary="rmse", direction="minimize"),
        ),
        history=history,
        carried_best=best,
    )
    assert d.title == "goes on"
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    ("order", "refused"),
    [
        ("model-swap: keep the RandomForest and raise n_estimators to 600.", "randomforest"),
        ("model-swap: keep the best RandomForest and raise n_estimators.", "randomforest"),
        ("numeric-transform: keep the best pipeline and add a PowerTransformer.", "powertransformer"),
        ("numeric-transform: keep the best pipeline + a PowerTransformer.", "powertransformer"),
        ("numeric-transform: keep the best pipeline, add a PowerTransformer.", "powertransformer"),
        ("imbalance-or-threshold: keep the best pipeline with a finer threshold.", "threshold"),
        ("imbalance-or-threshold: keep tuning the threshold in finer steps.", "threshold"),
        ("imbalance-or-threshold: keep lowering the threshold.", "threshold"),
        (
            "numeric-transform: the best model uses boosting. Try a PowerTransformer; compare.",
            "powertransformer",
        ),
        ("categorical-encoding: keep the OrdinalEncoder and add Cpu to it.", "ordinalencoder"),
    ],
    ids=[
        *("a forest it only probed", "called the best", "ordered after it", "with a plus"),
        *("after a comma", "with a new one", "keep tuning", "keep lowering", "the next sentence"),
        "the best has none",
    ],
)
def test_a_lost_technique_is_refused_beside_a_word_on_what_stays(order: str, refused: str) -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    history, best = _lost_to_the_log_best(
        "model-swap: swap the estimator for RandomForestRegressor.",
        "numeric-transform: apply a PowerTransformer.",
        "imbalance-or-threshold: tune the decision threshold.",
        "categorical-encoding: use an OrdinalEncoder.",
    )
    assert _recommissions_a_measured_lost_technique(f"next: {order}", history, best) == (
        f"'{refused}' was already measured this run (holdout 178.0800, did not beat 169.0500); "
        "pick a different technique"
    )


@pytest.mark.parametrize(
    ("order", "refused"),
    [
        ("feature-selection: keep the OrdinalEncoder and drop laptop_ID.", None),
        ("feature-selection: the forest and its threshold lost, so drop laptop_ID.", None),
        ("ensembling: average the best with a RandomForest.", None),
        ("hyperparameter-search: PowerTransformer lost, so search the best configuration.", None),
        ("model-swap: average nothing, try a RandomForest.", "randomforest"),
        ("ensembling: average the best with a LogisticRegression once more.", "logisticregression"),
        ("refine-best: go back to the RandomForest.", "randomforest"),
    ],
    ids=[
        *("an encoder it keeps", "why it drops a column", "a model that lost alone", "a search"),
        *("its own lever", "a model the same lever lost with", "no lever"),
    ],
)
def test_a_lost_technique_speaks_only_against_a_brief_on_its_lever(
    order: str, refused: str | None
) -> None:
    """A vote with a linear model that lost speaks against the same vote, though the model's
    name is another lever's."""
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    history, best = _lost_to_the_log_best(
        "model-swap: swap the estimator for RandomForestRegressor.",
        "numeric-transform: apply a PowerTransformer.",
        "imbalance-or-threshold: tune the decision threshold.",
        "categorical-encoding: use an OrdinalEncoder.",
        "ensembling: soft-vote the best with a LogisticRegression.",
        "feature-selection: with the OrdinalEncoder in place, drop the weak columns.",
    )
    said = _recommissions_a_measured_lost_technique(f"next: {order}", history, best)
    assert (said and said.split(" was ")[0]) == (refused and f"'{refused}'")


@pytest.mark.parametrize("word", ["configuration", "iterations", "calibration"])
def test_a_word_that_ends_like_ratio_names_no_ratio(word: str) -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    best = _rmse_experiment("plain", 169.05, code=_LAPTOP_BEST)
    brief = f"next: refine-best: search the {word} of the best further."
    lost = _rmse_experiment("a ratio", 178.08, "next: interactions-or-ratios: add a price ratio.")
    again = _rmse_experiment("again", 178.08, brief)
    assert _recommissions_a_measured_lost_technique(brief, [lost, again, best], best) is None
    ratio = brief.replace(word, "ratio")
    assert _recommissions_a_measured_lost_technique(ratio, [lost, best], best) is not None


def test_a_lost_try_did_not_measure_what_its_brief_kept_of_the_best() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    again = "next: interactions-or-ratios: add a second ratio, price per inch."
    kept = "feature-selection: keep the best pipeline (kg ratio, boosting) and drop laptop_ID."
    history, best = _lost_to_the_log_best(kept)
    assert _recommissions_a_measured_lost_technique(again, history, best) is None

    plain = _rmse_experiment("plain", 169.05, code=_LAPTOP_BEST)
    said = _recommissions_a_measured_lost_technique(again, [*history[:-1], plain], plain)
    assert said is not None  # the best has no ratio, so the one the try kept lost with it
    assert "'ratio' was already measured this run" in said


def test_plain_words_in_a_prompt_brief_do_not_trip_the_lost_guard() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    best = _scored_experiment("irony cues", 0.7845, "x")
    lost = Experiment(
        candidate=Candidate(description="examples", changes={"code": "x"}, rationale="r"),
        target="t",
        hypothesis="so far: x. next: add two examples of an interaction that turned ironic.",
        status="completed",
        result=ExperimentResult(
            experiment_id="l",
            metrics=Metrics(values={"f1": 0.7778}, primary="f1", direction="maximize"),
        ),
    )
    brief = "next: say that an interaction between friends is where irony shows most."
    reason = _recommissions_a_measured_lost_technique(brief, [best, lost], best)
    assert reason is not None
    assert "'interaction'" in reason
    for family in ("prompt", "prompt_scoring"):
        fake = _FakeLLM([
            _plan(False, "friends", brief),
            _plan(False, "literal", "next: ask for the literal meaning before the label."),
        ])
        d = Supervisor(fake, metric="f1", family=family).decide(
            data_summary="d", baseline=_baseline(), history=[best, lost], carried_best=best
        )
        assert d.title == "friends", family
        assert len(fake.calls) == 1, family


def test_a_move_claiming_a_phantom_best_score_is_rejected() -> None:
    # run 13 i6: the move cited "previous best was 0.6552" — a validation-split
    # number that never existed on the holdout.
    prior = _scored_experiment("best", 0.6251, "model = HGB().fit(Xa, ya)")
    fake = _FakeLLM([
        _plan(False, "bad", "next: ensembling: the previous best was 0.6552, stack models to beat it."),
        _plan(False, "ok", "next: ensembling: stack the top two models for variance reduction."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "ok"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "neither the banked best nor the baseline" in sent


_BLEND = "next: ensembling: average the best with a logistic regression, at the same 0.3 cutoff."


@pytest.mark.parametrize(
    ("text", "title"),
    [
        (_BLEND, "ensembling: average the best with a logistic regression, at"),
        (
            f"so far: best f1=0.63. {_BLEND}",
            "ensembling: average the best with a logistic regression, at",
        ),
        (
            f'plan_next(\nbrief="{_BLEND}",\ntitle="Blend",\nwant_inspect=false\n)',
            "Blend",
        ),
        (f"plan_next(title='The HGB\\'s blend', brief='{_BLEND}')", "The HGB's blend"),
        (f'```json\n{{"title": "Blend", "brief": "{_BLEND}"}}\n```', "Blend"),
        (
            f'{{"title": "Blend", "brief": "so far: best f1=0.71 via a stack.\\n{_BLEND}"}}',
            "Blend",
        ),
        (
            f'plan_next(title="Blend", brief="so far: best f1=0.71 via a stack.\\n{_BLEND}")',
            "Blend",
        ),
        (
            json.dumps({"name": "plan_next", "arguments": {"title": "Blend", "brief": _BLEND}}),
            "Blend",
        ),
    ],
    ids=[
        *("the brief alone", "with its so-far", "the call", "in single quotes", "as json"),
        *("a line break in json", "a line break in the call", "json with the call around it"),
    ],
)
def test_a_plan_written_out_as_text_is_taken(text: str, title: str) -> None:
    """A live model wrote five of 48 plans so. One cost its try, for the retry came so too."""
    best = _scored_experiment("best", 0.6251, "model = HGB().fit(Xa, ya)")
    fake = _FakeLLM([ChatResponse(model="fake", content=text)])

    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[best], carried_best=best
    )

    assert decision.brief.endswith(_BLEND)
    assert decision.title == title
    assert not decision.want_inspect
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "order",
    [
        "next: feature-selection: drop 'laptop_ID' and keep the best model's encoding.",
        'next: imbalance-or-threshold: train with class_weight="balanced" on the best.',
    ],
)
@pytest.mark.parametrize("quote", ["'", '"'])
def test_a_plan_written_out_is_not_cut_at_a_quote_inside_it(order: str, quote: str) -> None:
    text = f"plan_next(title={quote}One{quote}, brief={quote}{order}{quote}, want_research=true)"
    fake = _FakeLLM([ChatResponse(model="fake", content=text)])

    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[], carried_best=None
    )

    assert (decision.brief, decision.title, decision.want_research) == (order, "One", True)


_CALL = "next: imbalance-or-threshold: train HGB(class_weight='balanced') on the best."
_NAMED = "next: imbalance-or-threshold: use class_weight='balanced', threshold='tuned' on it."
_INNER = 'next: model-swap: fit CatBoostClassifier(auto_class_weights="Balanced") on these rows.'
_AS_ONE_TEXT = json.dumps({"title": "Swap", "brief": _INNER})


@pytest.mark.parametrize(
    ("text", "brief"),
    [
        (f"plan_next(title='Weigh', brief='{_CALL}')", _CALL),
        (f"plan_next(brief='{_CALL}', title='Weigh')", _CALL),
        (f"plan_next(brief='{_NAMED}', title='Weigh')", _NAMED),
        (f'plan_next(brief="{_INNER}", title="Swap")', _INNER),
        (f'plan_next(brief="""{_INNER}""", title="Swap")', _INNER),
        (f'plan_next(title="Weigh", brief="{_CALL}")\n\nThis is the "one" change (weights).', _CALL),
        (json.dumps({"name": "plan_next", "parameters": {"brief": _INNER}}), _INNER),
        (
            json.dumps(
                {"type": "function", "function": {"name": "p", "arguments": {"brief": _INNER}}}
            ),
            _INNER,
        ),
        (json.dumps({"plan_next": {"title": "Swap", "brief": _INNER}}), _INNER),
        (json.dumps({"name": "plan_next", "arguments": _AS_ONE_TEXT}), _INNER),
        (json.dumps({"function": {"name": "p", "arguments": _AS_ONE_TEXT}}), _INNER),
        (json.dumps({"plan_next": _AS_ONE_TEXT}), _INNER),
        (json.dumps({"name": "plan_next", "parameters": _AS_ONE_TEXT}), _INNER),
        (json.dumps({"type": "tool_use", "input": _AS_ONE_TEXT}), _INNER),
        ('plan_next(brief="so far: x.\\n\\tnext: y: z it.")', "so far: x.\n\tnext: y: z it."),
        (json.dumps({"call": {"title": "Weigh", "brief": _CALL}}), _CALL),
        (f"plan_next(title='Weigh', brief='{_CALL}', stop=False)", _CALL),
        (f'plan_next(title="Weigh", brief="{_CALL}", hypothesis="It is rare, so weigh it.")', _CALL),
        (
            'plan_next(title="W", brief="next: x: set class_weight="balanced", depth=4 on it.")',
            'next: x: set class_weight="balanced", depth=4 on it.',
        ),
        (
            'plan_next(title="W", brief="next: x: fit HGB(class_weight="balanced")")',
            'next: x: fit HGB(class_weight="balanced")',
        ),
        ('plan_next(title="W", brief="next: x: try {"loss": "log_loss"} on it.")', None),
        (json.dumps({"title": "Weigh", "read_runs": []}), None),
        ('plan_next(title="Weigh", read_runs=["none"])', None),
    ],
)
def test_a_plan_written_out_is_read_whole_or_asked_for_again(text: str, brief: str | None) -> None:
    from iterate.core.supervisor import _written_out

    plan = _written_out(text, read_runs=True)
    assert (plan.get("brief"), bool(plan)) == (brief, brief is not None)


@pytest.mark.parametrize(
    ("text", "ended", "title"),
    [
        ("Next: should I tune the threshold? Tell me which one you prefer.", "stop", "Called"),
        ("Next: I should look at which rows fail before I plan.", "stop", "Called"),
        ("next: hyperparameter-search: tune max_depth over 3, 4", "length", "Called"),
        ("next: hyperparameter-search: tune it.", "stop", "hyperparameter-search: tune it."),
    ],
    ids=["a question", "a thought", "cut at its cap", "a plan"],
)
def test_a_question_a_thought_or_half_a_plan_is_no_plan(text: str, ended: str, title: str) -> None:
    written = ChatResponse(model="fake", content=text, finish_reason=ended)
    fake = _FakeLLM([written, _plan(False, "Called", _BLEND)])

    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[], carried_best=None
    )

    assert decision.title == title


@pytest.mark.parametrize(
    "text",
    [
        'plan_next(brief="next: read it first.", title="Read", read_runs=["5fd3a1c2"])',
        'plan_next(read_runs="5fd3a1c2")',
        json.dumps({"brief": "next: read it first.", "read_runs": ["5fd3a1c2"]}),
    ],
    ids=["the call", "with no brief", "as json"],
)
def test_a_plan_written_out_that_asks_for_an_earlier_run_gets_it(text: str) -> None:
    """The brief of such a reply is not used."""
    fake = _FakeLLM([ChatResponse(model="fake", content=text)])

    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d",
        baseline=_baseline(),
        history=[],
        carried_best=None,
        earlier_runs="- run 5fd3a1c2: f1 0.61 -> 0.66, won by class weights",
    )

    assert decision.read_runs == ("5fd3a1c2",)


@pytest.mark.parametrize("family", ["prompt", "vision"])
def test_a_plan_written_out_is_taken_on_every_kind_of_run(family: str) -> None:
    move = {
        "prompt": "next: read-the-mistakes: rank the prompt on SAMPLE and print the misses.",
        "vision": "next: backbone: resnet18, because no pretrained model has scored this run.",
    }[family]
    photos = {"image_size": 64, "task": "classification", "outputs": 2}
    fake = _FakeLLM([ChatResponse(model="fake", content=move)])

    decision = Supervisor(
        fake, metric="f1", family=family, **(photos if family == "vision" else {})
    ).decide(data_summary="d", baseline=_baseline(), history=[], carried_best=None, this_run=[])

    assert decision.brief.endswith(move)
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "text",
    [
        "I would look at the thresholds next: they could move the score.",
        "plan_next(title='Blend')",
        "{}",
        "plan_next",
        "",
    ],
)
def test_a_text_that_is_no_plan_is_asked_for_one_again(text: str) -> None:
    fake = _FakeLLM([ChatResponse(model="fake", content=text), _plan(False, "one", _BLEND)])

    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[], carried_best=None
    )

    assert decision.title == "one"
    assert "calling" in str(fake.calls[1][-1].content)


def test_a_plan_written_out_is_held_to_the_same_guards() -> None:
    prior = _scored_experiment("best", 0.6251, "model = HGB().fit(Xa, ya)")
    fused = "next: hyperparameter-search: imbalance-or-threshold: tune both."
    one = _plan(False, "one", "next: feature-selection: drop weak one-hots.")
    fake = _FakeLLM([ChatResponse(model="fake", content=fused), one])

    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )

    assert decision.title == "one"
    assert "two lever classes" in "\n".join(m.content or "" for m in fake.calls[1])


@pytest.mark.parametrize(
    ("brief", "order"),
    [
        (
            "ensembling: no second model has been tried, so average it with a forest.",
            "average it with a forest",
        ),
        ("model-swap: deeper trees bring no gain, so swap in TabPFN.", "swap in tabpfn"),
        ("categorical-encoding: instead of one-hot use target encoding.", "use target encoding"),
        (
            "feature-selection: laptop_ID has no meaning (corr 0.09), so drop laptop_ID.",
            "drop laptop_id",
        ),
        (
            "categorical-encoding: Hypothesis: one-hot is wide. Change: target-encode Cpu.",
            "target-encode cpu",
        ),
        (
            "imbalance-or-threshold: keep the best, the only change is class_weight=w.",
            "class_weight=w",
        ),
    ],
)
def test_the_order_behind_what_a_move_rules_out_or_keeps_is_read(brief: str, order: str) -> None:
    assert order in its_move(f"next: {brief}")


@pytest.mark.parametrize(
    ("brief", "left", "gone"),
    [
        (
            "baseline: fit it, no class weighting, extra models or features.",
            "fit it",
            ("weighting", "models", "features"),
        ),
        (
            "hyperparameter-search: tune the depth, do not use class weights.",
            "tune the depth",
            ("weights",),
        ),
        (
            "ensembling: average it with a forest rather than a deeper tree.",
            "average it with a forest",
            ("deeper",),
        ),
        (
            "ensembling: rather than tune the threshold, average it with a forest.",
            "average it",
            ("threshold",),
        ),
        (
            "baseline: no weights, threshold tuning and extra trees yet; fit it.",
            "fit it",
            ("threshold", "trees"),
        ),
        (
            "hyperparameter-search: keep the ratio, the weights and the one-hot columns, tune it.",
            "tune it",
            ("one-hot", "ratio"),
        ),
        (
            "model-swap: deeper trees bring no gain, swap in catboost or lightgbm.",
            "swap in catboost",
            ("gain",),
        ),
    ],
)
def test_what_a_move_rules_out_is_no_part_of_its_order(
    brief: str, left: str, gone: tuple[str, ...]
) -> None:
    said = its_move(f"next: {brief}")
    assert left in said
    assert not any(word in said for word in gone)


_IDEAS = {
    "cutoff": "Tune the decision threshold on out-of-fold probabilities",
    "weights": "Class weighting for the rare label",
    "encoded": "Target encoding of the high-cardinality columns",
    "smote": "SMOTE oversampling of the minority class",
    "lightgbm": "LightGBM with leaf-wise growth",
}


@pytest.mark.parametrize(
    ("brief", "sent_for"),
    [
        # In front of any order the first comma ends what it goes without.
        ("no gain is left in the threshold, LightGBM with leaf-wise growth is next.", "lightgbm"),
        ("with no leakage, choose the threshold on out-of-fold probabilities.", "cutoff"),
        ("no resampling, sweep the decision threshold on out-of-fold probabilities.", "cutoff"),
        ("no new features, class_weight='balanced' on the final model.", "weights"),
        ("no change to the model, smoothed target encoding for City and Zip.", "encoded"),
        ("as no weighting has run, class_weight='balanced' goes on the final model.", "weights"),
        ("deeper trees bring no gain here, so swap in LightGBM.", "lightgbm"),
        # Behind an order it is a list.
        (
            "baseline: fit the default model; no extra models, class weights on the rare label, or"
            " work on the decision threshold.",
            "",
        ),
        ("baseline: fit it, no class weighting, threshold tuning and target encoding yet.", ""),
        ("baseline: the model with no class weights, threshold tuning, target encoding.", ""),
        ("baseline: the model without class weights, threshold tuning or target encoding.", ""),
        (
            "baseline: fit it with defaults and nothing else (no class weights, threshold tuning,"
            " target encoding), so the score is clean.",
            "",
        ),
        (
            "model-swap: train LightGBM with leaf-wise growth, no class weights, no threshold,"
            " same folds.",
            "lightgbm",
        ),
        (
            "categorical-encoding: use the best pipeline without one-hot, target-encode City"
            " instead.",
            "encoded",
        ),
        ("apply SMOTE inside each fold, with no class weights, no threshold tuning.", "smote"),
        # In place of what, and what stays.
        ("set class_weight='balanced' rather than tune the threshold.", "weights"),
        ("move the decision threshold rather than use class weights.", "cutoff"),
        ("tune the threshold on out-of-fold probabilities instead of adding SMOTE.", "cutoff"),
        ("rather than one-hot use target encoding for City.", "encoded"),
        ("train with class_weight='balanced', and leave the threshold alone.", "weights"),
        (
            "keep the best pipeline and its single threshold, and set class_weight='balanced'.",
            "weights",
        ),
        ("keep the best model, the only change is target encoding for City.", "encoded"),
        ("keep the best model, its only change target encoding for City.", "encoded"),
        # The plain first model says how it is scored.
        ("baseline: fit the default model and score f1 at the default 0.5 cut-off.", ""),
        ("train with class_weight='balanced' and hold it against the baseline.", "weights"),
        ("baseline recall is 0.52, so train with class_weight='balanced'.", "weights"),
    ],
)
def test_an_idea_a_brief_rules_out_or_keeps_was_not_sent_for(brief: str, sent_for: str) -> None:
    from iterate.core.supervisor import ideas_taken

    named = {idea: name for name, idea in _IDEAS.items()}
    taken = ideas_taken([*named], "One step", f"next: {brief}")
    assert [named[idea] for idea in taken] == ([sent_for] if sent_for else [])


def test_the_title_of_the_best_makes_no_brief_the_plain_first_model() -> None:
    from iterate.core.supervisor import ideas_taken

    facts = "so far: best f1 of 1=0.6201 via 'next: baseline: one-hot encode all' (used: HGB)."
    brief = f"{facts} next: imbalance-or-threshold: train with class_weight='balanced'."
    assert ideas_taken([_IDEAS["weights"]], "One step", brief) == [_IDEAS["weights"]]


def test_a_move_fusing_two_lever_classes_is_rejected() -> None:
    prior = _scored_experiment("best", 0.6251, "model = HGB().fit(Xa, ya)")
    fake = _FakeLLM([
        _plan(False, "fused", "next: hyperparameter-search: imbalance-or-threshold: tune both."),
        _plan(False, "one", "next: feature-selection: drop weak one-hots."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "one"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "two lever classes" in sent


@pytest.mark.parametrize(
    ("tag", "reason", "lever"),
    [
        ("ensembling: ", "cannot move mae, so average two boosters", "ensembling"),
        ("ensembling: ", "does not apply to a price, so average two boosters", "ensembling"),
        ("ensembling: ", "already lost, so average two boosters", "ensembling"),
        ("refine-best: ", "cannot move mae, so lower learning_rate", None),
        ("ensembling: ", "is out, so average two boosters", "ensembling"),
        ("ensembling: ", "has been pulled twice, so average two boosters", "ensembling"),
        ("ensembling: ", "is closed for this score, so average two boosters", "ensembling"),
        ("ensembling: ", "is a no-op here, so average two boosters", "ensembling"),
        ("ensembling: ", "is exhausted, so average two boosters", "ensembling"),
        ("", "is the strongest lever here: train with class weights", "imbalance-or-threshold"),
        ("", "has not been tried: train with class weights", "imbalance-or-threshold"),
        ("", "is untried, so train with class weights", "imbalance-or-threshold"),
        ("", "has not been tried yet, so train with class weights", "imbalance-or-threshold"),
    ],
)
def test_a_lever_a_move_only_gives_a_reason_about_is_not_its_order(
    tag: str, reason: str, lever: str | None
) -> None:
    from iterate.core.supervisor import _move_lint, dead_lever_reason, lever_class_for_brief

    said = f"next: {tag}imbalance-or-threshold {reason}."
    assert lever_class_for_brief(said) == lever
    assert (dead_lever_reason(said, "mae") is None) is (lever != "imbalance-or-threshold")
    assert _move_lint(said, baseline_score=0.5, carried=None) is None


@pytest.mark.parametrize(
    "fused",
    [
        "ensembling: imbalance-or-threshold as well: average two boosters.",
        "feature-selection: drop gender, plus a model-swap to XGBClassifier.",
        "feature-selection: drop gender; then model-swap: XGBClassifier.",
    ],
)
def test_two_levers_ordered_in_any_words_are_two(fused: str) -> None:
    from iterate.core.supervisor import _move_lint, lever_class_for_brief

    said = _move_lint(f"next: {fused}", baseline_score=0.5, carried=None)
    assert "two lever classes" in str(said)
    assert lever_class_for_brief(f"next: {fused}") == fused.partition(":")[0]


def test_a_move_citing_the_real_best_or_baseline_passes_the_lint() -> None:
    prior = _scored_experiment("best", 0.6251, "model = HGB().fit(Xa, ya)")
    fake = _FakeLLM([
        _plan(False, "ok", "next: ensembling: the best scored 0.6251, stack models to beat it.")
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "ok"
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    ("first", "refused"),
    [
        ("fit the default model. Nothing else: no class weights, no threshold change.", False),
        ("fit the default model without any threshold tuning.", False),
        ("fit the default model and tune its threshold.", True),
        ("no gain is left in the weights, so tune the threshold.", True),
    ],
)
def test_what_a_lost_brief_goes_without_was_not_measured(first: str, refused: bool) -> None:
    """A live run: the order to tune the threshold was sent back for the words "no threshold
    change" in the first brief."""
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    lost = _scored_experiment("Plain baseline", 0.6201, "m = HGB().fit(Xa, ya)")
    lost = lost.model_copy(update={"hypothesis": f"next: baseline: {first}"})
    best = _scored_experiment("Smaller trees", 0.6237, "m = HGB(max_depth=2).fit(Xa, ya)")
    order = "next: imbalance-or-threshold: choose the threshold on out-of-fold probabilities."

    said = _recommissions_a_measured_lost_technique(order, [lost, best], best)

    assert (said is not None) is refused


def test_an_order_that_goes_without_a_lost_step_does_not_ask_for_it() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    tuned = "next: imbalance-or-threshold: tune the decision threshold."
    lost = _scored_experiment("Tuned threshold", 0.6201, "m = HGB().fit(Xa, ya)")
    lost = lost.model_copy(update={"hypothesis": tuned})
    best = _scored_experiment("Smaller trees", 0.6237, "m = HGB(max_depth=2).fit(Xa, ya)")
    order = "next: imbalance-or-threshold: train with class_weight='balanced', no threshold change."

    assert _recommissions_a_measured_lost_technique(order, [lost, best], best) is None
    assert _recommissions_a_measured_lost_technique(tuned, [lost, best], best) is not None


@pytest.mark.parametrize(
    ("order", "refused"),
    [
        ("no new features, class_weight='balanced' on the final model.", True),
        ("as no weighting has run, class_weight='balanced' goes on the final model.", True),
        ("without class_weight, tune the decision threshold on validation.", False),
        ("with no need to tune class_weight, move the decision threshold.", False),
        ("no resampling, no class_weight: tune the decision threshold.", False),
    ],
)
def test_in_front_of_an_order_a_comma_ends_what_it_goes_without(order: str, refused: bool) -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    weights = "next: imbalance-or-threshold: train with class_weight='balanced'."
    lost = _scored_experiment("Weights", 0.6201, "m = HGB(class_weight='balanced').fit(Xa, ya)")
    lost = lost.model_copy(update={"hypothesis": weights})
    best = _scored_experiment("Smaller trees", 0.6237, "m = HGB(max_depth=2).fit(Xa, ya)")

    order = f"next: imbalance-or-threshold: {order}"
    said = _recommissions_a_measured_lost_technique(order, [lost, best], best)
    assert (said is not None) is refused


_QUOTES = "next: ensembling: keep the best pipeline (previous best {}) and average it with a Ridge."


@pytest.mark.parametrize(
    ("best", "said"),
    [
        (58493.8123, "58,493.81"),
        (58493.8123, "58493.8123"),
        (370.0651, "370.07"),
        (0.6251, "0.63"),
        (0.6251, "0.625"),
        (0.6251, ".6251"),
        (-0.1234, "-0.12"),
    ],
)
def test_a_brief_that_quotes_the_best_score_in_fewer_decimals_passes(best: float, said: str) -> None:
    from iterate.core.supervisor import _move_lint

    prior = _rmse_experiment("best", best)
    assert _move_lint(_QUOTES.format(said), baseline_score=best + 9, carried=prior) is None
    assert _move_lint(_QUOTES.format(said), baseline_score=best, carried=None) is None


@pytest.mark.parametrize(
    ("best", "said"),
    [
        (58493.8123, "58,120.44"),
        (58493.8123, "493.81"),
        (370.0651, "370.70"),
        (370.0651, "0.07"),
        (0.6251, "0.62"),
        (0.6251, "0.6552"),
        (0.6251, "1.6251"),
    ],
)
def test_a_made_up_score_is_refused_whatever_its_size(best: float, said: str) -> None:
    from iterate.core.supervisor import _move_lint

    prior = _rmse_experiment("best", best)
    assert _move_lint(_QUOTES.format(said), baseline_score=best + 9, carried=prior) == (
        f"the move claims a best/previous score ({said}) that is neither the banked best nor the "
        "baseline"
    )


@pytest.mark.parametrize(
    ("said", "passes"),
    [
        ("keep the best pipeline (best val MAE 197.50) and tune it.", True),
        ("keep the best pipeline (validation 197.5) and tune it.", True),
        ("the best try reached 197.496 on validation, so tune it.", True),
        ("the best pipeline scored 201.13 val mae before that.", True),
        ("tune it, so that the validation MAE drops below the current best of 197.50.", True),
        ("tune it on the validation rows. The best of the run is 197.50.", False),
        ("tune it, so that the validation MAE drops below the current best of 150.00.", False),
        ("keep the best pipeline (best val MAE 197.51) and tune it.", False),
        ("keep the best pipeline (best val MAE 150.00) and tune it.", False),
        ("keep the best pipeline (previous best 197.50) and tune it.", False),
        ("the best value was 197.50, so tune it.", False),
    ],
)
def test_a_validation_score_of_the_best_may_be_quoted_as_one(said: str, passes: bool) -> None:
    """The Supervisor is shown them beside the holdout score, as printed."""
    from iterate.core.supervisor import _move_lint

    best = _rmse_experiment("best", 185.34)
    best.candidate.changes["cells"] = [
        {"code": "x", "source": "agent", "error": None, "stdout": f"val rmse {score}"}
        for score in (201.1312, 197.4959)
    ]
    reason = _move_lint(
        f"next: hyperparameter-search: {said}", baseline_score=220.62, carried=best
    )
    assert (reason is None) is passes


@pytest.mark.parametrize(
    ("best", "said", "passes"),
    [
        (0.8324, "83.24%", True),
        (0.8324, "83.20%", True),
        (0.8324, "84.10%", False),
        (83.24, "83.24%", True),
        (5.3172, "5.32%", True),
        (5.3172, "7.10%", False),
    ],
)
def test_a_score_quoted_in_percent_is_a_share_or_a_score_in_percent(
    best: float, said: str, passes: bool
) -> None:
    from iterate.core.supervisor import _move_lint

    prior = _scored_experiment("best", best, "x = 1")
    reason = _move_lint(_QUOTES.format(said), baseline_score=0.5, carried=prior)
    assert (reason is None) is passes


@pytest.mark.parametrize(
    "move",
    [
        "keep the best features and 0.35 threshold.",
        "keep the best pipeline (threshold 0.35).",
        "keep the best pipeline at a cutoff of 0.35.",
    ],
)
def test_a_cutoff_beside_the_word_best_is_not_read_as_a_score(move: str) -> None:
    from iterate.core.supervisor import _move_lint

    prior = _scored_experiment("best", 0.6251, "x = 1")
    assert _move_lint(f"next: feature-selection: {move}", baseline_score=0.57, carried=prior) is None
    scored = "next: feature-selection: the best threshold run scored 0.65, so build on it."
    assert _move_lint(scored, baseline_score=0.57, carried=prior) is not None


def test_a_brief_that_quotes_the_best_score_in_thousands_passes() -> None:
    best = _rmse_experiment("best", 58493.8123)
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"rmse": 61002.5}, primary="rmse", direction="minimize"),
    )
    fake = _FakeLLM([_plan(False, "average", _QUOTES.format("58,493.81"))])
    d = Supervisor(fake, metric="rmse").decide(
        data_summary="d", baseline=baseline, history=[best], carried_best=best
    )
    assert d.title == "average"
    assert len(fake.calls) == 1


def test_false_api_claims_are_kept_out_of_the_dead_ends() -> None:
    # run 13: "HGB lacks class_weight" was banked while the prior session's executed
    # code contained a successful class_weight fit.
    from iterate.core.supervisor import _dead_ends
    from iterate.schemas.experiment import ExperimentDigest

    exp = _scored_experiment("e", 0.6, "x = 1")
    exp.candidate.changes["cells"] = [
        {"code": "model = HGB(class_weight='balanced').fit(Xa, ya)", "source": "agent", "error": None}
    ]
    poisoned = exp.model_copy(update={"digest": ExperimentDigest(
        techniques=[], score=0.6,
        what_hurt=["HistGradientBoostingClassifier lacks a class_weight parameter"],
        what_helped=[], data_insights=[], takeaway="t")})
    assert _dead_ends([poisoned]) == ""  # the hallucinated claim never enters


def test_a_settled_unbriefed_model_swap_is_not_recommissioned() -> None:
    # run 15 i8: iter 5 drifted into a GradientBoosting swap (unbriefed — its
    # hypothesis said feature-selection), submitted it, stamped holdout 0.6180 <
    # best 0.6254. The re-commission must be caught via the SUBMITTED estimator.
    best = _scored_experiment(
        "baseline", 0.6254,
        "model = HistGradientBoostingClassifier(random_state=42).fit(Xa, ya)",
    )
    settled = Experiment(
        candidate=Candidate(
            description="feature selection",
            changes={"code": (
                "sel = SelectFromModel(HistGradientBoostingClassifier())\n"
                "gb = GradientBoostingClassifier(random_state=42)\n"
                "gb.fit(Xa_sel, ya)\n"
            )},
            rationale="r",
        ),
        target="t",
        hypothesis="so far: x. next: feature-selection: drop weak features.",
        status="completed",
        result=ExperimentResult(
            experiment_id="s",
            metrics=Metrics(values={"f1": 0.6180}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([
        _plan(False, "swap", "next: model-swap: switch to GradientBoostingClassifier for stability."),
        _plan(False, "enc", "next: categorical-encoding: frequency-encode PaymentMethod."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[best, settled], carried_best=best
    )
    assert d.title == "enc"
    sent = "\n".join(m.content or "" for m in fake.calls[1])
    assert "'gradientboosting' was already measured this run" in sent
    assert "0.6180" in sent


def test_the_default_hgb_baseline_does_not_read_as_a_model_swap() -> None:
    # "gradientboosting" is a substring of "histgradientboosting": the baseline
    # must not mark model-swap tried, and a baseline brief must not trip guards.
    prior = _scored_experiment(
        "baseline", 0.6, "model = HistGradientBoostingClassifier().fit(Xa, ya)"
    )
    fake = _FakeLLM([_plan(False, "next", "next: feature-selection: drop weak one-hots.")])
    Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    tried_line = next(ln for ln in sent.splitlines() if ln.startswith("Levers tried:"))
    _, untried = tried_line.split("| Levers NOT yet tried:")
    assert "model-swap" in untried


def test_a_real_swap_marks_the_model_swap_lever_tried() -> None:
    prior = _scored_experiment(
        "rf swap", 0.6, "model = RandomForestClassifier(random_state=42).fit(Xa, ya)"
    )
    fake = _FakeLLM([_plan(False, "next", "next: feature-selection: drop weak one-hots.")])
    Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    tried_line = next(ln for ln in sent.splitlines() if ln.startswith("Levers tried:"))
    tried, _ = tried_line.split("| Levers NOT yet tried:")
    assert "model-swap" in tried


def test_settled_val_wins_that_lost_on_holdout_enter_the_dead_ends() -> None:
    # run 15: iter 5's digest recorded the GB swap as HELPED (val 0.6593) though
    # its holdout stamped 0.6180 — a val-vs-holdout mirage that invited the i8
    # re-commission. It must enter the do-NOT-retry channel with the real stamp.
    from iterate.core.supervisor import _dead_ends
    from iterate.schemas.experiment import ExperimentDigest

    best = _scored_experiment("baseline", 0.6254, "x = 1")
    loser = _scored_experiment("drifted", 0.6180, "x = 1").model_copy(update={
        "digest": ExperimentDigest(
            techniques=["GradientBoosting"], score=0.6180,
            what_helped=["Switch to GradientBoostingClassifier: 0.6480 -> 0.6593"],
            what_hurt=[], data_insights=[], takeaway="t"),
    })
    line = _dead_ends([best, loser])
    assert "GradientBoostingClassifier" in line
    assert "settled: its holdout was 0.6180" in line


def test_the_best_experiments_helped_items_are_not_marked_settled() -> None:
    from iterate.core.supervisor import _dead_ends
    from iterate.schemas.experiment import ExperimentDigest

    winner = _scored_experiment("best", 0.6254, "x = 1").model_copy(update={
        "digest": ExperimentDigest(
            techniques=[], score=0.6254,
            what_helped=["threshold tuning: 0.55 -> 0.6254"],
            what_hurt=[], data_insights=[], takeaway="t"),
    })
    assert _dead_ends([winner]) == ""  # the winner's helped items stay out


def test_top_performing_val_claims_trip_the_move_lint() -> None:
    # run 15 i10: "the top-performing model (0.6593)" — a same-fold val number.
    prior = _scored_experiment("best", 0.6254, "model = HGB().fit(Xa, ya)")
    fake = _FakeLLM([
        _plan(False, "bad", "next: model-swap: use the top-performing model (0.6593) as primary."),
        _plan(False, "ok", "next: feature-selection: drop weak one-hots."),
    ])
    d = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[prior], carried_best=prior
    )
    assert d.title == "ok"


def test_lever_markers_for_brief_maps_the_named_class() -> None:
    markers = lever_markers_for_brief(
        "so far: best f1=0.60. next: imbalance-or-threshold: set class_weight balanced."
    )
    assert "class_weight" in markers
    # no known class named -> gate stays off
    assert lever_markers_for_brief("next: just try something different") == ()


def test_history_shows_within_session_validation_trail() -> None:
    # a session that printed several validation scores as it iterated — the supervisor
    # must see the trail (incl. the attempts that lost), not just the final score.
    prior = Experiment(
        candidate=Candidate(
            description="iterated session",
            changes={
                "code": "from sklearn.linear_model import LogisticRegression\nLogisticRegression()",
                "cells": [
                    {"source": "agent", "stdout": "Validation F1 score: 0.5800", "error": None},
                    {"source": "agent", "stdout": "validation f1: 0.6100", "error": None},
                    {"source": "agent", "stdout": "Validation F1 score: 0.5900", "error": None},
                ],
            },
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": 0.61}, primary="f1", direction="maximize"),
        ),
    )
    fake = _FakeLLM([_plan(False, "next", "refine")])
    Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[prior])
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "val tries: 0.5800 -> 0.6100 -> 0.5900" in sent


@pytest.mark.parametrize(
    ("printed", "trail"),
    [
        (["Best threshold 0.3 gives f1 0.6364", "Validation f1: 0.6100"], "0.6364 -> 0.6100"),
        (["val f1 0.6533 threshold 0.5836", "val f1 0.6601 threshold 0.41"], "0.6533 -> 0.6601"),
        (["Validation f1: 0.6100"], None),
        (["train f1: 0.9912", "rows: 12.5"], None),
    ],
    ids=["a score by its name", "a threshold behind the score", "one alone", "no score"],
)
def test_a_table_try_shows_the_supervisor_the_scores_the_critic_reads(
    printed: list[str], trail: str | None
) -> None:
    from iterate.core.supervisor import _format_history

    exp = _held("a forest", (45, 0))
    assert exp.result is not None
    exp.result.metrics = Metrics(values={"f1": 0.6}, primary="f1", direction="maximize")
    exp.candidate.changes["cells"] = [{"source": "agent", "stdout": out} for out in printed]

    (line,) = _format_history([exp], "f1")

    assert (f"(val tries: {trail})" in line) if trail else ("val tries" not in line)


_LOADED = (
    "sample check: 100 of 960 training rows; label shares within 0.4 points; median length 80 vs "
    "76 characters; missing values 0% vs 0%"
)
_RANKED = "sample score {} for {} on 100 records; 1st of 2 ranked so far"
_CHECKED = (
    "best: top 2 checked on 200 records: v3 0.7778, v1 0.7561; v3 wins\n"
    "submitted 240 answers for the holdout"
)


@pytest.mark.parametrize("family", ["prompt", "prompt_scoring"])
@pytest.mark.parametrize(
    ("printed", "trail"),
    [
        (
            [_RANKED.format(0.7664, "BASE"), _RANKED.format(0.8246, "v3"), _CHECKED],
            " (val tries: 0.7778)",
        ),
        (
            [_RANKED.format(0.7664, "BASE"), _RANKED.format(0.7133757961783439, "v1")],
            " (val tries: 0.7664 -> 0.7134)",
        ),
        ([_RANKED.format(0.7664, "BASE")], " (val tries: 0.7664)"),
        (
            [_RANKED.format(f"0.{n}", f"v{n}") for n in (79, *range(71, 79))],
            " (val tries: 0.7900 -> 0.7200 -> 0.7300 -> 0.7400 -> 0.7500 -> 0.7600 -> 0.7700"
            " -> 0.7800)",
        ),
        (["tweet  verdict\nironic  51"], ""),
    ],
    ids=["the top 2 checked", "ranked only", "one ranked", "the last and the best", "none"],
)
def test_a_prompt_try_shows_the_supervisor_the_scores_the_critic_reads(
    printed: list[str], trail: str, family: str
) -> None:
    """The load cell prints numbers that are no scores, and says "values"."""
    tried = _prompt_try(_READ, 0.7542)
    tried.candidate.changes["cells"] = [
        {"source": "preamble", "stdout": _LOADED},
        *({"source": "agent", "stdout": out} for out in printed),
    ]

    _, fake = _prompt_decide([tried], tried, _RULE, family=family)

    sent = str(fake.calls[0][1].content).splitlines()
    assert f"- read-the-mistakes: rank the baseli -> f1=0.7542{trail}" in sent


# ─── Interactive (v0.3): guidance, routing, Q&A ──────────────────────────────


def _flat(messages: list[Message]) -> str:
    return "\n".join(m.content or "" for m in messages)


def test_user_guidance_and_rules_reach_the_prompt() -> None:
    fake = _FakeLLM([_plan(False, "t", "next: try lightgbm")])
    Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[],
        user_guidance="try lightgbm please", standing_rules=("never drop rows",),
    )
    flat = _flat(fake.calls[0])
    assert "USER GUIDANCE" in flat
    assert "try lightgbm please" in flat
    assert "USER RULES" in flat
    assert "never drop rows" in flat


def test_absent_guidance_leaves_the_prompt_unchanged() -> None:
    fake = _FakeLLM([_plan(False, "t", "next: x")])
    Supervisor(fake, metric="f1").decide(data_summary="d", baseline=_baseline(), history=[])
    flat = _flat(fake.calls[0])
    assert "USER GUIDANCE" not in flat
    assert "USER RULES" not in flat


def _route_reply(kind: str) -> ChatResponse:
    return ChatResponse(
        model="fake-model",
        tool_calls=[ToolCall(id="r", name="route_message", arguments={"kind": kind})],
    )


def test_route_message_returns_the_model_kind() -> None:
    fake = _FakeLLM([_route_reply("question")])
    kind = Supervisor(fake, metric="f1").route_message("which iteration won?", live_session=True)
    assert kind == "question"


def test_route_message_defaults_to_a_steer_after_garbage() -> None:
    fake = _FakeLLM([_text(), _text()])
    kind = Supervisor(fake, metric="f1").route_message("hmm", live_session=False)
    assert kind == "steer_now"


class _BoomLLM:
    @property
    def model(self) -> str:
        return "boom"

    def chat(self, *a: object, **kw: object) -> ChatResponse:
        raise RuntimeError("backend down")


class _SortingLLM(_FakeLLM):
    """Keeps the tools it was sent too."""

    def __init__(self, *replies: ChatResponse) -> None:
        super().__init__([*replies])
        self.kinds: list[str] = []

    def chat(self, messages: list[Message], **sent: Any) -> ChatResponse:
        (tool,) = sent["tools"]
        self.kinds.append(tool.parameters["properties"]["kind"]["description"])
        return super().chat(messages, **sent)


def test_a_change_of_the_evals_is_a_kind_only_where_it_is_offered() -> None:
    without, offered = _SortingLLM(_route_reply("rule")), _SortingLLM(_route_reply("evals"))
    Supervisor(without, metric="f1").route_message("hmm", live_session=True)
    said = Supervisor(offered, metric="f1").route_message("hmm", live_session=True, evals=True)
    assert said == "evals"
    assert without.kinds == ["One of: question | steer_now | steer_later | rule."]
    assert offered.kinds == ["One of: question | steer_now | steer_later | rule | evals."]

    plain, fifth = (llm.calls[0][0].content or "" for llm in (without, offered))
    assert "exactly one kind:\n- question: " in plain
    assert "exactly one kind:\n- evals: wants to change how the tries are JUDGED" in fifth
    assert "evals" not in plain
    # The kinds of a run without evals to change are told in the same words in both.
    assert fifth.endswith(plain.partition("exactly one kind:")[2])


@pytest.mark.parametrize(
    ("offered", "kinds"),
    [(False, "steer_now, steer_later, or rule"), (True, "steer_now, steer_later, rule, or evals")],
)
def test_a_reply_with_no_kind_is_told_every_kind_it_can_be(offered: bool, kinds: str) -> None:
    fake = _FakeLLM([_text(), _route_reply("rule")])
    sup = Supervisor(fake, metric="f1")
    assert sup.route_message("hmm", live_session=True, evals=offered) == "rule"
    told = fake.calls[1][-1].content or ""
    assert told.endswith(f"with a 'kind' of question, {kinds}. No prose.")


def test_a_kind_that_was_not_offered_is_not_taken() -> None:
    fake = _FakeLLM([_route_reply("evals"), _route_reply("evals")])
    sup = Supervisor(fake, metric="f1")
    assert sup.route_message("group 2 can go", live_session=True) == "steer_now"


def test_route_message_survives_a_backend_error() -> None:
    kind = Supervisor(_BoomLLM(), metric="f1").route_message("do it", live_session=True)  # type: ignore[arg-type]
    assert kind == "steer_now"


def _qa_experiment(iteration: int, score: float) -> Experiment:
    return Experiment(
        candidate=Candidate(
            description=f"exp {iteration}",
            changes={
                "code": "x = 1",
                "cells": [
                    {"code": "print('validation f1 0.61')", "stdout": "validation f1 0.61",
                     "error": None, "source": "agent", "outputs": [], "thinking": None}
                ],
            },
            rationale="r",
        ),
        target="tabular-model", hypothesis="next: something", status="completed",
        iteration=iteration,
        result=ExperimentResult(
            experiment_id=f"e{iteration}",
            metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize", n_samples=100),
        ),
    )


def test_answer_reads_a_notebook_and_answers() -> None:
    read = ChatResponse(
        model="fake-model",
        tool_calls=[ToolCall(id="n", name="read_notebook", arguments={"iteration": 1})],
    )
    final = ChatResponse(model="fake-model", content="Iteration 1 won with f1 0.6000.")
    fake = _FakeLLM([read, final])
    answer = Supervisor(fake, metric="f1").answer(
        "which iteration won?", history=[_qa_experiment(1, 0.60)], baseline=_baseline()
    )
    assert "0.60" in answer
    # the second turn carried the real notebook record (cells from Memory)
    flat = _flat(fake.calls[1])
    assert "cell 1" in flat
    assert "validation f1 0.61" in flat


@pytest.mark.parametrize(
    ("marks", "digest"),
    [
        ({}, "digest: helped=500 trees | hurt=the log | takeaway=stick with it"),
        ({"critic_rejected": "leak: it reads y"}, "digest: helped=- | hurt=the log | takeaway=-"),
        (
            {STAMP: "finds clearly fewer with y = yes than the base"},
            "digest: helped=- | hurt=the log | takeaway=-",
        ),
    ],
    ids=["it counts", "it leaked", "a bar threw it out"],
)
def test_a_question_reads_no_help_from_a_try_that_does_not_count(
    marks: dict[str, Any], digest: str
) -> None:
    exp = _qa_experiment(1, 0.60)
    exp.candidate.changes.update(marks)
    exp.digest = ExperimentDigest(
        what_helped=["500 trees"], what_hurt=["the log"], takeaway="stick with it"
    )
    asks = ToolCall(id="n", name="read_notebook", arguments={"iteration": 1})
    fake = _FakeLLM([
        ChatResponse(model="fake-model", content="", tool_calls=[asks]),
        ChatResponse(model="fake-model", content="so"),
    ])
    Supervisor(fake, metric="f1").answer("did it help?", history=[exp], baseline=_baseline())

    first, *_ = str(fake.calls[1][-1].content).splitlines()
    assert digest in str(fake.calls[1][-1].content).splitlines()
    assert first.endswith("]") is bool(marks)


_STOPPED = (
    "STOPPED: this cell ran past the time limit for one cell",
    "STOPPED: Python itself ended before this cell was done",
)


def test_a_question_reads_which_cells_were_stopped() -> None:
    """In the words the Summarizer reads, of a finished try and of the session that runs."""
    from iterate.core.coder import Cell
    from iterate.core.supervisor import _render_experiment, render_live_cells

    cells = [
        Cell("print(1)", "1", "", None, "agent"),
        Cell("search.fit(Xa, ya)", "fold 1", "", None, "agent", timed_out=True),
        Cell("svm.fit(Xa, ya)", "", "", None, "agent", timed_out=True, ended=True),
        Cell("model.fit(Xa)", "", "", "TypeError: no y", "agent"),
    ]
    said = [
        *("--- cell 1 (agent) ---", "print(1)", "output: 1"),
        *("--- cell 2 (agent) ---", "search.fit(Xa, ya)", "output: fold 1", _STOPPED[0]),
        *("--- cell 3 (agent) ---", "svm.fit(Xa, ya)", _STOPPED[1]),
        *("--- cell 4 (agent) ---", "model.fit(Xa)", "ERROR: TypeError: no y"),
    ]
    exp = _qa_experiment(1, 0.6)
    exp.candidate.changes["cells"] = [dataclasses.asdict(cell) for cell in cells]
    assert _render_experiment([exp], 1).splitlines()[2:] == said
    assert render_live_cells(cells).splitlines() == said


def test_a_question_reads_of_a_stopped_cell_behind_the_cut_of_a_long_record() -> None:
    from iterate.core.supervisor import _render_experiment

    long = {"code": "x = 1  # " + "a" * 600, "stdout": "b" * 300, "error": None, "source": "agent"}
    exp = _qa_experiment(1, 0.6)
    exp.candidate.changes["cells"] = [
        *[long] * 12,
        long | {"timed_out": True},
        long | {"timed_out": True, "ended": True},
    ]
    record = _render_experiment([exp], 1)
    assert "--- cell 13 " not in record
    assert record.splitlines()[-3:] == [
        *("...(truncated)", f"cell 13 {_STOPPED[0]}", f"cell 14 {_STOPPED[1]}"),
    ]


def test_answer_survives_a_backend_error() -> None:
    answer = Supervisor(_BoomLLM(), metric="f1").answer(  # type: ignore[arg-type]
        "what happened?", history=[], baseline=_baseline()
    )
    assert answer.startswith("(could not answer")


def test_guided_banked_rebrief_is_still_rejected() -> None:
    # Guidance steers toward work the carried best already contains; the banked
    # guard must still bounce it — guards outrank guidance.
    carried = _qa_experiment(1, 0.60)
    carried.candidate.changes = {
        "code": "model = HistGradientBoostingClassifier(class_weight='balanced')"
    }
    fake = _FakeLLM([
        _plan(False, "cw", "next: imbalance-or-threshold: set class_weight balanced"),
        _plan(False, "te", "next: encoding-of-categoricals: target encode the cats"),
    ])
    decision = Supervisor(fake, metric="f1").decide(
        data_summary="d", baseline=_baseline(), history=[carried], carried_best=carried,
        user_guidance="use class weights",
    )
    assert "target encode" in decision.brief
    # the nudge round-trip happened: two chat calls, the second carrying a rejection
    assert len(fake.calls) == 2


def test_answer_grounds_on_the_dataset_profile_and_live_session() -> None:
    class _LiveCell:
        code = "print(X_train.shape)"
        stdout = "Training fold shape: (4506, 19)"
        error = None
        source = "agent"

    from iterate.core.supervisor import render_live_cells

    live = render_live_cells([_LiveCell()])
    final = ChatResponse(model="fake-model", content="19 features; train fold 4506 rows.")
    fake = _FakeLLM([final])
    answer = Supervisor(fake, metric="f1").answer(
        "what is the train test split?", history=[], baseline=_baseline(),
        data_summary="7043 rows, 19 features (3 numeric, 16 categorical)",
        live_session=live,
    )
    assert "4506" in answer or answer  # the model answered; now check its context
    flat = _flat(fake.calls[0])
    assert "Dataset profile" in flat
    assert "16 categorical" in flat
    assert "RUNNING RIGHT NOW" in flat
    assert "Training fold shape: (4506, 19)" in flat


@pytest.mark.parametrize(
    ("move", "refused"),
    [
        ("tune the decision threshold on validation", True),
        ("pick the best cut-off for each fold", True),
        ("the classes are imbalanced (3/9/22/66), so tune the decision threshold", True),
        ("keep the best (class_weight='balanced') and tune the decision threshold", True),
        ("class weighting already helped, so tune a threshold for each rare label", True),
        ("class weights did not help, so set the threshold to 0.3 for the rare one", True),
        ("class weights are in, so instead optimize per-class thresholds", True),
        ("f1_macro weights each class the same, so search a cut-off per class", True),
        ("the rare label has 48 samples, so lower its threshold", True),
        ("with imbalanced classes and 48 samples the rare one needs a cut-off", True),
        ("train with class_weight='balanced' and tune the decision threshold", True),
        ("keep the best (class_weight='balanced') plus a per-class threshold", True),
        ("set class_weight='balanced' on the final model", False),
        ("give the rare label more weight", False),
        ("oversample the rare label with SMOTE, no threshold", False),
        ("class balance 3/9/22/66, help the rare one", False),
        ("no single threshold fits four labels, so weigh the rare one more", False),
        ("train with class_weight='balanced' instead of tuning a threshold", False),
        ("we cannot tune the threshold here, so oversample the rare label", False),
        ("a threshold is one number, so undersample the common label", False),
        ("use class_weight='balanced' at the usual 0.5 threshold", False),
        ("keep the tuned threshold and train with class_weight='balanced'", False),
        ("a tuned threshold gave nothing, so weigh the classes", False),
        ("weigh the classes, scored on the validation set at the usual threshold", False),
    ],
)
@pytest.mark.parametrize("metric", ["f1_macro", "accuracy"])
def test_with_three_labels_or_more_only_a_threshold_is_refused(
    metric: str, move: str, refused: bool
) -> None:
    """No single threshold decides between three labels. Weighting them does find more of a
    rare one. What counts is the step the brief orders: not a word on the weights it keeps or
    has tried, and not a threshold it rules out."""
    from iterate.core.supervisor import dead_lever_reason

    brief = f"next: imbalance-or-threshold: {move}"

    assert dead_lever_reason(brief, metric) is None  # two labels
    reason = dead_lever_reason(brief, metric, multiclass=True)
    assert reason == (
        "with three labels or more the answer is the likeliest label, so there is no single "
        "decision threshold to tune"
        if refused
        else None
    )


_NO_THRESHOLD = (
    "That move cannot work here: with three labels or more the answer is the likeliest label, so "
    "there is no single decision threshold to tune. "
)
_WEIGH_INSTEAD = (
    "Brief class weights instead, the half of imbalance-or-threshold that can help here. Call "
    "plan_next again with that move."
)
_ANOTHER_LEVER = (
    "Brief a lever that can: new features, a different model family, its settings, or an average "
    "of two models. Call plan_next again with that move."
)


@pytest.mark.parametrize(
    ("metric", "tried", "balance", "rules", "order"),
    [
        ("f1_macro", "x = 1", "66%, 22%, 9%, 3%", (), _WEIGH_INSTEAD),
        ("f1_macro", "m = HGB(class_weight='balanced')", "66%, 22%, 9%, 3%", (), _ANOTHER_LEVER),
        ("f1_macro", "x = 1", "25%, 25%, 25%, 25%", (), _ANOTHER_LEVER),
        ("f1_macro", "x = 1", "66%, 22%, 9%, 3%", ("no class weights",), _ANOTHER_LEVER),
        ("accuracy", "x = 1", "66%, 22%, 9%, 3%", (), _ANOTHER_LEVER),
    ],
    ids=["weights are left", "weights are tried", "equal labels", "a typed rule", "accuracy"],
)
def test_a_threshold_between_three_labels_is_answered_with_one_order(
    metric: str, tried: str, balance: str, rules: tuple[str, ...], order: str
) -> None:
    """The whole message: never that weights can work and that they cannot, and never the words
    for a score that is read from a ranking."""
    shares = ", ".join(f"{n}: {share}" for n, share in enumerate(balance.split(", ")))
    fake = _FakeLLM([_plan(False, "t", _RETUNE), _plan(False, "s", "next: feature-selection: x.")])
    scored = Metrics(values={metric: 0.5}, primary=metric, direction="maximize")
    result = ExperimentResult(experiment_id="b", metrics=scored)
    Supervisor(fake, metric=metric, multiclass=True, outputs=4).decide(
        data_summary=f"Rows: 100.\nClass balance: {shares}.\nData checks: none.",
        baseline=result,
        history=[_scored_experiment("a", 0.5, tried).model_copy(update={"result": result})],
        standing_rules=rules,
    )
    assert fake.calls[1][-1].content == _NO_THRESHOLD + order


@pytest.mark.parametrize("multiclass", [True, False], ids=["as a run on a table passes it", "not"])
@pytest.mark.parametrize("metric", ["mae", "rmse", "r2"])
def test_class_weights_on_a_number_are_refused_in_words_for_a_number(
    metric: str, multiclass: bool
) -> None:
    weights = _plan(False, "w", "next: imbalance-or-threshold: train with class_weight balanced")
    fake = _FakeLLM([weights, _plan(False, "r", "next: feature-selection: drop the noise")])
    result = ExperimentResult(
        experiment_id="b", metrics=Metrics(values={metric: 0.5}, primary=metric, direction="minimize")
    )
    decision = Supervisor(fake, metric=metric, multiclass=multiclass).decide(
        data_summary="d",
        baseline=result,
        history=[_scored_experiment("a", 0.5, "x = 1").model_copy(update={"result": result})],
    )
    assert decision.title == "r"
    assert (fake.calls[1][-1].content or "").strip() == (
        f"That move cannot work here: imbalance-or-threshold cannot move {metric}: the answer is "
        "a number, so there are no labels to weigh and no decision threshold to tune. Brief a "
        "lever that can: new features, a different model family, its settings, or an average of "
        "two models. Call plan_next again with that move."
    )


@pytest.mark.parametrize(
    ("plan", "title"),
    [
        ("feature-selection: drop laptop_ID.", "feature-selection: drop laptop_ID."),
        (
            "ensembling: average the best with a logistic regression, at equal weights.",
            "ensembling: average the best with a logistic regression, at",
        ),
        (
            "hyperparameter-search: keep the best target-encoded pipeline and tune it.",
            "hyperparameter-search",
        ),
        (
            "numeric-transform: Memory (cardinality 36) is still one-hot encoded, so parse it.",
            "numeric-transform",
        ),
    ],
    ids=["it fits", "its step comes first", "it keeps something first", "its reason comes first"],
)
def test_a_plan_without_a_title_is_called_by_its_step(plan: str, title: str) -> None:
    """Whole words of it, and not the word that marks where the step begins. Cut short before
    the step it named a run's best "categorical-encoding: keep the Weight and Ram numeric"."""
    from iterate.core.supervisor import _to_decision

    assert _to_decision({"brief": f"next: {plan}"}).title == title
    assert _to_decision({"brief": f"next: {plan}", "title": "Tune it"}).title == "Tune it"


def test_the_title_of_the_best_so_far_is_not_the_move_of_a_brief() -> None:
    """A try that the harness ordered carries its lever's name in its title, and the title
    stands in every later brief."""
    from iterate.core.supervisor import lever_class_for_brief

    brief = (
        "so far: best mae=182.4318 via 'untried lever: imbalance-or-threshold'. "
        "next: feature-selection: keep the 30 best columns with SelectKBest."
    )
    assert lever_class_for_brief(brief) == "feature-selection"
    assert "class_weight" not in lever_markers_for_brief(brief)


def test_the_dead_ends_the_harness_puts_behind_a_brief_are_no_part_of_its_move() -> None:
    """A try that a bar threw out is named there by its title, which holds a lever's name."""
    from iterate.core.supervisor import _dead_ends, lever_class_for_brief

    thrown = _held("untried lever: imbalance-or-threshold", (45, 0))
    ends = _dead_ends([thrown])
    assert "imbalance-or-threshold" in ends
    brief = f"next: feature-selection: keep the 30 best columns. {ends}"
    assert lever_class_for_brief(brief) == "feature-selection"
    assert "selectkbest" in lever_markers_for_brief(brief)
    assert lever_class_for_brief(f"next: refine-best: train longer. {ends}") is None


@pytest.mark.parametrize(
    "ends",
    [
        "Known dead ends: RandomForest (0.58), imbalance-or-threshold.",
        "Known dead ends this run (do NOT retry): RandomForest; imbalance-or-threshold.",
        "KNOWN DEAD ENDS so far are RandomForest and imbalance-or-threshold.",
    ],
)
@pytest.mark.parametrize("behind", [True, False], ids=["behind the order", "before it"])
def test_dead_ends_in_a_models_own_words_are_no_part_of_its_move(ends: str, behind: bool) -> None:
    from iterate.core.supervisor import (
        _move_lint,
        _recommissions_a_measured_lost_technique,
        lever_class_for_brief,
    )

    best = _scored_experiment("best", 0.62, "x = 1")
    lost = _scored_experiment("forest", 0.58, "x = 1").model_copy(
        update={"hypothesis": "so far: x. next: model-swap: swap in a RandomForest."}
    )
    order = "next: model-swap: try an ExtraTrees forest."
    brief = f"{order} {ends}" if behind else f"{ends} {order}"
    assert lever_class_for_brief(brief) == "model-swap"
    assert _move_lint(brief, baseline_score=0.5, carried=best) is None
    assert _recommissions_a_measured_lost_technique(brief, [best, lost], best) is None
    again = brief.replace("an ExtraTrees forest", "a RandomForest")
    assert _recommissions_a_measured_lost_technique(again, [best, lost], best) is not None


_BY_HAND = [
    ("categorical-encoding", "X['city_n'] = X['city'].map(counts)"),
    ("numeric-transform", "Xa['fare'] = np.sqrt(Xa['fare'])"),
    ("imbalance-or-threshold", "m = HistGradientBoostingClassifier().fit(Xa, ya, sample_weight=w)"),
    ("imbalance-or-threshold", "preds = (proba[:, 1] >= best_t).astype(int)"),
    ("interactions-or-ratios", "return pd.DataFrame({'ppi': (diag / inches).values}, index=df.index)"),
    ("interactions-or-ratios", "Xa['spend'] = Xa['monthly'] * Xa['tenure']"),
    ("feature-selection", "Xa = Xa.drop(columns=['laptop_ID'])"),
    ("feature-selection", "cats = [c for c in cat_cols if c != 'native_country']"),
    ("feature-selection", "Xa_small = Xa[top]"),
    ("feature-selection", "Xb_sel = Xb[selected_features]"),
    ("feature-selection", "Xa6 = pd.concat([Xa_num, Xa_cat[keep]], axis=1)"),
    ("feature-selection", "m.fit(Xa.loc[:, mask], ya)"),
    ("feature-selection", "Xa_s = Xa[feats]"),
    ("ensembling", "p = np.mean([m.predict(Xb) for m in models], axis=0)"),
    ("ensembling", "p = 0.6*p_boost + 0.4*p_forest"),
    ("ensembling", "p = (m1.predict_proba(Xb)[:, 1] + m2.predict_proba(Xb)[:, 1]) / 2"),
    ("ensembling", "p = w * p_boost + (1 - w) * p_forest"),
    ("ensembling", "votes = m1.predict(Xb) + m2.predict(Xb) + m3.predict(Xb)"),
    ("ensembling", "for m in models:\n    p += m.predict_proba(Xb)[:, 1] / 5"),
    ("ensembling", "meta = LogisticRegression().fit(np.column_stack([a, b]), ya)"),
    ("ensembling", "Z = np.column_stack([oof_boost, oof_forest])"),
    ("ensembling", "p = (1 - a) * p_boost + a * p_forest"),
    ("ensembling", "p = 0.5 * (p_boost + p_forest)"),
    ("ensembling", "Z = pd.DataFrame({'a': pred1, 'b': pred2})"),
    ("ensembling", "final = 0.5 * (hgb.predict(Xh) + rf_pred)"),
    ("ensembling", "p = (hgb.predict_proba(Xh)[:, 1] + p_lr) * 0.5"),
    ("ensembling", "p = hgb.predict(Xb) + 0.5 * resid.predict(Xb)"),
    ("ensembling", "p = sum(m.predict_proba(Xb)[:, 1] for m in models) / len(models)"),
    ("ensembling", "votes = np.vstack([m.predict(Xb) for m in models]).sum(0)"),
    ("ensembling", "for m in models:\n    p += 0.2 * m.predict_proba(Xb)[:, 1]"),
    ("ensembling", "final = LogisticRegression().fit(oof, ya)"),
    ("ensembling", "stacker = LogisticRegression().fit(np.c_[p1, p2], ya)"),
    ("ensembling", "meta_model.fit(stack_a, ya)"),
    ("ensembling", "stack = pd.DataFrame({'a': oof_a, 'b': oof_b})\nm = Logit().fit(stack, ya)"),
    (
        "ensembling",
        "p = a.predict_proba(prep(Xb))[:, 1] + b.predict_proba(prep(Xb))[:, 1]",
    ),
    ("hyperparameter-search", "for lr in [0.03, 0.1]:\n    m = Boost(learning_rate=lr).fit(Xa, ya)"),
    ("hyperparameter-search", "for how in settings:\n    m = Boost(**how)\n    m.fit(Xa, ya)"),
    ("hyperparameter-search", "for lr in rates:\n    m = Boost(\n        learning_rate=lr,\n    )"),
    ("hyperparameter-search", "for name, how in tries.items():\n    m = Boost(random_state=1, **how)"),
    ("hyperparameter-search", "for d in (3, 5):\n    how['max_depth'] = d\n    m = train(how, Xa)"),
    ("hyperparameter-search", "for n in (15, 31):\n    how = {**base, 'max_leaf_nodes': n}"),
    ("hyperparameter-search", "for d in (3, 4):\n    xgb_params['max_depth'] = d\n    fit(xgb_params)"),
    ("hyperparameter-search", "for c in (0.1, 1):\n    how['C'] = c\n    m = fit(how)"),
    ("hyperparameter-search", "for c in (0.1, 1):\n    logreg_params['C'] = c\n    fit(logreg_params)"),
    ("hyperparameter-search", "for d in (3, 4):\n    best_params['max_depth'] = d\n    fit(best_params)"),
    ("model-swap", "m = Ridge(alpha=2.0).fit(Xa, ya)"),
]
_NOT_IT = [
    ("categorical-encoding", "print(X['city'].value_counts())"),
    ("numeric-transform", "print(np.mean(ya))"),
    ("imbalance-or-threshold", "weights = 1.0"),
    ("interactions-or-ratios", "print(diag / inches)"),
    ("interactions-or-ratios", "p = 0.5*p_a\nprint(100 * score)\nf(*args)"),
    ("feature-selection", "num_cols = X.select_dtypes(include='number').columns.tolist()"),
    ("feature-selection", "Xa_num = Xa[num_cols]"),
    ("feature-selection", "Xa = Xa[features]"),
    ("feature-selection", "Xs = X_arr[idx]\nys = y_arr[mask]"),
    ("feature-selection", "X_tr = X_arr[tr]\nX_va = X_arr[va_idx]"),
    ("feature-selection", "Xa_te = te.fit_transform(Xa[hc], ya)"),
    ("ensembling", "print(np.mean(scores))\np = m.predict(Xb)"),
    ("ensembling", "te = smooth * means[c] + (1 - smooth) * prior"),
    ("ensembling", "print('val ' + str(f1(yb, m.predict(Xb))) + ' train ' + str(f1(ya, p)))"),
    ("ensembling", "for tr, va in folds:\n    total += f1_score(ya[va], m.predict(Xa[va]))"),
    ("ensembling", "oof_city, oof_plan = np.zeros(9), np.zeros(9)"),
    ("ensembling", "meta = json.load(open('meta.json'))"),
    ("ensembling", "both = np.column_stack([1 - p, p])"),
    ("ensembling", "print(pd.DataFrame({'y': yb, 'pred': pred_b, 'prob': prob_b}).head())"),
    ("ensembling", "print('mae ' + str(m.predict(Xb) + 1))"),
    ("ensembling", "print({'pred_pos': pred_pos, 'pred_neg': pred_neg})"),
    ("ensembling", "Xs = np.hstack([Xa_num, Xa_cat])"),
    ("ensembling", "from sklearn.ensemble import RandomForestClassifier\nm = Forest().fit(Xa, ya)"),
    ("hyperparameter-search", "for s in range(5):\n    m = Boost(random_state=s).fit(Xa, ya)"),
    ("hyperparameter-search", "for s in range(5):\n    m = Boost(random_state=s, max_depth=5)"),
    ("hyperparameter-search", "for s in range(5):\n    how['random_state'] = s\n    m = fit(how)"),
    ("hyperparameter-search", "for s in range(5):\n    m = fit({**how, 'random_state': s})"),
    ("hyperparameter-search", "for cut in cuts:\n    best['cutoff'] = cut"),
    ("hyperparameter-search", "for t in cuts:\n    found['t'] = t"),
    ("hyperparameter-search", "for tr, va in folds.split(Xa):\n    m.fit(Xa.iloc[tr], ya.iloc[tr])"),
    ("hyperparameter-search", "for t in cuts:\n    s = f1(yb, p >= t)\n    best_t, best = t, s"),
    ("hyperparameter-search", "for part in (Xa, Xb):\n    part['age'] = part['age'].fillna(0)"),
    ("hyperparameter-search", "for name, cols in kinds:\n    f = pd.DataFrame(X[cols], columns=cols)"),
    ("model-swap", "m = HistGradientBoostingClassifier(random_state=1).fit(Xa, ya)"),
]


@pytest.mark.parametrize(
    ("lever", "code", "ran"),
    [
        *((lever, code, True) for lever, code in _BY_HAND),
        *((lever, code, False) for lever, code in _NOT_IT),
    ],
)
def test_a_change_that_is_written_by_hand_counts_as_run(lever: str, code: str, ran: bool) -> None:
    from iterate.core.coder import Cell, lever_executed

    markers = lever_markers_for_brief(f"next: {lever}: make the change.")
    assert lever_executed([Cell(code, "", "", None, "agent")], markers, None) is ran


_ASKS_FOR_LEAVES = (
    "next: hyperparameter-search: keep learning_rate=0.1 and test a larger min_samples_leaf."
)


_LOSS = "next: hyperparameter-search: keep the best and change only the loss to absolute_error."
_BY_ITS_SCORE = "next: hyperparameter-search: tune max_depth by average_precision, drop n_addons."


@pytest.mark.parametrize(
    ("brief", "cell", "ran"),
    [
        (_ASKS_FOR_LEAVES, "m = Boost(min_samples_leaf=40).fit(Xa, ya)", True),
        (_ASKS_FOR_LEAVES, "tries = {'a': dict(min_samples_leaf=40)}", True),
        (_ASKS_FOR_LEAVES, "tries = [{'min_samples_leaf': [30, 60]}]", True),
        (_ASKS_FOR_LEAVES, "again = Boost(min_samples_leaf=20).fit(Xb, yb)", False),
        (_ASKS_FOR_LEAVES, "again = Boost(min_samples_leaf=200).fit(Xb, yb)", True),
        (_ASKS_FOR_LEAVES, "m = Boost(learning_rate=0.05).fit(Xa, ya)", False),
        (_ASKS_FOR_LEAVES, "m = Boost(max_depth=3).fit(Xa, ya)", False),
        ("next: hyperparameter-search: sweep depth.", "m = Boost(min_samples_leaf=40)", False),
        ("next: model-swap: a forest with min_samples_leaf 9.", "Boost(min_samples_leaf=9)", False),
        (_LOSS, "m = Boost(loss='absolute_error').fit(Xa, ya)", True),
        (_LOSS, "grid = {'loss': ['squared_error', 'absolute_error']}", True),
        (_LOSS, "print('val', mean_absolute_error(yb, p), 'absolute_error loss')", False),
        (_LOSS, "pipe.set_params(model__loss='absolute_error').fit(Xa, ya)", True),
        (_BY_ITS_SCORE, "cross_val_score(m, Xa, ya, scoring='average_precision')", False),
        (_BY_ITS_SCORE, "Xa = Xa.drop(columns=['n_addons'])", False),
    ],
    ids=[
        *("typed in", "one of a few", "a grid", "as the best has it", "not as the best has it"),
        *("a setting the brief keeps", "another setting", "none is named", "another lever"),
        *("a value in quotes", "a value among others", "a value only printed"),
        *("a value of a step", "the score it is tuned by", "a column"),
    ],
)
def test_a_setting_the_brief_names_counts_where_a_cell_gives_it_another_value(
    brief: str, cell: str, ran: bool
) -> None:
    """Told that its change is missing, a session that made it by hand runs a whole grid too."""
    from iterate.core.coder import Cell, lever_executed

    best = "m = Boost(min_samples_leaf=20, learning_rate=0.1).fit(Xa, ya)"
    markers = lever_markers_for_brief(brief, best)
    assert lever_executed([Cell(cell, "", "", None, "agent")], markers, best) is ran


@pytest.mark.parametrize(
    ("order", "cell", "ran"),
    [
        ("train with class_weight='balanced'.", "m = Boost(class_weight='balanced')", True),
        ("train with class_weight='balanced'.", "m.fit(Xa, ya, sample_weight=w)", True),
        ("train with class_weight='balanced'.", "preds = (proba[:, 1] >= 0.3).astype(int)", False),
        ("train with class_weight='balanced'.", "threshold = 0.3", False),
        ("train with class_weight='balanced'.", "print(f'balanced f1: {s}')", False),
        ("weigh the classes (balanced) and tune the threshold.", "threshold = 0.3", True),
        ("tune the decision threshold.", "threshold = 0.3", True),
        ("oversample the rare label.", "Xa, ya = resample(Xa, ya)", True),
    ],
)
def test_an_order_to_weigh_the_classes_is_not_done_by_a_threshold(
    order: str, cell: str, ran: bool
) -> None:
    """Of 54 recorded orders 7 moved the threshold alone, and nobody noticed."""
    from iterate.core.coder import Cell, lever_executed

    markers = lever_markers_for_brief(f"next: imbalance-or-threshold: keep the best and {order}")
    assert lever_executed([Cell(cell, "", "", None, "agent")], markers, None) is ran
    # The Coder is told the names of what is missing.
    assert isinstance(markers[0], str)


@pytest.mark.parametrize(
    ("order", "cell", "ran"),
    [
        ("parse Ram to its GB value.", "gb = df['Ram'].str.extract(r'(\\d+)')[0]", True),
        ("extract the size from Memory.", "m = re.search(r'(\\d+)GB', part)", True),
        ("convert Weight to a number.", "kg = pd.to_numeric(df['Weight'].str[:-2])", True),
        ("parse Ram to its GB value.", "names = df['Ram'].str.lower()", False),
        ("take the log1p of Weight.", "gb = df['Ram'].str.extract(r'(\\d+)')[0]", False),
        ("split Memory (36 values) into size and type.", "m = re.search(r'(\\d+)GB', part)", True),
        ("take the log1p of Weight; the skew hurts the splits.", "kg = pd.to_numeric(df['Weight'])", False),
    ],
)
def test_an_order_to_parse_a_text_is_done_by_code_that_does(
    order: str, cell: str, ran: bool
) -> None:
    """A live run was told twice that its change never ran, and those were its two best tries."""
    from iterate.core.coder import Cell, lever_executed

    for lever in ("numeric-transform", "interactions-or-ratios", "categorical-encoding"):
        markers = lever_markers_for_brief(f"next: {lever}: keep the best and {order}")
        assert lever_executed([Cell(cell, "", "", None, "agent")], markers, None) is ran


@pytest.mark.parametrize(
    ("order", "cell"),
    [
        (
            "interactions-or-ratios: add pixels per inch, parsed from ScreenResolution divided by "
            "Inches.",
            "kg = df['Weight'].str.extract(r'([0-9.]+)')[0]",
        ),
        (
            "categorical-encoding: convert Contract from one-hot to out-of-fold target encoding.",
            "charges = pd.to_numeric(df['TotalCharges'])",
        ),
    ],
)
def test_an_order_that_only_speaks_of_a_parse_is_not_done_by_one(order: str, cell: str) -> None:
    from iterate.core.coder import Cell, lever_executed

    markers = lever_markers_for_brief(f"next: {order}")
    assert not lever_executed([Cell(cell, "", "", None, "agent")], markers, None)


def test_what_the_order_names_stands_first_among_the_markers() -> None:
    order = "next: model-swap: replace HistGradientBoostingRegressor with XGBRegressor."
    assert lever_markers_for_brief(order)[:2] == ("xgb", "randomforest")


def test_the_history_names_no_model_that_only_crashed() -> None:
    """A plan then said that XGBRegressor had beaten the default, and it had never run."""
    from iterate.core.supervisor import _format_history

    exp = _scored_experiment("Swap the model", 0.62, "")
    cells = [
        {"code": "m = XGBRegressor().fit(Xa, ya)", "error": "ValueError: names"},
        {"code": "m = CatBoostRegressor(", "error": "SyntaxError: '(' was never closed"},
        {"code": "m = HistGradientBoostingRegressor().fit(Xa, ya)", "error": None},
    ]
    exp.candidate.changes["code"] = "\n\n".join(str(c["code"]) for c in cells)
    exp.candidate.changes["cells"] = [{**c, "source": "agent", "stdout": ""} for c in cells]
    assert "[used: HistGradientBoostingRegressor]" in _format_history([exp], "f1")[0]


def test_a_search_on_parsed_columns_is_not_done_by_parsing_them() -> None:
    from iterate.core.coder import Cell, lever_executed

    order = "next: hyperparameter-search: on the parsed Ram and Memory set max_depth to 3."
    parsed = Cell("gb = df['Ram'].str.extract(r'(\\d+)')[0]", "", "", None, "agent")
    markers = lever_markers_for_brief(order)
    assert not lever_executed([parsed], markers, None)
    assert lever_executed([Cell("m = HGB(max_depth=3)", "", "", None, "agent")], markers, None)


def test_a_search_written_as_a_loop_over_a_grid_counts_as_one() -> None:
    from iterate.core.coder import Cell, lever_executed

    cell = Cell("for p in ParameterGrid(grid):\n    fit(p)", "", "", None, "agent")
    markers = lever_markers_for_brief("next: hyperparameter-search: sweep l2 and max_depth.")
    assert lever_executed([cell], markers, None)


@pytest.mark.parametrize("metric", ["f1", "mae"])
def test_the_order_to_drop_weak_features_can_be_carried_out_on_the_default_model(
    metric: str,
) -> None:
    """To the letter, with labels in words or a number and a text column behind an encoder: on
    the encoded columns, and on the table's own."""
    from sklearn.compose import make_column_transformer
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    from iterate.core.supervisor import canonical_moves

    assert canonical_moves(metric)["feature-selection"] == (
        "drop the features whose permutation_importance on at most 1,000 rows of the validation "
        "split is not above zero, and re-measure"
    )
    rows = 400
    table = pd.DataFrame(
        {
            "city": ["Rome" if i % 2 else "Oslo" for i in range(rows)],
            "colour": [("red", "blue", "green")[i * 7 % 3] for i in range(rows)],
            "same": [1.0] * rows,
        }
    )
    answer = table["city"].map({"Rome": 9.5, "Oslo": 1.5})
    model = HistGradientBoostingRegressor(random_state=0, max_iter=5)
    if metric == "f1":
        answer = table["city"].map({"Rome": "stays", "Oslo": "leaves"})
        model = HistGradientBoostingClassifier(random_state=0, max_iter=5)
    text = ["city", "colour"]
    encoder = make_column_transformer(
        (OneHotEncoder(sparse_output=False), text),
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    train, validation = table[:300], table[300:]
    piped = make_pipeline(encoder, model).fit(train, answer[:300])
    ranked = permutation_importance(piped, validation, answer[300:], random_state=0)
    assert list(table.columns[ranked.importances_mean > 0]) == ["city"]

    encoded, held = encoder.transform(train), encoder.transform(validation)
    before = model.fit(encoded, answer[:300]).score(held, answer[300:])
    ranked = permutation_importance(model, held, answer[300:], random_state=0)
    kept = held.columns[ranked.importances_mean > 0]
    assert set(kept) <= {"city_Oslo", "city_Rome"}
    after = model.fit(encoded[kept], answer[:300]).score(held[kept], answer[300:])
    assert after == pytest.approx(before)


def test_carrying_out_the_order_to_drop_weak_features_tries_no_other_lever() -> None:
    from iterate.core.supervisor import run_ledger

    plain = _scored_experiment("plain", 0.5, "enc = OneHotEncoder()\nm = HGB().fit(Xa, ya)")
    dropped = _scored_experiment(
        "drop",
        0.5,
        "found = permutation_importance(m, Xb, yb, random_state=0).importances_mean\n"
        "kept = Xa.columns[found > 0]\n"
        "m = HGB().fit(Xa[kept], ya)",
    )
    tried = run_ledger([plain, dropped]).tried_levers
    assert tried == {"categorical-encoding", "feature-selection"}


def test_the_binary_threshold_guard_is_unchanged() -> None:
    """The measured binary case still moves f1 by ~0.02, so the lever stays legal
    there — the new guard must not widen into it."""
    from iterate.core.supervisor import dead_lever_reason

    brief = "next: imbalance-or-threshold: tune the decision threshold on validation"

    assert dead_lever_reason(brief, "f1") is None  # legal on binary f1
    assert dead_lever_reason(brief, "roc_auc") is not None  # ranking metric, still dead


_NEVER_HELPS = ["rmse", "mae", "r2", "roc_auc"]


def _fell_back(
    metric: str, *tried: str, multiclass: bool = False
) -> tuple[SupervisorDecision, _FakeLLM]:
    """What the harness orders itself, after two plans that make a score up, on a run whose
    tries used these."""
    sense = "minimize" if metric in ("rmse", "mae") else "maximize"
    result = ExperimentResult(
        experiment_id="b", metrics=Metrics(values={metric: 0.5}, primary=metric, direction=sense)
    )
    history = [
        _scored_experiment(code, 0.5, code).model_copy(update={"result": result}) for code in tried
    ]
    fake = _FakeLLM([_plan(False, "made up", _QUOTES.format("0.1234")) for _ in range(2)])
    decision = Supervisor(fake, metric=metric, multiclass=multiclass).decide(
        data_summary="d", baseline=result, history=history
    )
    assert len(fake.calls) == 2
    return decision, fake


@pytest.mark.parametrize("metric", _NEVER_HELPS)
def test_the_harness_never_orders_class_weights_where_they_cannot_help(metric: str) -> None:
    decision, _ = _fell_back(metric, "enc = OneHotEncoder()", multiclass=metric != "roc_auc")
    assert decision.title == "untried lever: feature-selection"
    assert "class_weight" not in decision.brief


@pytest.mark.parametrize("metric", _NEVER_HELPS)
def test_the_line_of_untried_levers_leaves_out_class_weights_where_they_cannot_help(
    metric: str,
) -> None:
    _, fake = _fell_back(metric, "enc = OneHotEncoder()", multiclass=metric != "roc_auc")
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert (
        "Levers tried: categorical-encoding | Levers NOT yet tried: numeric-transform, "
        "interactions-or-ratios, feature-selection, ensembling, hyperparameter-search, model-swap"
    ) in sent.splitlines()


_ORDERS_WEIGHTS = (
    "untried lever: imbalance-or-threshold",
    "next: imbalance-or-threshold: train with class_weight='balanced' on the current best "
    "pipeline.",
)
_ORDERS_NEITHER = (
    "untried lever: feature-selection",
    "next: feature-selection: drop the features whose permutation_importance on at most 1,000 "
    "rows of the validation split is not above zero, and re-measure.",
)


@pytest.mark.parametrize(
    ("metric", "multiclass", "order"),
    [
        *[(metric, False, _ORDERS_WEIGHTS) for metric in ("f1", "f1 of 1", "f1_macro")],
        *[(metric, False, _ORDERS_WEIGHTS) for metric in ("recall of 1", "balanced_accuracy")],
        *[(metric, False, _ORDERS_NEITHER) for metric in ("accuracy", "f1_weighted")],
        *[(metric, False, _ORDERS_NEITHER) for metric in ("precision of 1", "precision_macro")],
        ("f1_macro", True, _ORDERS_WEIGHTS),
        *[(metric, True, _ORDERS_NEITHER) for metric in ("accuracy", "f1_micro")],
        ("precision_macro", True, _ORDERS_NEITHER),
    ],
)
def test_the_harness_orders_class_weights_only_where_they_can_help_the_score(
    metric: str, multiclass: bool, order: tuple[str, str]
) -> None:
    """Weights buy finds of a rare label with false alarms, which works against accuracy and
    precision. The line of untried levers still offers the lever, and a model's own brief for
    weights runs."""
    decision, fake = _fell_back(metric, "enc = OneHotEncoder()", multiclass=multiclass)
    title, brief = order
    assert decision.title == title
    assert decision.brief.endswith(f". {brief}")
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "| Levers NOT yet tried: numeric-transform, imbalance-or-threshold, " in sent
    fake = _FakeLLM([_plan(False, "its own", _WEIGHTS)])
    result = _scored_experiment("a", 0.5, "x = 1")
    asked = Supervisor(fake, metric=metric, multiclass=multiclass).decide(
        data_summary="d", baseline=_baseline(), history=[result], carried_best=result
    )
    assert asked.title == "its own"


def _summary(
    target: list[Any], *, numeric: int = 2, words: int = 1, task: str = "classification"
) -> str:
    """What every agent reads of a table with this target and so many columns of each kind."""
    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.proposer import summarize_dataset

    rows = range(len(target))
    columns: dict[str, list[Any]] = {
        f"n{i}": [float(r * (i + 1) % 7) for r in rows] for i in range(numeric)
    }
    columns |= {f"w{i}": [f"v{r % 3}" for r in rows] for i in range(words)}
    table, answer = pd.DataFrame(columns), pd.Series(target)
    dataset = TabularDataset(
        table, answer, table[:0], answer[:0], "y", list(columns), 0, 0.2, "", task=task
    )
    return summarize_dataset(dataset)


def _shares(*shares: int) -> list[str]:
    return [f"label {n}" for n, share in enumerate(shares) for _ in range(share)]


@pytest.mark.parametrize(
    ("target", "even"),
    [
        (_shares(50, 50), True),
        (_shares(55, 45), True),
        (_shares(56, 44), False),
        (_shares(25, 25, 25, 25), True),
        (_shares(27, 26, 24, 23), True),
        (_shares(37, 33, 30), False),
        (_shares(35, 36, 29), False),
        (_shares(38, 31, 31), False),
        (_shares(*[10] * 10), True),
        (_shares(*[14] * 6, *[4] * 4), False),
        (_shares(*[46] * 6, 24), False),
    ],
    ids=[
        *("two halves", "the edge", "past the edge", "four alike", "four about alike"),
        *("one a little common", "one a little rare", "one that stands out", "ten alike"),
        *("four rare behind the six it names", "a rare seventh"),
    ],
)
def test_the_harness_orders_no_weights_where_the_labels_are_equally_common(
    target: list[str], even: bool
) -> None:
    """Read off the data summary as a run writes it, which names the six most common labels."""
    from iterate.core.supervisor import canonical_moves

    known = {"labels": len(set(target)), "data_summary": _summary(target)}
    assert ("imbalance-or-threshold" not in canonical_moves("f1_macro", **known)) is even


@pytest.mark.parametrize(
    ("numeric", "words", "left_out"),
    [
        (2, 1, set()),
        (12, 10, set()),
        (3, 0, {"categorical-encoding"}),
        (0, 3, {"numeric-transform", "interactions-or-ratios"}),
        (1, 2, {"interactions-or-ratios"}),
    ],
)
def test_the_harness_orders_no_step_that_the_table_has_no_column_for(
    numeric: int, words: int, left_out: set[str]
) -> None:
    from iterate.core.supervisor import canonical_moves

    summary = _summary(_shares(73, 27), numeric=numeric, words=words)
    menu = canonical_moves("f1", labels=2, data_summary=summary)
    assert canonical_moves("f1").keys() - menu.keys() == left_out


def test_a_run_hands_its_data_and_its_label_count_to_the_harness_own_orders() -> None:
    """Ten labels alike and numbers alone, so neither an encoding nor weights comes first."""
    prior = _scored_experiment("first", 0.58, "x = 1")
    fake = _FakeLLM([_plan(False, "again", "next: baseline: rebuild it.") for _ in range(2)])
    decision = Supervisor(fake, metric="f1_macro", multiclass=True, outputs=10).decide(
        data_summary=_summary(_shares(*[10] * 10), words=0), baseline=_baseline(), history=[prior]
    )
    assert decision.title == "untried lever: feature-selection"


def test_the_harness_gives_each_of_its_orders_once() -> None:
    """No try here leaves a word of its lever in its code, and some failed or were thrown out.
    Behind the last order the refused plan runs."""
    history = [_scored_experiment("first", 0.58, "x = 1")]
    ends: list[dict[str, Any]] = [{}, {STAMP: "finds fewer"}, {"critic_rejected": "a leak"}]
    given = []
    for n in range(9):
        fake = _FakeLLM([_plan(False, "again", "next: baseline: rebuild it.") for _ in range(2)])
        decision = Supervisor(fake, metric="f1").decide(
            data_summary="d", baseline=_baseline(), history=history, carried_best=history[0]
        )
        given.append(decision.title.removeprefix("untried lever: "))
        tried = _scored_experiment(decision.title, 0.5, "x = 1")
        tried.candidate.changes.update(ends[n % 3])
        if n == 3:
            tried.result = ExperimentResult(experiment_id="f", error="lost")
        history.append(tried)
    assert given == [
        "categorical-encoding",
        "imbalance-or-threshold",
        "feature-selection",
        "interactions-or-ratios",
        "hyperparameter-search",
        "model-swap",
        "ensembling",
        "numeric-transform",
        "again",
    ]


@pytest.mark.parametrize(
    ("family", "brief"),
    [
        ("tabular", "next: baseline: rebuild it."),
        ("prompt", "next: read-the-mistakes: rank the baseline again."),
    ],
)
def test_the_log_says_that_a_refused_plan_runs_for_want_of_an_order(
    family: str, brief: str, caplog: pytest.LogCaptureFixture
) -> None:
    from iterate.core.supervisor import _CANONICAL_MOVES, _PROMPT_MOVES

    word, orders = ("move", _PROMPT_MOVES) if family == "prompt" else ("lever", _CANONICAL_MOVES)
    history = [_scored_experiment(f"untried {word}: {lever}", 0.5, "x = 1") for lever in orders]
    fake = _FakeLLM([_plan(False, "Baseline", brief) for _ in range(2)])
    with caplog.at_level("INFO", logger="iterate.core.supervisor"):
        decision = Supervisor(fake, metric="f1", family=family).decide(
            data_summary="d", baseline=_baseline(), history=history
        )
    assert decision.title == "Baseline"
    assert caplog.messages == [
        "supervisor: rejected a baseline re-brief ('Baseline')",
        "supervisor: baseline re-brief ('Baseline') persisted; nothing is left to order in its "
        "place, so that plan runs all the same",
    ]


@pytest.mark.parametrize(
    ("rule", "forbidden"),
    [
        ("never use xgboost", "model-swap"),
        ("don't swap the model", "model-swap"),
        ("don\u2019t change the estimator", "model-swap"),
        ("no class weights please", "imbalance-or-threshold"),
        ("never drop a column", "feature-selection"),
        ("keep all my columns", "feature-selection"),
        ("no feature engineering", "interactions-or-ratios"),
        ("don't add new columns", "interactions-or-ratios"),
        ("work without grid search", "hyperparameter-search"),
        ("skip the ensembles", "ensembling"),
        ("no logistic regression", "ensembling"),
        ("no other library", "model-swap"),
        ("use only linear models", "model-swap"),
        ("stick to lightgbm", "model-swap"),
        ("use only HistGradientBoosting", "model-swap"),
        ("only gradient boosting", None),
        ("we cannot use xgboost here", "model-swap"),
        ("stop adding features", "interactions-or-ratios"),
        ("never transform the numbers", "numeric-transform"),
        ("leave the encoding as it is, don't touch it", "categorical-encoding"),
        ("keep the encoding of City", "categorical-encoding"),
        ("never one-hot encode", None),
        ("do not tune the threshold", None),
        ("not every column matters", None),
        ("never use lightgbm", None),
        ("xgboost is worth a try", None),
        ("keep trying new models", None),
        ("always keep it simple", None),
    ],
)
def test_the_harness_orders_nothing_that_a_typed_rule_forbids(
    rule: str, forbidden: str | None
) -> None:
    from iterate.core.supervisor import _CANONICAL_MOVES, _fallback_move

    history = [_scored_experiment("first", 0.58, "x = 1")]
    given = []
    while (order := _fallback_move(history, "f1", rules=("be quick", rule))) is not None:
        given.append(order[0].removeprefix("untried lever: "))
        history.append(_scored_experiment(order[0], 0.5, "x = 1"))
    left_out = [lever for lever in _CANONICAL_MOVES if lever not in given]
    assert left_out == ([forbidden] if forbidden else [])


def test_a_typed_rule_can_name_every_order_the_harness_can_give() -> None:
    from iterate.core.supervisor import _CANONICAL_MOVES, _IN_A_RULE, _PROMPT_MOVES, _SCORING_MOVES

    assert _IN_A_RULE.keys() == (_CANONICAL_MOVES | _PROMPT_MOVES | _SCORING_MOVES).keys()


@pytest.mark.parametrize(
    ("family", "rule", "order"),
    [
        ("tabular", "never use xgboost", "untried lever: ensembling"),
        ("tabular", "use xgboost next", "untried lever: model-swap"),
        ("prompt", "never put examples into it", "untried move: output-discipline"),
        ("prompt_scoring", "no worked examples", "untried move: fix-the-compression"),
    ],
)
def test_a_typed_rule_reaches_the_harness_own_order(family: str, rule: str, order: str) -> None:
    """The orders before it have been given."""
    given = [
        *(f"untried lever: {lever}" for lever in ("categorical-encoding", "feature-selection")),
        *("untried lever: imbalance-or-threshold", "untried lever: interactions-or-ratios"),
        *("untried lever: hyperparameter-search", "untried move: define-the-hard-case"),
        "untried move: describe-the-scale",
    ]
    fake = _FakeLLM([_plan(False, "Baseline", "next: rebuild the baseline.") for _ in range(2)])
    decision = Supervisor(fake, metric="f1", family=family).decide(
        data_summary="d",
        baseline=_baseline(),
        history=[_scored_experiment(title, 0.5, "x = 1") for title in given],
        standing_rules=(rule,),
    )
    assert decision.title == order


@pytest.mark.parametrize(
    ("untried", "order"),
    [
        (
            "model-swap",
            "next: model-swap: swap the estimator for XGBRegressor with defaults, same "
            "preprocessing.",
        ),
        (
            "ensembling",
            "next: ensembling: average the current best model with a Ridge in a VotingRegressor on "
            "the same features.",
        ),
    ],
)
def test_on_a_number_the_harness_orders_a_regressor_and_an_average(
    untried: str, order: str
) -> None:
    """The steps for labels were a classifier and a vote. The change a try makes on this order
    also holds a word the check on the Coder's code looks for."""
    from iterate.core.supervisor import _CANONICAL_MOVES, _LEVER_MARKERS, canonical_moves

    tried = [m[0] for lever, m in _LEVER_MARKERS.items() if lever != untried]
    decision, _ = _fell_back("mae", *tried)
    assert decision.title == f"untried lever: {untried}"
    assert decision.brief.endswith(order)
    assert any(m in order.lower() for m in lever_markers_for_brief(order))
    assert list(canonical_moves("mae")) == [k for k in _CANONICAL_MOVES if "threshold" not in k]
    for words in canonical_moves("mae").values():
        assert not any(w in words for w in ("Classifier", "Logistic", "vote ", "class_weight"))


def test_the_loops_own_best_settles_the_dead_ends() -> None:
    """A prompt pass the provider left records out of stores a score over fewer records:
    higher than the loop's best, and lost to it on the records both got answers for.
    The loop's best is the ruler, and its own lever is never called a dead end."""
    from iterate.core.supervisor import _dead_ends
    from iterate.schemas.experiment import ExperimentDigest

    def digest(helped: str, score: float) -> ExperimentDigest:
        return ExperimentDigest(
            techniques=[], score=score, what_helped=[helped], what_hurt=[],
            data_insights=[], takeaway="t",
        )

    fewer = _scored_experiment("fewer records", 0.75, "x = 1").model_copy(
        update={"digest": digest("an example per label: 0.70 -> 0.75", 0.75)}
    )
    banked = _scored_experiment("banked", 0.70, "x = 1").model_copy(
        update={"digest": digest("a definition of toxic: 0.65 -> 0.70", 0.70)}
    )
    between = _scored_experiment("between", 0.72, "x = 1").model_copy(
        update={"digest": digest("a shorter system prompt: 0.65 -> 0.72", 0.72)}
    )
    assert "a definition of toxic" in _dead_ends([fewer, banked])
    assert "a definition of toxic" not in _dead_ends([fewer, banked], banked)
    # Above the loop's best it lost to no one: the stored 0.75 is not the ruler.
    assert "a shorter system prompt" in _dead_ends([fewer, between])
    assert "a shorter system prompt" not in _dead_ends([fewer, between], banked)


@pytest.mark.parametrize(
    ("marks", "lost_by"),
    [
        ({}, "its holdout was 0.8014, not the best"),
        ({"failed_eval": "finds fewer than the base"}, "thrown out, it finds fewer than the base"),
    ],
    ids=["it scored lower", "a bar threw it out"],
)
def test_the_prompt_a_won_switch_carries_is_no_dead_end(
    marks: dict[str, Any], lost_by: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The switch asked the prompt of try 1 at another model and won, so the best scores higher
    than the try that wrote its prompt. What that try said to hurt stays, and so does what
    helped a try whose prompt the switch does not carry."""
    _no_lines_on_earlier_tries(monkeypatch)

    def session(iteration: int, brief: str, score: float, **said: list[str]) -> Experiment:
        digest = ExperimentDigest(**said)  # type: ignore[arg-type]
        return _prompt_try(brief, score).model_copy(
            update={"iteration": iteration, "digest": digest}
        )

    wrote = session(
        1, _READ, 0.8014, what_helped=["v3 (rule on venting): 0.7928"], what_hurt=["v5: 0.7664"]
    )
    wrote.candidate.changes.update(marks)
    switch = _prompt_try("the prompt from iteration 1, asked at b in place of a", 0.8070)
    later = session(3, _FEW_SHOT, 0.8059, what_helped=["four quoted insults: 0.7810"])

    def dead_ends(prompt_from: int, *run: Experiment) -> str:
        switch.candidate.changes["switch"] = {"outcome": "switched", "prompt_from": prompt_from}
        decision, _ = _prompt_decide([*run], switch, _RULE)
        return decision.brief.split("Known dead ends this run (do NOT retry): ")[1]

    assert dead_ends(1, wrote, switch) == "v5: 0.7664."
    assert dead_ends(1, wrote, switch, later) == (
        "four quoted insults: 0.7810 — settled: its holdout was 0.8059, not the best; v5: 0.7664."
    )
    # A switch that carries the starting prompt speaks for no try.
    assert f"v3 (rule on venting): 0.7928 — settled: {lost_by}" in dead_ends(0, wrote, switch)


# ─── the prompt dead-lever guard (v0.7 Day 13c) ──────────────────────────────


def _prompt_try(
    brief: str, score: float | None, metric: str = "f1", sense: str = "maximize"
) -> Experiment:
    """A prompt session as the loop stores it: the grounded brief, and its holdout
    score, or a failed session when the score is None."""
    result = (
        ExperimentResult(experiment_id="p", error="the session died")
        if score is None
        else ExperimentResult(
            experiment_id="p",
            metrics=Metrics(values={metric: score}, primary=metric, direction=sense),
        )
    )
    return Experiment(
        candidate=Candidate(description=brief[6:40], changes={"code": "x"}, rationale="r"),
        target="prompt",
        hypothesis=f"so far: best {metric}=0.8000 via 'x'. {brief}",
        status="failed" if score is None else "completed",
        result=result,
    )


_READ = "next: read-the-mistakes: rank the baseline on SAMPLE and print the rows it got wrong."
_FEW_SHOT = "next: few-shot: add three examples of quoted insults from EXAMPLES."
_RULE = "next: decision-rule: state the rule the correct answers imply."


def _prompt_decide(
    run: list[Experiment],
    best: Experiment | None,
    *briefs: str,
    family: str = "prompt",
    metric: str = "f1",
    baseline: ExperimentResult | None = None,
) -> tuple[SupervisorDecision, _FakeLLM]:
    """One decision of a prompt run whose session briefs ``briefs`` in turn, each titled
    with the class it names."""
    fake = _FakeLLM([_plan(False, brief.split(":")[1].strip(), brief) for brief in briefs])
    decision = Supervisor(fake, metric=metric, family=family).decide(
        data_summary="d",
        baseline=baseline or _baseline(),
        history=run,
        carried_best=best,
        this_run=run,
    )
    return decision, fake


@pytest.mark.parametrize(
    ("family", "rung"),
    [("prompt", "READ THE MISTAKES"), ("prompt_scoring", "READ THE ERRORS")],
)
def test_a_prompt_brief_that_starts_over_is_answered_by_its_own_ladder(
    family: str, rung: str
) -> None:
    again = "next: baseline: rebuild the baseline prompt and rank it."
    best = _prompt_try(_READ, 0.80)
    _, fake = _prompt_decide([best], best, again, _RULE, family=family)
    nudge = str(fake.calls[1][-1].content)
    assert f"so the {rung} rung fires ONCE per run and must not fire again" in nudge
    assert "lever class" not in nudge


@pytest.mark.parametrize(
    ("brief", "starts_over"),
    [
        ("next: read-the-mistakes: rank the baseline prompt on SAMPLE again.", True),
        ("next: read-the-errors: rank the baseline on SAMPLE again.", True),
        ("next: baseline: rank the baseline prompt.", True),
        ("next: rank the baseline prompt and print the wrong rows.", True),
        ("next: rank it on SAMPLE again and print every row that is wrong: the baseline.", True),
        ("next: read the mistakes: rank the baseline prompt on SAMPLE again.", True),
        ("next: Output Discipline: the baseline answers in a sentence, so ask for a word.", False),
        ("next: reader-role: the baseline speaks to nobody, so name who reads it.", False),
        ("next: decision-rule: the baseline never said what irony is, so add a rule.", False),
        ("next: role-framing: the baseline prompt has no role, so give it one.", False),
        ("next: fix-the-bias: the baseline errors lean high, so say that 1 is common.", False),
        ("next: few-shot: ground the baseline with three examples from EXAMPLES.", False),
        ("next: reframe: the baseline asks for a label, so split the judgement in two.", False),
        ("next: repair: the baseline session failed to submit, so call submit(best()).", False),
    ],
)
def test_only_the_first_rung_of_a_prompt_ladder_starts_over(brief: str, starts_over: bool) -> None:
    """The model reads of a baseline prompt to beat in every message, so it uses the word."""
    best = _prompt_try(_READ, 0.80)
    decision, fake = _prompt_decide([best], best, brief, _RULE)
    assert len(fake.calls) == (2 if starts_over else 1)
    asked = brief.split(":")[1].strip()
    assert decision.title == ("decision-rule" if starts_over else asked)


def test_a_prompt_class_that_lost_twice_running_is_nudged_off_a_third_brief() -> None:
    """The ladder's PIVOT rule as a guard: the last two sessions briefed the same class
    and neither beat the best, so a third brief of it is sent back once."""
    best = _prompt_try(_READ, 0.80)
    first = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.78)
    second = _prompt_try("next: few-shot: swap in six harder examples.", 0.77)
    decision, fake = _prompt_decide([best, first], best, _FEW_SHOT)
    assert decision.title == "few-shot"  # one loss is not two
    assert len(fake.calls) == 1
    decision, fake = _prompt_decide([best, first, second], best, _FEW_SHOT, _RULE)
    assert decision.title == "decision-rule"
    assert len(fake.calls) == 2
    nudge = fake.calls[1][-1].content or ""
    assert "'few-shot' lost twice running this run: f1 0.7800 then 0.7700" in nudge
    assert "the best is 0.8000" in nudge
    assert "PIVOT" in nudge
    failed = _prompt_try("next: few-shot: swap in six harder examples.", None)
    decision, fake = _prompt_decide([best, first, failed], best, _FEW_SHOT, _RULE)
    assert decision.title == "decision-rule"  # a failed session did not beat the best either
    assert "f1 0.7800 then failed" in (fake.calls[1][-1].content or "")


def test_a_prompt_class_that_won_this_run_is_never_refused() -> None:
    """Refining the class the best holds stays open, and so does a class that set the
    best once and was overtaken. The same two losses from a class that never set it are
    sent back."""
    read = _prompt_try(_READ, 0.80)
    won = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.84)
    lost = _prompt_try("next: few-shot: swap in six harder examples.", 0.83)
    decision, fake = _prompt_decide([read, won, lost], won, _FEW_SHOT)
    assert decision.title == "few-shot"
    assert len(fake.calls) == 1
    rule = _prompt_try(_RULE, 0.86)
    again = _prompt_try("next: few-shot: add one example per label.", 0.82)
    decision, fake = _prompt_decide([read, won, rule, lost, again], rule, _FEW_SHOT)
    assert decision.title == "few-shot"
    assert len(fake.calls) == 1
    never = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.79)
    decision, fake = _prompt_decide([read, never, rule, lost, again], rule, _FEW_SHOT, _RULE)
    assert decision.title == "decision-rule"
    assert len(fake.calls) == 2
    # A pass the provider left records out of can store a higher score than the loop's
    # best and still have lost to it; the class the best holds stays open all the same.
    fewer = _prompt_try(_RULE, 0.88)
    held = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.84)
    decision, fake = _prompt_decide([read, fewer, held, lost], held, _FEW_SHOT)
    assert decision.title == "few-shot"
    assert len(fake.calls) == 1


def test_on_a_lower_is_better_prompt_metric_a_lower_score_is_the_win() -> None:
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"mae": 0.90}, primary="mae", direction="minimize"),
    )

    def mae(brief: str, score: float) -> Experiment:
        return _prompt_try(brief, score, metric="mae", sense="minimize")

    read, rule = mae(_READ, 0.80), mae(_RULE, 0.60)
    won = mae("next: few-shot: add three examples spanning the range.", 0.70)
    lost = mae("next: few-shot: add six examples near the ends.", 0.75)
    again = mae("next: few-shot: add one example per point.", 0.72)
    decision, fake = _prompt_decide(
        [read, won, rule, lost, again], rule, _FEW_SHOT, metric="mae", baseline=baseline
    )
    assert decision.title == "few-shot"  # it set the best once, at 0.70
    assert len(fake.calls) == 1
    never = mae("next: few-shot: add three examples spanning the range.", 0.85)
    _, fake = _prompt_decide(
        [read, never, rule, lost, again], rule, _FEW_SHOT, _RULE, metric="mae", baseline=baseline
    )
    assert "mae 0.7500 then 0.7200, and the best is 0.6000" in (fake.calls[1][-1].content or "")


def test_the_prompt_dead_lever_guard_never_runs_on_a_table_or_image_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iterate.core import supervisor as sup

    run = [
        _prompt_try(_READ, 0.80),
        _prompt_try("next: few-shot: add three examples of sarcasm.", 0.78),
        _prompt_try("next: few-shot: swap in six harder examples.", 0.77),
    ]
    _, fake = _prompt_decide(run, run[0], _FEW_SHOT, _RULE)
    assert len(fake.calls) == 2  # a prompt run sends the third brief back

    def boom(*_: object, **__: object) -> str | None:
        raise AssertionError("the dead-lever guard reads a prompt run's classes only")

    monkeypatch.setattr(sup, "_prompt_dead_lever_reason", boom)
    decision, fake = _prompt_decide(run, run[0], _FEW_SHOT, family="tabular")
    assert decision.title == "few-shot"
    assert len(fake.calls) == 1
    image = _FakeLLM([_plan(False, "few-shot", _FEW_SHOT), _plan(False, "few-shot", _FEW_SHOT)])
    Supervisor(image, metric="f1", family="vision").decide(
        data_summary="120 rows", baseline=_baseline(), history=[]
    )


def test_a_dead_prompt_class_briefed_again_falls_back_to_a_class_never_briefed() -> None:
    hard = _prompt_try("next: define-the-hard-case: quoting abuse to condemn it is fine.", 0.80)
    first = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.78)
    second = _prompt_try("next: few-shot: swap in six harder examples.", 0.77)
    decision, fake = _prompt_decide([hard, first, second], hard, _FEW_SHOT, _FEW_SHOT)
    assert len(fake.calls) == 2
    assert decision.title == "untried move: output-discipline"
    assert "next: output-discipline:" in decision.brief
    assert decision.brief.startswith("so far:")


def test_the_dead_lever_guard_counts_this_runs_sessions_only() -> None:
    """Memory can hold an earlier run under the same name, and its losses are not this
    run's."""
    earlier = [
        _prompt_try(_READ, 0.80),
        _prompt_try("next: few-shot: add three examples of sarcasm.", 0.78),
        _prompt_try("next: few-shot: swap in six harder examples.", 0.77),
    ]
    fake = _FakeLLM([_plan(False, "few-shot", _FEW_SHOT), _plan(False, "few-shot", _FEW_SHOT)])
    decision = Supervisor(fake, metric="f1", family="prompt").decide(
        data_summary="d",
        baseline=_baseline(),
        history=earlier,
        carried_best=earlier[0],
        this_run=[],
    )
    assert decision.title == "few-shot"
    assert len(fake.calls) == 1
    fake = _FakeLLM([_plan(False, "few-shot", _FEW_SHOT), _plan(False, "few-shot", _FEW_SHOT)])
    Supervisor(fake, metric="f1", family="prompt").decide(
        data_summary="d", baseline=_baseline(), history=earlier, carried_best=earlier[0]
    )
    assert len(fake.calls) == 2  # the same rows read as this run send it back


def test_the_guard_is_quiet_while_no_session_has_beaten_the_baseline() -> None:
    """The v0.5 irony run of 2026-09-08 (run b220457a): two define-the-hard-case briefs
    lost to the baseline and the third set the run's best. With no best yet there is
    nothing to lose to, so the third brief goes through; once a session has set a best,
    the same two losses send it back."""
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"f1": 0.7652}, primary="f1", direction="maximize"),
    )
    hard = "next: define-the-hard-case: say that mock-praise is ironic and frustration is not."
    first = _prompt_try("next: define-the-hard-case: name mock-praise as irony.", 0.7442)
    second = _prompt_try("next: define-the-hard-case: set mock-praise against frustration.", 0.7287)
    decision, fake = _prompt_decide([first, second], None, hard, baseline=baseline)
    assert decision.title == "define-the-hard-case"
    assert len(fake.calls) == 1
    read = _prompt_try(_READ, 0.7700)
    _, fake = _prompt_decide([read, first, second], read, hard, _RULE, baseline=baseline)
    assert len(fake.calls) == 2


def test_a_switch_between_two_prompt_losses_does_not_reset_them() -> None:
    """After sessions with no gain the loop may ask the best prompt at another pair. The
    switch briefs nothing, so the losses on either side of it are still two in a row."""
    best = _prompt_try(_READ, 0.80)
    first = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.78)
    switch = _prompt_try("the prompt from iteration 1, unchanged, asked at b in place of a", 0.79)
    switch.candidate.changes["switch"] = {"outcome": "stayed"}
    second = _prompt_try("next: few-shot: swap in six harder examples.", 0.77)
    decision, fake = _prompt_decide([best, first, switch, second], best, _FEW_SHOT, _RULE)
    assert decision.title == "decision-rule"
    assert len(fake.calls) == 2


def test_a_switch_that_won_is_the_bar_the_sessions_after_it_lose_to() -> None:
    """A switch that won moves the best to another pair. Two sessions there that score
    above the old pair's best and below the switch's lost twice running. One that stayed
    moved nothing, whatever it scored over the whole holdout."""
    read = _prompt_try(_READ, 0.75)
    switch = _prompt_try("the prompt from iteration 1, unchanged, asked at b in place of a", 0.85)
    switch.candidate.changes["switch"] = {"outcome": "switched"}
    first = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.80)
    second = _prompt_try("next: few-shot: swap in six harder examples.", 0.82)
    decision, fake = _prompt_decide([read, switch, first, second], switch, _FEW_SHOT, _RULE)
    assert decision.title == "decision-rule"
    assert "f1 0.8000 then 0.8200, and the best is 0.8500" in (fake.calls[1][-1].content or "")
    stayed = _prompt_try("the prompt from iteration 1, unchanged, asked at b in place of a", 0.90)
    stayed.candidate.changes["switch"] = {"outcome": "stayed"}
    rule = _prompt_try(_RULE, 0.83)
    third = _prompt_try("next: few-shot: add one example per label.", 0.81)
    run = [read, stayed, first, rule, second, third]
    decision, fake = _prompt_decide(run, rule, _FEW_SHOT, _RULE)
    assert decision.title == "few-shot"  # it set the best at 0.80
    assert len(fake.calls) == 1


def test_a_pass_weighed_on_the_records_both_answered_is_judged_as_the_loop_judged_it() -> None:
    """A pass the provider left records out of stores its score over the records it got,
    and the loop weighs it against the best on the records both answered. A class that
    won there with a lower stored score is never refused, and one that lost there with a
    higher stored score is refused after two more losses."""
    read = _prompt_try(_READ, 0.80)
    won = _prompt_try("next: few-shot: add three examples of sarcasm.", 0.79)
    won.candidate.changes["compared_on_common_records"] = [0.82, 0.80]
    role = _prompt_try("next: role-framing: answer as a moderator who knows sarcasm.", 0.85)
    lost = [_prompt_try("next: few-shot: swap in six harder examples.", s) for s in (0.83, 0.84)]
    decision, fake = _prompt_decide([read, won, role, *lost], role, _FEW_SHOT, _RULE)
    assert decision.title == "few-shot"
    assert len(fake.calls) == 1
    fewer = _prompt_try(_RULE, 0.88)
    fewer.candidate.changes["compared_on_common_records"] = [0.79, 0.80]
    again = [_prompt_try("next: decision-rule: name the rule for quotes.", s) for s in (0.83, 0.84)]
    decision, fake = _prompt_decide([read, fewer, role, *again], role, _RULE, _FEW_SHOT)
    assert decision.title == "few-shot"
    assert "'decision-rule' lost twice running this run: f1 0.8300 then 0.8400" in (
        fake.calls[1][-1].content or ""
    )


# The STS-B run of 2026-08-11 (run 5e1d7916 in the stored memory.db): pearson, a 0.8690
# baseline, and each session's "next:" slot as recorded, with its holdout score.
_STSB = (
    (
        "next: read-the-errors: measure the baseline on a sample of training rows and print "
        "the biggest over- and under-estimates next to their true values.",
        0.9222,
    ),
    (
        "next: describe-the-scale: The target range is 0-5; define what a 0 (completely "
        "different), a 2.5 (partially similar), and a 5 (identical) mean in terms of "
        "actions/objects to ensure the model doesn't invent its own scale.",
        0.9201,
    ),
    (
        "next: describe-the-scale: the errors are spread across the range (e.g., 3.5 vs 4.0, "
        "1.0 vs 3.5), so define what 0, 2.5, and 5 mean in terms of action/object overlap to "
        "ground the model's internal scale.",
        0.9165,
    ),
    (
        "next: describe-the-scale: The model over-scores cases with shared actions but "
        "different objects (e.g., 'cutting flowers' vs 'cutting broccoli') as 4.0 instead of "
        "~1.0; define what a 5.0 represents versus a 3.0 to clarify the impact of object "
        "identity on the score.",
        0.9211,
    ),
)


def test_the_recorded_stsb_run_is_stopped_once_two_scale_briefs_have_lost() -> None:
    """Carry-in 4's replay. Iterations 2 to 4 all briefed describe-the-scale and all three
    scored below iteration 1. The guard is quiet on the briefs of iterations 2 and 3, sends
    back the one of iteration 4, and when the model repeats it the harness briefs the next
    rung of the scoring ladder, which the run never tried."""
    run = [_prompt_try(brief, score, metric="pearson") for brief, score in _STSB]
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"pearson": 0.8690}, primary="pearson", direction="maximize"),
    )
    calls = []
    for iteration in (2, 3, 4):
        brief = _STSB[iteration - 1][0]
        decision, fake = _prompt_decide(
            run[: iteration - 1],
            run[0],
            brief,
            brief,
            family="prompt_scoring",
            metric="pearson",
            baseline=baseline,
        )
        calls.append(len(fake.calls))
    assert calls == [1, 1, 2]
    nudge = fake.calls[1][-1].content or ""
    assert (
        "'describe-the-scale' lost twice running this run: pearson 0.9201 then 0.9165, "
        "and the best is 0.9222"
    ) in nudge
    assert decision.title == "untried move: anchor-with-examples"
    assert "describe-the-scale" not in decision.brief.split("next:", 1)[1]


_CLAIMS_A_SCORE = "next: read-the-errors: the previous best was 0.1234, so look at the misses again."


@pytest.mark.parametrize("metric", ["mae", "pearson"])
def test_a_prompt_that_answers_with_a_number_gets_the_steps_of_its_own_ladder(metric: str) -> None:
    """The guard fires twice, and the harness orders the rungs that need no errors read, one a
    try: never a step for a table, nor one about the edge between two answers."""
    from iterate.core.scoring import direction
    from iterate.prompts import PROMPTS

    sense = direction(metric)
    baseline = ExperimentResult(
        experiment_id="b", metrics=Metrics(values={metric: 0.9}, primary=metric, direction=sense)
    )
    run = [_prompt_try(_READ, 0.8, metric=metric, sense=sense)]
    ordered = []
    for _ in range(4):
        decision, fake = _prompt_decide(
            run,
            run[0],
            _CLAIMS_A_SCORE,
            _CLAIMS_A_SCORE,
            family="prompt_scoring",
            metric=metric,
            baseline=baseline,
        )
        assert len(fake.calls) == 2
        ordered.append((decision.title, decision.brief.split("next: ", 1)[1]))
        step = f"next: {ordered[-1][1]}"
        run.append(_prompt_try(step, 0.8, metric=metric, sense=sense))

    assert ordered == [
        (
            "untried move: describe-the-scale",
            "describe-the-scale: say in the system message what the lowest, the middle and the "
            "highest score mean in words, so the model does not invent a scale of its own.",
        ),
        (
            "untried move: anchor-with-examples",
            "anchor-with-examples: add 3 to 6 worked examples drawn from EXAMPLES, the training "
            "rows never measured, chosen to span the range rather than cluster in the middle.",
        ),
        (
            "untried move: fix-the-compression",
            "fix-the-compression: ask the model to use the whole range and commit to extremes "
            "when they are warranted.",
        ),
        # Nothing is left to order, so the model's own brief goes through.
        ("read-the-errors", _CLAIMS_A_SCORE.removeprefix("next: ")),
    ]
    ladder = PROMPTS["supervisor"]["prompt_scoring_system"]
    steps = [title.removeprefix("untried move: ").replace("-", " ") for title, _ in ordered[:3]]
    rungs = [ladder.index(f". {step.upper()}. ") for step in steps]
    assert rungs == sorted(rungs)


def test_a_prompt_that_answers_with_a_label_keeps_its_own_steps() -> None:
    run = [_prompt_try(_READ, 0.8)]
    decision, _ = _prompt_decide(run, run[0], _CLAIMS_A_SCORE, _CLAIMS_A_SCORE)
    assert decision.title == "untried move: define-the-hard-case"


# ─── a try that broke a bar (v0.8 Day 2) ─────────────────────────────────────


def _held(
    title: str,
    found: tuple[int, int],
    *,
    at_least: float | None = None,
    code: str = "x = 1",
    hypothesis: str = "h",
    digest: ExperimentDigest | None = None,
    iteration: int = 1,
    **marks: Any,
) -> Experiment:
    """A try that finds these numbers of rows, held to a bar on y = yes as a run holds it. The
    base finds 60 of the 100. ``marks``: what else the run says of it."""
    exp = Experiment(
        candidate=Candidate(description=title, changes={"code": code, **marks}, rationale="r"),
        target="tabular-model",
        hypothesis=hypothesis,
        status="completed",
        iteration=iteration,
        result=_finds(*found),
        digest=digest,
    )
    judge = _one_bar(at_least)
    judge.start(_finds(60, 60))
    judge.stamp(exp)
    return exp


@pytest.mark.parametrize(
    ("digest", "idea"),
    [
        (None, "a random forest"),
        (ExperimentDigest(what_helped=["500 trees beat boosting"]), "500 trees beat boosting"),
    ],
    ids=["no digest", "digest"],
)
@pytest.mark.parametrize("before", [[(60, 40)], []], ids=["beside a best", "with no best"])
def test_a_broken_bar_counts_as_a_loss(
    before: list[tuple[int, int]],
    digest: ExperimentDigest | None,
    idea: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The forest scores 0.6207, over the best's 0.6, and loses 15 of the 60 the base finds."""
    _no_lines_on_earlier_tries(monkeypatch)
    kept = [_held("tuned boosting", found) for found in before]
    forest = _held("a random forest", (45, 0), hypothesis=_FOREST_HYPOTHESIS, digest=digest)
    fake = _FakeLLM(
        [
            _plan(False, "again", _FOREST_REBRIEF),
            _plan(False, "enc", "next: categorical-encoding: frequency-encode the city."),
        ]
    )

    decision = Supervisor(fake, metric="f1 of yes").decide(
        data_summary="d",
        baseline=_finds(60, 60),
        history=[*kept, forest],
        carried_best=kept[0] if kept else None,
    )

    broke = "it finds clearly fewer with y = yes than the base"
    refused = (
        f"'randomforest' was already measured this run and thrown out: {broke}; pick a different "
        "technique"
    )
    assert refused in str(fake.calls[1][-1].content)
    assert decision.title == "enc"
    lost = f"Known dead ends this run (do NOT retry): {idea} — settled: thrown out, {broke}."
    assert decision.brief.endswith(f" {lost}")


_BROKE = "finds clearly fewer with y = yes than the base"
_THROWN_OUT = f"[thrown out, it {_BROKE}: a real score, but never the winner]"

_WEIGHTS = "next: imbalance-or-threshold: train with class_weight balanced."
_FOREST = "RandomForestClassifier"
# The brief's change stood in no cell that ran, or the session handed in nothing at all.
_NEVER_RAN: dict[str, Any] = {"lever_unmeasured": True}
_FALLBACK: dict[str, Any] = {"cells": [{"source": "fallback", "code": "x = 1"}]}
_AGAIN: dict[str, Any] = {"duplicate_submission": True}


def _hands_in(model: str) -> str:
    return (
        f"m = {model}(random_state=0)\nm.fit(X, y)\n"
        "pd.Series(m.predict(X_holdout)).to_csv('predictions.csv', index=False)"
    )


@pytest.mark.parametrize(
    ("asked", "model", "marks", "again", "refused"),
    [
        (_WEIGHTS, _FOREST, _NEVER_RAN, _WEIGHTS, None),
        (_WEIGHTS, _FOREST, _NEVER_RAN | _AGAIN, _WEIGHTS, None),
        (_WEIGHTS, "LogisticRegression", _FALLBACK, _WEIGHTS, None),
        (_WEIGHTS, _FOREST, _NEVER_RAN, _FOREST_REBRIEF, "randomforest"),
        (_FOREST_HYPOTHESIS, _FOREST, {}, _FOREST_REBRIEF, "randomforest"),
        (_FOREST_HYPOTHESIS, _FOREST, _AGAIN, _FOREST_REBRIEF, "randomforest"),
        (_WEIGHTS, _FOREST, _AGAIN, _WEIGHTS, "class_weight"),
    ],
    ids=[
        *("it never ran", "never ran, old answers", "the fallback scored"),
        *("handed in unasked", "it ran", "it ran, old answers", "it ran in a forest, old answers"),
    ],
)
def test_a_broken_bar_refuses_only_an_idea_that_ran(
    asked: str, model: str, marks: dict[str, Any], again: str, refused: str | None
) -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    broke = _held("a try", (45, 0), code=_hands_in(model), hypothesis=asked, **marks)

    assert _recommissions_a_measured_lost_technique(again, [broke], None) == (
        refused
        and f"'{refused}' was already measured this run and thrown out: it {_BROKE}; pick a "
        "different technique"
    )


@pytest.mark.parametrize("marks", [_NEVER_RAN, _FALLBACK], ids=["never ran", "fallback"])
def test_an_idea_that_never_ran_is_briefed_again_as_a_new_one(marks: dict[str, Any]) -> None:
    broke = _held("class weights", (45, 0), hypothesis=_WEIGHTS, **marks)
    fake = _FakeLLM([_plan(False, "again", _WEIGHTS)])

    decision = Supervisor(fake, metric="f1 of yes").decide(
        data_summary="d", baseline=_finds(60, 60), history=[broke], carried_best=None
    )

    assert decision.title == "again"
    assert "dead ends" not in decision.brief


def test_a_change_that_never_ran_was_not_measured_by_the_score_beside_it() -> None:
    """The model that try handed in was."""
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    best = _scored_experiment("best", 0.62, "x = 1")
    lost = _scored_experiment("a try", 0.58, _hands_in(_FOREST))
    lost = lost.model_copy(update={"hypothesis": _WEIGHTS})
    assert "'class_weight' was already measured" in str(
        _recommissions_a_measured_lost_technique(_WEIGHTS, [best, lost], best)
    )
    lost.candidate.changes.update(_NEVER_RAN)
    assert _recommissions_a_measured_lost_technique(_WEIGHTS, [best, lost], best) is None
    assert "'randomforest' was already measured" in str(
        _recommissions_a_measured_lost_technique(_FOREST_REBRIEF, [best, lost], best)
    )


def test_what_helped_beside_an_idea_that_never_ran_is_a_dead_end() -> None:
    from iterate.core.supervisor import _dead_ends

    digest = ExperimentDigest(what_helped=["the log of z"])
    broke = _held("class weights", (45, 0), digest=digest, **_NEVER_RAN)

    assert _dead_ends([broke]) == (
        f"Known dead ends this run (do NOT retry): the log of z — settled: thrown out, it {_BROKE}."
    )


def test_what_helped_a_thrown_out_try_is_a_dead_end_though_it_names_an_error() -> None:
    """That error was put right and the idea ran. A digest that says None names no idea."""
    from iterate.core.supervisor import _dead_ends

    fixed = "TargetEncoder, once its TypeError was fixed"
    digest = ExperimentDigest(what_helped=["None", fixed])

    assert _dead_ends([_held("class weights", (45, 0), digest=digest)]) == (
        f"Known dead ends this run (do NOT retry): {fixed} — settled: thrown out, it {_BROKE}."
    )


@pytest.mark.parametrize(
    ("tries", "ideas"),
    [
        (["class weights", "a random forest"], ["a random forest", "class weights"]),
        (["SVM", "KNN"], ["KNN", "SVM"]),
        (
            ["untried lever: feature-selection", "untried lever: numeric-transform"],
            ["numeric-transform", "feature-selection"],
        ),
    ],
    ids=["in words", "short names", "titles of the harness"],
)
def test_two_ideas_one_bar_threw_out_are_both_dead_ends(tries: list[str], ideas: list[str]) -> None:
    from iterate.core.supervisor import _dead_ends

    said = _dead_ends([_held(tries[0], (45, 0)), _held(tries[1], (50, 0))])

    each = "; ".join(f"{idea} — settled: thrown out, it {_BROKE}" for idea in ideas)
    assert said == f"Known dead ends this run (do NOT retry): {each}."


def test_one_idea_thrown_out_twice_is_one_dead_end() -> None:
    from iterate.core.supervisor import _dead_ends

    ideas = ["a random forest", "class weights", "a random forest of 500 trees"]

    said = _dead_ends([_held(idea, (45, 0)) for idea in ideas])

    named = said.removeprefix("Known dead ends this run (do NOT retry): ").split("; ")
    assert [line.split(" — ")[0] for line in named] == [ideas[2], ideas[1]]


def test_what_hurt_a_thrown_out_try_and_a_kept_one_is_told_once() -> None:
    from iterate.core.supervisor import _dead_ends

    hurt = ExperimentDigest(what_hurt=["KNN"])

    said = _dead_ends(
        [_held("weights", (45, 0), digest=hurt), _held("boosting", (60, 40), digest=hurt)]
    )

    assert said == (
        f"Known dead ends this run (do NOT retry): KNN; weights — settled: thrown out, it {_BROKE}."
    )


def test_with_nothing_thrown_out_the_dead_ends_read_as_before() -> None:
    """Ideas that only lost to the best are told as one, by the words of their shared reason,
    and so are the ones with no long word."""
    from iterate.core.supervisor import _dead_ends

    best = _held("city", (80, 0))
    log, forest = (
        _held("a try", found, digest=ExperimentDigest(what_helped=[helped], what_hurt=[hurt]))
        for found, helped, hurt in (
            ((60, 40), "the log of z", "SVM"),
            ((60, 50), "a forest", "KNN"),
        )
    )

    assert _dead_ends([best, log, forest], best) == (
        "Known dead ends this run (do NOT retry): a forest — settled: its holdout was 0.5714, not "
        "the best; KNN."
    )


def test_a_kept_try_is_not_measured_against_a_thrown_out_one() -> None:
    """Nothing has beaten the base yet, and the highest score was thrown out."""
    from iterate.core.supervisor import _dead_ends

    kept = _held("city", (60, 90), digest=ExperimentDigest(what_helped=["city by its share"]))

    assert _dead_ends([kept]) == ""
    assert "city" not in _dead_ends([kept, _held("a random forest", (45, 0))])


def test_a_prompt_class_that_broke_a_bar_has_lost() -> None:
    """Its first session scores highest and is thrown out, so a third brief is sent back."""
    best = _prompt_try(_READ, 0.80)
    broke = _prompt_try(_FEW_SHOT, 0.90)
    broke.candidate.changes["failed_eval"] = "finds clearly fewer with y = yes than the base"
    second = _prompt_try("next: few-shot: swap in six harder examples.", 0.77)

    decision, _ = _prompt_decide([best, broke, second], best, _FEW_SHOT, _RULE)

    assert decision.title == "decision-rule"


def test_the_scoreboard_counts_kept_tries_only() -> None:
    from iterate.core.supervisor import _technique_table, earlier_runs_index, earlier_runs_read

    kept = _held("boosting", (60, 40), digest=ExperimentDigest(techniques=["boosting"], score=0.6))
    both = ExperimentDigest(techniques=["boosting", "a forest"], score=0.6207)
    table = _technique_table([kept, _held("both", (45, 0), digest=both)], "f1 of yes")
    assert table == (
        "Technique scoreboard (best f1 of yes when each appeared): boosting 0.6000 (x1)"
    )

    memory = InMemoryMemory()
    result, *_ = _judged_loop(_one_bar(), (45, 0), memory=memory)
    earlier = memory.earlier_runs("tabular-model")
    line = earlier_runs_index(earlier, None, "tabular-model")
    lost = "no try that broke no bar beat its baseline"
    assert line.endswith(f"; {lost}, f1 of yes = 0.5455 on that run's data; 1 experiment")
    read = earlier_runs_read(earlier, [result.run_id], "tabular")
    assert f"what won: {lost}" in read.splitlines()


def test_a_try_that_reaches_your_number_wins(tmp_path: Path) -> None:
    """The run's winner is found again from its memory file: the fourth try, which scores under
    the base's 0.5455 and under the first and third."""
    from iterate.core.supervisor import best_of_run

    tries = [(60, 20), (75, 150), (69, 0), (75, 120), (75, 150)]
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        result, *_ = _judged_loop(_one_bar(at_least=0.7), *tries, memory=memory)
    with contextlib.closing(SqliteMemory(tmp_path / "memory.db")) as memory:
        (run,) = memory.earlier_runs("tabular-model")

    winner = best_of_run(run.experiments, run.baseline)

    assert winner is not None
    assert winner.id == run.experiments[3].id
    assert result.best is not None
    assert result.best.id == winner.id


def test_both_lists_of_tries_say_which_was_thrown_out() -> None:
    from iterate.core.supervisor import _experiment_index, _format_history

    run = [_held("boosting", (60, 40)), _held("a forest", (45, 0), iteration=2)]

    broke = (
        "[thrown out, it finds clearly fewer with y = yes than the base: a real score, but never "
        "the winner]"
    )
    assert _format_history(run, "f1 of yes") == [
        "- boosting -> f1 of yes = 0.6000",
        f"- a forest -> f1 of yes = 0.6207 {broke}",
    ]
    assert _experiment_index(run).splitlines() == [
        "iter 1: 'boosting' -> 0.6000 (the best so far)",
        f"iter 2: 'a forest' -> 0.6207 {broke}",
    ]


@pytest.mark.parametrize(
    ("tries", "said"),
    [
        (
            [((60, 40), {}), ((70, 40), {}), ((65, 40), {})],
            ["0.6000", "0.6667 (the best so far)", "0.6341"],
        ),
        (
            [((60, 40), {}), ((70, 40), {"critic_rejected": "leak: it reads y"})],
            [
                "0.6000 (the best so far)",
                "0.6667 [REJECTED, leak: it reads y — this number is not a result]",
            ],
        ),
        (
            [((60, 40), {}), ((70, 40), {"over_budget": 147.0})],
            [
                "0.6000 (the best so far)",
                "0.6667 [over the serving budget at $147 a month: a real score, but never the"
                " winner]",
            ],
        ),
        # The base gets 0.5455.
        ([((60, 62), {})], ["0.5405", "None of them is kept as better than the baseline so far."]),
    ],
    ids=["the highest", "a leak above it", "a dear one above it", "none"],
)
def test_a_question_about_the_best_try_finds_it_in_the_index(
    tries: list[tuple[tuple[int, int], dict[str, Any]]], said: list[str]
) -> None:
    run = [_held("a try", found, iteration=n, **marks) for n, (found, marks) in enumerate(tries, 1)]
    fake = _FakeLLM([ChatResponse(model="fake-model", content="that one")])

    supervisor = Supervisor(fake, metric="f1 of yes")
    supervisor.answer("what is the best so far?", history=run, baseline=_finds(60, 60))

    (messages,) = fake.calls
    index = messages[-1].content.split("Experiment index (finished experiments):\n")[1]
    assert [line.split("'a try' -> ")[-1] for line in index.splitlines()] == said


def test_a_suspicious_gain_that_broke_a_bar_still_reads_as_thrown_out() -> None:
    """The Critic flags a try whose holdout beats its own validation, and still lets it win."""
    from iterate.core.critic import Verdict, stamp
    from iterate.core.supervisor import _format_history

    exp = _held("a forest", (45, 0))
    stamp(exp, Verdict(mirage=True, reason="the holdout beats every validation score"))

    (line,) = _format_history([exp], "f1 of yes")

    assert "thrown out, it finds clearly fewer with y = yes than the base" in line


@pytest.mark.parametrize(
    ("marks", "beside"),
    [
        (
            {"over_budget": 147.0},
            "[over the serving budget at $147 a month: a real score, but never the winner]",
        ),
        (_FALLBACK, "[floor: harness fallback submission, the lever itself did not score]"),
        (_AGAIN, "[duplicate submission of an earlier experiment — no new information]"),
        (
            _NEVER_RAN,
            "[no cell was seen to make the change asked for: the score may say nothing of it]",
        ),
        (
            {**_NEVER_RAN, "levers_moved": []},
            "[commissioned lever never executed — the score is the carried pipeline's]",
        ),
    ],
    ids=[
        *("over the budget", "the fallback scored", "the same answers", "it was not seen to run"),
        "a photo run knows",
    ],
)
def test_a_broken_bar_is_said_beside_the_other_marks(marks: dict[str, Any], beside: str) -> None:
    from iterate.core.supervisor import _format_history

    assert _format_history([_held("a forest", (45, 0), **marks)], "f1 of yes") == [
        f"- a forest -> f1 of yes = 0.6207 {beside} {_THROWN_OUT}"
    ]


@pytest.mark.parametrize("marks", [_FALLBACK, _AGAIN, _NEVER_RAN])
def test_a_suspicious_gain_does_not_hide_that_the_score_is_not_the_levers_own(
    marks: dict[str, Any],
) -> None:
    from iterate.core.supervisor import _format_history

    (alone,) = _format_history([_held("a forest", (62, 60), **marks)], "f1 of yes")
    own = alone[alone.index(" [") :]
    flagged = {"critic_flagged": "suspicious gain: over every score", "over_budget": 147.0}
    (line,) = _format_history([_held("a forest", (62, 60), **marks, **flagged)], "f1 of yes")

    assert line == (
        f"{alone.removesuffix(own)} [suspicious gain: over every score] [over the serving budget "
        f"at $147 a month: a real score, but never the winner]{own}"
    )


def test_a_leaked_score_is_never_called_a_real_one() -> None:
    from iterate.core.supervisor import _experiment_index, _format_history

    leaked = _held("a forest", (45, 0), critic_rejected="leak: it reads y")

    assert _format_history([leaked], "f1 of yes") == [
        "- a forest -> f1 of yes = 0.6207 [REJECTED, leak: it reads y — this number is not a "
        "result]"
    ]
    assert _experiment_index([leaked]).splitlines()[0] == (
        "iter 1: 'a forest' -> 0.6207 [REJECTED, leak: it reads y — this number is not a result]"
    )


def test_a_leak_is_not_a_dead_end_for_the_bar_it_broke_too() -> None:
    """Nothing about that score is real, a loss there no more than a gain."""
    from iterate.core.supervisor import _dead_ends

    digest = ExperimentDigest(what_helped=["the log of z"])
    broke = _held("class weights", (45, 0), digest=digest)
    leaked = _held("class weights", (45, 0), digest=digest, critic_rejected="leak: it reads y")

    assert "the log of z — settled: thrown out, it " in _dead_ends([broke])
    assert _dead_ends([leaked]) == ""


@pytest.mark.parametrize(
    ("found", "marks", "earlier", "builds_on_it"),
    [
        ((45, 0), {}, False, False),
        ((60, 40), {"critic_rejected": "leak: it reads y"}, False, False),
        ((60, 40), {"critic_rejected": "leak: it reads y"}, True, False),
        ((45, 0), {}, True, True),
        ((60, 40), {"over_budget": 147.0}, False, True),
        ((60, 40), {}, False, True),
    ],
    ids=[
        *("thrown out", "leaked", "leaked in an earlier run", "a bar of an earlier run"),
        *("over the budget", "it can win"),
    ],
)
def test_only_a_try_that_counts_says_what_helped_and_what_to_do_next(
    found: tuple[int, int], marks: dict[str, Any], earlier: bool, builds_on_it: bool
) -> None:
    """The line above says the try is no result, so no line below it says to stick with it. What
    its data showed and what hurt it hold all the same."""
    from iterate.core.supervisor import _format_history

    digest = ExperimentDigest(
        data_insights=["27 of 100 leave"],
        what_helped=["500 trees beat boosting"],
        what_hurt=["KNN"],
        takeaway="stick with the forest",
    )
    exp = _held("a forest", found, digest=digest, **marks)

    _, *told = _format_history([exp], "f1 of yes", earlier=earlier)

    helped, next_idea = "    helped: 500 trees beat boosting", "    next-idea: stick with the forest"
    assert told == [
        "    data: 27 of 100 leave",
        *([helped] if builds_on_it else []),
        "    hurt: KNN",
        *([next_idea] if builds_on_it else []),
    ]


def test_an_earlier_runs_broken_bar_is_said_of_that_run() -> None:
    """Its user may have dropped the bar since. A try over that run's budget reads as before."""
    from iterate.core.supervisor import earlier_runs_read

    memory = InMemoryMemory()
    result, *_ = _judged_loop(_one_bar(), (45, 0), memory=memory)
    (run,) = memory.earlier_runs("tabular-model")
    tries = _held("a forest", (45, 0)), _held("a network", (60, 40), over_budget=147.0)
    earlier = dataclasses.replace(run, experiments=tries)

    read = earlier_runs_read([earlier], [result.run_id], "tabular")

    _, tried = read.split("what it tried:\n")
    assert tried.splitlines() == [
        f"- a forest -> f1 of yes = 0.6207 [thrown out, it {_BROKE}: a real score, but it could "
        "not win in that run]",
        "- a network -> f1 of yes = 0.6000 [over the serving budget at $147 a month: a real score, "
        "but never the winner]",
    ]


@pytest.mark.parametrize(
    ("marks", "wins"),
    [
        ({}, ", so it beats the baseline whatever it scores"),
        ({"critic_rejected": "leak: it reads y"}, ""),
        ({"over_budget": 147.0}, ""),
        ({"failed_eval": "finds clearly fewer with y = no than the base"}, ""),
    ],
    ids=["it can win", "leaked", "over the budget", "thrown out"],
)
def test_a_typed_question_is_answered_knowing_who_reached_your_number(
    marks: dict[str, Any], wins: str
) -> None:
    from iterate.core.supervisor import _experiment_index

    reached = _held("a lower cutoff", (75, 150), at_least=0.7, **marks)
    said = _experiment_index([_held("boosting", (60, 40)), reached]).splitlines()

    assert said[0].startswith("iter 1: 'boosting' -> 0.6000")
    assert said[1].startswith("iter 1: 'a lower cutoff' -> 0.4615")
    assert said[1].endswith(
        f"[it finds at least 70 of 100 with y = yes, which the base does not{wins}]"
    )


def test_the_list_says_which_try_reached_your_number() -> None:
    from iterate.core.supervisor import _format_history

    exp = _held("a lower cutoff", (75, 150), at_least=0.7)

    assert _format_history([exp], "f1 of yes") == [
        "- a lower cutoff -> f1 of yes = 0.4615 [it finds at least 70 of 100 with y = yes, which "
        "the base does not]"
    ]
