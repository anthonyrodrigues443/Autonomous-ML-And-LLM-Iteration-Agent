"""Tests for the Supervisor — briefs the coder from run history (fake LLM)."""

from __future__ import annotations

import contextlib
import dataclasses
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.supervisor import Supervisor, SupervisorError, lever_markers_for_brief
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
                    "from sklearn.preprocessing import OneHotEncoder\n"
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


def test_dead_ends_from_digests_reach_the_brief() -> None:
    # failure knowledge must reach the CODER: without it, sessions re-probed the
    # same rejected feature in 8 of 10 notebooks of a live run.
    from iterate.schemas.experiment import ExperimentDigest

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


def test_no_digests_means_no_dead_ends_line() -> None:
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


def test_plain_words_in_a_prompt_brief_do_not_trip_the_lost_guard() -> None:
    from iterate.core.supervisor import _recommissions_a_measured_lost_technique

    best = _scored_experiment("irony cues", 0.7845, "x")
    lost = Experiment(
        candidate=Candidate(description="examples", changes={"code": "x"}, rationale="r"),
        target="t",
        hypothesis="so far: x. next: add two demonstrations of ironic exaggeration.",
        status="completed",
        result=ExperimentResult(
            experiment_id="l",
            metrics=Metrics(values={"f1": 0.7778}, primary="f1", direction="maximize"),
        ),
    )
    brief = "next: name exaggeration as the plainest sign of irony."
    reason = _recommissions_a_measured_lost_technique(brief, [best, lost], best)
    assert reason is not None
    assert "'ratio'" in reason
    for family in ("prompt", "prompt_scoring"):
        fake = _FakeLLM([
            _plan(False, "exaggeration", brief),
            _plan(False, "literal", "next: ask for the literal meaning before the label."),
        ])
        d = Supervisor(fake, metric="f1", family=family).decide(
            data_summary="d", baseline=_baseline(), history=[best, lost], carried_best=best
        )
        assert d.title == "exaggeration", family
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


def test_answer_survives_a_backend_error() -> None:
    answer = Supervisor(_BoomLLM(), metric="f1").answer(  # type: ignore[arg-type]
        "what happened?", history=[], baseline=_baseline()
    )
    assert answer.startswith("(could not answer")


def test_guided_banked_rebrief_is_still_rejected() -> None:
    # Guidance steers toward work the carried best already contains; the banked
    # guard must still bounce it — guards outrank guidance.
    carried = _qa_experiment(1, 0.60)
    carried.candidate.changes["code"] = "model = HistGradientBoostingClassifier(class_weight='balanced')"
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


def test_a_threshold_lever_is_dead_on_multiclass_whatever_the_metric() -> None:
    """Carry-in 4, measured 2026-08-10 before shipping the guard, per the standing
    rule that no guard ships unmeasured.

    Across 57 class-prior reweightings on a 4-class target the BEST achievable move
    was +0.0000 on both f1_macro and accuracy — against +0.0036 and +0.0022 on the
    same experiment run as binary. The prediction is an argmax over classes, so
    there is no single decision threshold to tune, whatever the metric.
    """
    from iterate.core.supervisor import dead_lever_reason

    brief = "next: imbalance-or-threshold: tune the decision threshold on validation"

    # accuracy is NOT threshold-free, so the binary guard lets this through
    assert dead_lever_reason(brief, "accuracy") is None
    # but on multiclass it cannot move the number at all
    reason = dead_lever_reason(brief, "accuracy", multiclass=True)
    assert reason is not None
    assert "argmax" in reason


def test_the_binary_threshold_guard_is_unchanged() -> None:
    """The measured binary case still moves f1 by ~0.02, so the lever stays legal
    there — the new guard must not widen into it."""
    from iterate.core.supervisor import dead_lever_reason

    brief = "next: imbalance-or-threshold: tune the decision threshold on validation"

    assert dead_lever_reason(brief, "f1") is None  # legal on binary f1
    assert dead_lever_reason(brief, "roc_auc") is not None  # ranking metric, still dead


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
    back the one of iteration 4, and when the model repeats it the harness briefs a prompt
    class the run never tried."""
    from iterate.core.supervisor import _PROMPT_MOVES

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
    assert decision.title.removeprefix("untried move: ") in _PROMPT_MOVES
    assert "describe-the-scale" not in decision.brief.split("next:", 1)[1]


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
    before: list[tuple[int, int]], digest: ExperimentDigest | None, idea: str
) -> None:
    """The forest scores 0.6207, over the best's 0.6, and loses 15 of the 60 the base finds."""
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


def test_what_helped_beside_an_idea_that_never_ran_is_a_dead_end() -> None:
    from iterate.core.supervisor import _dead_ends

    digest = ExperimentDigest(what_helped=["the log of z"])
    broke = _held("class weights", (45, 0), digest=digest, **_NEVER_RAN)

    assert _dead_ends([broke]) == (
        f"Known dead ends this run (do NOT retry): the log of z — settled: thrown out, it {_BROKE}."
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
            "[commissioned lever never executed — the score is the carried pipeline's]",
        ),
    ],
    ids=["over the budget", "the fallback scored", "the same answers", "it never ran"],
)
def test_a_broken_bar_is_said_beside_the_other_marks(marks: dict[str, Any], beside: str) -> None:
    from iterate.core.supervisor import _format_history

    assert _format_history([_held("a forest", (45, 0), **marks)], "f1 of yes") == [
        f"- a forest -> f1 of yes = 0.6207 {beside} {_THROWN_OUT}"
    ]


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
