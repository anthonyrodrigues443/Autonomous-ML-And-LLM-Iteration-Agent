"""Tests for the Summarizer — distills one finished experiment into a digest.

Driven by a deterministic fake LLM; no real backend. Proves the deterministic
skeleton (techniques + score + validation trail) is always filled, the LLM's
insight fields are merged in, and any LLM failure degrades to the skeleton rather
than raising (a digest must never cost the run).
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core.summarizer import Summarizer
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, ToolCall

if TYPE_CHECKING:
    from iterate.schemas.llm import Message

_FIT_CODE = (
    "from sklearn.preprocessing import OneHotEncoder\n"
    "from sklearn.ensemble import HistGradientBoostingClassifier\n"
    "enc = OneHotEncoder(); model = HistGradientBoostingClassifier()\n"
)


class _FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    @property
    def model(self) -> str:
        return "fake"

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None) -> ChatResponse:  # type: ignore[no-untyped-def]
        self.calls.append(list(messages))
        return self._responses.pop(0)


class _RaisingLLM(_FakeLLM):
    def chat(self, *a: Any, **kw: Any) -> ChatResponse:
        raise RuntimeError("backend down")


def _digest_call(**fields: Any) -> ChatResponse:
    return ChatResponse(
        model="fake", tool_calls=[ToolCall(id="d", name="summarize_experiment", arguments=fields)]
    )


def _experiment(*, score: float | None = 0.61) -> Experiment:
    cells = [
        {"code": "# preamble", "stdout": "loaded", "error": None, "source": "preamble", "outputs": []},
        {"code": "print(X_train.nunique())", "stdout": "PaymentMethod unique: 4", "error": None,
         "source": "agent", "outputs": []},
        {"code": _FIT_CODE, "stdout": "Validation f1: 0.55\nValidation f1: 0.61",
         "error": None, "source": "agent", "outputs": []},
    ]
    result = (
        ExperimentResult(
            experiment_id="e",
            metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize", n_samples=100),
        )
        if score is not None
        else ExperimentResult(experiment_id="e", error="code-gen contract: no predictions")
    )
    return Experiment(
        candidate=Candidate(
            description="Target encoding attempt",
            changes={"code": _FIT_CODE, "cells": cells},
            rationale="r",
        ),
        target="t", hypothesis="h",
        status="completed" if score is not None else "failed",
        result=result,
    )


def test_digest_merges_deterministic_skeleton_with_llm_insight() -> None:
    fake = _FakeLLM([
        _digest_call(
            data_insights=["PaymentMethod cardinality 4"],
            what_helped=["target encoding: 0.55 -> 0.61"],
            what_hurt=[],
            takeaway="Push target encoding to the other high-cardinality columns.",
        )
    ])
    digest = Summarizer(fake, metric="f1").summarize(_experiment(score=0.61))
    # deterministic skeleton (no LLM needed for these)
    assert "OneHotEncoder" in digest.techniques
    assert any("HistGradientBoosting" in t for t in digest.techniques)
    assert digest.score == 0.61
    # 4dp, matching how scores render everywhere else, rather than echoing whatever
    # precision the session happened to print. Also dedups by value, so a session
    # printing 0.55 and then 0.5500 is one entry rather than two.
    assert digest.val_trail == "0.5500 -> 0.6100"
    # LLM-filled insight
    assert digest.data_insights == ["PaymentMethod cardinality 4"]
    assert digest.what_helped == ["target encoding: 0.55 -> 0.61"]
    assert "target encoding" in digest.takeaway
    # the session was actually handed to the model
    sent = "\n".join(m.content or "" for m in fake.calls[0])
    assert "PaymentMethod" in sent
    assert "0.55" in sent


def test_failed_experiment_digest_has_no_score_but_still_summarizes() -> None:
    fake = _FakeLLM([_digest_call(what_hurt=["target encoding errored on NaN"], takeaway="Impute first.")])
    digest = Summarizer(fake, metric="f1").summarize(_experiment(score=None))
    assert digest.score is None
    assert digest.what_hurt == ["target encoding errored on NaN"]


def test_no_tool_call_falls_back_to_skeleton_not_raise() -> None:
    fake = _FakeLLM([ChatResponse(model="fake", content="here is a summary in prose"),
                     ChatResponse(model="fake", content="still prose")])
    digest = Summarizer(fake, metric="f1", max_retries=1).summarize(_experiment(score=0.61))
    assert digest.score == 0.61  # skeleton survives
    assert "OneHotEncoder" in digest.techniques
    assert digest.data_insights == []  # no insight, but no crash
    assert digest.takeaway == ""


def test_empty_takeaway_from_the_tool_is_synthesized_not_left_blank() -> None:
    # the model called the tool but returned an empty takeaway (observed once live);
    # the merge must synthesize a concrete one from the evidence, never leave it blank.
    fake = _FakeLLM([_digest_call(what_helped=["threshold tuning: 0.54 -> 0.62"], takeaway="")])
    digest = Summarizer(fake, metric="f1").summarize(_experiment(score=0.61))
    assert digest.takeaway != ""
    assert "threshold tuning" in digest.takeaway  # built from what_helped


def test_llm_exception_degrades_to_skeleton() -> None:
    digest = Summarizer(_RaisingLLM([]), metric="f1").summarize(_experiment(score=0.61))
    assert digest.score == 0.61  # a backend failure never costs the run a digest
    assert digest.takeaway == ""

# ─── the Summarizer authoring the dossier: BUILT, MEASURED, REVERTED ──────────
# A same-model before/after on churn (gemma4:12b, 6 iterations each) showed the
# change carried no benefit and a score regression, so it is not in the code and
# there is nothing here to test. What IS tested is the property the revert
# restores: the digest's insight fields come from the model, never from the
# harness's observations, so the planning context stays as lean as it was.
# Measurement in BUILD_LOG 2026-08-10.


def _errored_experiment() -> Experiment:
    exp = _experiment()
    cells = list(exp.candidate.changes["cells"])
    cells.append(
        {
            "code": "import category_encoders",
            "stdout": "",
            "error": "ModuleNotFoundError: No module named 'category_encoders'",
            "source": "agent",
            "outputs": [],
        }
    )
    exp.candidate.changes["cells"] = cells
    return exp


def test_the_harness_observations_do_not_reach_the_summarizer_prompt() -> None:
    """Reverted 2026-08-10 after the before/after. Pinned so it cannot creep back
    in without a measurement, which is the actual lesson of the June revert."""
    llm = _FakeLLM([_digest_call(takeaway="t")])

    Summarizer(llm, metric="f1").summarize(_experiment())

    assert "What the harness observed" not in (llm.calls[0][-1].content or "")


def _heard(cells: list[dict[str, Any]], *, score: float | None = 0.61) -> str:
    """What the Summarizer is sent about a session of these cells."""
    exp = _experiment(score=score)
    exp.candidate.changes["cells"] = cells
    llm = _FakeLLM([_digest_call(takeaway="t")])
    Summarizer(llm, metric="f1").summarize(exp)
    return llm.calls[0][-1].content or ""


def test_an_error_that_ends_in_a_column_name_is_told_with_its_type() -> None:
    error = (
        "ValueError                                Traceback (most recent call last)\n"
        "ValueError: The feature names should match those that were passed during fit.\n"
        "Feature names seen at fit time, yet now missing:\n"
        "- Value\n"
    )
    cell = {"code": "model.predict(X_ho)", "stdout": "", "error": error, "source": "agent"}

    assert (
        "model.predict(X_ho)\n"
        "# ERROR: ValueError: The feature names should match those that were passed during fit. "
        "Feature names seen at fit time, yet now missing: - Value\n---"
    ) in _heard([cell])


@pytest.mark.parametrize(
    ("marks", "told"),
    [
        ({"timed_out": True}, "# STOPPED: this cell ran past the time limit for one cell"),
        (
            {"timed_out": True, "ended": True},
            "# STOPPED: Python itself ended before this cell was done",
        ),
        ({"timed_out": True, "error": "KeyboardInterrupt"},
         "# STOPPED: this cell ran past the time limit for one cell"),
    ],
    ids=["stopped", "Python ended", "stopped by an interrupt"],
)
def test_a_cell_that_never_finished_is_told_as_one(marks: dict[str, Any], told: str) -> None:
    cell = {"code": "search.fit(X, y)", "stdout": "", "error": None, "source": "agent", **marks}

    assert f"search.fit(X, y)\n{told}\n---" in _heard([cell])


def test_the_summarizer_is_told_when_the_harness_handed_the_score_in() -> None:
    lost = {"code": "boom()", "stdout": "", "error": "NameError: boom", "source": "agent"}
    floor = {"code": "x", "stdout": "banked", "error": None, "source": "fallback"}
    score = "Final score (f1) on the sealed holdout, other rows than the validation scores below:"

    assert (
        f"{score} 0.6100 (the harness's fallback, not this session's own)\nComponents"
    ) in _heard([lost, floor])
    assert f"{score} 0.6100\nComponents" in _heard([lost])
    assert f"{score} FAILED (no valid predictions)\nComponents" in _heard(
        [lost, floor], score=None
    )


def test_an_insight_field_the_model_left_empty_stays_empty() -> None:
    """The digest is what the model wrote. An error the model omitted is lost, and
    that is the accepted cost: seeding it back measured worse than losing it."""
    llm = _FakeLLM([_digest_call(takeaway="t", what_hurt=[])])

    digest = Summarizer(llm, metric="f1").summarize(_errored_experiment())

    assert digest.what_hurt == []
    assert digest.data_insights == []


# ─── the words follow the metric's direction ─────────────────────────────────


class _Heard(_FakeLLM):
    """Keeps the tools each call offered as well as its messages."""

    def __init__(self) -> None:
        super().__init__([_digest_call(takeaway="t")])
        self.tools: list[Any] = []

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None) -> ChatResponse:  # type: ignore[no-untyped-def]
        self.tools.extend(tools or [])
        return super().chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)


def _sent(metric: str) -> tuple[str, dict[str, str]]:
    """The system message the Summarizer sends on this metric, and its tool's fields."""
    llm = _Heard()
    Summarizer(llm, metric=metric).summarize(_experiment())
    (tool,) = llm.tools
    fields = {name: spec["description"] for name, spec in tool.parameters["properties"].items()}
    return llm.calls[0][0].content or "", fields


@pytest.mark.parametrize("metric", ["rmse", "mae", "log_loss"])
def test_where_lower_is_better_a_fall_is_what_helped(metric: str) -> None:
    """Told that what helped RAISED the score, a digest of an rmse run files the winning
    change under what_hurt, which the Supervisor drops and the coder is told not to retry."""
    system, fields = _sent(metric)
    assert "what_helped: techniques or changes that LOWERED the score" in system
    assert '"target encoding of high-cardinality columns: val 0.58 -> 0.55"' in system
    assert "what_hurt: techniques that RAISED the score, did nothing, or errored" in system
    assert fields["what_helped"].startswith("Techniques or changes that LOWERED the score")
    assert '"target encoding: 0.58 -> 0.55"' in fields["what_helped"]
    assert fields["what_hurt"].startswith("Techniques that RAISED the score")
    assert '"ratio tenure/MonthlyCharges: 0.53 -> 0.62"' in fields["what_hurt"]


# The system message and the tool's fields the Summarizer sent on an f1 run on main c23f0fe.
_F1_ON_MAIN = "119df4179b9d534f07e12b30adc8d48922e744ce1f05f4c63e6a535ce820b981"


def test_where_higher_is_better_the_summarizer_is_sent_what_main_sent() -> None:
    system, fields = _sent("f1")
    assert "what_helped: techniques or changes that RAISED the score" in system
    sent = json.dumps([system, fields], sort_keys=True)
    assert hashlib.sha256(sent.encode()).hexdigest() == _F1_ON_MAIN
