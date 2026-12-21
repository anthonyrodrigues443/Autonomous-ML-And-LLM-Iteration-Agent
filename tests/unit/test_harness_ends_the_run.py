"""Only the harness ends a run: the Supervisor's model has no stop.

A model that sends stop=true anyway, beside a brief or alone, never ends the run. Patience,
the iteration cap and the serving budget still do, on a table, a prompt and an image run.
The runs here are the real Supervisor over test_supervisor_frozen's fixtures.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from iterate.core.agent_loop import run_supervised
from iterate.core.memory import InMemoryMemory
from iterate.core.supervisor import Supervisor
from iterate.core.terminator import Composite, MaxIterations, Patience
from iterate.schemas.llm import ChatResponse, ToolCall
from tests.unit.test_supervisor_frozen import (
    BASELINE_RECIPE,
    RECIPE,
    _fit_lines,
    _scored,
    _Session,
    _supervisor,
    _Target,
)
from tests.unit.test_vision_roles import _wall

pytestmark = pytest.mark.unit

FAMILIES = ("tabular", "prompt", "vision")

BRIEFS = {
    "tabular": [
        "next: plain baseline: one-hot encode, median-impute, fit HistGradientBoostingClassifier.",
        "next: imbalance-or-threshold: class balance 73/27, keep the best pipeline and train "
        "with class_weight balanced.",
        "next: interactions-or-ratios: tenure and monthly correlate 0.61, add their ratio.",
    ],
    "prompt": [
        "next: read the mistakes: rank the baseline prompt on SAMPLE and print the wrong rows.",
        "next: define-the-hard-case: 9 of 14 misses quote an insult to criticise it, so say "
        "that quoting abuse to condemn it is not toxic.",
        "next: few-shot: add 4 examples from EXAMPLES that quote abuse to condemn it.",
    ],
    "vision": [
        "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs (because the "
        "baseline is a small CNN trained from zero).",
        "next: image-size: keep the best and train at 128 px (because 128 px fits the budget "
        "at about 144s).",
        "next: backbone: keep the recipe and swap the backbone to convnext_tiny (because "
        "resnet18 took 12s an epoch, so convnext_tiny fits the budget at about 126s).",
    ],
}


class _WantsToStop:
    """A Supervisor model that sends stop=true on every reply: beside each brief in turn,
    the last one again once they run out, and alone when it is given none."""

    def __init__(self, briefs: list[str]) -> None:
        self._briefs = list(briefs)
        self.replies: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return "fake-model"

    def chat(self, messages: list[Any], **kw: Any) -> ChatResponse:
        brief = self._briefs.pop(0) if len(self._briefs) > 1 else "".join(self._briefs)
        args: dict[str, Any] = {"stop": True, "title": "t"}
        if brief:
            args["brief"] = brief
        self.replies.append(args)
        call = ToolCall(id=str(len(self.replies)), name="plan_next", arguments=args)
        return ChatResponse(model="fake-model", tool_calls=[call])


def _prompt_session(score: float, system: str, digest: str) -> _Session:
    submitted = {"prompt.json": json.dumps({"system": system, "user_template": "{comment}"})}
    return _Session(
        [("submit(best())", "wrong: 12 of 60")], _scored("f1", score, submitted), digest
    )


def _vision_session(
    recipe: dict[str, Any], trains: list[float], score: float, digest: str, start: dict[str, Any]
) -> _Session:
    lines, payload = _fit_lines(recipe, trains, score - 0.001, start)
    cells = [("f = fit()", lines), ("submit(f)", "SUBMITTED " + json.dumps(payload))]
    return _Session(cells, _scored("accuracy", score), digest)


def _one_win_then_misses(family: str) -> list[_Session]:
    """A win over the baseline, then two tries that do not beat it."""
    if family == "tabular":
        fit = "model = HistGradientBoostingClassifier({})\nmodel.fit(X_train, y_train)"
        write = "pd.DataFrame({'churn': model.predict(X_holdout)}).to_csv('predictions.csv')"
        return [
            _Session(
                [("enc = OneHotEncoder()", ""), (fit.format(""), "val f1: 0.60"), (write, "OK")],
                _scored("f1", 0.60),
                "t1",
            ),
            _Session(
                [(fit.format("class_weight='balanced'"), "val f1: 0.58"), (write, "OK")],
                _scored("f1", 0.58),
                "t2",
            ),
            _Session(
                [("X_train['ratio'] = X_train['tenure'] / X_train['monthly']", ""), (write, "OK")],
                _scored("f1", 0.59),
                "t3",
            ),
        ]
    if family == "prompt":
        return [
            _prompt_session(0.55, "Say whether the comment is toxic.", "p1"),
            _prompt_session(0.52, "Quoting abuse to condemn it is not toxic.", "p2"),
            _prompt_session(0.53, "Four examples of quoted abuse.", "p3"),
        ]
    trains = [0.912, 0.958, 0.981]
    return [
        _vision_session(RECIPE, trains, 0.9785, "v1", BASELINE_RECIPE),
        _vision_session({**RECIPE, "image_size": 128}, trains, 0.9700, "v2", RECIPE),
        _vision_session({**RECIPE, "backbone": "convnext_tiny"}, trains, 0.9650, "v3", RECIPE),
    ]


def _run(family: str, client: _WantsToStop, terminator: Any, sessions: list[_Session], **kw: Any):
    memory = InMemoryMemory()
    left = iter(sessions)
    result = run_supervised(
        target=_Target(family),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=kw.pop("supervisor", None) or _supervisor(family, client),  # type: ignore[arg-type]
        make_coder=lambda: next(left),  # type: ignore[arg-type,return-value]
        terminator=terminator,
        memory=memory,
        data_summary="d",
        family=family,
        **kw,
    )
    return result, memory


@pytest.mark.parametrize("family", FAMILIES)
def test_patience_not_the_model_ends_a_run_after_its_misses(family: str) -> None:
    client = _WantsToStop(BRIEFS[family])
    result, memory = _run(
        family, client, Composite(MaxIterations(10), Patience(2)), _one_win_then_misses(family)
    )

    assert result.stopped_because == "patience"
    assert len(result.history) == 3  # the win, then the two misses patience allows
    assert result.best is result.history[0]
    assert memory._runs[result.run_id]["stopped_because"] == "patience"
    assert memory.proposer_failures(result.history[0].target) == []
    # Every reply asked to stop, and every brief beside a stop ran as the experiment.
    assert client.replies == [{"stop": True, "title": "t", "brief": b} for b in BRIEFS[family]]
    for experiment, brief in zip(result.history, BRIEFS[family], strict=True):
        assert experiment.hypothesis.endswith(brief)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    ("cap", "patience", "ended", "iterations"),
    [(10, 3, "patience", 3), (2, 3, "max_iterations", 2)],
)
def test_a_model_that_only_ever_sends_stop_runs_out_patience_or_the_cap(
    family: str, cap: int, patience: int, ended: str, iterations: int
) -> None:
    client = _WantsToStop([])
    result, memory = _run(family, client, Composite(MaxIterations(cap), Patience(patience)), [])

    assert result.stopped_because == ended
    assert result.history == []
    assert client.replies == [{"stop": True, "title": "t"}] * iterations  # one call an iteration
    failures = memory.proposer_failures(_Target(family).name)
    assert [(f.iteration, f.current_model, f.error) for f in failures] == [
        (i, "supervisor", "plan_next returned no brief") for i in range(1, iterations + 1)
    ]


def test_the_serving_budget_still_ends_an_image_run_with_its_own_stop() -> None:
    """$5 a month is under even the first pretrained try: the line is empty before any
    model is asked, and with no Researcher and no one at the terminal the run stops."""
    client = _WantsToStop(BRIEFS["vision"])
    wall = _wall(5.0)
    supervisor = Supervisor(
        client,  # type: ignore[arg-type]
        metric="accuracy",
        family="vision",
        multiclass=True,
        image_size=64,
        image_width=64,
        outputs=10,
        wall=wall,
    )
    result, memory = _run(
        "vision",
        client,
        Composite(MaxIterations(10), Patience(3)),
        [],
        supervisor=supervisor,
        wall=wall,
    )

    assert result.stopped_because == "over_budget"
    assert result.history == []
    assert client.replies == []
    assert memory._runs[result.run_id]["stopped_because"] == "over_budget"
    assert memory.proposer_failures(_Target("vision").name) == []
