"""What the Supervisor is sent on a run whose memory db holds no earlier run, frozen.

Every quality-bar run starts from a fresh db, so these bytes are what its numbers were
measured with. The expected file was recorded on main db90147, before runs were kept
apart in memory; tests/fixtures/memory/README.txt says how.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from iterate.core.agent_loop import run_supervised
from iterate.core.coder import Cell, CodingResult
from iterate.core.memory import SqliteMemory
from iterate.core.researcher import Findings, Suggestion
from iterate.core.supervisor import Supervisor
from iterate.core.terminator import MaxIterations
from iterate.schemas.experiment import ExperimentDigest, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, ToolCall

pytestmark = pytest.mark.unit

FROZEN = Path(__file__).resolve().parent.parent / "fixtures" / "memory" / "fresh-db-supervisor.json"
FAMILIES = ("tabular", "prompt", "vision")

SUMMARY = {
    "tabular": (
        "Rows: 1,200 train, 300 holdout. Target 'churn': 0 = 73%, 1 = 27%.\n"
        "PROFILE: tenure numeric skew 1.9; plan categorical 41 levels; monthly numeric, "
        "2% missing; top correlation tenure/monthly 0.61."
    ),
    "prompt": (
        "Eval set: 240 rows, input column 'comment', answer column 'toxic' (yes 31%, no 69%).\n"
        "Few-shot pool: EXAMPLES, 180 training rows that are never measured."
    ),
    "vision": "Images: 2,000 train, 500 holdout, 10 classes, median 64x64 px.",
}
RECIPE = {
    "backbone": "resnet18",
    "image_size": 64,
    "unfreeze": "all",
    "epochs": 3,
    "batch_size": 64,
    "lr": 0.001,
    "optimizer": "adamw",
    "schedule": "onecycle",
    "augment": "flip",
    "label_smoothing": 0.0,
    "head_init": "random",
    "seed": 42,
}
BASELINE_RECIPE = {
    **RECIPE,
    "backbone": "simple_cnn",
    "epochs": 20,
    "schedule": "cosine",
    "augment": "none",
}


def _plan(brief: str, title: str, **more: Any) -> dict[str, Any]:
    return {"stop": False, "title": title, "brief": brief, **more}


PLANS = {
    "tabular": [
        _plan(
            "next: plain baseline: one-hot encode, median-impute, fit "
            "HistGradientBoostingClassifier.",
            "baseline",
            want_research=True,
        ),
        _plan(
            "next: imbalance-or-threshold: class balance 73/27, keep the best pipeline and "
            "train with class_weight balanced.",
            "class weights",
        ),
        _plan(
            "next: imbalance-or-threshold: set class_weight balanced on the model again.",
            "class weights again",
        ),
        _plan(
            "next: interactions-or-ratios: tenure and monthly correlate 0.61, add their ratio.",
            "tenure ratio",
        ),
        _plan(
            "next: interactions-or-ratios: add a second ratio, monthly over tenure.",
            "another ratio",
        ),
        _plan(
            "next: feature-selection: drop the lowest-importance features via SelectFromModel.",
            "select features",
        ),
    ],
    "prompt": [
        _plan(
            "next: read the mistakes: rank the baseline prompt on SAMPLE and print the wrong rows.",
            "read the mistakes",
            want_research=True,
        ),
        _plan("next: rebuild the baseline prompt and rank it again.", "baseline again"),
        _plan(
            "next: define-the-hard-case: 9 of 14 misses quote an insult to criticise it, so "
            "say that quoting abuse to condemn it is not toxic.",
            "quoted insults",
        ),
        _plan(
            "next: few-shot: add 4 examples from EXAMPLES that quote abuse to condemn it.",
            "four examples",
        ),
    ],
    "vision": [
        _plan(
            "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs (because "
            "the baseline is a small CNN trained from zero).",
            "resnet18",
        ),
        _plan(
            "next: epochs: keep the recipe and train 6 epochs (because train_acc was still "
            "rising, 0.912 -> 0.981).",
            "six epochs",
        ),
        _plan(
            "next: epochs: keep the recipe and train 6 epochs (because train_acc was still "
            "rising).",
            "six epochs again",
        ),
    ],
}


def _scored(metric: str, score: float, artifacts: dict[str, str] | None = None) -> ExperimentResult:
    return ExperimentResult(
        experiment_id="x",
        metrics=Metrics(
            values={metric: score}, primary=metric, direction="maximize", n_samples=100
        ),
        artifacts=artifacts or {},
    )


def _fit_lines(
    recipe: dict[str, Any], trains: list[float], val: float, start: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    lines = [
        f"epoch {i + 1}/{recipe['epochs']} loss=0.5000 train_acc={t:.4f} 12s"
        for i, t in enumerate(trains)
    ]
    payload = {
        **recipe,
        "epochs_planned": recipe["epochs"],
        "epochs_run": len(trains),
        "seconds": 12 * len(trains),
        "val": val,
        "val_accuracy": val,
        "from": start,
    }
    return "\n".join([*lines, "FIT " + json.dumps(payload)]), payload


class _Session:
    """One coding session's cells and score, as the coder hands them back."""

    def __init__(self, cells: list[tuple[str, str]], result: ExperimentResult, digest: str) -> None:
        self._cells = cells
        self._result = result
        self._digest = digest

    def run(self, **kwargs: Any) -> CodingResult:
        cells = [Cell("# preamble", "loaded", "", None, "preamble")]
        cells += [Cell(code, stdout, "", None, "agent") for code, stdout in self._cells]
        return CodingResult(result=self._result, cells=cells, predictions_sha256=self._digest)


def _sessions(family: str) -> list[_Session]:
    if family == "tabular":
        fit = "model = HistGradientBoostingClassifier({})\nmodel.fit(X_train, y_train)"
        write = "pd.DataFrame({'churn': model.predict(X_holdout)}).to_csv('predictions.csv')"
        return [
            _Session(
                [
                    ("enc = OneHotEncoder(handle_unknown='ignore')", ""),
                    (fit.format(""), "val f1: 0.58\nval f1: 0.60"),
                    (write, "SUBMITTED"),
                ],
                _scored("f1", 0.60),
                "a",
            ),
            _Session(
                [
                    (fit.format("class_weight='balanced'"), "val f1: 0.63\nval f1: 0.65"),
                    (write, "SUBMITTED"),
                ],
                _scored("f1", 0.66),
                "b",
            ),
            _Session(
                [
                    ("X_train['tenure_per_monthly'] = X_train['tenure'] / X_train['monthly']", ""),
                    (fit.format("class_weight='balanced'"), "val f1: 0.64"),
                    (write, "SUBMITTED"),
                ],
                _scored("f1", 0.62),
                "c",
            ),
            _Session(
                [
                    ("sel = SelectFromModel(HistGradientBoostingClassifier())", ""),
                    (fit.format("class_weight='balanced'"), "val f1: 0.64\nval f1: 0.65"),
                    (write, "SUBMITTED"),
                ],
                _scored("f1", 0.64),
                "d",
            ),
        ]
    if family == "prompt":

        def submitted(system: str) -> dict[str, str]:
            return {"prompt.json": json.dumps({"system": system, "user_template": "{comment}"})}

        return [
            _Session(
                [("rank(prompt)", "wrong: 14 of 60")],
                _scored("f1", 0.55, submitted("Say whether the comment is toxic.")),
                "p1",
            ),
            _Session(
                [("rank(prompt)", "wrong: 14 of 60")],
                _scored("f1", 0.55, submitted("Say whether the comment is toxic.")),
                "p2",
            ),
            _Session(
                [("submit(best())", "wrong: 9 of 60")],
                _scored("f1", 0.68, submitted("Quoting abuse to condemn it is not toxic.")),
                "p3",
            ),
        ]
    first, payload = _fit_lines(RECIPE, [0.912, 0.958, 0.981], 0.9771, BASELINE_RECIPE)
    longer = {**RECIPE, "epochs": 6}
    second, payload2 = _fit_lines(longer, [0.91, 0.95, 0.97, 0.98, 0.985, 0.99], 0.979, RECIPE)
    return [
        _Session(
            [
                ("f = fit(backbone='resnet18')", first),
                ("submit(f)", "SUBMITTED " + json.dumps(payload)),
            ],
            _scored("accuracy", 0.9785),
            "v1",
        ),
        _Session(
            [("f = fit(epochs=6)", second), ("submit(f)", "SUBMITTED " + json.dumps(payload2))],
            _scored("accuracy", 0.9790),
            "v2",
        ),
    ]


DIGESTS = {
    "tabular": [
        ExperimentDigest(
            techniques=["OneHotEncoder", "HistGradientBoostingClassifier"],
            data_insights=["plan has 41 levels"],
            what_helped=["one-hot plan with HGB: banked 0.60"],
            score=0.60,
            takeaway="class weights for the 27% minority",
        ),
        ExperimentDigest(
            techniques=["HistGradientBoostingClassifier", "class_weight"],
            what_helped=["class_weight balanced lifted recall"],
            score=0.66,
            takeaway="try a tenure ratio",
        ),
        ExperimentDigest(
            techniques=["ratio feature", "class_weight"],
            what_helped=["tenure_per_monthly ratio feature added signal"],
            what_hurt=["tenure_per_monthly ratio feature lowered holdout f1"],
            score=0.62,
            takeaway="feature selection",
        ),
        ExperimentDigest(
            techniques=["SelectFromModel", "class_weight"],
            what_hurt=["SelectFromModel dropped useful plan levels"],
            score=0.64,
            takeaway="",
        ),
    ],
    "prompt": [
        ExperimentDigest(
            techniques=["baseline prompt"],
            what_hurt=["quoted insults read as toxic"],
            score=0.55,
            takeaway="define the quoted-insult case",
        ),
        ExperimentDigest(techniques=["baseline prompt"], score=0.55),
        ExperimentDigest(
            techniques=["hard-case sentence"],
            what_helped=["a sentence on quoted abuse fixed 5 misses"],
            score=0.68,
            takeaway="few-shot on the same case",
        ),
    ],
    "vision": [
        ExperimentDigest(
            techniques=["resnet18", "fine-tune all"],
            what_helped=["pretrained resnet18 beat the small CNN"],
            score=0.9785,
            takeaway="train longer",
        ),
        ExperimentDigest(techniques=["resnet18", "6 epochs"], score=0.9790),
    ],
}


class _Recorded:
    """The Supervisor's model: every request kept whole, every reply a scripted plan."""

    def __init__(self, plans: list[dict[str, Any]]) -> None:
        self._plans = list(plans)
        self.sent: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return "fake-model"

    def chat(
        self,
        messages: list[Any],
        *,
        tools: list[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.sent.append(
            {
                "messages": [m.model_dump(mode="json") for m in messages],
                "tools": [t.model_dump(mode="json") for t in tools or []],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        call = ToolCall(id=f"p{len(self.sent)}", name="plan_next", arguments=self._plans.pop(0))
        return ChatResponse(model="fake-model", tool_calls=[call])


class _Digests:
    def __init__(self, digests: list[ExperimentDigest]) -> None:
        self._digests = list(digests)

    def summarize(self, experiment: Any) -> ExperimentDigest:
        return self._digests.pop(0)


class _Researcher:
    def __init__(self) -> None:
        self.tried: list[Any] = []

    def research(self, *, profile: str, tried: Any, **kwargs: Any) -> Findings:
        self.tried.append(list(tried))
        return Findings(
            suggestions=[
                Suggestion(
                    "frequency-encode the 41-level plan column",
                    "one-hot on high cardinality overfits small data",
                    "doi:10.1000/plan",
                )
            ],
            papers_seen=4,
        )


class _Target:
    def __init__(self, family: str) -> None:
        self._family = family
        self.name = {
            "tabular": "tabular-model",
            "prompt": "prompt ollama/gemma4:12b",
            "vision": "vision-model",
        }[family]

    def baseline(self) -> ExperimentResult:
        if self._family == "vision":
            recipe = {**BASELINE_RECIPE, "epochs_planned": 20, "epochs_run": 20}
            return _scored("accuracy", 0.9496, {"recipe.json": json.dumps(recipe)})
        return _scored("f1", 0.50)

    def meta_json(self) -> bytes:
        return json.dumps({"image_size": 64}).encode()

    def run(self, candidate: object) -> ExperimentResult:  # pragma: no cover - unused
        raise NotImplementedError


def _supervisor(family: str, client: _Recorded) -> Supervisor:
    if family == "vision":
        return Supervisor(
            client,
            metric="accuracy",
            family="vision",
            multiclass=True,
            image_size=64,
            image_width=64,
            outputs=10,
        )
    return Supervisor(client, metric="f1", family=family)


def _sent_to_the_supervisor(family: str, tmp_path: Path, **loop: Any) -> dict[str, Any]:
    """Every request the Supervisor's model was sent over one run on a fresh db, and what
    the Researcher was told the run had tried."""
    client = _Recorded(PLANS[family])
    sessions = iter(_sessions(family))
    researcher = _Researcher()
    run_supervised(
        target=_Target(family),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_supervisor(family, client),
        make_coder=lambda: next(sessions),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(len(DIGESTS[family])),
        memory=SqliteMemory(tmp_path / "memory.db"),
        data_summary=SUMMARY[family],
        summarizer=_Digests(DIGESTS[family]),  # type: ignore[arg-type]
        researcher=researcher,  # type: ignore[arg-type]
        family=family,
        **loop,
    )
    return {"supervisor": client.sent, "researcher_tried": researcher.tried}


@pytest.mark.parametrize("family", FAMILIES)
def test_a_run_whose_db_holds_no_earlier_run_sends_the_supervisor_what_main_sent(
    family: str, tmp_path: Path
) -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert _sent_to_the_supervisor(family, tmp_path) == frozen[family]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_run_that_records_its_data_on_a_fresh_db_sends_the_same_messages(
    family: str, tmp_path: Path
) -> None:
    from iterate.core.memory import RunRecord

    record = RunRecord(
        data_file="churn.csv",
        fingerprint="0123456789abcdef",
        columns=("tenure", "plan", "monthly"),
        target="churn",
        task="classification",
        metric="f1",
        direction="maximize",
        rows=1200,
        holdout_rows=300,
    )
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert _sent_to_the_supervisor(family, tmp_path, run_record=record) == frozen[family]
