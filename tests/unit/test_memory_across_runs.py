"""Runs kept apart in memory: what a run records about its data, the index of earlier
runs the Supervisor chooses from, the runs it reads, and the guards, dead ends,
scoreboards and bests that only ever weigh this run's own experiments."""

from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from iterate.adapters.data.tabular import split_frame, train_fingerprint
from iterate.core.agent_loop import run_supervised
from iterate.core.coder import Cell, CodingResult
from iterate.core.memory import InMemoryMemory, Memory, RunRecord, SqliteMemory
from iterate.core.researcher import Findings
from iterate.core.supervisor import (
    Supervisor,
    SupervisorDecision,
    earlier_runs_index,
    earlier_runs_read,
)
from iterate.core.terminator import MaxIterations
from iterate.schemas.experiment import (
    Candidate,
    Experiment,
    ExperimentDigest,
    ExperimentResult,
    Metrics,
)
from iterate.schemas.llm import ChatResponse, ToolCall

pytestmark = pytest.mark.unit

OLD_DB = Path(__file__).resolve().parent.parent / "fixtures" / "operating" / "memory-pre-day11.db"
BASELINE = (
    "next: plain baseline: one-hot encode, median-impute, fit HistGradientBoostingClassifier."
)
CLASS_WEIGHT = "next: imbalance-or-threshold: train with class_weight balanced."
RATIO = "next: interactions-or-ratios: add the ratio of tenure to monthly."


def _scored(score: float, metric: str = "f1", direction: str = "maximize") -> ExperimentResult:
    return ExperimentResult(
        experiment_id="x",
        metrics=Metrics(values={metric: score}, primary=metric, direction=direction, n_samples=100),  # type: ignore[arg-type]
    )


def _experiment(
    title: str,
    score: float | None,
    *,
    code: str = "model = HistGradientBoostingClassifier()",
    hypothesis: str = "h",
    digest: ExperimentDigest | None = None,
    target: str = "tabular-model",
    metric: str = "f1",
    direction: str = "maximize",
) -> Experiment:
    result = (
        _scored(score, metric, direction)
        if score is not None
        else ExperimentResult(experiment_id="x", error="the session never submitted")
    )
    return Experiment(
        candidate=Candidate(description=title, changes={"code": code}, rationale="r"),
        target=target,
        hypothesis=hypothesis,
        status="completed" if score is not None else "failed",
        result=result,
        digest=digest,
    )


def _record(**changed: Any) -> RunRecord:
    fields: dict[str, Any] = {
        "data_file": "churn.csv",
        "fingerprint": "aaaaaaaaaaaaaaaa",
        "columns": ("tenure", "plan"),
        "target": "churn",
        "task": "classification",
        "metric": "f1",
        "direction": "maximize",
        "rows": 1600,
        "holdout_rows": 400,
    }
    return RunRecord(**{**fields, **changed})


def _earlier(
    memory: Memory,
    experiments: list[Experiment],
    *,
    name: str = "tabular-model",
    baseline: float = 0.50,
    record: RunRecord | None = None,
) -> str:
    """A finished earlier run in ``memory``; its id."""
    metrics = experiments[0].result.metrics if experiments and experiments[0].result else None
    run_id = memory.start_run(
        name,
        _scored(baseline, metrics.primary, metrics.direction) if metrics else _scored(baseline),
    )
    if record is not None:
        memory.describe_run(run_id, record)
    for experiment in experiments:
        memory.record(run_id, experiment)
    memory.finish_run(run_id, "patience")
    return run_id


class _LLM:
    """The Supervisor's model: scripted plan_next replies, every request kept."""

    def __init__(self, *plans: dict[str, Any]) -> None:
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
                "messages": [m.content or "" for m in messages],
                "tools": [t.model_dump(mode="json") for t in tools or []],
            }
        )
        call = ToolCall(id=f"p{len(self.sent)}", name="plan_next", arguments=self._plans.pop(0))
        return ChatResponse(model="fake-model", tool_calls=[call])

    def everything(self) -> str:
        return "\n".join(text for request in self.sent for text in request["messages"])


def _plan(brief: str, title: str = "t", **more: Any) -> dict[str, Any]:
    return {"stop": False, "title": title, "brief": brief, **more}


class _Session:
    def __init__(self, score: float, code: str = "model = HistGradientBoostingClassifier()"):
        self._score = score
        self._code = code
        self.brief = ""
        self.earlier_tries = ""

    def run(self, *, brief: str, earlier_tries: str = "", **kwargs: Any) -> CodingResult:
        self.brief, self.earlier_tries = brief, earlier_tries
        cells = [Cell(self._code, "", "", None, "agent")]
        return CodingResult(
            result=_scored(self._score), cells=cells, predictions_sha256=str(id(self))
        )


class _Digests:
    def __init__(self, *digests: ExperimentDigest) -> None:
        self._digests = list(digests)

    def summarize(self, experiment: Any) -> ExperimentDigest:
        return self._digests.pop(0)


class _Target:
    def __init__(self, name: str = "tabular-model") -> None:
        self.name = name

    def baseline(self) -> ExperimentResult:
        return _scored(0.50)

    def run(self, candidate: object) -> ExperimentResult:  # pragma: no cover - unused
        raise NotImplementedError


def _run(
    memory: Memory,
    llm: _LLM | None,
    sessions: list[_Session],
    *,
    supervisor: Any = None,
    target: Any = None,
    **loop: Any,
) -> Any:
    queue = iter(sessions)
    return run_supervised(
        target=target or _Target(),
        dataset=object(),  # type: ignore[arg-type]
        supervisor=supervisor or Supervisor(llm, metric="f1"),  # type: ignore[arg-type]
        make_coder=lambda: next(queue),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(len(sessions)),
        memory=memory,
        data_summary="Rows: 2,000. Target churn.",
        **loop,
    )


class _Watching:
    """A Supervisor that briefs the same move every time and keeps what it was handed."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    def decide(self, **kwargs: Any) -> SupervisorDecision:
        self.seen.append(kwargs)
        return SupervisorDecision(False, "t", "next: try one more thing")


@pytest.fixture(params=["in-memory", "sqlite"])
def memory(request: pytest.FixtureRequest, tmp_path: Path) -> Memory:
    if request.param == "in-memory":
        return InMemoryMemory()
    return SqliteMemory(tmp_path / "memory.db")


# ─── What a run records ──────────────────────────────────────────────────


def test_a_run_keeps_what_it_ran_on_and_a_later_run_reads_it_back(memory: Memory) -> None:
    first = _earlier(memory, [_experiment("one", 0.7)], record=_record())
    later = memory.start_run("tabular-model", _scored(0.5))
    (run,) = memory.earlier_runs("tabular-model", exclude=later)
    assert run.run_id == first
    assert run.record == _record()
    assert [e.candidate.description for e in run.experiments] == ["one"]


def test_the_loop_records_the_run_it_was_handed(tmp_path: Path) -> None:
    memory = SqliteMemory(tmp_path / "memory.db")
    result = _run(memory, None, [_Session(0.6)], supervisor=_Watching(), run_record=_record(rows=9))
    later = memory.start_run("tabular-model", _scored(0.5))
    (run,) = memory.earlier_runs("tabular-model", exclude=later)
    assert run.run_id == result.run_id
    assert run.record == _record(rows=9)


def test_the_training_fingerprint_follows_the_training_rows() -> None:
    frame = pd.DataFrame({"x": range(100), "y": [i % 2 for i in range(100)]})
    grown = pd.DataFrame({"x": range(140), "y": [i % 2 for i in range(140)]})
    once, again = split_frame(frame, "y"), split_frame(frame.copy(), "y")
    assert train_fingerprint(once) == train_fingerprint(again)
    assert train_fingerprint(once) != train_fingerprint(split_frame(grown, "y"))


def test_history_for_one_run_leaves_out_every_other_run(memory: Memory) -> None:
    _earlier(memory, [_experiment("earlier", 0.9)])
    now = memory.start_run("tabular-model", _scored(0.5))
    memory.record(now, _experiment("mine", 0.6))
    assert [e.candidate.description for e in memory.history("tabular-model", now)] == ["mine"]
    assert len(memory.history("tabular-model")) == 2


def test_earlier_runs_are_the_same_kind_newest_first_without_the_asking_run(
    memory: Memory,
) -> None:
    table = _earlier(memory, [_experiment("t", 0.7)])
    gemma = _earlier(memory, [], name="prompt ollama/gemma4:12b")
    mini = _earlier(memory, [], name="prompt openai/gpt-4.1-mini")
    now = memory.start_run("prompt ollama/gemma4:12b", _scored(0.5))
    assert [r.run_id for r in memory.earlier_runs("prompt ollama/gemma4:12b", now)] == [
        mini,
        gemma,
    ]
    assert [r.run_id for r in memory.earlier_runs("tabular-model", now)] == [table]


def test_an_old_db_with_no_records_still_opens_and_lists_its_runs(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    shutil.copy(OLD_DB, db)
    memory = SqliteMemory(db)
    now = memory.start_run("tabular-model", _scored(0.5))
    (table,) = memory.earlier_runs("tabular-model", now)
    assert table.run_id.startswith("32f3bd77")
    assert table.record is None
    assert len(table.experiments) == 3
    assert len(memory.earlier_runs("prompt openai/gpt-4.1-mini", now)) == 4
    line = earlier_runs_index([table], _record(), "tabular-model")
    assert line.startswith("- run 32f3bd77, 2026-08-01: recorded before this version")
    assert "3 experiments" in line


def test_a_run_an_older_version_wrote_in_a_shape_it_cannot_read_is_left_out(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    memory = SqliteMemory(db)
    _earlier(memory, [_experiment("kept", 0.7)])
    broken = _earlier(memory, [_experiment("unreadable", 0.6)])
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE runs SET baseline_json = '{}' WHERE id = ?", (broken,))
    now = memory.start_run("tabular-model", _scored(0.5))
    assert [
        r.experiments[0].candidate.description for r in memory.earlier_runs("tabular-model", now)
    ] == ["kept"]


def test_a_record_of_another_shape_reads_as_unknown_and_the_index_still_builds(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    memory = SqliteMemory(db)
    other = _earlier(memory, [_experiment("kept", 0.7)])
    shape = {**json.loads(_record().to_json()), "rows": {"train": 1600}, "holdout_rows": "400"}
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO run_records (run_id, record_json) VALUES (?, ?)",
            (other, json.dumps(shape)),
        )
    now = memory.start_run("tabular-model", _scored(0.5))
    (run,) = memory.earlier_runs("tabular-model", now)
    assert run.record is None
    line = earlier_runs_index([run], _record(), "tabular-model")
    assert "so its data is unknown" in line


# ─── The index and the runs the Supervisor reads ─────────────────────────


def test_an_index_line_says_what_an_earlier_run_ran_on_beside_this_run(memory: Memory) -> None:
    _earlier(
        memory,
        [_experiment("class weights", 0.81), _experiment("ratio", 0.74)],
        record=_record(rows=1600),
        baseline=0.70,
    )
    now = memory.start_run("tabular-model", _scored(0.5))
    (run,) = memory.earlier_runs("tabular-model", now)
    line = earlier_runs_index([run], _record(rows=3200, fingerprint="bbbbbbbbbbbbbbbb"), "x")
    date = f"{run.started_at:%Y-%m-%d}"
    assert line == (
        f"- run {run.run_id[:8]}, {date} (tabular-model): churn.csv, 1,600 train rows (this run "
        "3,200), target churn, f1 (maximize); best f1 0.8100 on that run's data, by 'class "
        "weights'; 2 experiments; other training rows"
    )


def test_an_index_line_names_the_columns_this_run_adds_or_drops(memory: Memory) -> None:
    then = ("tenure", "plan", "fee", "a", "b", "c", "d")
    _earlier(memory, [_experiment("class weights", 0.81)], record=_record(columns=then))
    now = memory.start_run("tabular-model", _scored(0.5))
    this = _record(columns=("tenure", "plan", "age", "region"))

    line = earlier_runs_index(memory.earlier_runs("tabular-model", now), this, "tabular-model")

    assert line.endswith(
        "; same training rows as this run; this run adds 2 columns: age, region; this run "
        "drops 5 columns: fee, a, b and 2 more"
    )


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({}, "as many rows of the same file, with other columns"),
        ({"rows": 1700}, "other training rows"),
        ({"data_file": "new.csv"}, "other training rows"),
        ({"columns": ("tenure", "plan", "gender")}, "other training rows"),
        ({"fingerprint": "aaaaaaaaaaaaaaaa"}, "same training rows as this run"),
    ],
    ids=["a column less", "more rows", "another file", "the same columns", "the same rows"],
)
def test_rows_without_a_left_out_column_are_not_called_other_rows(
    memory: Memory, changed: dict[str, Any], said: str
) -> None:
    then = _record(columns=("tenure", "plan", "gender"))
    _earlier(memory, [_experiment("class weights", 0.81)], record=then)
    now = memory.start_run("tabular-model", _scored(0.5))
    this = {"columns": ("tenure", "plan"), "dropped": ("gender",), "fingerprint": "b" * 16}

    line = earlier_runs_index(
        memory.earlier_runs("tabular-model", now), _record(**this | changed), "tabular-model"
    )

    out = "; this run leaves 1 of its columns out" if "columns" not in changed else ""
    assert line.endswith(f"1 experiment; {said}{out}")
    assert "gender" not in line


def test_an_earlier_run_does_not_name_a_column_that_is_left_out_now(memory: Memory) -> None:
    tried = _experiment("one-hot gender", 0.81, code="X['gender_known'] = X['gender'].notna()")
    _earlier(memory, [tried], record=_record(columns=("tenure", "gender")))
    now = memory.start_run("tabular-model", _scored(0.5))
    earlier = memory.earlier_runs("tabular-model", now)
    this = _record(columns=("tenure",), dropped=("gender",))

    index = earlier_runs_index(earlier, this, "tabular-model")
    read = earlier_runs_read(earlier, [earlier[0].run_id[:8]], "tabular", this)

    assert "by 'one-hot a left-out column'" in index
    assert "one-hot a left-out column" in read
    assert "one-hot gender" in earlier_runs_read(earlier, [earlier[0].run_id[:8]], "tabular")
    assert re.search(r"\bgender\b", index + read) is None


def test_an_earlier_run_that_saw_the_split_column_is_told_without_its_words(memory: Memory) -> None:
    digest = ExperimentDigest(what_helped=["a flag for P1006"], takeaway="an encoding of P1006")
    tries = [_experiment("a flag for P1006", 0.81, digest=digest), _experiment("P1006 out", None)]
    _earlier(memory, tries, record=_record(columns=("tenure", "patient_id")))
    now = memory.start_run("tabular-model", _scored(0.5))
    earlier = memory.earlier_runs("tabular-model", now)

    def told(**this: Any) -> tuple[str, str]:
        mine = _record(fingerprint="b" * 16, **{"columns": ("tenure",), **this})
        read = earlier_runs_read(earlier, [earlier[0].run_id[:8]], "tabular", mine)
        return earlier_runs_index(earlier, mine, "tabular-model"), read

    index, read = told(split_by="patient_id")

    assert "P1006" not in index + read
    assert "best f1 0.8100" in index
    assert "; 2 experiments; other training rows; this run drops 1 column: patient_id" in index
    assert "final model: HistGradientBoostingClassifier" in read
    # A run by rows, and one whose earlier run never saw the column, are told all of it.
    for this in ({}, {"split_by": "ward"}):
        index, read = told(**this)
        assert index.count("P1006") == 1
        assert read.count("P1006") == 5
    assert "as many rows of the same file, with other columns" in told()[0]


@pytest.mark.parametrize("then", ["no record", "it predicted the column"])
def test_an_earlier_model_is_told_to_a_run_by_patients_without_its_arguments(
    memory: Memory, then: str
) -> None:
    code = """
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
m = HistGradientBoostingClassifier(max_iter=90, class_weight={"P1006": 3.0})
m.fit(X_train, y_train)
pd.DataFrame({"prediction": m.predict(X_holdout)}).to_csv("predictions.csv", index=False)
"""
    record = _record(columns=("tenure",), target="patient_id", metric="f1 of P1006")
    tried = _experiment("a flag", 0.81, code=code, metric="f1 of P1006")
    _earlier(memory, [tried], record=None if then == "no record" else record)
    now = memory.start_run("tabular-model", _scored(0.5))
    earlier = memory.earlier_runs("tabular-model", now)

    def told(split_by: str) -> str:
        this = _record(fingerprint="b" * 16, columns=("tenure",), split_by=split_by)
        index = earlier_runs_index(earlier, this, "tabular-model")
        return index + earlier_runs_read(earlier, [earlier[0].run_id[:8]], "tabular", this)

    mine = told("patient_id")
    assert "P1006" not in mine
    assert "final model: HistGradientBoostingClassifier; used" in mine
    assert "best f1 0.8100" in mine
    assert "P1006" in told("")
    assert "class_weight" in told("")


@pytest.mark.parametrize("then", ["no record", "it predicted the column"])
def test_words_that_may_quote_a_patient_are_not_told_to_a_run_by_patients(
    memory: Memory, then: str
) -> None:
    record = None if then == "no record" else _record(columns=("tenure",), target="patient_id")
    _earlier(memory, [_experiment("a flag for P1006", 0.81)], record=record)
    now = memory.start_run("tabular-model", _scored(0.5))
    earlier = memory.earlier_runs("tabular-model", now)

    def told(split_by: str) -> str:
        this = _record(fingerprint="b" * 16, columns=("tenure",), split_by=split_by)
        index = earlier_runs_index(earlier, this, "tabular-model")
        return index + earlier_runs_read(earlier, [earlier[0].run_id[:8]], "tabular", this)

    assert "0.81" in told("patient_id")
    assert "P1006" not in told("patient_id")
    assert "P1006" in told("")


@pytest.mark.parametrize(
    ("column", "tried", "left"),
    [
        ("gender", "one-hot gender_Male and is_gender_known", "one-hot {} and {}"),
        ("gender", "Gender by plan, genderMale, OneHotGender", "{} by plan, {}, {}"),
        ("gender", "two genders engender no gain", "two {} engender no gain"),
        ("tenure", "log_tenure, tenure2 and 2tenure", "{}, {} and {}"),
        ("MonthlyCharges", "monthly charges, monthly_charges_log", "{}, {}"),
        ("customer_age", "bins of customer age", "bins of {}"),
        # Signs that mean something in a pattern.
        ("income (k$)", "log of income (k$), income_k squared", "log of {}, {} squared"),
        ("a(b", "a(b in bins", "{} in bins"),
        # V1 is no part of V10, and columns that stay keep their names.
        ("V1", "V1_sq beside V10", "{} beside V10"),
        ("rate", "rate by plan_rate", "{} by plan_rate"),
        # A name without a letter would take the scores.
        ("0", "0 as a flag", "0 as a flag"),
    ],
)
def test_names_made_from_a_left_out_column_are_not_told(
    memory: Memory, column: str, tried: str, left: str
) -> None:
    stay = ("plan", "plan_rate")
    _earlier(memory, [_experiment(tried, 0.81)], record=_record(columns=(*stay, column)))
    now = memory.start_run("tabular-model", _scored(0.5))
    earlier = memory.earlier_runs("tabular-model", now)
    this = _record(columns=stay, dropped=(column,))

    index = earlier_runs_index(earlier, this, "tabular-model")
    read = earlier_runs_read(earlier, [earlier[0].run_id[:8]], "tabular", this)

    said = left.format(*["a left-out column"] * left.count("{}"))
    assert f"by '{said}'" in index
    assert f"what won: '{said}'" in read
    assert "0.8100" in index


def test_a_short_name_takes_neither_the_id_of_a_run_nor_its_score(memory: Memory) -> None:
    _earlier(memory, [_experiment("bins", 0.81)], record=_record(columns=("tenure", "f1", "a")))
    now = memory.start_run("tabular-model", _scored(0.5))
    (run,) = memory.earlier_runs("tabular-model", now)
    run = replace(run, run_id="a1b2c3d4e5")
    this = _record(columns=("tenure",), dropped=("f1", "a"))

    assert "- run a1b2c3d4, " in earlier_runs_index([run], this, "tabular-model")
    assert "best f1 0.8100" in earlier_runs_index([run], this, "tabular-model")
    assert earlier_runs_read([run], ["a1b2c3d4"], "tabular", this).startswith("run a1b2c3d4, ")


def test_the_supervisor_never_reads_the_name_of_a_left_out_column(memory: Memory) -> None:
    old = _record(columns=("tenure", "gender"))
    chosen = _earlier(memory, [_experiment("one-hot gender_Male", 0.80)], record=old)
    llm = _LLM(
        _plan("next: reading first", "read", read_runs=[chosen[:8]]), _plan(BASELINE, "baseline")
    )
    this = _record(columns=("tenure",), dropped=("gender",), fingerprint="b" * 16)

    _run(memory, llm, [_Session(0.6)], run_record=this)

    assert "WHAT THE EARLIER RUNS YOU CHOSE LEARNED" in llm.everything()
    assert "gender" not in llm.everything()


def test_an_earlier_runs_best_is_a_switch_only_when_the_run_took_it(memory: Memory) -> None:
    name = "prompt ollama/gemma4:12b"
    lines = []
    for outcome in ("stayed", "switched"):
        switch = _experiment("switch to openai/gpt-4.1-mini", 0.74, target=name)
        switch.candidate.changes["switch"] = {"outcome": outcome}
        _earlier(memory, [_experiment("quoted insults", 0.70, target=name), switch], name=name)
        now = memory.start_run(name, _scored(0.5))
        lines.append(earlier_runs_index(memory.earlier_runs(name, now)[:1], None, name))
    stayed, switched = lines
    assert "best f1 0.7000 on that run's data, by 'quoted insults'" in stayed
    assert "best f1 0.7400 on that run's data, by 'switch to openai/gpt-4.1-mini'" in switched


def test_an_earlier_prompt_runs_best_is_the_pass_its_loop_kept_on_the_records_both_answered(
    tmp_path: Path,
) -> None:
    from iterate.core.agent_loop import _settle

    memory = SqliteMemory(tmp_path / "memory.db")
    name = "prompt ollama/gemma4:12b"
    baseline = _scored(0.50)
    run_id = memory.start_run(name, baseline)
    kept = _experiment("A: define the hard case", 0.70, target=name)
    timed_out = _experiment("B: terse prompt that timed out", 0.90, target=name)

    def paired(result: ExperimentResult, bar: ExperimentResult) -> tuple[float, float] | None:
        return (0.69, 0.72) if result is timed_out.result else None

    best = None
    for iteration, experiment in enumerate((kept, timed_out), start=1):
        best, _ = _settle(
            experiment,
            title=experiment.candidate.description,
            won=None,
            best=best,
            baseline=baseline,
            paired=paired,
            memory=memory,
            run_id=run_id,
            filed_as=None,
            iteration=iteration,
            controller=None,
            on_experiment=None,
        )
    assert best is kept
    memory.finish_run(run_id, "patience")
    now = memory.start_run(name, baseline)

    index = earlier_runs_index(memory.earlier_runs(name, now), None, name)

    assert "best f1 0.7000 on that run's data, by 'A: define the hard case'" in index


def test_an_earlier_prompt_runs_best_is_never_a_session_that_submitted_no_prompt(
    memory: Memory,
) -> None:
    """The fallback's score is the baseline's own or the most common answer's, above the
    baseline only by which records got a reply."""
    name = "prompt ollama/gemma4:12b"
    fallback = _experiment("broke off", 0.70, target=name)
    fallback.candidate.changes["cells"] = [{"code": "submit(BASE)", "source": "fallback"}]
    fallback.result.artifacts["prompt.json"] = "{}"  # type: ignore[union-attr]
    _earlier(memory, [fallback], name=name)
    now = memory.start_run(name, _scored(0.5))

    index = earlier_runs_index(memory.earlier_runs(name, now), None, name)

    assert "nothing beat its baseline, f1 0.5000 on that run's data" in index


def test_the_supervisor_gets_the_index_when_the_db_holds_earlier_runs(memory: Memory) -> None:
    earlier = _earlier(memory, [_experiment("class weights", 0.81)], record=_record())
    llm = _LLM(_plan(BASELINE, "baseline"))
    _run(memory, llm, [_Session(0.6)], run_record=_record(rows=3200))
    (request,) = llm.sent
    index = request["messages"][-1]
    assert index.startswith("EARLIER RUNS in this memory, on earlier data")
    assert f"- run {earlier[:8]}" in index
    assert "best f1 0.8100 on that run's data" in index
    assert "read_runs" in request["tools"][0]["parameters"]["properties"]


def test_no_index_and_no_read_field_when_the_db_holds_no_earlier_run(memory: Memory) -> None:
    watching = _Watching()
    _run(memory, None, [_Session(0.6)], supervisor=watching, run_record=_record())
    assert "earlier_runs" not in watching.seen[0]
    llm = _LLM(_plan(BASELINE, "baseline"))
    _run(InMemoryMemory(), llm, [_Session(0.6)], run_record=_record())
    assert "read_runs" not in llm.sent[0]["tools"][0]["parameters"]["properties"]
    assert not any("EARLIER RUNS" in text for text in llm.sent[0]["messages"])


def test_a_chosen_run_is_read_in_full_and_an_unchosen_one_never_is(memory: Memory) -> None:
    chosen = _earlier(
        memory,
        [
            _experiment("chosen winner", 0.80),
            _experiment(
                "chosen loser",
                0.72,
                digest=ExperimentDigest(what_hurt=["chosen: target encoding overfit plan"]),
            ),
        ],
        record=_record(),
    )
    _earlier(
        memory,
        [
            _experiment("other winner", 0.85),
            _experiment(
                "other loser",
                0.70,
                digest=ExperimentDigest(what_hurt=["other: smote made noise"]),
            ),
        ],
        record=_record(),
    )
    llm = _LLM(
        _plan("next: reading first", "read", read_runs=[chosen[:8]]),
        _plan(BASELINE, "baseline"),
    )
    _run(memory, llm, [_Session(0.6)], run_record=_record())
    first, second = llm.sent
    assert "read_runs" in first["tools"][0]["parameters"]["properties"]
    assert "read_runs" not in second["tools"][0]["parameters"]["properties"]
    learned = second["messages"][-1]
    assert learned.startswith("WHAT THE EARLIER RUNS YOU CHOSE LEARNED, on earlier data")
    assert f"run {chosen[:8]}" in learned
    assert "not comparable with this run's" in learned
    assert "what won: 'chosen winner', f1 0.8000" in learned
    assert "- chosen loser" in learned
    assert "chosen: target encoding overfit plan" in learned
    everything = llm.everything()
    assert "other loser" not in everything
    assert "smote made noise" not in everything


def test_the_run_says_which_earlier_runs_the_supervisor_read_and_any_id_none_has(
    memory: Memory, caplog: pytest.LogCaptureFixture
) -> None:
    chosen = _earlier(memory, [_experiment("chosen winner", 0.80)], record=_record())
    _earlier(memory, [_experiment("other winner", 0.85)], record=_record())
    llm = _LLM(
        _plan("next: reading first", "read", read_runs=[chosen[:8], "0000ffff"]),
        _plan(BASELINE, "baseline"),
    )

    with caplog.at_level(logging.INFO, logger="iterate.core.agent_loop"):
        _run(memory, llm, [_Session(0.6)], run_record=_record())

    assert (
        f"agent loop: the supervisor read earlier runs {chosen[:8]}; 0000ffff matched no "
        "earlier run" in caplog.messages
    )


def test_a_long_earlier_run_is_read_within_a_budget_keeping_every_try_and_its_next_idea(
    memory: Memory,
) -> None:
    from iterate.core.supervisor import _EARLIER_RECORD_CHARS, earlier_runs_read

    note = "tenure under 6 months carries most of the churn signal and interacts with contract"
    digest = ExperimentDigest(
        data_insights=[note] * 4, what_helped=[note] * 4, what_hurt=[note] * 4, takeaway=note
    )

    def tries() -> list[Experiment]:
        return [
            _experiment(
                f"lever {i}: a title that names the move and its settings",
                0.6 + i / 100,
                digest=digest,
            )
            for i in range(14)
        ]

    ids = [_earlier(memory, tries(), record=_record()) for _ in range(3)]
    now = memory.start_run("tabular-model", _scored(0.5))

    earlier = memory.earlier_runs("tabular-model", now)
    read = earlier_runs_read(earlier, [i[:8] for i in ids], "tabular")

    records = read.split("\n\n")
    assert len(records) == 3
    for record in records:
        assert len(record) <= _EARLIER_RECORD_CHARS
        assert "what won: 'lever 13: a title" in record
        assert all(f"- lever {i}: a title" in record for i in range(2, 14))
        assert record.count("    next-idea: ") == 12
        assert "    helped: " not in record


def test_the_runs_read_ride_every_later_brief_and_the_index_is_offered_once(
    memory: Memory,
) -> None:
    chosen = _earlier(memory, [_experiment("chosen winner", 0.80)], record=_record())
    llm = _LLM(
        _plan("next: reading first", "read", read_runs=[chosen[:8]]),
        _plan(BASELINE, "baseline"),
        _plan(CLASS_WEIGHT, "class weights"),
    )
    _run(memory, llm, [_Session(0.6), _Session(0.65)], run_record=_record())
    assert len(llm.sent) == 3
    assert "WHAT THE EARLIER RUNS YOU CHOSE LEARNED" in llm.sent[2]["messages"][-1]
    assert not any("EARLIER RUNS in this memory" in t for t in llm.sent[2]["messages"])


# ─── Nothing that compares or refuses reads an earlier run ───────────────


def test_the_supervisor_history_holds_this_runs_experiments_alone(memory: Memory) -> None:
    _earlier(memory, [_experiment("earlier", 0.95)])
    watching = _Watching()
    result = _run(memory, None, [_Session(0.6), _Session(0.62)], supervisor=watching)
    assert [len(seen["history"]) for seen in watching.seen] == [0, 1]
    assert watching.seen[1]["history"][0].id == result.history[0].id


def test_the_first_brief_is_not_refused_as_a_baseline_rebuild_for_an_earlier_run(
    memory: Memory,
) -> None:
    _earlier(memory, [_experiment("earlier baseline", 0.7)])
    llm = _LLM(_plan(BASELINE, "baseline"))
    result = _run(memory, llm, [_Session(0.6)])
    assert "BASELINE rung must NOT fire" not in llm.everything()
    assert len(llm.sent) == 1
    assert len(result.history) == 1


def test_the_lost_try_guard_never_refuses_a_technique_an_earlier_run_measured(
    memory: Memory,
) -> None:
    _earlier(
        memory,
        [
            _experiment(
                "tenure ratio",
                0.62,
                hypothesis="next: interactions-or-ratios: add a tenure ratio",
                code="X['tenure_per_monthly'] = X['tenure'] / X['monthly']",
            )
        ],
    )
    llm = _LLM(_plan(CLASS_WEIGHT, "class weights"), _plan(RATIO, "ratio"))
    _run(memory, llm, [_Session(0.70), _Session(0.71)])
    assert "already measured this run" not in llm.everything()
    assert len(llm.sent) == 2


@pytest.mark.parametrize("lines", [True, False], ids=["lines on earlier tries", "dead ends"])
def test_what_a_coder_reads_of_earlier_tries_never_comes_from_an_earlier_run(
    memory: Memory, lines: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "iterate.core.earlier_tries.ON", frozenset({"tabular"} if lines else ())
    )
    _earlier(
        memory,
        [
            _experiment(
                "interactions",
                0.6,
                digest=ExperimentDigest(what_hurt=["PolynomialFeatures blew up the feature count"]),
            )
        ],
    )
    sessions = [_Session(0.70), _Session(0.72)]
    _run(memory, _LLM(_plan(CLASS_WEIGHT), _plan(RATIO)), sessions)
    assert "PolynomialFeatures" not in sessions[1].brief
    assert "Known dead ends" not in sessions[1].brief
    # The session's one cell holds no class weights.
    line = "- try 1 (t): 0.5000 -> 0.7000, the best so far, the change asked for was not seen."
    assert sessions[1].earlier_tries == (line if lines else "")


def test_the_scoreboard_never_shows_an_earlier_runs_techniques(memory: Memory) -> None:
    _earlier(
        memory,
        [
            _experiment(
                "earlier swap",
                0.91,
                digest=ExperimentDigest(techniques=["CatBoostClassifier"], score=0.91),
            )
        ],
    )
    llm = _LLM(_plan(CLASS_WEIGHT), _plan(RATIO))
    digests = _Digests(
        ExperimentDigest(techniques=["HistGradientBoostingClassifier"], score=0.70),
        ExperimentDigest(techniques=["class_weight"], score=0.72),
    )
    weighted = "model = HistGradientBoostingClassifier(class_weight='balanced')"
    _run(memory, llm, [_Session(0.70, weighted), _Session(0.72)], summarizer=digests)
    history = llm.sent[1]["messages"][1]
    assert (
        "Technique scoreboard (best f1 when each appeared): HistGradientBoostingClassifier"
        in history
    )
    assert "CatBoostClassifier" not in llm.everything()


def test_the_settled_best_in_the_dead_ends_is_this_runs_own(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("iterate.core.earlier_tries.ON", frozenset())
    _earlier(memory, [_experiment("earlier peak", 0.95)])
    sessions = [_Session(0.45), _Session(0.55)]
    digests = _Digests(
        ExperimentDigest(what_helped=["one-hot encoding helped validation"], score=0.45),
        ExperimentDigest(score=0.55),
    )
    _run(memory, _LLM(_plan(CLASS_WEIGHT), _plan(RATIO)), sessions, summarizer=digests)
    assert "settled:" not in sessions[1].brief


def test_the_lever_ledger_counts_only_this_runs_levers(memory: Memory) -> None:
    _earlier(memory, [_experiment("selection", 0.7, code="sel = SelectFromModel(model)")])
    llm = _LLM(_plan(CLASS_WEIGHT), _plan(RATIO))
    _run(memory, llm, [_Session(0.70), _Session(0.72)])
    assert "Levers tried: none | Levers NOT yet tried:" in llm.sent[1]["messages"][1]


def test_the_researcher_is_never_told_what_an_earlier_run_tried(memory: Memory) -> None:
    _earlier(memory, [_experiment("swap", 0.7, code="model = CatBoostClassifier(depth=6)")])

    class Researcher:
        def __init__(self) -> None:
            self.tried: list[list[str]] = []

        def research(self, *, profile: str, tried: Any, **kwargs: Any) -> Findings:
            self.tried.append(list(tried))
            return Findings()

    researcher = Researcher()
    _run(memory, None, [_Session(0.6)], supervisor=_Watching(), researcher=researcher)
    assert researcher.tried == [[]]


def test_an_image_run_never_lists_an_earlier_image_runs_experiments(memory: Memory) -> None:
    _earlier(
        memory,
        [_experiment("earlier convnext try", None, metric="accuracy")],
        name="vision-model",
    )
    recipe = {
        "backbone": "simple_cnn",
        "image_size": 64,
        "unfreeze": "all",
        "epochs": 20,
        "batch_size": 64,
        "lr": 0.001,
        "optimizer": "adamw",
        "schedule": "cosine",
        "augment": "none",
        "label_smoothing": 0.0,
        "head_init": "random",
        "seed": 42,
    }

    class Target:
        name = "vision-model"

        def baseline(self) -> ExperimentResult:
            return _scored(0.9496, "accuracy").model_copy(
                update={"artifacts": {"recipe.json": json.dumps(recipe)}}
            )

        def meta_json(self) -> bytes:
            return json.dumps({"image_size": 64}).encode()

    llm = _LLM(_plan("next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs"))
    supervisor = Supervisor(
        llm, metric="accuracy", family="vision", multiclass=True, image_size=64, outputs=10
    )
    _run(memory, None, [_Session(0.97)], supervisor=supervisor, target=Target(), family="vision")
    history = llm.sent[0]["messages"][1]
    assert "No experiments yet" in history
    assert "earlier convnext try" not in llm.everything()


def test_a_prompt_run_reads_no_earlier_prompt_run_and_indexes_every_one(memory: Memory) -> None:
    same = _earlier(
        memory,
        [_experiment("same-model try", 0.7, target="prompt ollama/gemma4:12b")],
        name="prompt ollama/gemma4:12b",
    )
    other = _earlier(
        memory,
        [_experiment("other-model try", 0.8, target="prompt openai/gpt-4.1-mini")],
        name="prompt openai/gpt-4.1-mini",
    )
    table = _earlier(memory, [_experiment("table try", 0.9)])
    watching = _Watching()
    _run(
        memory,
        None,
        [_Session(0.6), _Session(0.62)],
        supervisor=watching,
        target=_Target("prompt ollama/gemma4:12b"),
        family="prompt",
    )
    assert [len(seen["history"]) for seen in watching.seen] == [0, 1]
    index = watching.seen[0]["earlier_runs"]
    assert f"- run {other[:8]}" in index
    assert "(prompt openai/gpt-4.1-mini)" in index
    assert f"- run {same[:8]}" in index
    assert table[:8] not in index


def test_the_spec_proposer_reads_this_runs_history_alone() -> None:
    from iterate.core.orchestrator import Orchestrator

    memory = InMemoryMemory()
    _earlier(memory, [_experiment("earlier spec", 0.9)])

    class Proposer:
        def __init__(self) -> None:
            self.seen: list[int] = []

        def propose(self, *, history: list[Experiment], **kwargs: Any) -> Candidate:
            self.seen.append(len(history))
            return Candidate(description="lr", changes={"model": "m"}, rationale="r")

    class Executor:
        def execute(self, target: Any, candidate: Any = None) -> ExperimentResult:
            return _scored(0.6)

    proposer = Proposer()
    Orchestrator(
        _Target(),  # type: ignore[arg-type]
        proposer,  # type: ignore[arg-type]
        Executor(),  # type: ignore[arg-type]
        MaxIterations(2),
        memory,
        data_summary="d",
        baseline_model="m",
        run_record=_record(),
    ).run()
    assert proposer.seen == [0, 1]
    later = memory.start_run("tabular-model", _scored(0.5))
    assert memory.earlier_runs("tabular-model", later)[0].record == _record()


def _spec(title: str, score: float, model: str, **scored: Any) -> Experiment:
    experiment = _experiment(title, score, **scored)
    experiment.candidate.changes.clear()
    experiment.candidate.changes["model"] = model
    return experiment


def test_the_baseline_from_memory_is_the_latest_runs_best_estimator_for_this_runs_task(
    memory: Memory,
) -> None:
    from iterate.cli import _prior_best

    rmse = {"metric": "rmse", "direction": "minimize"}
    _earlier(memory, [_spec("older f1 winner", 0.90, "sklearn.ensemble.RandomForestClassifier")])
    _earlier(
        memory,
        [
            _spec("rmse 4", 4.0, "sklearn.linear_model.Ridge", **rmse),
            _spec("rmse 3", 3.0, "sklearn.ensemble.RandomForestRegressor", **rmse),
        ],
        record=_record(task="regression", **rmse),
    )
    _earlier(memory, [_experiment("newest code winner", 0.95)], record=_record())

    for task, picked in (("regression", "rmse 3"), ("classification", "older f1 winner")):
        prior = _prior_best(memory, "tabular-model", task)
        assert prior is not None
        assert prior.candidate.description == picked


def test_an_index_with_more_runs_than_it_shows_says_how_many_are_left_out(
    memory: Memory,
) -> None:
    for _ in range(12):
        _earlier(memory, [])
    now = memory.start_run("tabular-model", _scored(0.5))
    index = earlier_runs_index(memory.earlier_runs("tabular-model", now), None, "tabular-model")
    assert index.splitlines()[-1] == "- and 2 older runs, not listed"
    assert len(index.splitlines()) == 11


def test_a_word_that_cannot_be_a_run_id_is_not_an_ask_to_read() -> None:
    index = "- run abcd1234, 2026-09-14: churn.csv"
    for asked, read in (("none", ()), ("abcd1234, EF567890", ("abcd1234", "ef567890"))):
        llm = _LLM(_plan(BASELINE, "baseline", read_runs=asked))
        decision = Supervisor(llm, metric="f1").decide(
            data_summary="d", baseline=_scored(0.5), history=[], earlier_runs=index
        )
        assert decision.read_runs == read


def test_a_run_id_copied_with_the_index_words_around_it_is_still_an_ask() -> None:
    index = "- run abcd1234, 2026-09-14: churn.csv"
    for asked in (["run abcd1234"], ["abcd1234,"], ["'abcd1234'"], "['abcd1234'] (2026-09-14)"):
        llm = _LLM(_plan("", "read", read_runs=asked))
        decision = Supervisor(llm, metric="f1").decide(
            data_summary="d", baseline=_scored(0.5), history=[], earlier_runs=index
        )
        assert decision.read_runs == ("abcd1234",)
