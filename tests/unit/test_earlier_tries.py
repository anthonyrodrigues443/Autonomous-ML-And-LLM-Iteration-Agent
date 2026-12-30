"""The lines on a run's earlier tries: what each one says, and the way from the Supervisor to the
next Coder. A line may leave something out, and never says what no cell or mark shows."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import earlier_tries as module
from iterate.core.coder import CodingAgent, _build_messages
from iterate.core.earlier_tries import ON, earlier_tries, how_it_ended, never_ran
from iterate.core.memory import SqliteMemory
from iterate.core.supervisor import Supervisor, best_of_run
from iterate.prompts import PROMPTS
from iterate.schemas.experiment import (
    Candidate,
    Experiment,
    ExperimentDigest,
    ExperimentResult,
    Metrics,
)
from tests.unit.test_agent_loop import _loop
from tests.unit.test_coder import _dataset, _run, _wrote_zeros
from tests.unit.test_coder import _FakeLLM as _Model
from tests.unit.test_supervisor import _FakeLLM, _plan

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.core.coder import CodingResult

pytestmark = pytest.mark.unit

_ASKED = (
    "under the change it was asked for: the best holdout score before it -> that of all it handed "
    "in, which can hold more changes or leave that one out. Then "
)
_TELL = {
    "tabular": f"{_ASKED}what it measured on its own validation rows",
    "prompt": (
        f"{_ASKED}what its prompt added, with its score on the training rows it was asked on"
    ),
    "vision": (
        "with the best holdout score before it -> its own, then what it trained, with the scores "
        "on its own validation photos"
    ),
}


def _heading(family: str = "tabular") -> str:
    return (
        f"EARLIER TRIES of this run, each {_TELL[family]}. A record, not a ban: do not repeat one "
        "as it stands, but an idea that lost can win beside another change."
    )


_HEADING = _heading()
_BAR = "finds clearly fewer with y = yes than the base"


@pytest.fixture
def every_family(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "ON", frozenset({"tabular", "prompt", "prompt_scoring", "vision"}))


def _scored(score: float, metric: str = "f1", **artifacts: str) -> ExperimentResult:
    down = metric in ("mae", "rmse")
    return ExperimentResult(
        experiment_id="r",
        metrics=Metrics(
            values={metric: score}, primary=metric, direction="minimize" if down else "maximize"
        ),
        artifacts=artifacts,
    )


def _cell(code: str, printed: str = "", error: str | None = None, **more: Any) -> dict[str, Any]:
    return {"code": code, "stdout": printed, "error": error, "source": "agent", **more}


_FIRST = _cell("m = HGB().fit(Xa, ya)\nprint('val', f1_score(yb, m.predict(Xb)))", "val 0.5568")


def _try(
    number: int,
    result: float | ExperimentResult,
    title: str = "a try",
    *,
    cells: list[dict[str, Any]] | None = None,
    hurt: tuple[str, ...] = (),
    helped: tuple[str, ...] = (),
    brief: str = "so far: x. next: do it.",
    metric: str = "f1",
    **marks: Any,
) -> Experiment:
    return Experiment(
        candidate=Candidate(
            description=title, changes={"code": "x", "cells": cells or [], **marks}, rationale="r"
        ),
        target="tabular-model",
        hypothesis=brief,
        status="completed",
        iteration=number,
        result=_scored(result, metric) if isinstance(result, float) else result,
        digest=ExperimentDigest(what_hurt=list(hurt), what_helped=list(helped)),
    )


def _lines(
    *run: Experiment, start: float = 0.55, metric: str = "f1", family: str = "tabular"
) -> list[str]:
    base = _scored(start, metric)
    return earlier_tries(run, best_of_run(run, base), base, family).splitlines()


# ─── From the Supervisor to the next Coder ────────────────────────────────────


def _decided(run: list[Experiment], family: str = "tabular") -> Any:
    fake = _FakeLLM([_plan(False, "next", "next: feature-selection: drop the noisy one-hots.")] * 2)
    base = _scored(0.55)
    return Supervisor(fake, metric="f1", family=family).decide(
        data_summary="d", baseline=base, history=run, carried_best=best_of_run(run, base)
    )


_RUN = [
    _try(1, 0.60, "Baseline", hurt=("RobustScaler: 0.60 -> 0.58",)),
    _try(2, 0.58, "Class weights", hurt=("SVC on scaled columns: no change",)),
]
_DEAD = (
    " Known dead ends this run (do NOT retry): SVC on scaled columns: no change; RobustScaler: "
    "0.60 -> 0.58."
)


def test_the_lines_take_the_place_of_the_dead_ends_in_the_brief() -> None:
    decision = _decided(_RUN)

    assert decision.brief.endswith("next: feature-selection: drop the noisy one-hots.")
    assert decision.earlier_tries == (
        "- try 1 (Baseline): 0.5500 -> 0.6000, the best so far.\n"
        "- try 2 (Class weights): 0.6000 -> 0.5800, not better."
    )


@pytest.mark.parametrize("family", ["tabular", "prompt"])
def test_a_family_that_is_not_on_reads_its_dead_ends_and_no_lines(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "ON", frozenset())

    decision = _decided(_RUN, family)

    assert decision.brief.endswith(f"next: feature-selection: drop the noisy one-hots.{_DEAD}")
    assert decision.earlier_tries == ""


def test_every_kind_of_run_has_the_lines() -> None:
    assert frozenset({"tabular", "prompt", "prompt_scoring", "vision"}) == module.ON


def test_before_the_first_try_there_is_no_line() -> None:
    assert _decided([]).earlier_tries == ""
    assert earlier_tries([], None, _scored(0.55), "tabular") == ""


_OPENING: dict[str, Any] = {
    "data_summary": "D",
    "metric": "f1",
    "direction": "maximize",
    "brief": "B",
    "preamble_output": "P",
    "starting_code": "best = {1: 2}",
    "starting_score": 0.61,
    "starting_recipe": {"backbone": "resnet18", "image_size": 64, "epochs": 3},
}


@pytest.mark.parametrize(
    ("family", "best"),
    [
        ("tabular", "BEST APPROACH SO FAR (scored f1=0.6100 on the sealed holdout)"),
        ("prompt", "BEST APPROACH SO FAR (scored f1=0.6100)"),
        ("vision", "BEST RECIPE SO FAR (holdout f1 0.6100)"),
    ],
)
def test_the_lines_stand_in_front_of_the_best_so_far(family: str, best: str) -> None:
    lines = "- try 1 ({a title}): 0.5500 -> 0.6100, the best so far."
    plain = _build_messages(family=family, **_OPENING)
    told = _build_messages(family=family, earlier_tries=lines, **_OPENING)

    assert told[0] == plain[0]
    before, found, after = str(plain[1].content).partition(f"\n{best}")
    assert found
    assert told[1].content == f"{before}\n{_heading(family)}\n{lines}\n{found}{after}"


def test_with_no_best_yet_the_lines_stand_behind_the_brief() -> None:
    opening = {**_OPENING, "starting_code": None}
    plain = str(_build_messages(**opening)[1].content)
    told = _build_messages(earlier_tries="- try 1 (a): no score, x.", **opening)[1].content

    head = "Strategy brief for this experiment: B\n"
    assert told == plain.replace(head, f"{head}\n{_HEADING}\n- try 1 (a): no score, x.\n", 1)


def test_a_session_opens_with_the_lines_it_is_handed(tmp_path: Path) -> None:
    opened = []
    for given in ({}, {"earlier_tries": "- try 1 (a): 0.5 -> 0.6, the best so far."}):
        model = _Model([_run("x = 1")])
        kernel = _wrote_zeros()
        agent = CodingAgent(model, kernel, metric="f1", max_cells=1)  # type: ignore[arg-type]
        agent.run(dataset=_dataset(tmp_path), brief="b", experiment_id="e", **given)
        opened.append(str(model.calls[0][1].content))

    assert _HEADING not in opened[0]
    assert f"\n{_HEADING}\n- try 1 (a): 0.5 -> 0.6, the best so far.\n" in opened[1]


class _Session:
    """A coder that keeps what it was handed."""

    given: list[dict[str, Any]]

    def __init__(self, given: list[dict[str, Any]], score: float) -> None:
        self.given, self._score = given, score

    def run(self, **given: Any) -> CodingResult:
        from iterate.core.coder import Cell, CodingResult

        self.given.append(given)
        cells = [Cell("m = HGB()", "val 0.5", "", None, "agent")]
        return CodingResult(result=_scored(self._score), cells=cells)


def test_the_next_session_is_handed_the_lines_from_the_memory_file(tmp_path: Path) -> None:
    from iterate.core.terminator import MaxIterations

    plans = [_plan(False, title, f"next: {title}.") for title in ("plain", "ratio", "stack")]
    given: list[dict[str, Any]] = []
    _loop(
        Supervisor(_FakeLLM(plans), metric="f1"),  # type: ignore[arg-type]
        [_Session(given, score) for score in (0.60, 0.58, 0.61)],  # type: ignore[arg-type]
        MaxIterations(3),
        memory=SqliteMemory(tmp_path / "memory.db"),  # type: ignore[arg-type]
    )

    assert "earlier_tries" not in given[0]
    assert given[1]["earlier_tries"] == "- try 1 (plain): 0.5000 -> 0.6000, the best so far."
    assert given[2]["earlier_tries"] == (
        "- try 1 (plain): 0.5000 -> 0.6000, the best so far.\n"
        "- try 2 (ratio): 0.6000 -> 0.5800, not better."
    )
    assert "dead ends" not in given[2]["brief"]


# ─── How a try ended ──────────────────────────────────────────────────────────


def test_the_best_try_comes_first_and_then_the_newest() -> None:
    run = [_try(n, score) for n, score in enumerate((0.60, 0.65, 0.58, 0.64), 1)]

    assert _lines(*run) == [
        "- try 2 (a try): 0.6000 -> 0.6500, the best so far.",
        "- try 4 (a try): 0.6500 -> 0.6400, not better.",
        "- try 3 (a try): 0.6500 -> 0.5800, not better.",
        "- try 1 (a try): 0.5500 -> 0.6000, beaten since.",
    ]


def test_where_lower_is_better_the_scores_are_weighed_that_way() -> None:
    run = [_try(n, score, metric="mae") for n, score in enumerate((178.0814, 173.7196, 181.5), 1)]

    assert _lines(*run, start=220.6245, metric="mae") == [
        "- try 2 (a try): 178.0814 -> 173.7196, the best so far.",
        "- try 3 (a try): 173.7196 -> 181.5000, not better.",
        "- try 1 (a try): 220.6245 -> 178.0814, beaten since.",
    ]


def test_a_try_the_critic_threw_out_says_why_and_is_no_score_to_beat() -> None:
    leaked = _try(1, 0.90, critic_rejected="leak: the encoder saw X_holdout.")

    assert _lines(leaked, _try(2, 0.60)) == [
        "- try 2 (a try): 0.5500 -> 0.6000, the best so far.",
        "- try 1 (a try): 0.5500 -> 0.9000, thrown out, leak: the encoder saw X_holdout.",
    ]


def test_a_reason_is_given_once_and_then_by_its_try() -> None:
    other = f"{_BAR} and finds under 50 of 100"
    run = [_try(n, 0.62, failed_eval=broke) for n, broke in enumerate((_BAR, other, _BAR), 1)]

    assert _lines(*run) == [
        f"- try 3 (a try): 0.5500 -> 0.6200, thrown out, it {_BAR}.",
        f"- try 2 (a try): 0.5500 -> 0.6200, thrown out, it {other}.",
        "- try 1 (a try): 0.5500 -> 0.6200, thrown out for the same reason as try 3.",
    ]


@pytest.mark.parametrize(
    ("marks", "ended"),
    [
        ({"over_budget": 1368.4}, "over the serving budget at $1,368 a month"),
        ({"duplicate_submission": True}, "it handed in an earlier try's answers again"),
        (
            {"cells": [{"source": "fallback", "code": "x"}]},
            "the harness's own fallback, the try handed nothing in",
        ),
        ({"critic_flagged": "suspicious gain: over every validation score"}, "not better"),
    ],
)
def test_each_mark_of_the_loop_has_its_words(marks: dict[str, Any], ended: str) -> None:
    lost = _try(2, 0.60)
    lost.candidate.changes.update(marks)

    assert _lines(_try(1, 0.61), lost)[1] == f"- try 2 (a try): 0.6100 -> 0.6000, {ended}."


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (
            "code-gen contract: no predictions file produced (1 cell(s) timed out; last killed: "
            "'search.fit(Xa, ya)')",
            "no predictions file produced (1 cell(s) timed out; last killed: 'search.fit(Xa, ya)')",
        ),
        (
            "not scored: the provider did not answer 4 of 240 records, each asked twice",
            "the provider did not answer 4 of 240 records, each asked twice",
        ),
        ("code failed:\nTraceback (most recent call last)\nValueError: no y", "ValueError: no y"),
    ],
)
def test_a_try_with_no_score_says_why(error: str, said: str) -> None:
    failed = _try(1, ExperimentResult(experiment_id="r", error=error), "Stacking")

    assert _lines(failed) == [f"- try 1 (Stacking): no score, {said}."]


def test_a_try_with_no_result_at_all_gives_no_reason() -> None:
    cut = _try(1, 0.60, "Stacking", cells=_printed(0.5568, 0.5521), hurt=("SVC: 0.5568 -> 0.5521",))
    cut.result = None

    assert _lines(cut) == ["- try 1 (Stacking): no score. SVC: 0.5568 -> 0.5521."]


def test_a_try_that_won_by_a_number_you_typed_says_so() -> None:
    """It scores under the base, and finds what the base does not."""
    reached = "finds at least 70 in 100 with y = yes, which the base does not"

    assert _lines(_try(1, 0.50, reached_eval=reached), _try(2, 0.49)) == [
        f"- try 1 (a try): 0.5500 -> 0.5000, the best so far, because it {reached}.",
        "- try 2 (a try): 0.5000 -> 0.4900, not better.",
    ]
    # The next one leads by its score, and every try behind it carries the mark as well.
    later = _try(2, 0.60, reached_eval=reached)
    assert _lines(_try(1, 0.50, reached_eval=reached), later) == [
        "- try 2 (a try): 0.5000 -> 0.6000, the best so far.",
        f"- try 1 (a try): 0.5500 -> 0.5000, beaten since, it led because it {reached}.",
    ]


@pytest.mark.parametrize("mark", ["critic_rejected", "failed_eval", "reached_eval"])
def test_no_reason_takes_all_the_room(mark: str) -> None:
    (line,) = _lines(_try(1, 0.50, **{mark: "finds more with y = yes " * 40}))

    assert len(line) < 250
    assert line.endswith("finds more ...")


def test_who_does_not_ask_whether_a_try_led_is_told_no_more_than_that_it_is_not_the_best() -> None:
    old, best = _try(1, 0.60), _try(2, 0.61)

    assert how_it_ended(old, best) == "not the best"
    assert how_it_ended(best, best) == "the best so far"
    assert how_it_ended(old, best, led=True) == "beaten since"


@pytest.mark.parametrize(
    ("title", "told"),
    [
        ("untried lever: ensembling", "ensembling"),
        ("untried move: few-shot", "few-shot"),
        ("evidence: own-model", "own-model"),
        (
            "next: imbalance-or-threshold: class balance 27% minority, me",
            "imbalance-or-threshold: class balance ...",
        ),
        ("two\nlines", "two lines"),
    ],
)
def test_a_title_is_one_short_piece_without_the_harness_label(title: str, told: str) -> None:
    assert _lines(_try(1, 0.60, title)) == [f"- try 1 ({told}): 0.5500 -> 0.6000, the best so far."]


# ─── Whether the change a try was asked for ran ───────────────────────────────

_SWEEP = _cell("for d in (3, 5): print('val', s(HGB(max_leaf_nodes=d).fit(Xa, ya)))", "val 0.60")
_WEIGHTS = "so far: x. next: imbalance-or-threshold: train with class_weight='balanced'."


@pytest.mark.parametrize(
    ("brief", "cells", "hurt", "said"),
    [
        (_WEIGHTS, [_FIRST], (), True),
        # What the brief says before and behind the move, a comment and an import are no sign.
        (
            f"so far: best via HGB(max_leaf_nodes=4). {_WEIGHTS} Known dead ends this run (do NOT "
            "retry): max_iter: hurt.",
            [_cell("m = HGB(max_iter=50, max_leaf_nodes=4).fit(Xa, ya)", "val 0.54")],
            (),
            True,
        ),
        (
            "next: numeric-transform: apply PowerTransformer.",
            [_cell("from sklearn.preprocessing import PowerTransformer\n# PowerTransformer")],
            (),
            True,
        ),
        (
            "next: numeric-transform: apply PowerTransformer.",
            [_cell("PowerTransformer(random_state=1)", error="TypeError: no")],
            (),
            True,
        ),
        # A sweep by hand holds none of the names the loop looks for.
        ("next: hyperparameter-search: sweep max_leaf_nodes by hand.", [_SWEEP], (), False),
        (
            "next: feature-selection: drop 'native_country'.",
            [_cell("X.drop('native_country')")],
            (),
            False,
        ),
        # A name that the brief only keeps, and the score's own, stand in every try.
        (
            "next: imbalance-or-threshold: keep the best pipeline (OneHotEncoder + SimpleImputer) "
            "and set class_weight='balanced', judged by f1_score.",
            [_cell("p = make_pipeline(OneHotEncoder(), SimpleImputer(), m)\nf1_score(yb, p)")],
            (),
            True,
        ),
        # The order stands behind what brings nothing.
        (
            "next: model-swap: deeper trees bring no gain, so swap in TabPFNClassifier.",
            [_cell("m = TabPFNClassifier().fit(Xa, ya)")],
            (),
            False,
        ),
        # Another way to the same change, by the digest's own words.
        (
            _WEIGHTS,
            [_FIRST, _cell("m.fit(Xa, ya, sample_weight=w)", "val 0.54")],
            ("balanced sample weights: 0.5568 -> 0.54",),
            False,
        ),
    ],
)
def test_a_change_never_ran_only_where_nothing_speaks_against_it(
    brief: str, cells: list[dict[str, Any]], hurt: tuple[str, ...], said: bool
) -> None:
    marked = _try(1, 0.54, brief=brief, cells=cells, hurt=hurt, lever_unmeasured=True)

    assert never_ran(marked) is said
    assert (", not better, the change asked for was not seen." in _lines(marked)[0]) is said
    del marked.candidate.changes["lever_unmeasured"]
    assert not never_ran(marked)


# ─── What a table try measured ────────────────────────────────────────────────

_TUNED = _cell("p = m.predict_proba(Xb)[:, 1]\nprint(max(f1(p > t) for t in T))", "0.6387")
_LATER = _cell("m2 = HGB().fit(Xs, ya); print('val', f1_score(yb, m2.predict(Xs_b)))", "val 0.5654")


_SAME = "Log of z: 0.5568 -> 0.5568"


def _printed(*scores: float) -> list[dict[str, Any]]:
    return [_cell("print('val', f1_score(yb, m.predict(Xb)))", f"val {score}") for score in scores]


@pytest.mark.parametrize(
    ("note", "cells", "told"),
    [
        ("SVC: 0.5568 -> 0.5521 (worse)", _printed(0.55681, 0.55213), "SVC: 0.5568 -> 0.5521"),
        ("SVC: val f1 0.5568 → 0.5521.", _printed(0.5568, 0.5521), "SVC: 0.5568 → 0.5521"),
        # A number is read rounded or cut, and a long one is cut to four places.
        ("SVC: 0.5568 -> 0.5522", _printed(0.55688, 0.55219), "SVC: 0.5568 -> 0.5522"),
        ("SVC: 0.55681818 -> 0.55213", _printed(0.55681818, 0.55213), "SVC: 0.5568 -> 0.5521"),
        # No change is the same score twice, and two cells have to have printed it.
        ("Log of z: no change (0.5568).", _printed(0.5568, 0.5568), _SAME),
        ("Log of z: no change (0.5568 -> 0.5568)", _printed(0.5568, 0.5568), _SAME),
        ("Log of z: no change (0.5568).", _printed(0.5568), None),
        ("Log of z: no change, trees do not mind", _printed(0.5568), None),
        ("Log of z: no real gain (0.5568).", _printed(0.5568, 0.5568), _SAME),
        ("Log of z: unchanged (0.5568).", _printed(0.5568, 0.5568), _SAME),
        ("Log of z: f1 remained 0.5568", _printed(0.5568, 0.5568), _SAME),
        # A score no cell printed, by one in the last place too, and a last one that came before
        # the first.
        ("SVC: 0.5568 -> 0.5521", _printed(0.5569, 0.5521), None),
        ("SVC: 0.5568 -> 0.5521", _printed(0.5568, 0.5530), None),
        ("SVC: 0.5521 -> 0.5568", _printed(0.5568, 0.5521), None),
        # One score alone, where the session did not begin with it.
        ("SVC: 0.5521 (worse)", _printed(0.5568, 0.5521), "SVC: 0.5521, no gain"),
        ("Plain HGB: 0.5568 (baseline)", _printed(0.5568, 0.5521), None),
        # Two scores that are not one step from the other.
        ("SVC: 0.5521 vs 0.5568 before", _printed(0.5568, 0.5521), "SVC: 0.5521 vs 0.5568"),
        ("Vote: 0.5521 (RF) & 0.5568 (HGB) -> 0.5600", _printed(0.55, 0.5521, 0.5568, 0.56), None),
        ("Weights: f1 0.5521 against 0.5600 tuned", _printed(0.5568, 0.5521, 0.56), None),
        ("SVC: f1 0.5521 at 0.5 to 0.5568 at 0.3", _printed(0.5521, 0.5568), None),
        # A sentence, up to its scores. Not where a number in it is something else.
        (
            "Adding the ratio reduced F1 to 0.5521; the bands gave 0.5530.",
            _printed(0.5568, 0.5521),
            "Adding the ratio reduced F1 to 0.5521, no gain",
        ),
        (
            "The search raised F1 from 0.5521 to 0.5568.",
            _printed(0.5521, 0.5568),
            "The search raised F1 from 0.5521 to 0.5568",
        ),
        ("Tuned on few rows, so the 0.5521 may be luck", _printed(0.5568, 0.5521), None),
        ("Cut at 0.5521 instead", _printed(0.5568, 0.5521), None),
        ("A 0.5521 cutoff was picked", _printed(0.5568, 0.5521), None),
        ("A threshold of 0.5521 was picked", _printed(0.5568, 0.5521), None),
        ("max_iter=450 (0.5521) and 500 (0.5530) lost", _printed(0.5568, 0.5521), None),
        # What stands before the score is another matter, so none of it is left out.
        (
            "Stacking: timed out, best stayed 0.5521",
            _printed(0.5568, 0.5521),
            "Stacking: timed out, best stayed 0.5521, no gain",
        ),
        (
            "Bigger: 300 trees 0.5568 -> 0.5521",
            _printed(0.5568, 0.5521),
            "Bigger: 300 trees 0.5568 -> 0.5521",
        ),
        (
            "cst={'z': -1} on the ratio: 0.5568 -> 0.5521",
            _printed(0.5568, 0.5521),
            "cst={'z': -1} on the ratio: 0.5568 -> 0.5521",
        ),
        # A setting is no score.
        (
            "Cutoff from 0.5 to 0.3: 0.5568 -> 0.5521",
            _printed(0.5568, 0.5521),
            "Cutoff from 0.5 to 0.3: 0.5568 -> 0.5521",
        ),
        ("lr=0.5521 with more trees", _printed(0.5568, 0.5521), None),
        # Another score than the run's own.
        ("Weights: recall 0.5568 -> 0.5521", _printed(0.5568, 0.5521), None),
        ("Weights: 0.5568 -> 0.5521 recall", _printed(0.5568, 0.5521), None),
        ("Weights raised accuracy from 0.5521 to 0.5568", _printed(0.5521, 0.5568), None),
        ("Weights: RMSE 0.5568 -> 0.5521", _printed(0.5568, 0.5521), None),
        # A score at a tuned threshold beside one that is not.
        ("KBest: 0.6387 -> 0.5654", [_FIRST, _TUNED, _LATER], None),
        ("KBest: 0.5568 -> 0.5654", [_FIRST, _TUNED, _LATER], "KBest: 0.5568 -> 0.5654"),
        ("Tuned threshold: 0.5568 -> 0.6387", [_FIRST, _TUNED], None),
        ("Cutoff search: 0.5568 -> 0.6387", [_FIRST, _TUNED], "Cutoff search: 0.5568 -> 0.6387"),
        # A long name is cut, and the scores stay.
        (
            "x" * 95 + ": 0.5568 -> 0.5521",
            _printed(0.5568, 0.5521),
            "x" * 88 + " ...: 0.5568 -> 0.5521",
        ),
        (
            "Ordinal-encoding categoricals with HistGradientBoosting native categorical_features, "
            "with Product excluded and log target: val f1 0.5568 -> 0.5821 (best)",
            _printed(0.5568, 0.5821),
            "Ordinal-encoding categoricals with HistGradientBoosting native categorical_features "
            "...: 0.5568 -> 0.5821",
        ),
        # What the harness's own cell printed is nothing the try measured.
        (
            "SVC: 0.5568 -> 0.5521",
            [{**_cell("load()", "share of y 0.5568"), "source": "preamble"}, *_printed(0.5521)],
            None,
        ),
    ],
)
def test_an_idea_is_told_only_as_far_as_its_cells_bear_it_out(
    note: str, cells: list[dict[str, Any]], told: str | None
) -> None:
    line = "- try 1 (a try): 0.5500 -> 0.5400, not better."

    assert _lines(_try(1, 0.54, cells=cells, hurt=(note,))) == [f"{line} {told}." if told else line]


def test_a_note_may_call_the_metric_by_its_first_letters() -> None:
    metric = "root_mean_squared_error"
    cells = _printed(350.35, 354.43)
    lost = _try(1, 420.0, cells=cells, hurt=("log y: RMSE 350.35 -> 354.43",), metric=metric)

    assert _lines(lost, start=411.0, metric=metric)[0].endswith(". log y: 350.35 -> 354.43.")


def test_what_helped_is_told_of_a_try_that_lost_and_of_no_other() -> None:
    cells = _printed(0.5568, 0.5521, 0.5601, 0.5610, 0.5620)
    notes: dict[str, Any] = {
        "cells": cells,
        "hurt": ("SVC: 0.5568 -> 0.5521",),
        "helped": ("ratio: 0.5568 -> 0.5601", "bands: 0.5601 -> 0.5610", "vote: 0.5610 -> 0.5620"),
    }
    marked: tuple[dict[str, Any], ...] = ({}, {}, {"failed_eval": _BAR}, {"critic_rejected": "x"})
    lost, best, barred, leaked = (
        _lines(_try(1, score, **notes, **marks))[0].partition("SVC: 0.5568 -> 0.5521")[2]
        for score, marks in zip((0.54, 0.60, 0.60, 0.60), marked, strict=True)
    )

    assert lost == barred == "; ratio: 0.5568 -> 0.5601; bands: 0.5601 -> 0.5610."
    assert best == leaked == "."


def test_a_step_that_the_best_measured_too_is_no_idea_of_a_try_that_lost() -> None:
    """A session builds the best again before it changes something."""
    best = _try(1, 0.60, cells=_printed(0.5568, 0.5601), helped=("ratio: 0.5568 -> 0.5601",))
    cells = _printed(0.5568, 0.5601, 0.5610)
    notes = ("ratio: 0.5568 -> 0.5601", "bands: 0.5601 -> 0.5610")
    lost = _try(2, 0.54, cells=cells, helped=notes)

    assert _lines(best, lost)[1].endswith("not better. bands: 0.5601 -> 0.5610.")


def test_what_the_ordered_change_did_comes_first() -> None:
    cells = _printed(0.5568, 0.5521, 0.5601)
    order = "so far: x. next: interactions-or-ratios: add a tenure x internet interaction."
    helped = (f"tenure x internet interaction features ({'a long list, ' * 9}more): 0.5568 -> 0.5601",)
    lost = _try(1, 0.54, cells=cells, brief=order, helped=helped, hurt=("SVC: 0.5568 -> 0.5521",))

    assert _lines(lost)[0].endswith(
        "not better. tenure x internet interaction features: 0.5568 -> 0.5601; "
        "SVC: 0.5568 -> 0.5521."
    )


def test_a_fallback_that_is_the_best_says_both() -> None:
    first = _try(1, 0.60, cells=[_cell("x", source="fallback")])

    assert _lines(first) == [
        "- try 1 (a try): 0.5500 -> 0.6000, the best so far, the harness's own fallback, the try "
        "handed nothing in."
    ]


def test_an_idea_that_was_measured_twice_is_told_once() -> None:
    cells = _printed(0.8765, 0.8458, 0.8765)
    first = ("RandomForest with class_weight: 0.8765 -> 0.8458", "RobustScaler: 0.8765 -> 0.8765")
    again = (
        "class_weight in RandomForest: 0.8765 -> 0.8458",
        "HGB: 0.8765 vs 0.8458",
        "log of z: 0.8765 -> 0.8765",
    )
    run = [_try(1, 0.54, cells=cells, hurt=first), _try(2, 0.53, cells=cells, hurt=again)]

    assert [line.partition("not better. ")[2] for line in _lines(*run)] == [
        "class_weight in RandomForest: 0.8765 -> 0.8458; log of z: 0.8765 -> 0.8765.",
        "RobustScaler: 0.8765 -> 0.8765.",
    ]


# ─── Calls that crashed ───────────────────────────────────────────────────────


def _crash(line: str, error: str) -> dict[str, Any]:
    said = (
        f"{'-' * 75}\nTypeError   Traceback (most recent call last)\nCell In[9], line 2\n"
        f"      1 x = 1\n----> 2 {line}\n      3 y = 2\n\n{error}"
    )
    return _cell(f"x = 1\n{line}\ny = 2", error=said)


_NO_Y = "TargetEncoder.fit_transform() missing 1 required positional argument: 'y'"
_NO_SEED = "PowerTransformer.__init__() got an unexpected keyword argument 'random_state'"
_ENCODES = _crash("Z = te.fit_transform(X)", f"TypeError: {_NO_Y}")
_POWERS = _crash("pt = PowerTransformer(random_state=1)", f"TypeError: {_NO_SEED}")
_ONLY_CRASHED = f"only crashed, never measured: {_NO_SEED}"


@pytest.mark.parametrize(
    ("cells", "told"),
    [
        (
            [_POWERS, _cell("pt = PowerTransformer(method='yeo-johnson')")],
            f"crashed: {_NO_SEED}, then ran as PowerTransformer(method='yeo-johnson')",
        ),
        (
            [_ENCODES, _cell("Z = pd.DataFrame(te.fit_transform(X, y), columns=(1, 2))")],
            f"crashed: {_NO_Y}, then ran as te.fit_transform(X, y)",
        ),
        ([_POWERS], _ONLY_CRASHED),
        ([_POWERS, _cell("# PowerTransformer(method='box-cox')")], _ONLY_CRASHED),
        # Killed at the time limit, and Python gone: neither ran, though they hold no error.
        ([_POWERS, _cell("PowerTransformer()", timed_out=True)], _ONLY_CRASHED),
        ([_POWERS, _cell("PowerTransformer()", timed_out=True, ended=True)], _ONLY_CRASHED),
        # The class ran before, or under another name: nothing is known to be missing.
        ([_cell("pt = PowerTransformer().fit(X)", "val 0.55"), _POWERS], None),
        ([_cell("from sklearn import PowerTransformer as PT\nPT().fit(X)"), _POWERS], None),
        # An error that names no class: what it stopped may have been fitted.
        ([_crash("print(SVC().fit(X, y), scroe)", "NameError: name 'scroe' is not defined")], None),
    ],
)
def test_a_crash_is_told_with_its_fix_or_as_never_measured(
    cells: list[dict[str, Any]], told: str | None
) -> None:
    line = "- try 1 (a try): 0.5500 -> 0.5400, not better."

    assert _lines(_try(1, 0.54, cells=cells)) == [f"{line} {told}." if told else line]


def test_a_class_that_ran_in_a_cell_that_crashed_later_is_not_told_as_never_measured() -> None:
    """The lines that wrote the answers count, and so do those that printed a score."""
    error = (
        "TypeError: PowerTransformer.__init__() got an unexpected keyword argument 'random_state'\n"
        "----> 4 PowerTransformer(random_state=1)"
    )
    code = "t = PowerTransformer().fit(Xa)\nprint('val', 0.7058)\nx = 1\nPowerTransformer(random_state=1)"
    wrote = _cell(code, "", error, counts=3)
    scored = _cell(code, "val 0.7058", error)
    silent = _cell(code, "", error)

    assert "never measured" not in _lines(_try(1, 0.60, cells=[wrote]))[0]
    assert "never measured" not in _lines(_try(1, 0.60, cells=[scored]))[0]
    assert "never measured" in _lines(_try(1, 0.60, cells=[silent]))[0]


def test_two_reasons_that_begin_alike_are_not_told_as_one() -> None:
    long = f"finds clearly fewer with y = yes where {'plan is year and ' * 12}z over 1"
    run = [_try(1, 0.60, failed_eval=long), _try(2, 0.61, failed_eval=f"{long} and w over 2")]

    assert not any("for the same reason" in line for line in _lines(*run))


def test_a_class_that_another_try_ran_is_not_told_as_never_measured() -> None:
    ran = _try(2, 0.53, cells=[_cell("pt = PowerTransformer().fit(X)")])

    assert "crashed" not in "".join(_lines(_try(1, 0.54, cells=[_POWERS]), ran))


def test_the_same_crash_in_two_tries_is_told_once() -> None:
    run = [_try(n, 0.54, cells=[_POWERS]) for n in (1, 2)]

    assert _lines(*run) == [
        f"- try 2 (a try): 0.5500 -> 0.5400, not better. {_ONLY_CRASHED}.",
        "- try 1 (a try): 0.5500 -> 0.5400, not better.",
    ]


def test_the_best_does_not_tell_a_fix_that_its_code_shows() -> None:
    fixed = _cell("pt = PowerTransformer()")

    assert _lines(_try(1, 0.60, cells=[_POWERS, fixed, _ENCODES])) == [
        "- try 1 (a try): 0.5500 -> 0.6000, the best so far. only crashed, never measured: "
        f"{_NO_Y}."
    ]


# ─── The room ─────────────────────────────────────────────────────────────────


def test_ten_tries_keep_their_results_and_the_ideas_take_what_room_is_left() -> None:
    cells = _printed(0.5568, *(0.54 + n / 1000 for n in range(13)))
    ideas = [(f"long idea number {n}: 0.5568 -> {0.54 + n / 1000:.3f}",) for n in range(13)]
    run = [
        _try(n, 0.60 + n / 1000, f"idea {n}", cells=cells, hurt=ideas[n]) for n in range(1, 13)
    ]
    text = "\n".join(_lines(*run))
    lines = text.splitlines()

    assert len(text) <= 800
    assert [line.split(" (")[0] for line in lines[:-1]] == [f"- try {n}" for n in range(12, 2, -1)]
    assert lines[-1] == "- and 2 older, not the best."
    told = [("long idea" in line) for line in lines[:-1]]
    assert told == sorted(told, reverse=True)
    assert 0 < sum(told) < 10
    assert all(line.endswith(", beaten since.") for line in lines[sum(told) : -1])


def test_each_try_tells_one_idea_before_any_tells_its_second() -> None:
    """There is room for seven of the nine."""
    ends = [[f"0.55{n}{k}" for k in (1, 2, 3)] for n in (1, 2, 3)]
    cells = _printed(0.5568, *(float(end) for try_ends in ends for end in try_ends))
    run = [
        _try(n, 0.54, cells=cells, hurt=tuple(f"{'x' * 65}: 0.5568 -> {end}" for end in try_ends))
        for n, try_ends in enumerate(ends, 1)
    ]

    assert [line.count("0.5568") for line in _lines(*run)] == [3, 2, 2]


def test_long_reasons_push_out_whole_tries_the_oldest_first() -> None:
    reasons = [f"{_BAR} number {n}, {'where the plan is monthly ' * 5}" for n in range(9)]
    run = [_try(n, 0.62, failed_eval=broke) for n, broke in enumerate(reasons, 1)]
    text = "\n".join(_lines(*run))

    assert len(text) <= 800
    assert [line.partition(" (")[0] for line in text.splitlines()] == [
        *("- try 9", "- try 8", "- try 7"),
        "- and 6 older, not the best.",
    ]
    assert all(line.endswith("where the plan is ...") for line in text.splitlines()[:-1])


# ─── Prompt runs ──────────────────────────────────────────────────────────────

_ASK = {"system": "Is it ironic?", "user_template": "{input}"}


def _prompt_try(
    number: int, score: float, system: str, *ranked: tuple[float | None, int], **more: Any
) -> Experiment:
    handed = {"system": system, "user_template": more.pop("template", "{input}")}
    rows = [{"kind": "rank", "name": "v1", "score": val, "n": n, **handed} for val, n in ranked]
    rows += [{"kind": "rank", "name": "BASE", "score": 0.7, "n": 100, **_ASK}]
    spoiled = [
        {**rows[0], "score": 0.9, "n": None},
        {"name": "BASE", "n": 1},
        {**_ASK, "name": "BASE", "system": 1, "n": 1},
    ]
    board = "\n".join(["{", "[1]", *map(json.dumps, [*spoiled, *rows])])
    result = _scored(score, **{"prompt.json": json.dumps(handed), "board.jsonl": board})
    return _try(number, result, "Few-shot", **more)


@pytest.mark.parametrize(
    ("system", "more", "told"),
    [
        (
            "Is it ironic?\nIrony {says} the\nopposite.",
            {},
            'its prompt added "Irony {says} the opposite", 0.7500 on 200 training rows',
        ),
        (
            "Is it ironic? Yes or no",
            {"template": "{input}\nVerdict:"},
            'its prompt added "Yes or no" and changed the user template, 0.7500 on 200 training '
            "rows",
        ),
        ("Judge the tone.", {}, 'its prompt reads "Judge the tone", 0.7500 on 200 training rows'),
        ("Is it ironic?", {}, "it handed in the starting prompt"),
        (
            "Is it ironic? " + "so many words " * 20,
            {},
            f'its prompt added "{"so many words " * 10}so ...", 0.7500 on 200 training rows',
        ),
    ],
)
def test_a_prompt_try_is_told_by_what_its_prompt_adds(
    system: str, more: dict[str, Any], told: str, every_family: None
) -> None:
    lost = _prompt_try(1, 0.54, system, (0.8, 100), (0.75, 200), (None, 0), **more)

    assert _lines(lost, family="prompt") == [
        f"- try 1 (Few-shot): 0.5500 -> 0.5400, not better. {told}."
    ]


_RULES = "Is it ironic? " + "Praise for something bad is ironic. " * 3


@pytest.mark.parametrize(
    ("system", "told"),
    [
        (
            _RULES + "\nA hashtag decides nothing.",
            'added to the best one before it "A hashtag decides nothing"',
        ),
        (_RULES[:-36], 'cut from the best one before it "Praise for something bad is ironic"'),
        (_RULES, "is the best one before it"),
        (
            _RULES[:-2] + ", or of a delay.",
            'put "ironic, or of a delay" in place of "ironic" in the best one before it',
        ),
        ("Judge the tone.", 'reads "Judge the tone"'),
    ],
    ids=["more", "less", "the same", "from inside a line", "another one"],
)
def test_a_prompt_built_on_the_best_one_is_told_by_what_is_new_in_it(
    system: str, told: str, every_family: None
) -> None:
    """Two live tries built on each other read alike, by the words they had in common."""
    best, later = _prompt_try(1, 0.60, _RULES), _prompt_try(2, 0.58, system, (0.7, 200))

    assert _lines(best, later, family="prompt")[1] == (
        f"- try 2 (Few-shot): 0.6000 -> 0.5800, not better. its prompt {told}, 0.7000 on 200"
        " training rows."
    )


_HEAD = (
    "Is it ironic? Rules:\n1. Praise for something bad is ironic.\n2. A plain complaint is not.\n"
)
_TAIL = "3. Hashtags decide nothing.\n4. When in doubt, say no."


@pytest.mark.parametrize(
    ("system", "template", "told"),
    [
        (
            _HEAD.partition("2.")[0] + _TAIL,
            "Tweet: {input}",
            'cut from the best one before it "2. A plain complaint is not"',
        ),
        (
            _HEAD + "A question can be ironic too.\n" + _TAIL,
            "Tweet: {input}",
            'added to the best one before it "A question can be ironic too"',
        ),
        (_HEAD + _TAIL, "{input}", "is the best one before it and changed the user template"),
    ],
    ids=["a rule less", "a rule in the middle", "the starting template again"],
)
def test_what_the_best_prompt_has_already_is_not_told_as_new(
    system: str, template: str, told: str, every_family: None
) -> None:
    best = _prompt_try(1, 0.60, _HEAD + _TAIL, template="Tweet: {input}")
    later = _prompt_try(2, 0.58, system, (0.7, 200), template=template)

    assert _lines(best, later, family="prompt")[1] == (
        f"- try 2 (Few-shot): 0.6000 -> 0.5800, not better. its prompt {told}, 0.7000 on 200"
        " training rows."
    )


@pytest.mark.parametrize(("asked", "told"), [(100, True), (97, True), (47, False)])
def test_a_variant_that_was_asked_only_a_part_of_the_rows_is_not_told_as_lost(
    asked: int, told: bool, every_family: None
) -> None:
    """The clock can stop a rank half way. A few records that got no answer change nothing."""
    ranked = _cell("rank(base)\nrank(rules)", "sample score 0.7999\nsample score 0.7600")
    lost = _prompt_try(
        *(1, 0.60, "Is it ironic? A", (0.83, 100), (0.76, asked)),
        cells=[ranked],
        hurt=("rules: 0.7999 -> 0.7600",),
    )
    (line,) = _lines(lost, family="prompt")
    assert ("; rules: 0.7999 -> 0.7600." in line) is told


@pytest.mark.parametrize("files", [{}, {"prompt.json": json.dumps(_ASK)}])
def test_a_prompt_try_that_ranked_nothing_keeps_its_result(
    files: dict[str, str], every_family: None
) -> None:
    assert _lines(_try(1, _scored(0.54, **files), "Few-shot"), family="prompt") == [
        "- try 1 (Few-shot): 0.5500 -> 0.5400, not better."
    ]


def test_a_switch_has_no_line_and_the_try_it_came_from_wrote_the_best_prompt(
    every_family: None,
) -> None:
    wrote = _prompt_try(1, 0.60, "Is it ironic? A")
    switch = _try(2, 0.63, "switch to b", switch={"outcome": "switched", "prompt_from": 1})
    later = _prompt_try(3, 0.62, "Is it ironic? B")

    assert _lines(wrote, switch, later, family="prompt") == [
        "- try 1 (Few-shot): 0.5500 -> 0.6000, its prompt is the best one, asked with another "
        'model or setting since. its prompt added "A".',
        '- try 3 (Few-shot): 0.6300 -> 0.6200, not better. its prompt added "B".',
    ]


def test_a_prompt_try_weighed_on_common_records_shows_the_scores_that_decided(
    every_family: None,
) -> None:
    """It scores 0.61 on fewer records, and 0.59 on the ones both got answers for."""
    fewer = _prompt_try(2, 0.61, "Is it ironic? B", compared_on_common_records=[0.59, 0.602])

    assert _lines(_prompt_try(1, 0.60, "Is it ironic? A"), fewer, family="prompt")[1] == (
        '- try 2 (Few-shot): 0.6020 -> 0.5900, not better. its prompt added "B".'
    )


# ─── Photo runs ───────────────────────────────────────────────────────────────

_RECIPE = {
    **{"backbone": "resnet18", "image_size": 128, "unfreeze": "all"},
    **{"epochs": 6, "lr": 0.001, "augment": "flip"},
}


def _fit(val: float, **changes: Any) -> dict[str, Any]:
    recipe = {**_RECIPE, "epochs_planned": 6, "epochs_run": 6, "val": val, **changes}
    return _cell("f = fit()", f"FIT {json.dumps(recipe)}\nval accuracy = {val}")


def test_a_photo_try_is_told_by_its_fits_with_the_epochs_that_ran(every_family: None) -> None:
    refused = _crash("f = fit(backbone='vit')", "RecipeError: backbone must be one of ['a', 'b']")
    late = _crash("f = fit(image_size=512)", "RecipeError: one epoch needs about 900s")
    cells = [
        _fit(0.9710, epochs_run=3),
        _fit(0.8130, backbone="resnet50", epochs_run=0),
        *(_fit(0.9630, image_size=64), _fit(0.9601, lr=0.1)),
        *(refused, late),
    ]
    kept = {**_RECIPE, "epochs_run": 3, "val": 0.9710}
    seen = _try(1, 0.9750, "Initial try", cells=cells, recipe=kept)

    assert _lines(seen, start=0.95, family="vision") == [
        "- try 1 (resnet18 128px all layers): 0.9500 -> 0.9750, the best so far. 3 epochs, augment "
        "flip, lr 0.001: val 0.9710; backbone resnet50, epochs under 1: val 0.8130; image_size 64, "
        "epochs 6: val 0.9630; fit(backbone='vit') was refused: backbone must be one of ['a', 'b']."
    ]


def test_a_photo_try_that_handed_nothing_in_is_told_by_its_last_fit(every_family: None) -> None:
    dead = ExperimentResult(experiment_id="r", error="code-gen contract: no predictions file")
    cells = [_fit(0.9630, image_size=64), _fit(0.9630, image_size=64), _fit(0.9710)]

    assert _lines(_try(1, dead, cells=cells), family="vision") == [
        "- try 1 (resnet18 128px all layers): no score, no predictions file. 6 epochs, augment "
        "flip, lr 0.001: val 0.9710; image_size 64: val 0.9630."
    ]


def _own(val: float, **settings: Any) -> dict[str, Any]:
    recipe = {"model": "vit_b", "image_size": 224, "epochs": 2.45, **settings, "val": val}
    return _cell("evaluate(p, model='vit_b')", f"MODEL {json.dumps(recipe)}")


def test_a_photo_try_of_own_code_is_told_by_every_setting_that_was_different(
    every_family: None,
) -> None:
    """A recorded run: its line said that 0.06 of an epoch less cost a point. Drop path did."""
    kept = {"model": "vit_b", "image_size": 224, "epochs": 2.45, "tta": "hflip"}
    kept |= {"label_smoothing": 0.05, "drop_path_rate": 0.05, "val": 0.9684}
    more = _own(0.9579, epochs=2.39, label_smoothing=0.05, drop_path_rate=0.1)
    seen = _try(1, 0.9684, "Drop path 0.1", cells=[more], recipe=kept)

    assert _lines(seen, start=0.95, family="vision") == [
        "- try 1 (own code: vit_b): 0.9500 -> 0.9684, the best so far. 224px, 2.45 epochs, "
        "label_smoothing 0.05, tta hflip, drop_path_rate 0.05: val 0.9684; epochs 2.39, no tta, "
        "drop_path_rate 0.1: val 0.9579."
    ]


def test_a_photo_try_names_its_own_side_of_a_setting_two_fits_differ_in(every_family: None) -> None:
    kept = {**_RECIPE, "epochs_run": 6, "batch_size": 32, "val": 0.9710}
    cells = [_fit(0.9630, batch_size=64)]

    assert _lines(_try(1, 0.97, cells=cells, recipe=kept), family="vision") == [
        "- try 1 (resnet18 128px all layers): 0.5500 -> 0.9700, the best so far. 6 epochs, augment "
        "flip, lr 0.001, batch_size 32: val 0.9710; batch_size 64: val 0.9630."
    ]


@pytest.mark.parametrize(
    ("family", "system"),
    [("tabular", "system"), ("vision", "vision_system")],
)
def test_a_supervisor_is_told_that_its_coder_reads_the_lines(family: str, system: str) -> None:
    assert family in ON
    assert "one line on each earlier try" in PROMPTS["supervisor"][system]


def test_a_photo_try_with_no_fit_keeps_its_title(every_family: None) -> None:
    dead = _try(1, ExperimentResult(experiment_id="r", error="the kernel died"), "Own ViT")

    assert _lines(dead, family="vision") == ["- try 1 (Own ViT): no score, the kernel died."]


@pytest.mark.parametrize(
    ("kept", "other", "told"),
    [
        ({"head": "linear(512)"}, {"lr": 0.0005}, "lr 0.0005, no head: val 0.9630"),
        ({"drop_stages": 1}, {}, "no drop_stages: val 0.9630"),
        ({"head_init": "probe"}, {"head_init": "random"}, "head_init random: val 0.9630"),
    ],
)
def test_a_photo_try_says_what_a_fit_did_not_have(
    every_family: None, kept: dict[str, Any], other: dict[str, Any], told: str
) -> None:
    handed = {**_RECIPE, "epochs_run": 6, "val": 0.9710, **kept}
    (line,) = _lines(
        _try(1, _scored(0.97), "a head", cells=[_fit(0.9630, **other)], recipe=handed),
        family="vision",
    )
    assert told in line
