"""`prompts.yaml`: the harness owns the scoreboard, and the Critic outranks a score."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from iterate.core import codegen
from iterate.core.critic import REJECTED
from iterate.core.evals import STAMP
from iterate.core.prompting import Prompt
from iterate.deliver import prompt_record
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from tests.unit.test_leaderboard import _board, _dataset, _noisy, _run, _scored

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

BASELINE = Prompt(system="Say whether the comment is toxic.", user_template="{input}")


def _experiment(
    *,
    description: str,
    score: float | None,
    system: str,
    rejected: str = "",
    submitted: bool = True,
    over_budget: float | None = None,
    answers: list[str] | None = None,
    floor: bool = False,
    duplicate: bool = False,
) -> Experiment:
    changes: dict[str, object] = {"code": "..."}
    if rejected:
        changes[REJECTED] = rejected
    if over_budget is not None:
        changes["over_budget"] = over_budget
    if floor:
        changes["cells"] = [{"code": "floor()", "source": "fallback", "error": None}]
    if duplicate:
        changes["duplicate_submission"] = True
    artifacts = {}
    if submitted:
        artifacts[codegen.PROMPT_JSON] = (
            '{"system": ' + f'"{system}"' + ', "user_template": "{input}"}'
        )
    if answers is not None:
        artifacts[codegen.ANSWERS_JSON] = json.dumps(answers)
    result = ExperimentResult(
        experiment_id="e",
        metrics=(
            Metrics(values={"accuracy": score}, primary="accuracy", direction="maximize")
            if score is not None
            else None
        ),
        error=None if score is not None else "kernel died",
        artifacts=artifacts,
    )
    return Experiment(
        candidate=Candidate(description=description, changes=changes, rationale="r"),
        target="prompt",
        hypothesis="h",
        status="completed" if score is not None else "failed",
        result=result,
    )


def _build(history: list[Experiment], baseline_score: float | None = 0.61, **kwargs: Any) -> dict:
    text = prompt_record.build(
        task="Say whether the comment is toxic.",
        metric="accuracy",
        direction="maximize",
        model_under_test="gemma4:12b",
        baseline_prompt=BASELINE,
        baseline_score=baseline_score,
        history=history,
        **kwargs,
    )
    return yaml.safe_load(text)


def _marked(document: dict) -> list[str]:
    return [v["version"] for v in document["versions"] if v["best"]]


def test_the_baseline_is_version_zero() -> None:
    document = _build([])

    assert document["versions"][0]["version"] == "v0"
    assert document["versions"][0]["kind"] == "baseline"
    assert document["versions"][0]["score"] == pytest.approx(0.61)


def test_the_best_scoring_version_is_marked() -> None:
    document = _build(
        [
            _experiment(description="added examples", score=0.70, system="A"),
            _experiment(description="tightened wording", score=0.66, system="B"),
        ]
    )

    marked = [v["version"] for v in document["versions"] if v["best"]]

    assert marked == ["v1"]


def test_a_rejected_score_can_never_be_marked_best() -> None:
    """That number is not a result. Marking it best would hand the user a prompt the
    Critic proved was cheating."""
    document = _build(
        [
            _experiment(description="honest gain", score=0.70, system="A"),
            _experiment(
                description="suspicious jump",
                score=0.95,
                system="B",
                rejected="few-shot examples restated the answer key",
            ),
        ]
    )

    best = [v["version"] for v in document["versions"] if v["best"]]

    assert best == ["v1"]
    assert document["versions"][2]["rejected"].startswith("few-shot")


def test_a_rejected_version_still_appears() -> None:
    """A prompt that looked good and was not is worth being able to see."""
    document = _build([_experiment(description="x", score=0.95, system="B", rejected="leak")])

    assert len(document["versions"]) == 2


def test_a_minimising_metric_picks_the_lowest() -> None:
    text = prompt_record.build(
        task="t",
        metric="rmse",
        direction="minimize",
        model_under_test="m",
        baseline_prompt=BASELINE,
        baseline_score=10.0,
        history=[
            _experiment(description="a", score=8.0, system="A"),
            _experiment(description="b", score=12.0, system="B"),
        ],
    )
    document = yaml.safe_load(text)

    assert [v["version"] for v in document["versions"] if v["best"]] == ["v1"]


def test_a_failed_experiment_with_no_prompt_is_skipped() -> None:
    document = _build([_experiment(description="died", score=None, system="", submitted=False)])

    assert len(document["versions"]) == 1


def test_when_nothing_scored_nothing_is_best() -> None:
    document = _build([], baseline_score=None)

    assert not any(v["best"] for v in document["versions"])


def test_prompts_render_as_readable_blocks(tmp_path: Path) -> None:
    """A multi-line prompt dumped in flow style is unusable as a deliverable."""
    multiline = Prompt(system="line one\nline two\nline three", user_template="{input}")
    text = prompt_record.build(
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="m",
        baseline_prompt=multiline,
        baseline_score=0.5,
        history=[],
    )

    assert "system: |" in text
    assert "\\n" not in text


def test_the_header_explains_the_placeholders() -> None:
    text = prompt_record.build(
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="m",
        baseline_prompt=BASELINE,
        baseline_score=0.5,
        history=[],
    )

    assert "{input}" in text
    assert "production" in text


def test_write_puts_the_file_in_the_run_directory(tmp_path: Path) -> None:
    path = prompt_record.write(
        tmp_path / "run-1",
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="m",
        baseline_prompt=BASELINE,
        baseline_score=0.5,
        history=[],
    )

    assert path.name == "prompts.yaml"
    assert yaml.safe_load(path.read_text())["model_under_test"] == "m"


def test_the_full_holdout_number_leads_the_file() -> None:
    """Per-version scores come from the cheap slice the search ranked on. That is the
    right basis for choosing between prompts and the wrong basis for quoting one, so
    the winner's full-holdout score is stated separately and first."""
    text = prompt_record.build(
        task="t",
        metric="f1",
        direction="maximize",
        model_under_test="gemma4:12b",
        baseline_prompt=BASELINE,
        baseline_score=0.86,
        history=[_experiment(description="one change", score=0.91, system="A")],
        final_score={"score": 0.8814123, "n": 300},
    )
    document = yaml.safe_load(text)

    assert document["best_score_on_full_holdout"] == pytest.approx(0.8814)
    assert document["full_holdout_records"] == 300
    assert "number to quote" in document["note"]
    # the loop score is still recorded, just not presented as the headline
    assert document["versions"][1]["score"] == pytest.approx(0.91)


def test_no_final_score_means_no_misleading_headline() -> None:
    """A run that used the full holdout throughout, or whose re-score failed, must
    not gain a field implying a measurement that never happened."""
    document = _build([_experiment(description="x", score=0.9, system="A")])

    assert "best_score_on_full_holdout" not in document
    assert "note" not in document


def test_the_serving_profile_sits_above_the_versions() -> None:
    serving = {
        "requests_per_hour": 1000,
        "chosen": None,
        "by_cloud": [],
        "usd_per_1k_requests": None,
        "prices_as_of": "2026-09-25",
        "unpriced_because": "no live price for m on groq",
        "basis": [],
    }
    text = prompt_record.build(
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="m",
        baseline_prompt=BASELINE,
        baseline_score=0.5,
        history=[],
        serving=serving,
    )
    document = yaml.safe_load(text)

    assert document["serving"] == serving
    assert list(document).index("serving") < list(document).index("versions")


_TUNING = {
    "spent_usd": 0.412,
    "budget_usd": 5.0,
    "calls": 812,
    "tokens_in": 190_400,
    "tokens_out": 12_992,
    "prices_read_on": "2026-09-30",
    "counts": "calls to the model under test only",
    "by_model": [
        {
            "scope": "anthropic|api.anthropic.com",
            "model": "claude-haiku-4-5",
            "calls": 812,
            "tokens_in": 190_400,
            "tokens_out": 12_992,
            "spent_usd": 0.412,
        }
    ],
}


def test_the_tuning_spend_sits_after_serving_and_above_the_versions() -> None:
    text = prompt_record.build(
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="claude-haiku-4-5",
        baseline_prompt=BASELINE,
        baseline_score=0.5,
        history=[],
        serving={"requests_per_hour": 1000},
        tuning=_TUNING,
    )
    document = yaml.safe_load(text)

    assert document["tuning"] == _TUNING
    keys = list(document)
    assert keys.index("serving") < keys.index("tuning") < keys.index("versions")


def test_a_record_written_with_no_tuning_spend_has_no_tuning_block(tmp_path: Path) -> None:
    path = prompt_record.write(
        tmp_path,
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="m",
        baseline_prompt=BASELINE,
        baseline_score=0.5,
        history=[],
    )

    assert "tuning" not in yaml.safe_load(path.read_text(encoding="utf-8"))


def test_the_call_settings_sit_right_after_the_model_under_test(tmp_path: Path) -> None:
    from iterate.core.call_settings import CallSettings

    call = CallSettings(max_tokens=64, temperature=None, thinking="disabled").as_dict()
    path = prompt_record.write(
        tmp_path,
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="claude-haiku-5-5",
        baseline_prompt=BASELINE,
        baseline_score=0.5,
        history=[],
        serving={"requests_per_hour": 1000},
        call=call,
    )
    document = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert document["call"] == call
    assert CallSettings.from_dict(document["call"]).max_tokens == 64
    keys = list(document)
    assert keys.index("model_under_test") + 1 == keys.index("call") < keys.index("serving")


def test_a_record_written_with_no_call_settings_has_no_call_block() -> None:
    text = prompt_record.build(
        task="t",
        metric="accuracy",
        direction="maximize",
        model_under_test="m",
        baseline_prompt=BASELINE,
        baseline_score=0.5,
        history=[],
    )

    assert "call" not in yaml.safe_load(text)


def test_a_version_over_the_serving_budget_is_never_marked_best() -> None:
    """The loop never banks it, so the file must not tell the user to ship it: a best
    the user cannot afford to serve is the one thing the wall exists to prevent."""
    document = _build(
        [
            _experiment(description="within the budget", score=0.70, system="A"),
            _experiment(description="bigger few-shot", score=0.95, system="B", over_budget=147.17),
        ]
    )

    assert [v["version"] for v in document["versions"] if v["best"]] == ["v1"]
    assert document["versions"][2]["over_budget"] == (
        "costs about $147 a month to serve, over the serving budget"
    )
    assert "over_budget" not in document["versions"][1]


def test_when_every_version_is_over_the_budget_the_baseline_is_best() -> None:
    document = _build([_experiment(description="x", score=0.95, system="B", over_budget=40.0)])

    assert [v["version"] for v in document["versions"] if v["best"]] == ["v0"]
    assert len(document["versions"]) == 2


def test_the_wall_stamp_on_the_experiment_is_what_the_record_reads() -> None:
    """The loop stamps each finished experiment and hands the same objects to the
    record, so the flag needs no plumbing: priced here the way the loop prices them."""
    from functools import partial

    from iterate.core import serving
    from tests.unit.price_fixtures import live_price_row

    def measured(system: str, score: float, tokens_in: float) -> Experiment:
        experiment = _experiment(description=system, score=score, system=system)
        assert experiment.result is not None
        experiment.result.artifacts[codegen.PROMPT_JSON] = json.dumps(
            {
                "system": system,
                "user_template": "{input}",
                "records_measured": 100,
                "tokens_in_per_record": tokens_in,
                "tokens_out_per_record": 8,
            }
        )
        return experiment

    wall = serving.Wall(
        requests_per_hour=1000,
        prices=serving.load_prices().model_copy(
            update={"api_models": [live_price_row("openai", "gpt-4o-mini")]}
        ),
        budget=50.0,
        facts_of=partial(
            serving.experiment_facts, family="prompt", provider="openai", model="gpt-4o-mini"
        ),
    )
    short, long = measured("short", 0.70, 100), measured("long", 0.95, 2000)
    for experiment in (short, long):
        wall.stamp(experiment)

    document = _build([short, long])

    assert "over_budget" not in short.candidate.changes
    assert [v["version"] for v in document["versions"] if v["best"]] == ["v1"]
    assert document["versions"][2]["over_budget"].startswith("costs about $")


def test_the_best_is_the_loops_own_and_each_score_says_how_many_records_it_covers() -> None:
    """A pass that lost records to the provider has a stored score over fewer records;
    the loop weighed it on the records both got answers for, and its verdict stands."""
    fewer = _experiment(description="lost two records", score=0.9, system="a")
    assert fewer.result is not None
    assert fewer.result.metrics is not None
    fewer.result.metrics.n_samples = 18
    full = _experiment(description="every record", score=0.8, system="b")

    def build(loop_best: Experiment | None) -> dict:
        text = prompt_record.build(
            task="t",
            metric="accuracy",
            direction="maximize",
            model_under_test="m",
            baseline_prompt=BASELINE,
            baseline_score=0.61,
            history=[fewer, full],
            loop_best=loop_best,
            baseline_records=20,
        )
        return yaml.safe_load(text)

    document = build(full)
    assert [v["best"] for v in document["versions"]] == [False, False, True]
    assert [v.get("records") for v in document["versions"]] == [20, 18, None]
    assert [v["best"] for v in build(None)["versions"]] == [True, False, False]


def test_a_floor_banked_version_and_a_duplicate_say_so() -> None:
    """Both stamps were on the experiment and the record read neither, so a reader saw a
    brief's title beside a prompt the harness banked, and a re-run beside a result."""
    document = _build(
        [
            _experiment(description="sharper", score=0.70, system="A", answers=["a", "b"]),
            _experiment(
                description="died", score=0.61, system=BASELINE.system, answers=["b"], floor=True
            ),
            _experiment(
                description="sharper again",
                score=0.70,
                system="A",
                answers=["a", "b"],
                duplicate=True,
            ),
            _experiment(
                description="died again",
                score=0.61,
                system=BASELINE.system,
                answers=["b"],
                floor=True,
                duplicate=True,
            ),
        ]
    )

    versions = document["versions"]
    assert [v.get("kind") for v in versions] == ["baseline", None, "fallback", None, "fallback"]
    assert [v.get("duplicate_of") for v in versions] == [None, None, None, "v1", "v2"]
    assert _marked(document) == ["v1"]


def test_a_duplicate_of_a_submission_the_file_does_not_list_still_says_so() -> None:
    document = _build(
        [
            _experiment(
                description="no prompt kept", score=0.7, system="", submitted=False, answers=["a"]
            ),
            _experiment(
                description="same answers", score=0.7, system="B", answers=["a"], duplicate=True
            ),
        ]
    )

    assert document["versions"][1]["duplicate_of"] == "an earlier submission"


def test_a_fallback_is_never_marked_best_while_another_version_can_be() -> None:
    """A majority floor can top a weak baseline under accuracy, and its prompt.json holds
    the baseline prompt: marked best, it would hand the user that prompt at the floor's
    number."""
    document = _build(
        [
            _experiment(description="sharper", score=0.64, system="A"),
            _experiment(description="died", score=0.75, system=BASELINE.system, floor=True),
        ]
    )

    assert _marked(document) == ["v1"]
    alone = _build([_experiment(description="died", score=0.75, system="F", floor=True)])
    assert _marked(alone) == ["v0"]


def test_a_fallback_the_loop_banked_marks_the_version_that_holds_its_prompt() -> None:
    """That is the prompt the winner's re-score and serving price read."""
    floor = _experiment(description="died", score=0.75, system=BASELINE.system, floor=True)
    carried = _experiment(description="carried", score=0.80, system="A", floor=True)
    history = [_experiment(description="a", score=0.66, system="A"), floor, carried]

    assert _marked(_build(history, loop_best=floor)) == ["v0"]
    assert _marked(_build(history, loop_best=carried)) == ["v1"]


def test_a_duplicate_the_loop_banked_marks_the_version_it_repeats_where_that_can_be_best() -> None:
    """Over the budget, the version it repeats can never be best, and the duplicate is the
    prompt that serves those answers within it, which the loop banked."""
    first = _experiment(description="a", score=0.70, system="A", answers=["a"])
    again = _experiment(description="b", score=0.70, system="B", answers=["a"], duplicate=True)
    dear = _experiment(description="c", score=0.80, system="C", answers=["c"], over_budget=147.0)
    cheap = _experiment(description="d", score=0.80, system="D", answers=["c"], duplicate=True)

    assert _marked(_build([first, again], loop_best=again)) == ["v1"]
    document = _build([dear, cheap], loop_best=cheap)
    assert _marked(document) == ["v2"]
    assert document["versions"][2]["duplicate_of"] == "v1"


# ─── the scores of each version ──────────────────────────────────────────────


def test_each_version_holds_its_scores_on_one_line() -> None:
    truth = ["ironic"] * 121 + ["not ironic"] * 119
    dataset, metric = _dataset(truth), "f1 of not ironic"
    tries = (
        _scored(dataset, answers, metric, prompt=True)
        for answers in (
            ["not ironic"] * 240,
            ["ironic"] * 60 + ["not ironic"] * 180,
            ["ironic"] * 70 + ["not ironic"] * 51 + ["ironic"] * 4 + ["not ironic"] * 115,
        )
    )
    switch = "switch to anthropic claude-haiku-5-5 (effort medium)"
    result = _run(*tries, best=2, titles=["a longer prompt", switch])
    result.history[1].candidate.changes["switch"] = {"outcome": "switched"}
    text = prompt_record.build(
        task="Say whether the tweet is ironic.",
        metric=metric,
        direction="maximize",
        model_under_test="gemma4:12b",
        baseline_prompt=BASELINE,
        baseline_score=0.6630,
        history=result.history,
        loop_best=result.best,
        leaders=_board(result, dataset, metric, prompt=True),
    )

    assert (
        """\
- version: v2
  kind: switch
  score: 0.8070175438596491
  metrics: {accuracy: 0.7708, f1 of not ironic: 0.807, precision of not ironic: 0.6928, \
recall of not ironic: 0.9664,
    f1 of ironic: 0.7179, precision of ironic: 0.9459, recall of ironic: 0.5785}
  by_label:
    ironic: {records: 121, said: 74, found: 70, precision: 0.9459, recall: 0.5785, f1: 0.7179}
    not ironic: {records: 119, said: 166, found: 115, precision: 0.6928, recall: 0.9664, f1: 0.807}
  changed: switch to anthropic claude-haiku-5-5 (effort medium)
"""
        in text
    )
    versions = yaml.safe_load(text)["versions"]
    assert all(list(v).index("metrics") < list(v).index("system") for v in versions)
    assert [("by_label" in v, v["best"]) for v in versions] == [
        *((True, False), (False, False), (True, True))
    ]


def test_a_version_has_no_key_the_reader_does_not_know() -> None:
    """A run given the file back tells it from a prompt of the user's own by these keys."""
    truth = [f"intent {i}" for i in range(13)] * 2
    dataset, metric = _dataset(truth), "f1_macro"
    tries = (_scored(dataset, _noisy(truth, seed), metric, prompt=True) for seed in range(4))
    result = _run(*tries, best=1, over_budget=(2,))
    first, dear, last = result.history
    first.candidate.changes["pair"] = {"name": "gemma4:12b"}
    dear.candidate.changes[STAMP] = "finds clearly fewer with intent = intent 3 than the base"
    last.candidate.changes |= {REJECTED: "a leak", "duplicate_submission": True}

    document = _build(
        result.history,
        loop_best=result.best,
        leaders=_board(result, dataset, metric, prompt=True),
        baseline_records=26,
        baseline_serving={"monthly_usd": 4.2},
        baseline_pair="gemma4:12b",
    )

    keys = {key for version in document["versions"] for key in version}
    assert keys == prompt_record.VERSION_KEYS


def test_a_version_after_a_failed_try_holds_the_scores_of_its_own_try() -> None:
    truth = ["clean"] * 6 + ["toxic"] * 4
    dataset, metric = _dataset(truth), "f1 of toxic"
    base, first, last = (
        _scored(dataset, ["clean"] * n + ["toxic"] * (10 - n), metric, prompt=True)
        for n in (2, 4, 6)
    )
    result = _run(base, first, "the kernel died", "every record came back unusable", last, best=4)
    unusable = result.history[2].result
    assert unusable is not None
    unusable.artifacts[codegen.PROMPT_JSON] = '{"system": "C", "user_template": "{input}"}'

    document = _build(
        result.history,
        loop_best=result.best,
        leaders=_board(result, dataset, metric, prompt=True),
    )

    versions = {version["version"]: version for version in document["versions"]}
    assert list(versions) == ["v0", "v1", "v3", "v4"]
    assert "metrics" not in versions["v3"]
    # 4 of 8 right among the toxic it said, then 4 of 6, then every one.
    assert {k: v["metrics"]["precision of toxic"] for k, v in versions.items() if k != "v3"} == {
        "v0": 0.5,
        "v1": 0.6667,
        "v4": 1.0,
    }


def test_the_winners_scores_on_the_whole_holdout_stand_above_the_versions() -> None:
    dataset, metric = _dataset(["clean"] * 6 + ["toxic"] * 4), "f1 of toxic"
    answers = ["clean"] * 4 + ["toxic"] * 6
    result = _run(_scored(dataset, answers, metric, prompt=True))
    board = _board(result, dataset, metric, prompt=True)
    text = prompt_record.build(
        task="t",
        metric=metric,
        direction="maximize",
        model_under_test="gemma4:12b",
        baseline_prompt=BASELINE,
        baseline_score=0.8,
        history=[],
        final_score={"score": 0.8, "n": 10, "scores": board.saved_row(board.rows[0])},
    )

    keys = list(yaml.safe_load(text))
    assert keys.index("full_holdout") < keys.index("versions")
    assert (
        """\
full_holdout:
  metrics: {accuracy: 0.8, f1 of toxic: 0.8, precision of toxic: 0.6667, recall of toxic: 1.0, \
f1 of clean: 0.8,
    precision of clean: 1.0, recall of clean: 0.6667}
  by_label:
    clean: {records: 6, said: 4, found: 4, precision: 1.0, recall: 0.6667, f1: 0.8, too_few: true}
    toxic: {records: 4, said: 6, found: 4, precision: 0.6667, recall: 1.0, f1: 0.8, too_few: true}
"""
        in text
    )
