"""What a switch leaves behind outside the loop: memory filed per pair's model, the
serving wall reading each experiment at its own pair, and the Supervisor's history lines
naming the pair and the switch."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import codegen
from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.serving import ProbeTokens, experiment_facts
from iterate.core.supervisor import _format_history
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

HAIKU = "prompt anthropic/claude-haiku-5-5"
MINI = "prompt openai/gpt-4.1-mini"


def _experiment(changes: dict[str, Any], score: float = 0.8, title: str = "x") -> Experiment:
    result = ExperimentResult(
        experiment_id="x",
        metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize"),
    )
    return Experiment(
        candidate=Candidate(description=title, changes=changes, rationale="r"),
        target=HAIKU,
        hypothesis="h",
        status="completed",
        result=result,
    )


def _baseline() -> ExperimentResult:
    return ExperimentResult(
        experiment_id="baseline",
        metrics=Metrics(values={"f1": 0.5}, primary="f1", direction="maximize"),
    )


@pytest.mark.parametrize("kind", ["in_memory", "sqlite"])
def test_memory_files_an_experiment_under_the_model_it_was_asked_at(
    kind: str, tmp_path: Path
) -> None:
    memory = InMemoryMemory() if kind == "in_memory" else SqliteMemory(tmp_path / "m.db")
    run = memory.start_run(HAIKU, _baseline())
    memory.record(run, _experiment({"code": "a"}, title="at haiku"))
    memory.record(run, _experiment({"code": "b"}, title="at mini"), target_name=MINI)
    assert [e.candidate.description for e in memory.history(HAIKU)] == ["at haiku"]
    assert [e.candidate.description for e in memory.history(MINI)] == ["at mini"]
    with pytest.raises(ValueError, match="unknown run_id"):
        memory.record("nope", _experiment({"code": "c"}), target_name=MINI)


def _with_tokens(changes: dict[str, Any]) -> Experiment:
    experiment = _experiment(changes)
    assert experiment.result is not None
    experiment.result.artifacts[codegen.PROMPT_JSON] = (
        '{"system": "s", "user_template": "t", "records_measured": 0}'
    )
    return experiment


def test_the_wall_reads_a_prompt_experiment_at_the_pair_it_ran_at() -> None:
    probe = ProbeTokens(tokens_in=500.0, tokens_out=200.0, prompt_chars=2)
    at_mini = _with_tokens(
        {"pair": {"name": "gpt-4.1-mini", "provider": "openai", "model": "gpt-4.1-mini"}}
    )
    facts = experiment_facts(
        at_mini, family="prompt", provider="anthropic", model="claude-haiku-5-5", probe=probe
    )
    assert (facts.provider, facts.model) == ("openai", "gpt-4.1-mini")
    # The run's probe is another model's: it no longer sizes the estimate.
    assert facts.tokens_out == pytest.approx(8.0)
    same = _with_tokens(
        {
            "pair": {
                "name": "haiku (effort medium)",
                "provider": "anthropic",
                "model": "claude-haiku-5-5",
            }
        }
    )
    kept = experiment_facts(
        same, family="prompt", provider="anthropic", model="claude-haiku-5-5", probe=probe
    )
    assert (kept.provider, kept.model, kept.tokens_out) == ("anthropic", "claude-haiku-5-5", 200.0)
    plain = experiment_facts(
        _with_tokens({"code": "x"}),
        family="prompt",
        provider="anthropic",
        model="claude-haiku-5-5",
        probe=probe,
    )
    assert (plain.provider, plain.tokens_out) == ("anthropic", 200.0)


def _switch(outcome: str, chunk: list[float] | None, why: str) -> dict[str, Any]:
    return {
        "iteration": 3,
        "trigger": "new_best",
        "from": {"name": "claude-haiku-5-5 (effort high)"},
        "to": {"name": "claude-haiku-5-5 (effort medium)"},
        "prompt_from": 2,
        "holdout": [0.812, 0.809],
        "chunk": chunk,
        "rows": "training rows 200 to 300, which neither pair was picked on",
        "outcome": outcome,
        "why": why,
    }


def test_the_supervisors_history_names_the_switch_and_each_sessions_pair() -> None:
    history = [
        _experiment(
            {"code": "x = 1", "pair": {"name": "claude-haiku-5-5 (effort high)"}},
            title="tighten the labels",
        ),
        _experiment({"switch": _switch("switched", [0.771, 0.770], "it beat the best")}),
        _experiment({"switch": _switch("stayed", None, "it did not beat the best on the holdout")}),
    ]
    lines = _format_history(history, "f1", "prompt")
    assert lines[0] == "- tighten the labels [at claude-haiku-5-5 (effort high)] -> f1=0.8000"
    assert lines[1] == (
        "- switch: the prompt from iteration 2 asked at claude-haiku-5-5 (effort medium): f1 "
        "0.8120 on the holdout against 0.8090 at claude-haiku-5-5 (effort high); 0.7710 "
        "against 0.7700 on training rows 200 to 300 -> switched, the run went on there"
    )
    assert lines[2].endswith("-> stayed (it did not beat the best on the holdout)")
    assert "0.7710" not in lines[2]


def test_a_switch_that_a_typed_bar_threw_out_says_so_behind_its_line() -> None:
    broke = "finds clearly fewer with y = good than the base"
    out = {"switch": _switch("switched", [0.771, 0.770], "it beat the best"), "failed_eval": broke}
    (line,) = _format_history([_experiment(out)], "f1", "prompt")
    assert line.endswith(
        f"-> switched, the run went on there [thrown out, it {broke}: a real score, but never the"
        " winner]"
    )


def test_a_history_with_no_pair_reads_as_it_did() -> None:
    lines = _format_history([_experiment({"code": "x = 1"}, title="tighten")], "f1", "prompt")
    assert lines == ["- tighten -> f1=0.8000"]


def test_the_switch_notebook_cells_are_valid_python() -> None:
    cells = codegen.switch_cells({"system": "a 'quoted'\nline", "user_template": "{text}"})
    for cell in cells:
        compile(cell, "<switch>", "exec")
    assert cells[-1] == "answers = submit(PROMPT)"
