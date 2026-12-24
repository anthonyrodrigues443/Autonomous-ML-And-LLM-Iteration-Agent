"""The screen replayed on a small recorded fixture: two runs' answer caches, one with the
run folder its session read, and the table it prints. No model is called."""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from evals import replay_screen
from iterate.core.prompt_runtime import _key, call_key_for
from iterate.core.prompting import Prompt, render
from iterate.core.spend import SPEND_TABLES

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

PROMPT = Prompt(system="say whether the comment is toxic", user_template="{input}")
CALL = {
    "effort": None,
    "max_tokens": 64,
    "strict": False,
    "temperature": None,
    "thinking": "disabled",
    "tool": "forced",
    "v": 1,
}


def _truth(i: int) -> str:
    return "toxic" if i % 3 == 0 else "clean"


def _run(
    root: Path,
    name: str,
    *,
    scope: str,
    model: str,
    wrong: set[int],
    folder: bool,
    start: float,
    tuned: float,
    answered: range | None = None,
    n: int = 30,
    call: dict[str, Any] | None = None,
    metric: str = "f1",
) -> Path:
    """A recorded run of ``n`` training comments: its cache answers the starting prompt
    on ``answered`` of them (all by default) at the setting ``call`` (CALL by default),
    right but on ``wrong``; its prompts.yaml says what it scored."""
    from iterate.core.call_settings import CallSettings

    call = call or CALL
    answered = range(n) if answered is None else answered
    run = root / name
    kept = run / ".iterate" / "runs" / "r1"
    kept.mkdir(parents=True)
    rows = [{"text": f"comment {i}", "label": _truth(i)} for i in range(n)]
    if folder:
        lines = ["text,label"] + [f"{r['text']},{r['label']}" for r in rows]
        (kept / "train.csv").write_text("\n".join(lines), encoding="utf-8")
        meta = {
            "target": "label",
            "features": ["text"],
            "labels": ["clean", "toxic"],
            "metric": metric,
            "task_kind": "classification",
            "sample_kind": "classification",
            "numeric_range": None,
            "median": None,
            "baseline_prompt": PROMPT.as_dict(),
            "target_settings": call,
        }
        (kept / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    doc = {
        "task": "say whether the comment is toxic",
        "metric": metric,
        "model_under_test": model,
        "call": call,
        "versions": [
            {"version": "v0", "score": start, **PROMPT.as_dict(), "best": False},
            {"version": "v1", "score": tuned, "system": "x", "user_template": "y", "best": True},
        ],
    }
    (kept / "prompts.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    filed = call_key_for(
        CallSettings.from_dict(call), provider=scope.split("|")[0], model=model, default_cap=64
    )
    conn = sqlite3.connect(run / ".iterate" / "prompt-answers.db")
    conn.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, value TEXT)")
    for table in SPEND_TABLES:
        conn.execute(table)
    for i in answered:
        text = render(PROMPT.user_template, {"text": f"comment {i}"}, ["text"])
        answer = ("clean" if _truth(i) == "toxic" else "toxic") if i in wrong else _truth(i)
        conn.execute(
            "INSERT INTO answers VALUES (?, ?)", (_key(scope, model, PROMPT, text, filed), answer)
        )
    conn.execute(
        "INSERT INTO tuning_spend (run, scope, model, requests, prompt_tokens, completion_tokens, usd) VALUES ('t', ?, ?, ?, 0, 0, NULL)", (scope, model, len(answered))
    )
    conn.commit()
    conn.close()
    return run


def _runs(tmp_path: Path, metrics: tuple[str, str, str] = ("f1", "f1", "f1")) -> list[Path]:
    first, second, third = metrics
    return [
        _run(
            tmp_path,
            "a-good-start",
            scope="ollama|localhost:11434",
            model="gemma4:12b",
            wrong=set(),
            folder=True,
            start=0.80,
            tuned=0.80,
            metric=first,
        ),
        _run(
            tmp_path,
            "b-weak-start",
            scope="anthropic|api.anthropic.com",
            model="claude-haiku-4-5",
            wrong={0, 3, 6, 1},
            folder=False,
            start=0.60,
            tuned=0.85,
            metric=second,
        ),
        _run(
            tmp_path,
            "c-probe-only",
            scope="openai|api.openai.com/v1",
            model="gpt-4o-mini",
            wrong=set(),
            folder=False,
            start=0.0,
            tuned=0.0,
            answered=range(1),
            metric=third,
        ),
    ]


def test_the_replay_chooses_as_the_screen_does_and_sets_the_tuned_scores_beside_it(
    tmp_path: Path,
) -> None:
    result = replay_screen.replay(_runs(tmp_path))
    assert (result["base_records"], result["check_records"]) == (30, 30)
    assert result["chosen"] == "ollama gemma4:12b"
    assert result["top_2"] == ["ollama gemma4:12b", "anthropic claude-haiku-4-5"]
    assert result["tuned_best"] == "anthropic claude-haiku-4-5"
    by = {r["model"]: r for r in result["models"]}
    assert by["ollama gemma4:12b"]["screen_rank"] == 1
    assert by["anthropic claude-haiku-4-5"]["screen_rank"] == 2
    assert by["anthropic claude-haiku-4-5"]["tuned_rank"] == 1
    assert by["anthropic claude-haiku-4-5"]["holdout_start"] == [0.60]
    assert by["openai gpt-4o-mini"]["answered_base"] == 1
    assert "more than 1 in 5" in str(by["openai gpt-4o-mini"]["left_out"])


@pytest.mark.parametrize(
    "metrics", [("f1 of toxic", "f1", "f1"), ("f1", "f1 of toxic", "f1 of toxic")]
)
def test_runs_from_before_and_after_the_label_joined_the_name_are_read_together(
    tmp_path: Path, metrics: tuple[str, str, str]
) -> None:
    before = replay_screen.replay(_runs(tmp_path / "before"))
    mixed = replay_screen.replay(_runs(tmp_path / "mixed", metrics))
    assert mixed["models"] == before["models"]
    assert mixed["tuned_best"] == before["tuned_best"] == "anthropic claude-haiku-4-5"


def test_a_run_scored_on_the_other_label_sets_no_score_beside_the_choice(tmp_path: Path) -> None:
    result = replay_screen.replay(_runs(tmp_path, ("f1", "f1 of clean", "f1")))
    by = {r["model"]: r for r in result["models"]}
    assert by["anthropic claude-haiku-4-5"]["holdout_start"] == []
    assert by["ollama gemma4:12b"]["holdout_start"] == [0.80]


def test_the_table_prints_one_row_per_model_and_writes_no_network_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import socket

    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the replay opened a socket")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    out = tmp_path / "replay.json"
    assert replay_screen.main([*map(str, _runs(tmp_path)), "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith(
        "Screen replayed on 30 base and 30 check training records (f1, compared on the "
    )
    assert "chooses ollama gemma4:12b" in printed
    assert "best after tuning anthropic claude-haiku-4-5" in printed
    assert "| ollama gemma4:12b | 30, 0 | 1 |" in printed
    assert "| openai gpt-4o-mini | 1, 0 | left out |" in printed
    assert json.loads(out.read_text())["chosen"] == "ollama gemma4:12b"


def test_a_metric_lower_is_better_ranks_the_lowest_tuned_score_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_screen, "direction", lambda metric: "minimize")
    result = replay_screen.replay(_runs(tmp_path))
    by = {r["model"]: r for r in result["models"]}
    assert result["tuned_best"] == "openai gpt-4o-mini"
    assert by["openai gpt-4o-mini"]["tuned_rank"] == 1
    assert by["anthropic claude-haiku-4-5"]["tuned_rank"] == 3


def test_with_no_run_folder_the_replay_says_so(tmp_path: Path) -> None:
    runs = _runs(tmp_path)[1:]
    with pytest.raises(SystemExit, match=r"no run folder holds the train\.csv and meta\.json"):
        replay_screen.replay(runs)
