"""The switch replay on small recorded fixtures: runs that asked one pair the starting
prompt are draws that truly tie; how often each bar a switch must clear lets one through,
with an equal score staying and going to the cheaper, the winner's curse, a run seeded
from another's cache, and the real-pair table. No model is called."""

from __future__ import annotations

import json
import shutil
import sqlite3
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from evals import replay_screen, replay_switch
from iterate.core import slices
from iterate.core.call_settings import CallSettings
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE, _key, call_key_for
from iterate.core.prompting import render
from iterate.core.scoring import named, score
from iterate.core.spend import SPEND_TABLES
from tests.unit.test_replay_screen import PROMPT, _truth

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

pytestmark = pytest.mark.unit

_SCOPE = "anthropic|api.anthropic.com"
_HAIKU = "claude-haiku-5-5"
_HIGH: dict[str, Any] = {
    "effort": "high",
    "max_tokens": 2048,
    "strict": True,
    "temperature": None,
    "thinking": "adaptive",
    "tool": "auto",
    "v": 1,
}
_MEDIUM = {**_HIGH, "effort": "medium", "max_tokens": 1024}
_N = 400
_HELD = 30


def _order(n: int = _N) -> list[int]:
    return slices.slice_order([_truth(i) for i in range(n)], kind="classification")


def _clean(lo: int, hi: int, k: int) -> set[int]:
    """The first ``k`` places in the session's order from ``lo`` to ``hi`` holding a clean
    comment: answering one toxic is a false positive, so on records whose toxic ones
    are all right, fewer of them always scores higher, and as many scores the same."""
    order = _order()
    return set([p for p in range(lo, hi) if _truth(order[p]) == "clean"][:k])


def _held_truth(j: int) -> str:
    return "toxic" if j % 3 == 0 else "clean"


def _flip(label: str) -> str:
    return "clean" if label == "toxic" else "toxic"


def _run(
    root: Path,
    name: str,
    *,
    call: dict[str, Any] = _HIGH,
    held_wrong: Collection[int] = (),
    held_missing: Collection[int] = (),
    held_unusable: Collection[int] = (),
    wrong: Collection[int] = (),
    asked: int = 300,
    out_tokens: int = 20,
    opened: float = 1.0,
    folder: bool = False,
    seed: Path | None = None,
    panel: bool = True,
    recorded: dict[str, float] | None = None,
    n: int = _N,
    metric: str = "f1",
) -> Path:
    """A recorded run of Haiku 5.5 at ``call`` on ``n`` training comments and a holdout
    of _HELD: its baseline's holdout answers, right but on ``held_wrong``, none on
    ``held_missing``, unusable on ``held_unusable``, kept in memory.db with the scores
    the run would record (``recorded`` in place of some); its answers on the first
    ``asked`` places of the session's order, right but on ``wrong``; 100 tokens in and
    ``out_tokens`` out a record."""
    run = root / name
    kept = run / ".iterate" / "runs" / "r1"
    kept.mkdir(parents=True)
    if folder:
        lines = ["text,label"] + [f"comment {i},{_truth(i)}" for i in range(n)]
        (kept / "train.csv").write_text("\n".join(lines), encoding="utf-8")
        held_lines = ["text"] + [f"held {j}" for j in range(_HELD)]
        (kept / "holdout.csv").write_text("\n".join(held_lines), encoding="utf-8")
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
        "metric": metric,
        "model_under_test": _HAIKU,
        "call": call,
        "versions": [{"version": "v0", "score": 0.5, **PROMPT.as_dict(), "best": True}],
    }
    (kept / "prompts.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")

    filed = call_key_for(
        CallSettings.from_dict(call), provider="anthropic", model=_HAIKU, default_cap=64
    )

    def key(text: str) -> str:
        return _key(
            _SCOPE, _HAIKU, PROMPT, render(PROMPT.user_template, {"text": text}, ["text"]), filed
        )

    held: list[str] = []
    for j in range(_HELD):
        if j in held_missing:
            held.append(NO_REPLY)
        elif j in held_unusable:
            held.append(UNPARSEABLE)
        else:
            held.append(_flip(_held_truth(j)) if j in held_wrong else _held_truth(j))
    order = _order(n)
    asked_rows = [
        (f"comment {order[p]}", _flip(_truth(order[p])) if p in wrong else _truth(order[p]))
        for p in range(min(asked, n))
    ]
    db = run / ".iterate" / "prompt-answers.db"
    if seed is not None:
        shutil.copyfile(seed / ".iterate" / "prompt-answers.db", db)
    conn = sqlite3.connect(db)
    if seed is None:
        conn.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute(
            "CREATE TABLE answer_tokens (key TEXT PRIMARY KEY, prompt_tokens INTEGER NOT "
            "NULL, completion_tokens INTEGER NOT NULL) WITHOUT ROWID"
        )
        for table in SPEND_TABLES:
            conn.execute(table)
    for table in ("tuning_runs", "tuning_spend", "tuning_prices"):
        conn.execute(f"DELETE FROM {table}")
    pairs = [(f"held {j}", a) for j, a in enumerate(held) if a != NO_REPLY] + asked_rows
    for text, answer in pairs:
        conn.execute("INSERT OR IGNORE INTO answers VALUES (?, ?)", (key(text), answer))
        conn.execute(
            "INSERT OR IGNORE INTO answer_tokens VALUES (?, 100, ?)", (key(text), out_tokens)
        )
    conn.execute(
        "INSERT INTO tuning_runs (run, provider, model, usd_per_1m_in, usd_per_1m_out, "
        "opened_at) VALUES (?, 'anthropic', ?, 0.1, 0.5, ?)",
        (name, _HAIKU, opened),
    )
    conn.execute(
        "INSERT INTO tuning_spend (run, scope, model, requests, prompt_tokens, "
        "completion_tokens, usd) VALUES (?, ?, ?, ?, 0, 0, NULL)",
        (name, _SCOPE, _HAIKU, len(pairs)),
    )
    conn.commit()
    conn.close()

    answered = [j for j in range(_HELD) if held[j] != NO_REPLY]
    truth = [_held_truth(j) for j in answered]
    values = named(
        score(
            "classification",
            truth,
            [held[j] for j in answered],
            include=(metric,),
            open_vocabulary=True,
        ),
        metric,
        truth,
    )
    if not panel:
        values = {metric: values[metric]}
    values.update(recorded or {})
    baseline = {
        "experiment_id": "baseline",
        "metrics": {"values": values, "primary": metric, "n_samples": len(answered)},
        "artifacts": {"answers.json": json.dumps(held)},
    }
    memory = sqlite3.connect(run / ".iterate" / "memory.db")
    memory.execute(
        "CREATE TABLE runs (id TEXT PRIMARY KEY, target_name TEXT NOT NULL, baseline_json "
        "TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, stopped_because TEXT)"
    )
    memory.execute(
        "INSERT INTO runs VALUES (?, 'prompt', ?, 'now', NULL, NULL)",
        (name, json.dumps(baseline)),
    )
    memory.commit()
    memory.close()
    return run


def _three(tmp_path: Path, **kw: Any) -> list[Path]:
    """Three draws of one pair. Errors (all false positives) on the holdout, the base
    chunk, the check chunk and the fresh chunk: x 0, 0, 1, 1; y 1, 0, 0, 0; z 1, 2, 0, 0;
    tokens out a record x 30, y 20, z 10, so z serves cheapest. z's first two answers are
    x's too, in the same order: two runs at a temperature of 0 share their first calls
    without either being a copy."""
    return [
        _run(
            tmp_path,
            "x",
            wrong=_clean(100, 200, 1) | _clean(200, 300, 1),
            out_tokens=30,
            opened=1.0,
            folder=True,
            **kw,
        ),
        _run(tmp_path, "y", held_wrong={1}, out_tokens=20, opened=2.0, **kw),
        _run(
            tmp_path, "z", held_wrong={2}, wrong=_clean(0, 100, 2), out_tokens=10, opened=3.0, **kw
        ),
    ]


def _pairs(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {g["pair"]: g for g in result["pairs"]}


def _counts(found: dict[str, int]) -> tuple[int, int, int]:
    return found["pairs"], found["stay"], found["cheaper"]


def test_each_bar_and_each_tie_rule_are_counted_exactly(tmp_path: Path) -> None:
    """Six ordered pairs. The holdout: x beats y and z, which tie (z cheaper). (a) on the
    200 (x 1, y 0, z 2 errors): only z to x clears both. (b) and its stand-in (x 1, y 0,
    z 0): none clears both, but y to z ties twice and z is cheaper. (c) pooled (x 1, y 1,
    z 3): z to x; y to x ties pooled, but x is dearer."""
    result = replay_switch.replay(_three(tmp_path))
    assert (result["base_records"], result["check_records"]) == (100, 200)
    assert result["fresh_rows"] == [200, 300]
    (group,) = result["pairs"]
    assert group["runs"] == ["x", "y", "z"]
    assert group["draws"] == {"holdout": 3, "a": 3, "b": 3, "b_stand_in": 3, "c": 3}
    assert _counts(group["holdout"]) == (6, 2, 3)
    assert _counts(group["a"]) == (6, 1, 1)
    assert _counts(group["b"]) == (6, 0, 1)
    assert _counts(group["b_stand_in"]) == (6, 0, 1)
    assert _counts(group["c"]) == (6, 1, 1)
    assert result["totals"]["c"] == group["c"]
    assert result["providers"]["anthropic"]["a"] == group["a"]


@pytest.mark.parametrize(
    ("metric", "newer"),
    [("f1 of toxic", "xyz"), ("f1 of clean", "xyz"), ("f1 of toxic", "y")],
    ids=["the last label", "a picked label", "beside older runs"],
)
def test_the_replays_read_a_run_named_by_label(metric: str, newer: str, tmp_path: Path) -> None:
    """Every error in the three draws calls a clean comment toxic, so they stand in the same
    order whichever label is scored."""
    bare = _three(tmp_path / "bare")
    labelled = _three(tmp_path / "labelled", metric=metric)
    runs = [b if a.name in newer else a for a, b in zip(bare, labelled, strict=True)]

    (before,) = replay_switch.replay(bare)["pairs"]
    (now,) = replay_switch.replay(runs)["pairs"]

    assert now["runs"] == ["x", "y", "z"]
    assert now["draws"] == {"holdout": 3, "a": 3, "b": 3, "b_stand_in": 3, "c": 3}
    assert [_counts(now[bar]) for bar in now["draws"]] == [
        _counts(before[bar]) for bar in now["draws"]
    ]


def test_the_best_draw_on_the_holdout_as_incumbent_never_switches(tmp_path: Path) -> None:
    x, y, z = _three(tmp_path)
    curse = replay_switch.replay([y, z, x])["pairs"][0]["curse"]
    assert (curse["draws"], curse["incumbent"]) == (3, "x")
    assert curse["lead"] == pytest.approx(1 - (1 + 2 * 20 / 21) / 3)
    for bar in replay_switch.BARS:
        assert _counts(curse[bar]) == (2, 0, 0)


def test_a_run_seeded_from_another_cache_is_not_a_draw_of_its_copies(tmp_path: Path) -> None:
    runs = _three(tmp_path)
    seeded = _run(tmp_path, "s", call=_MEDIUM, held_wrong={4}, opened=4.0, seed=runs[0])
    runs.append(seeded)
    caches = replay_switch._caches(runs)
    copied = replay_switch.seeded(caches)
    x_keys = {
        k for (k,) in sqlite3.connect(caches[0]).execute("SELECT key FROM answers").fetchall()
    }
    assert copied[caches[3]] == x_keys
    assert copied[caches[0]] == copied[caches[1]] == copied[caches[2]] == set()
    result = replay_switch.replay(runs)
    (group,) = result["pairs"]
    assert group["runs"] == ["x", "y", "z"]
    # The copy still counts as a draw of its pair where pairs differ, and only once.
    assert len(result["real"]) == 6
    assert not any("[s]" in r["incumbent"] and "high" in r["incumbent"] for r in result["real"])


def test_draws_under_two_call_keys_are_never_paired_but_set_against_each_other(
    tmp_path: Path,
) -> None:
    """High wrong on one holdout record and one base one; medium right on the holdout and
    wrong on the same base record, every other chunk alike, and cheaper."""
    base = _clean(0, 100, 1)
    runs = [
        _run(tmp_path, "high", held_wrong={1}, wrong=base, out_tokens=30, folder=True),
        _run(tmp_path, "medium", call=_MEDIUM, wrong=base, out_tokens=10, opened=2.0),
    ]
    result = replay_switch.replay(runs)
    assert result["pairs"] == []
    assert result["totals"]["holdout"]["pairs"] == 0
    up, down = result["real"]
    assert up["incumbent"].endswith("[high]")
    assert up["switch"].endswith("[medium]")
    assert up["holdout_scores"] == pytest.approx((20 / 21, 1.0))
    verdicts = {bar: replay_switch._verdict(up[bar]) for bar in replay_switch.BARS}
    assert verdicts == {
        "holdout": "switch",
        "a": "switch on a tie",
        "b": "switch on a tie",
        "b_stand_in": "switch on a tie",
        "c": "switch",
    }
    assert {replay_switch._verdict(down[bar]) for bar in replay_switch.BARS} == {"stay"}
    text = replay_switch.table(result)
    assert "| switch | switch on a tie | switch on a tie | switch on a tie | switch |" in text


def test_with_no_answers_past_the_check_bar_b_says_it_cannot_be_measured(
    tmp_path: Path,
) -> None:
    result = replay_switch.replay(_three(tmp_path, asked=200))
    (group,) = result["pairs"]
    assert group["draws"]["b"] == 0
    assert _counts(group["b"]) == (0, 0, 0)
    assert _counts(group["b_stand_in"]) == (6, 0, 1)
    text = replay_switch.table(result)
    assert "(b): cannot be measured. No recorded cache asked the starting prompt on " in text
    assert "rows 200 to 300" in text


def test_with_no_room_for_a_fresh_chunk_bar_b_is_bar_a(tmp_path: Path) -> None:
    runs = [
        _run(tmp_path, "x", wrong=_clean(100, 200, 1), out_tokens=30, folder=True, n=250),
        _run(tmp_path, "y", held_wrong={1}, opened=2.0, n=250),
    ]
    result = replay_switch.replay(runs)
    assert (result["fresh_room"], result["fresh_rows"]) == (False, [0, 200])
    (group,) = result["pairs"]
    assert group["b"] == group["a"]
    assert "so (b) is (a) here" in replay_switch.table(result)


def test_draws_that_asked_the_base_chunk_alone_count_on_the_holdout_only(
    tmp_path: Path,
) -> None:
    result = replay_switch.replay(_three(tmp_path, asked=100))
    (group,) = result["pairs"]
    assert (group["draws"]["holdout"], group["draws"]["a"]) == (3, 0)
    assert _counts(group["holdout"]) == (6, 2, 3)
    assert _counts(group["a"]) == (0, 0, 0)
    assert group["curse"] == {}
    assert (
        "The holdout alone, with fewer than two draws of their own on the rows (a) reads"
        in replay_switch.table(result)
    )


def test_two_holdout_passes_that_left_out_different_records_are_not_compared(
    tmp_path: Path,
) -> None:
    runs = [*_three(tmp_path), _run(tmp_path, "m", held_missing={5}, opened=4.0)]
    (group,) = replay_switch.replay(runs)["pairs"]
    assert group["draws"]["holdout"] == 4
    assert group["holdout"]["pairs"] == 6


def test_the_pooled_bar_needs_the_scores_that_rebuild_the_holdout(tmp_path: Path) -> None:
    result = replay_switch.replay(_three(tmp_path, panel=False))
    (group,) = result["pairs"]
    assert _counts(group["c"]) == (0, 0, 0)
    assert _counts(group["a"]) == (6, 1, 1)
    assert "(c): cannot be measured." in replay_switch.table(result)


def test_a_holdout_whose_recorded_scores_disagree_is_left_out_of_the_pooled_bar(
    tmp_path: Path,
) -> None:
    """x's f1 recorded as another averaging would give it: its precision, recall and
    accuracy rebuild counts whose f1 is not the one recorded."""
    x = _run(tmp_path, "x", folder=True, recorded={"f1": 0.99})
    runs = [x, _run(tmp_path, "y", held_wrong={1}, opened=2.0)]
    runs.append(_run(tmp_path, "z", held_wrong={2}, opened=3.0))
    (group,) = replay_switch.replay(runs)["pairs"]
    assert group["draws"]["a"] == 3
    assert group["draws"]["c"] == 2
    assert group["c"]["pairs"] == 2


def test_the_holdout_is_rebuilt_with_the_counts_its_recorded_scores_fix(tmp_path: Path) -> None:
    runs = [
        _run(tmp_path, "u", held_wrong={1, 3}, held_unusable={0, 2}, folder=True),
    ]
    sample = replay_switch.load_sample(runs)
    judge = replay_switch.Judge(sample)
    (entry,) = replay_screen.models_of(runs, sample.data)
    ((filed, name),) = [p for p in replay_switch.pairs_of(entry, sample) if p[0] != "{}"]
    (draw,) = replay_switch.draws_of(
        entry,
        filed,
        name,
        sample,
        scores=replay_switch.recorded_scores(runs),
        copied={},
        rates=replay_switch.prices(replay_switch._caches(runs)),
    )
    rebuilt = judge.records(draw)
    assert rebuilt is not None
    truth, given = rebuilt
    assert truth.count("toxic") == 10
    assert given.count(UNPARSEABLE) == 2
    # Record 0 is toxic, 3 toxic answered clean, 1 clean answered toxic, 2 clean.
    assert sorted(zip(truth, given, strict=True)) == sorted(
        [("toxic", UNPARSEABLE), ("toxic", "clean"), ("clean", "toxic"), ("clean", UNPARSEABLE)]
        + [("toxic", "toxic")] * 8
        + [("clean", "clean")] * 18
    )
    assert judge.score(truth, given) == pytest.approx(judge.held(draw))
    assert draw.cost == pytest.approx((100 * 0.1 + 20 * 0.5) / 1e6)


def test_main_prints_the_tables_writes_the_json_and_opens_no_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import socket

    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the replay opened a socket")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    runs = _three(tmp_path / "runs")
    out = tmp_path / "replay.json"
    assert replay_switch.main([*map(str, runs), "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("Same pair, two draws or more (f1; 30 holdout records;")
    assert (
        "| anthropic claude-haiku-5-5 (effort high, up to 2,048 tokens) | 3, 3, 3, 3 |" in printed
    )
    assert (
        "| anthropic | 2 / 3 of 6 | 1 / 1 of 6 | 0 / 1 of 6 | 0 / 1 of 6 | 1 / 1 of 6 |" in printed
    )
    assert "Winner's curse" in printed
    assert json.loads(out.read_text())["totals"]["a"] == {"pairs": 6, "stay": 1, "cheaper": 1}
