"""The settings replay on a small recorded fixture: three runs that asked one model at
one setting are three draws that truly tie; how far they move from each other, how often
each win rule picks one that changes nothing, and the winner's curse. No model is
called."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from evals import replay_settings
from tests.unit.test_replay_screen import _run

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_GEMMA = {"scope": "ollama|localhost:11434", "model": "gemma4:12b"}
_HAIKU = {"scope": "anthropic|api.anthropic.com", "model": "claude-haiku-5-5"}


def _draws(tmp_path: Path) -> list[Path]:
    """Three draws of gemma4 at one setting, the first holding the session's files; two
    identical draws of Haiku 5.5, and one more run of it that only its probe asked."""
    return [
        _run(tmp_path, "a", **_GEMMA, wrong=set(), folder=True, start=0.8, tuned=0.8),
        _run(tmp_path, "b", **_GEMMA, wrong={3, 25}, folder=False, start=0.8, tuned=0.8),
        _run(tmp_path, "c", **_GEMMA, wrong={1, 4, 27}, folder=False, start=0.8, tuned=0.8),
        _run(tmp_path, "d", **_HAIKU, wrong={2}, folder=False, start=0.7, tuned=0.7),
        _run(tmp_path, "e", **_HAIKU, wrong={2}, folder=False, start=0.7, tuned=0.7),
        _run(
            tmp_path, "f", **_HAIKU, wrong=set(), folder=False, start=0, tuned=0, answered=range(1)
        ),
    ]


def test_each_cache_is_its_own_draw_never_merged(tmp_path: Path) -> None:
    runs = _draws(tmp_path)
    data = replay_settings.load_data(runs)
    gemma = next(m for m in replay_settings.models_of(runs, data) if m.model == "gemma4:12b")
    draws = replay_settings.draws_of(gemma, data)
    assert [d.run for d in draws] == ["a", "b", "c"]
    assert len({tuple(d.answers) for d in draws}) == 3


def test_the_spread_is_measured_on_the_base_sample_and_over_both_chunks(tmp_path: Path) -> None:
    result = replay_settings.replay(_draws(tmp_path))
    rows = {r["model"]: r for r in result["models"]}
    gemma = rows["ollama gemma4:12b"]
    assert gemma["draws"] == gemma["draws_both_chunks"] == 3
    assert gemma["pairs_100"] == gemma["pairs_200"] == 3
    assert gemma["spread_100_max"] > 0
    assert gemma["spread_200_max"] > 0
    haiku = rows["anthropic claude-haiku-5-5"]
    # The run its probe alone asked is no draw.
    assert haiku["runs"] == ["d", "e"]
    assert haiku["spread_100_max"] == pytest.approx(0.0)
    assert haiku["spread_200_max"] == pytest.approx(0.0)


def test_two_draws_that_answer_alike_never_give_a_false_win_under_either_rule(
    tmp_path: Path,
) -> None:
    rows = {r["model"]: r for r in replay_settings.replay(_draws(tmp_path))["models"]}
    haiku = rows["anthropic claude-haiku-5-5"]
    assert (haiku["pairs"], haiku["false_wins_a"], haiku["false_wins_b"]) == (2, 0, 0)


def test_rule_a_lets_a_better_draw_win_where_rule_b_needs_both_chunks(tmp_path: Path) -> None:
    runs = _draws(tmp_path)
    data = replay_settings.load_data(runs)
    gemma = next(m for m in replay_settings.models_of(runs, data) if m.model == "gemma4:12b")
    a, b, c = replay_settings.draws_of(gemma, data)
    asked = [int(str(row["text"]).split()[-1]) for row in data.rows]
    in_base = {3, 25} & set(asked[: data.base])
    in_check = {3, 25} & set(asked[data.base : data.check])
    # a is right everywhere: against b as the start it wins over both chunks, and under
    # rule (b) only where b is wrong on a record of each chunk.
    assert replay_settings.rule_a(b, [a], data)[0] is True
    assert replay_settings.rule_b(b, [a], data) is bool(in_base and in_check)
    # The start right everywhere is kept under both.
    assert replay_settings.rule_a(a, [b, c], data)[0] is False
    assert replay_settings.rule_b(a, [b, c], data) is False


def test_a_pool_of_every_draw_reports_each_rule_and_the_winners_curse(tmp_path: Path) -> None:
    rows = {r["model"]: r for r in replay_settings.replay(_draws(tmp_path))["models"]}
    pool = rows["ollama gemma4:12b"]["pool"]
    assert pool["draws"] == pool["starts"] == 3
    assert pool["false_wins_a"] == 2
    assert pool["winners_curse_mean"] is not None
    assert pool["winners_curse_mean"] > 0


def test_the_table_has_a_row_per_model_and_a_row_per_provider(tmp_path: Path) -> None:
    text = replay_settings.table(replay_settings.replay(_draws(tmp_path)))
    assert "| ollama gemma4:12b | 3 (3) |" in text
    assert "| anthropic claude-haiku-5-5 | 2 (2) |" in text
    assert "| provider | spread on 100, max (pairs) | spread on 200, max (pairs) |" in text
    assert "rule (a) chose the challenger" in text


def test_main_prints_the_table_and_writes_the_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    runs = _draws(tmp_path / "runs")
    out = tmp_path / "replay.json"
    assert replay_settings.main([*map(str, runs), "--json", str(out)]) == 0
    assert "Same setting, two draws" in capsys.readouterr().out
    assert json.loads(out.read_text())["pairs"] == 8


_QWEN = {"scope": "ollama|localhost:11434", "model": "qwen3:14b"}
_N = 150


def _at(*positions: int) -> set[int]:
    """The comments at these places in the session's order of _N comments."""
    from iterate.core import slices
    from tests.unit.test_replay_screen import _truth

    order = slices.slice_order([_truth(i) for i in range(_N)], kind="classification")
    return {order[p] for p in positions}


def _two_chunks(tmp_path: Path) -> list[Path]:
    """150 comments, so 100 base and 50 check, 33 and 17 of them toxic. Three draws of
    gemma4: x right on every base record and wrong on 10 check ones (3 toxic), y wrong on
    base 0 (clean) and 1 (toxic), z wrong on base 0, 1, 2 and check 100 (clean) and 101
    (toxic). Two of qwen3: one right everywhere, one wrong on base 0."""
    return [
        _run(
            tmp_path,
            "x",
            **_GEMMA,
            wrong=_at(*range(100, 110)),
            folder=True,
            start=0,
            tuned=0,
            n=_N,
        ),
        _run(tmp_path, "y", **_GEMMA, wrong=_at(0, 1), folder=False, start=0, tuned=0, n=_N),
        _run(
            tmp_path,
            "z",
            **_GEMMA,
            wrong=_at(0, 1, 2, 100, 101),
            folder=False,
            start=0,
            tuned=0,
            n=_N,
        ),
        _run(tmp_path, "q1", **_QWEN, wrong=set(), folder=False, start=0, tuned=0, n=_N),
        _run(tmp_path, "q2", **_QWEN, wrong=_at(0), folder=False, start=0, tuned=0, n=_N),
    ]


def test_each_rule_and_the_pool_are_counted_exactly_over_two_chunks(tmp_path: Path) -> None:
    """f1 on the base: x 1, y 64/66, z 64/67; over both chunks: x 94/104, y 98/100, z
    96/101. Rule (a) picks y over x, z over x and y over z; rule (b) only y over z, the one
    pair that wins each chunk alone. Every start of the pool ends at y, whose base score is
    under the pool's mean there: a winner's curse below zero."""
    result = replay_settings.replay(_two_chunks(tmp_path))
    assert (result["base_records"], result["check_records"]) == (100, 150)
    rows = {r["model"]: r for r in result["models"]}
    gemma = rows["ollama gemma4:12b"]
    assert gemma["spread_100_max"] == pytest.approx(1 - 64 / 67)
    assert gemma["spread_200_max"] == pytest.approx(98 / 100 - 94 / 104)
    assert (gemma["pairs"], gemma["false_wins_a"], gemma["false_wins_b"]) == (6, 3, 1)
    pool = gemma["pool"]
    assert (pool["false_wins_a"], pool["false_wins_b"]) == (2, 1)
    mean = (1 + 64 / 66 + 64 / 67) / 3
    assert pool["winners_curse_mean"] == pytest.approx(64 / 66 - mean)
    qwen = rows["ollama qwen3:14b"]
    assert qwen["spread_100_max"] == pytest.approx(1 - 66 / 67)
    assert qwen["spread_200_max"] == pytest.approx(1 - 100 / 101)
    assert (qwen["false_wins_a"], qwen["false_wins_b"]) == (1, 0)
    ollama = result["providers"]["ollama"]
    assert ollama["spread_100_max"] == pytest.approx(gemma["spread_100_max"])
    assert ollama["spread_200_max"] == pytest.approx(gemma["spread_200_max"])
    assert (ollama["pairs_100"], ollama["pairs_200"], ollama["a"], ollama["b"]) == (4, 4, 4, 1)
    assert (result["pairs"], result["false_wins_a"], result["false_wins_b"]) == (8, 4, 1)


def test_two_runs_of_one_model_at_two_settings_are_never_paired(tmp_path: Path) -> None:
    high = {
        "effort": "high",
        "max_tokens": 2048,
        "strict": True,
        "temperature": None,
        "thinking": "adaptive",
        "tool": "auto",
        "v": 1,
    }
    runs = [
        _run(tmp_path, "a", **_GEMMA, wrong=set(), folder=True, start=0, tuned=0),
        _run(tmp_path, "off", **_HAIKU, wrong={0, 3, 6, 9, 12}, folder=False, start=0, tuned=0),
        _run(tmp_path, "high", **_HAIKU, wrong=set(), folder=False, start=0, tuned=0, call=high),
    ]
    data = replay_settings.load_data(runs)
    haiku = next(m for m in replay_settings.models_of(runs, data) if m.model == _HAIKU["model"])
    draws = replay_settings.draws_of(haiku, data)
    assert len({d.filed for d in draws}) == 2
    result = replay_settings.replay(runs)
    assert "anthropic claude-haiku-5-5" not in {r["model"] for r in result["models"]}
    assert result["pairs"] == 0
