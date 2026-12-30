"""The settings search in a run: after the model screen on its top 2, and on a pinned run
after its probe. The starting settings the screen answered cost no call, the chosen
setting's first rank is free in the session, the choice may change the model, the money,
time and serving rules leave a setting out with its figure, the pins turn it off or cap
it, Ctrl-C writes nothing, and prompts.yaml, the lines and the opening cell say what was
chosen.

Every provider is the fixtures' (tests/fixtures/screen); every model under test is a
fake client per (model, setting) that reads the record it is asked."""

from __future__ import annotations

import dataclasses
import re
import sqlite3
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from iterate.core import settings_search, tuning
from iterate.core.call_settings import label
from tests.unit.test_cli_run import _REAL_PROBE, _plain
from tests.unit.test_cli_screen import _screened, _stopped
from tests.unit.test_cli_screen_choice import _Reader, _run, _yaml

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_CLAUDE = {"ANTHROPIC_API_KEY": "sk-ant"}
_PAIR = [
    *["--providers", "anthropic", "--tuning-budget", "50"],
    *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
]
_HAIKU = ["--target-backend", "anthropic", "--target-model", "claude-haiku-5-5"]
_MEDIOCRE = (3, 6, 9, 12)


class _PerSetting:
    """Every model under test the run builds, one client per (model, setting label),
    the same client each time it is built: ``clients`` names some, the rest get four of
    the first 15 records wrong, in 33 tokens."""

    def __init__(self, **clients: Any) -> None:
        self.clients: dict[str, Any] = dict(clients)
        self.built: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def __call__(self, backend: str, *, model: str, api_key: str | None, **kw: Any) -> Any:
        settings = kw.get("settings")
        key = f"{model}/{label(settings) if settings is not None else 'none'}"
        with self._lock:
            self.built.append((model, key))
            if key not in self.clients:
                self.clients[key] = _Reader(model, wrong=_MEDIOCRE)
            return self.clients[key]

    def calls(self, key: str) -> int:
        found = self.clients.get(key)
        return int(found.calls) if found is not None else 0


def _searched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    models: _PerSetting,
    *,
    rows: int = 150,
    real_probe: bool = False,
    env: dict[str, str] | None = None,
    **stub: Any,
) -> tuple[Any, dict[str, Any], str]:
    if real_probe:
        monkeypatch.setattr(cli_module, "_probe_target", _REAL_PROBE)
    return _run(
        tmp_path,
        monkeypatch,
        extra,
        models=models,  # type: ignore[arg-type]
        env=env or _CLAUDE,
        rows=rows,
        **stub,
    )


def _run_row(tmp_path: Path, *columns: str) -> tuple[Any, ...]:
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        found = conn.execute(f"SELECT {', '.join(columns)} FROM tuning_runs").fetchone()
    finally:
        conn.close()
    return tuple(found)


# ─── after the model screen ──────────────────────────────────────────────────


def test_the_top_2s_settings_are_searched_and_the_starting_ones_cost_no_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6, 9)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3,)),
        }
    )
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    # The screen asked each starting setting its probe, its 99 and the 20 check rows; the
    # search asked them nothing more.
    assert models.calls("claude-haiku-5-5/thinking off") == 1 + 99 + 20
    assert models.calls("claude-sonnet-5-5/between tool calls") == 1 + 99 + 20
    assert (
        "settings search of anthropic claude-sonnet-5-5 (between tool calls) on the first 100 "
        "records: answered by the model screen, no call"
    ) in text
    assert (
        "settings search: 10 settings of anthropic claude-sonnet-5-5 and claude-haiku-5-5" in text
    )
    for key in ("claude-haiku-5-5/effort low", "claude-sonnet-5-5/effort high"):
        # Its probe and the rest of the base sample, and the check rows in the top 2.
        assert models.calls(key) in (1 + 99, 1 + 99 + 20)


def test_the_search_can_choose_the_screens_runner_up_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrong = (3, 6, 9, 12, 15)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=wrong),
            **{
                f"claude-haiku-5-5/effort {e}": _Reader("claude-haiku-5-5", wrong=(3,))
                for e in ("low", "medium", "high")
            },
            **{
                f"claude-sonnet-5-5/{s}": _Reader("claude-sonnet-5-5", wrong=wrong)
                for s in (
                    "between tool calls, effort low",
                    "between tool calls, effort medium",
                    "effort low",
                    "effort high",
                )
            },
            "claude-sonnet-5-5/effort medium": _Reader("claude-sonnet-5-5"),
        }
    )
    result, built, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    # Haiku 5.5 was screened twice, thinking off and at effort low, which tie: the one
    # ranked first is chosen and named with its setting.
    assert "chosen: anthropic claude-haiku-5-5 (thinking off), " in text
    assert (
        "the settings search chose anthropic claude-sonnet-5-5 (effort medium) over the model "
        "screen's anthropic claude-haiku-5-5"
    ) in text
    kept = _yaml(tmp_path)
    assert kept["settings"]["model_changed"] is True
    assert kept["settings"]["chosen"]["model"] == "claude-sonnet-5-5"
    assert kept["screen"]["ranked"][0]["model"] == "claude-haiku-5-5"
    assert kept["screen"]["ranked"][0]["label"] == "thinking off"
    assert kept["model_under_test"] == "claude-sonnet-5-5"
    assert kept["call"]["effort"] == "medium"
    assert built["loop"]["target"].name == "prompt anthropic/claude-sonnet-5-5"
    # The screen's record keeps the screen's own choice; the settings block says where
    # the search went from it.
    assert kept["screen"]["chosen"] == "anthropic claude-haiku-5-5 (thinking off)"
    assert kept["screen"]["top_2"] == [
        "anthropic claude-haiku-5-5 (thinking off)",
        "anthropic claude-sonnet-5-5",
    ]
    assert "anthropic claude-haiku-5-5 (thinking off): 0.9846" in text
    assert "anthropic claude-sonnet-5-5: 0.9355" in text
    board = text[text.index("model screen, ") :]
    assert board.index("(chosen)") < board.index("anthropic claude-sonnet-5-5: 0.9355")
    # Haiku's other settings were searched before Sonnet was chosen.
    assert "to probe, screen and search 1 other model before this one was chosen" in text
    tried = {t["label"]: t for t in kept["settings"]["tried"] if t["from_screen"]}
    assert {t["spent"]["usd"] for t in tried.values()} == {0.0}


def test_the_choice_line_names_the_setting_its_scores_the_runner_up_and_the_spread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6, 9)),
        }
    )
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert (
        "settings: chosen anthropic claude-haiku-5-5 (effort low), thinks first at effort low, "
        "up to 512 tokens: 0.9846 on the first 100 records and 0.9873 over both chunks; "
        "runner-up anthropic claude-haiku-5-5 (thinking off), 0.9688 on the first 100 records "
        "and 0.9744 over both chunks; a setting of anthropic moved from itself"
    ) in text
    assert (
        "a setting of anthropic moved from itself by up to 0.039 f1 on 100 tweet_irony records "
        "(4 pairs) and 0.002 on 200 (1 pair), on recorded runs that asked one setting twice, "
        "replayed free"
    ) in text
    assert "serving the starting prompt a month at 1,000 requests an hour: anthropic " in text
    assert "no --serving-budget: --serving-budget " in text
    assert "settings search, f1 of toxic on the 100 of the first 100 training records" in text


def test_prompts_yaml_keeps_the_settings_block_after_the_screen_and_call_is_the_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort medium": _Reader("claude-haiku-5-5"),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6, 9)),
        }
    )
    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    kept = _yaml(tmp_path)
    keys = list(kept)
    assert keys.index("screen") < keys.index("settings") < keys.index("versions")
    block = kept["settings"]
    assert block["searched"] == ["anthropic claude-haiku-5-5", "anthropic claude-sonnet-5-5"]
    assert block["pinned"] == {"effort": None, "max_tokens": None}
    assert (block["base_records"], block["check_records"]) == (100, 120)
    assert block["chosen"]["label"] == "effort medium"
    assert block["chosen"]["settings"] == kept["call"]
    assert block["same_setting_spread"]["on_100_records"] == pytest.approx(0.039)
    assert block["same_setting_spread"]["metric"] == "f1"
    tried = {f"{t['model']} ({t['label']})": t for t in block["tried"]}
    assert tried["claude-haiku-5-5 (thinking off)"]["from_screen"] is True
    assert tried["claude-haiku-5-5 (thinking off)"]["spent"]["calls"] == 0
    medium = tried["claude-haiku-5-5 (effort medium)"]
    assert medium["from_screen"] is False
    assert medium["spent"]["calls"] == 1 + 99 + 20
    assert medium["tokens_out_per_record"] == pytest.approx(33.0)
    assert medium["score_both_chunks"] is not None
    assert medium["serving_usd_per_month"] is not None
    assert block["left_out"] == []
    assert block["spent"]["calls"] > 0
    assert "the settings search among them" in kept["tuning"]["counts"]


def test_the_notice_says_the_top_2_get_the_same_records_again_at_each_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, _PerSetting())
    _screened(result, tmp_path)
    assert (
        "the top 2 get 20 more each; the top 2 models get the same records again at each "
        "setting the settings search tries, the label never sent"
    ) in text


def test_the_chosen_model_is_marked_so_its_average_counts_only_the_chosen_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, _PerSetting())
    _screened(result, tmp_path)
    marked, model = _run_row(tmp_path, "mark_requests", "model")
    assert marked is not None
    assert marked > 0
    assert model == "claude-haiku-5-5"


def test_a_screen_whose_top_2_take_one_setting_has_no_search_no_mark_and_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama", "--target-model", "gemma4:12b,qwen3:14b"],
        models=_PerSetting(),  # type: ignore[arg-type]
    )
    _screened(result, tmp_path)
    assert (
        "settings search: neither of the top 2 takes a setting but the one it starts at, so "
        "there is none to search"
    ) in text
    assert "settings search:" not in text.replace(
        "settings search: neither of the top 2", "neither of the top 2"
    )
    assert _run_row(tmp_path, "mark_requests") == (None,)
    assert "settings" not in _yaml(tmp_path)


def test_the_chosen_settings_first_rank_is_free_in_the_real_opening_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import codegen
    from iterate.core.prompt_runtime import TUNING_RUN_ENV
    from iterate.schemas.experiment import Candidate
    from tests.unit.prompt_fixtures import keep_import_hooks

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort medium": _Reader("claude-haiku-5-5"),
        }
    )
    handed: dict[str, bytes] = {}
    preambles: list[str] = []

    def keep_inputs(target: Any) -> None:
        job = target.build_code_job(
            Candidate(description="x", changes={"code": "pass"}, rationale="r")
        )
        handed.update(job.inputs)
        preambles.append(target.session_preamble())

    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models, on_target=keep_inputs)
    _screened(result, tmp_path)
    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in handed.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    keep_import_hooks(monkeypatch)
    printed: list[str] = []
    ns: dict[str, Any] = {"print": lambda *a, **k: printed.append(" ".join(map(str, a)))}
    exec(preambles[0], ns)
    chosen = models.clients["claude-haiku-5-5/effort medium"]
    calls, built = chosen.calls, len(models.built)

    score = ns["rank"](ns["BASE"])

    assert score == pytest.approx(1.0)
    assert (chosen.calls, len(models.built)) == (calls, built)
    assert (
        "settings: thinks first at effort medium, up to 1,024 tokens (chosen by the settings "
        "search)"
    ) in printed
    assert preambles[0] != codegen.prompt_session_preamble()


def test_the_delivered_notebook_runs_all_from_the_cache_at_the_chosen_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run All on the delivered files asks the holdout at the setting meta.json names,
    the one chosen, and with every answer cached it makes no call and scores the same."""
    import pandas as pd

    from iterate.core import codegen
    from iterate.core.prompt_runtime import TUNING_RUN_ENV
    from iterate.schemas.experiment import Candidate
    from tests.unit.prompt_fixtures import keep_import_hooks

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort high": _Reader("claude-haiku-5-5"),
        }
    )
    handed: dict[str, bytes] = {}
    preambles: list[str] = []

    def keep_inputs(target: Any) -> None:
        job = target.build_code_job(
            Candidate(description="x", changes={"code": "pass"}, rationale="r")
        )
        handed.update(job.inputs)
        preambles.append(target.session_preamble())

    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models, on_target=keep_inputs)
    _screened(result, tmp_path)
    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in handed.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    keep_import_hooks(monkeypatch)
    ns: dict[str, Any] = {"print": lambda *a, **k: None}
    exec(preambles[0], ns)
    first = ns["submit"](ns["BASE"])
    chosen = models.clients["claude-haiku-5-5/effort high"]
    calls, built = chosen.calls, len(models.built)

    again: dict[str, Any] = {"print": lambda *a, **k: None}
    exec(preambles[0], again)
    second = again["submit"](again["BASE"])

    assert (chosen.calls, len(models.built)) == (calls, built)
    assert second == first
    predicted = pd.read_csv(folder / codegen.PREDICTIONS_CSV, header=None)[0].tolist()
    assert predicted == second


# ─── money and time per setting ──────────────────────────────────────────────


class _Verbose(_Reader):
    """A model that writes ``out`` tokens a call at every setting it is built at."""

    def __init__(self, model: str, out: int) -> None:
        super().__init__(model)
        self.usage = (120, out)


def test_the_dearest_settings_the_money_left_cannot_carry_are_left_out_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.5 pinned with $3: its starting setting is carried, and its levels are
    reckoned at 128 tokens out at low, doubling per level, so high and medium, the
    dearest, are left out before their probes, each with what it needs."""
    models = _PerSetting()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "anthropic", "--target-model", "claude-sonnet-5-5"],
            *["--tuning-budget", "3"],
        ],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    block = _yaml(tmp_path)["settings"]
    left = {row["label"]: row["why"] for row in block["left_out"]}
    assert set(left) == {"effort high", "effort medium", "between tool calls, effort medium"}
    for why in left.values():
        assert why.startswith("needs about $")
        assert why.endswith("what is left of your --tuning-budget of $3 cannot carry it")
    assert models.calls("claude-sonnet-5-5/effort high") == 0
    assert "settings search: anthropic claude-sonnet-5-5 (effort high) left out: needs about $" in (
        text
    )
    assert {t["label"] for t in block["tried"]} == {
        "between tool calls",
        "between tool calls, effort low",
        "effort low",
    }


def test_a_setting_its_probe_prices_past_what_is_left_is_left_out_after_its_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(**{"claude-sonnet-5-5/effort low": _Verbose("claude-sonnet-5-5", 500)})
    result, _, _ = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "anthropic", "--target-model", "claude-sonnet-5-5"],
            *["--tuning-budget", "3"],
        ],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    left = {row["label"]: row["why"] for row in _yaml(tmp_path)["settings"]["left_out"]}
    assert left["effort low"].startswith(
        "were it chosen, what is left of your --tuning-budget of $3 would not carry its "
        "baseline and first experiment at its own price: a --tuning-budget of about $"
    )
    assert models.calls("claude-sonnet-5-5/effort low") == 1


def test_a_slow_setting_of_a_free_model_is_left_out_by_the_time_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ollama's qwen3 with thinking on is far slower than with it off: one experiment
    would pass a session's 30 minutes, so it is left out with its figure."""
    import time

    from iterate.core import codegen

    monkeypatch.setattr(
        "iterate.llm.factory._ollama_show",
        lambda host, model, timeout: {"thinking": {"values": [True, False], "default": True}},
    )
    monkeypatch.setattr(codegen, "PROMPT_SESSION_SECONDS", 2.0)

    class _Slow(_Reader):
        def chat(self, messages: Any, **kw: Any) -> Any:
            time.sleep(0.01)
            return super().chat(messages, **kw)

    models = _PerSetting(**{"qwen3:14b/thinking on": _Slow("qwen3:14b")})
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        ["--target-model", "qwen3:14b", "--target-backend", "ollama"],
        models,
        real_probe=True,
        env={},
    )
    assert result.exit_code == 0, result.output
    assert "settings search: ollama qwen3:14b (thinking on) left out:" not in text
    kept = _yaml(tmp_path)["settings"]
    (left,) = kept["left_out"]
    assert left["label"] == "thinking on"
    assert left["why"].startswith("at about ")
    assert "minutes of a session" in left["why"]
    assert kept["chosen"]["label"] == "thinking off"
    assert models.calls("qwen3:14b/thinking on") == 1


def test_a_setting_over_the_serving_budget_is_left_out_with_its_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(**{"claude-haiku-5-5/effort high": _Verbose("claude-haiku-5-5", 1500)})
    result, _, _ = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    left = {row["label"]: row["why"] for row in _yaml(tmp_path)["settings"]["left_out"]}
    assert left["effort high"] == (
        "serves for about $556.26 a month at 1,000 requests an hour at the tokens its pass "
        "averaged a record, above your --serving-budget of $100"
    )
    # Its probe and the other 99 records of its first pass; never the check rows.
    assert models.calls("claude-haiku-5-5/effort high") == 1 + 99


def _one_call_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every pass the run asks sends one call at a time, so the cap has every earlier
    reply's bill before it sends the next: where replies bill past their room, the money
    runs out at the same call every run, not at however many were in flight."""
    from iterate.core import prompt_runtime

    real = prompt_runtime.make_ask

    def make_ask(**kw: Any) -> Any:
        return real(**{**kw, "max_workers": 1})

    monkeypatch.setattr(prompt_runtime, "make_ask", make_ask)


def _billed(
    out: int,
    *,
    later: int,
    wrong: tuple[int, ...] = _MEDIOCRE,
    tokens_in: int = 120,
    later_in: int = 120,
) -> _Reader:
    """Haiku 5.5 billed ``tokens_in`` in and ``out`` out on its probe, then ``later_in``
    in and ``later`` out."""
    reader = _Reader("claude-haiku-5-5", wrong=wrong, later=(later_in, later))
    reader.usage = (tokens_in, out)
    return reader


def test_a_setting_whose_probe_serves_over_the_budget_and_its_pass_under_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low's probe wrote 400 tokens, $154.76 a month at 1,000 requests an hour,
    over $100; its pass averaged 33.7 a record, $21.06. It stays in, wins, and every
    serving figure the search prints and records for it is its pass's."""
    models = _PerSetting(**{"claude-haiku-5-5/effort low": _billed(400, later=30, wrong=())})
    result, built, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert "probe of anthropic claude-haiku-5-5 (effort low): 1 call on a training record, 400" in (
        text
    )
    assert "(effort low) left out" not in text
    assert "$154.76" not in text
    assert built["settings"].effort == "low"
    assert (
        "serving the starting prompt a month at 1,000 requests an hour: anthropic "
        "claude-haiku-5-5 (effort low) about $21.06, "
    ) in text
    assert re.search(
        r"anthropic claude-haiku-5-5 \(effort low\): 1\.0000, 1\.0000 both chunks on 120 "
        r"records; 120 calls, \$[\d.]+; 34 tokens out a record; serves for about \$21\.06 a "
        r"month \(chosen\)",
        text,
    )
    block = _yaml(tmp_path)["settings"]
    assert block["chosen"]["label"] == "effort low"
    (low,) = [row for row in block["tried"] if row["label"] == "effort low"]
    assert low["serving_usd_per_month"] == pytest.approx(21.06)
    assert low["tokens_out_per_record"] == pytest.approx(33.7)


def test_the_runner_up_is_priced_from_its_pass_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort medium's probe wrote 400 tokens, $154.76 a month, over $100, and its pass
    33.7 a record, $21.06: it stays in, ranks second behind effort low, and the choice
    line, the board and the record price it from its pass."""
    models = _PerSetting(
        **{
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5"),
            "claude-haiku-5-5/effort medium": _billed(400, later=30, wrong=(3,)),
        }
    )
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert "settings: chosen anthropic claude-haiku-5-5 (effort low)" in text
    assert "; runner-up anthropic claude-haiku-5-5 (effort medium), 0.9846 on the first 100" in text
    assert (
        "serving the starting prompt a month at 1,000 requests an hour: anthropic "
        "claude-haiku-5-5 (effort low) about $20.80, anthropic claude-haiku-5-5 (effort medium) "
        "about $21.06. "
    ) in text
    assert re.search(
        r"anthropic claude-haiku-5-5 \(effort medium\): 0\.9846, [^;]*; 120 calls, \$[\d.]+; 34 "
        r"tokens out a record; serves for about \$21\.06 a month",
        text,
    )
    assert "$154.76" not in text
    (medium,) = [t for t in _yaml(tmp_path)["settings"]["tried"] if t["label"] == "effort medium"]
    assert medium["serving_usd_per_month"] == pytest.approx(21.06)


def test_a_setting_whose_probe_serves_under_the_budget_and_its_pass_over_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort medium's probe wrote 30 tokens and its pass 891.3 a record: left out after
    its pass, before the check rows, with its pass's figure, $334.08 a month."""
    models = _PerSetting(**{"claude-haiku-5-5/effort medium": _billed(30, later=900)})
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    why = (
        "serves for about $334.08 a month at 1,000 requests an hour at the tokens its pass "
        "averaged a record, above your --serving-budget of $100"
    )
    assert (
        "settings search of anthropic claude-haiku-5-5 (effort medium) on the first 100 "
        "records: 99 calls, "
    ) in text
    assert f"; left out: {why}" in text
    assert "(effort medium) left out at its probe" not in text
    block = _yaml(tmp_path)["settings"]
    left = {row["label"]: row["why"] for row in block["left_out"]}
    assert left["effort medium"] == why
    assert models.calls("claude-haiku-5-5/effort medium") == 1 + 99
    assert (
        "where its first pass, at the tokens it averaged a record, serves above the serving budget"
    ) in block["rule"]


def test_a_starting_setting_whose_pass_serves_over_the_budget_ranks_behind_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setting a model starts at is never left out by the wall: thinking off, the
    best score, priced at $156.67 a month from its pass where its probe said $20.80,
    stays in behind every setting under $100 and is asked no check row. effort low is
    chosen, and the lines and prompts.yaml say why."""
    start = _billed(33, later=33, wrong=(), later_in=2000)
    models = _PerSetting(**{"claude-haiku-5-5/thinking off": start})
    result, built, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert re.search(
        r"settings search of anthropic claude-haiku-5-5 \(thinking off\) on the first 100 "
        r"records: 99 calls, \$[\d.]+; serves for about \$156\.67 a month at 1,000 requests an "
        r"hour at the tokens its pass averaged a record, above your --serving-budget of \$100; "
        r"it stays in as the setting its model starts at, ranked behind every setting under it",
        text,
    )
    assert models.calls("claude-haiku-5-5/thinking off") == 1 + 99
    assert "settings: chosen anthropic claude-haiku-5-5 (effort low)" in text
    assert (
        "Chosen on score among the settings under your --serving-budget: cost only breaks a "
        "tie. anthropic claude-haiku-5-5 (thinking off) serves above your --serving-budget at "
        "its pass, so it ranks behind every setting under it"
    ) in text
    assert "the baseline alone" not in text
    assert built["settings"].effort == "low"
    block = _yaml(tmp_path)["settings"]
    assert block["chosen"]["label"] == "effort low"
    last = block["tried"][-1]
    assert last["label"] == "thinking off"
    assert last["serving_usd_per_month"] == pytest.approx(156.67)
    assert "it ranks behind every setting under it" in block["rule"]


def test_a_pinned_run_whose_starting_probe_serves_over_the_budget_is_searched_at_its_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """thinking off's probe read 8,000 tokens, $594.95 a month over $100, and its pass
    averaged 198.8, $25.46. The search runs, prices it from its pass, chooses it, and the
    run's own check of the baseline reads that pass, so the run goes on."""
    models = _PerSetting(
        **{"claude-haiku-5-5/thinking off": _billed(30, later=30, wrong=(), tokens_in=8000)}
    )
    result, built, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert "the baseline alone" not in text
    assert "$594.95" not in text
    assert models.calls("claude-haiku-5-5/effort low") > 0
    assert "settings: chosen anthropic claude-haiku-5-5 (thinking off)" in text
    assert "anthropic claude-haiku-5-5 (thinking off) about $25.46" in text
    assert built["settings"].thinking == "disabled"


def test_a_pinned_search_that_stands_checks_the_baseline_at_the_starting_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same start, where every other setting serves over $100 at its pass: the
    search stands at thinking off, and the run's check reads its pass, $25.46, not its
    probe's $594.95."""
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _billed(30, later=30, wrong=(), tokens_in=8000),
            **{
                f"claude-haiku-5-5/effort {level}": _billed(30, later=1500)
                for level in ("low", "medium", "high")
            },
        }
    )
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert (
        "settings search: every other setting was left out, so anthropic claude-haiku-5-5 goes "
        "on at the setting it starts at"
    ) in text
    assert "the baseline alone" not in text
    assert "$594.95" not in text


def test_a_setting_left_out_after_a_pass_the_cache_answered_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live run of Dec 11 on a cache an earlier run filled: effort high's pass came
    whole from the cache and served over the budget, and its line said it was left out
    at its probe. The second run here asks nothing and says where it was left out."""
    from iterate.config import get_settings
    from tests.unit.test_cli_run import app, runner

    models = _PerSetting(**{"claude-haiku-5-5/effort high": _billed(30, later=1500)})
    first, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert first.exit_code == 0, first.output
    asked = models.calls("claude-haiku-5-5/effort high")
    assert asked >= 1 + 99
    get_settings.cache_clear()
    try:
        again = runner.invoke(
            app,
            [
                "run",
                *["--data", "eval.csv", "--target", "label", "--metric", "f1"],
                *["--task", "say whether the comment is toxic"],
                *["--no-research", "--plain", "--fresh", "--memory", str(tmp_path / "m.db")],
                *[*_HAIKU, "--tuning-budget", "2", "--serving-budget", "100"],
            ],
        )
    finally:
        get_settings.cache_clear()
    assert again.exit_code == 0, again.output
    text = _plain(again.output)
    assert models.calls("claude-haiku-5-5/effort high") == asked
    assert (
        "settings search of anthropic claude-haiku-5-5 (effort high) on the first 100 records: "
        "answered from the cache, no call; left out: serves for about $550.89 a month at 1,000 "
        "requests an hour at the tokens its pass averaged a record, above your "
        "--serving-budget of $100"
    ) in text
    assert "(effort high) left out at its probe" not in text


def test_a_thinking_entrant_whose_probe_serves_over_the_budget_is_screened_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5's effort low, the model screen's thinking entrant, read 8,000 tokens on
    its probe, $594.95 a month over $500, and averaged 198.8 in its pass, $25.46. The
    screen keeps it, the search chooses it, and the run's own check of the baseline reads
    its pass, so the run goes on. The session's wall sizes an experiment that served no
    measured holdout record from that pass too."""
    sized: list[Any] = []
    real = cli_module._facts_of

    def facts_of(**kw: Any) -> Any:
        if "probe" in kw:
            sized.append(kw["probe"])
        return real(**kw)

    monkeypatch.setattr(cli_module, "_facts_of", facts_of)
    models = _PerSetting(
        **{"claude-haiku-5-5/effort low": _billed(30, later=30, wrong=(), tokens_in=8000)}
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_PAIR, "--serving-budget", "500"], models
    )
    assert result.exit_code == 0, result.output
    (probe,) = sized
    assert probe.tokens_in == pytest.approx(198.8)
    assert probe.source == "the chosen setting's pass on 100 training records"
    assert "left out by its probe: anthropic claude-haiku-5-5 (effort low)" not in text
    assert (
        "screen of anthropic claude-haiku-5-5 (effort low) on the first 100 records: 99 calls, "
    ) in text
    assert "$594.95" not in text
    assert "settings: chosen anthropic claude-haiku-5-5 (effort low)" in text
    assert (
        "serving the starting prompt a month at 1,000 requests an hour: anthropic "
        "claude-haiku-5-5 (effort low) about $25.46, "
    ) in text
    assert built["settings"].effort == "low"
    data = _yaml(tmp_path)
    assert data["call"]["effort"] == "low"
    _assert_v0_serves_at_the_pass(data)


def _assert_v0_serves_at_the_pass(data: dict[str, Any]) -> None:
    """prompts.yaml's v0 is priced from effort low's pass, as the run's check was, not
    from its probe's 8,000 tokens."""
    served = data["versions"][0]["serving"]
    assert served["usd_per_month"] == pytest.approx(25.46)
    assert "from the chosen setting's pass on 100 training records" in served["basis"][0]
    assert "probe" not in served["basis"][0]


def test_a_starting_setting_the_search_chose_after_a_screen_is_priced_at_its_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5's thinking off, right on every record, read 120 tokens on its probe and
    averaged 1,981 a record in its screen pass: the search chooses it, and prompts.yaml's
    v0 is priced from that pass, as the settings choice line is, not from its probe."""
    models = _PerSetting(
        **{"claude-haiku-5-5/thinking off": _billed(33, later=33, wrong=(), later_in=2000)}
    )
    result, _, text = _searched(tmp_path, monkeypatch, [*_PAIR, "--serving-budget", "500"], models)
    assert result.exit_code == 0, result.output
    assert "settings: chosen anthropic claude-haiku-5-5 (thinking off)" in text
    assert (
        "serving the starting prompt a month at 1,000 requests an hour: anthropic "
        "claude-haiku-5-5 (thinking off) about $156.67, "
    ) in text
    served = _yaml(tmp_path)["versions"][0]["serving"]
    assert served["usd_per_month"] == pytest.approx(156.67)
    assert "from the chosen setting's pass on 100 training records" in served["basis"][0]


def test_a_thinking_entrant_the_screen_chose_with_no_search_after_goes_on_at_its_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same entrant, where Sonnet's dear reply spends the screen's money so no search
    follows: the screen chooses it, and the run's check of the baseline reads its pass."""
    _one_call_at_a_time(monkeypatch)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _billed(30, later=30, wrong=(), tokens_in=8000),
            # $3 a reply: the cap stops Sonnet's pass after one, and the $1.99 left carries
            # effort low's baseline and first experiment, about $1.01 at its probe's size.
            "claude-sonnet-5-5/between tool calls": _Reader(
                "claude-sonnet-5-5", later=(120, 300000)
            ),
        }
    )
    result, built, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "5", "--serving-budget", "500"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        models,
    )
    assert result.exit_code == 0, result.output
    assert "settings search: off, the tuning budget ran out during the model screen" in text
    assert "settings search of" not in text
    assert "settings: chosen" not in text
    assert "chosen: anthropic claude-haiku-5-5 (effort low), 1.0000 on the first 100" in text
    assert "anthropic claude-haiku-5-5 (effort low) about $25.46" in text
    assert "$594.95" not in text
    assert built["settings"].effort == "low"
    _assert_v0_serves_at_the_pass(_yaml(tmp_path))


# ─── a pinned run ────────────────────────────────────────────────────────────


def test_a_pinned_paid_run_with_a_budget_searches_its_model_after_its_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5"),
        }
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "settings search: 4 settings of anthropic claude-haiku-5-5 on the same 100 records" in text
    )
    assert built["settings"].effort == "low"
    kept = _yaml(tmp_path)
    assert kept["call"]["effort"] == "low"
    assert kept["settings"]["model_changed"] is False
    assert kept["settings"]["chosen"]["label"] == "effort low"
    # The starting setting's pass is paid here: there was no screen.
    assert models.calls("claude-haiku-5-5/thinking off") == 1 + 99 + 20
    assert _run_row(tmp_path, "mark_requests")[0] is not None


def test_a_pinned_paid_run_with_no_budget_gets_its_line_and_no_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, text = _searched(tmp_path, monkeypatch, _HAIKU, models, real_probe=True)
    assert result.exit_code == 0, result.output
    assert (
        "settings search: off. claude-haiku-5-5 takes up to 6 settings; on a paid model the "
        "search runs only under --tuning-budget, which bounds what it spends, so pass one to "
        "search them"
    ) in text
    assert [key for _, key in models.built] == ["claude-haiku-5-5/thinking off"]
    assert "settings" not in _yaml(tmp_path)


def test_target_effort_turns_the_search_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--target-effort", "medium"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert "settings search" not in text
    assert {key for _, key in models.built} == {"claude-haiku-5-5/effort medium"}
    assert _run_row(tmp_path, "mark_requests") == (None,)


def test_target_effort_turns_the_search_off_after_a_screen_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, text = _searched(tmp_path, monkeypatch, [*_PAIR, "--target-effort", "low"], models)
    _screened(result, tmp_path)
    assert "settings search" not in text
    assert {key.split("/")[1] for _, key in models.built} == {"effort low"}


def test_target_max_tokens_caps_every_setting_the_search_tries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, _ = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--target-max-tokens", "700"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    sent = {r.get("max_tokens") for c in models.clients.values() for r in c.requests}
    assert sent == {700}
    block = _yaml(tmp_path)["settings"]
    assert block["pinned"] == {"effort": None, "max_tokens": 700}
    assert {t["settings"]["max_tokens"] for t in block["tried"]} == {700}


def test_a_probe_cut_at_its_levels_room_is_asked_once_more_at_four_times_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Fills(_Reader):
        """Writes all of a cap up to 1,024, and 1,500 tokens with more room."""

        def chat(self, messages: Any, **kw: Any) -> Any:
            cap = int(kw.get("max_tokens") or 0)
            self.usage = (120, cap if cap <= 1024 else 1500)
            return super().chat(messages, **kw)

    models = _PerSetting(**{"claude-haiku-5-5/effort medium": _Fills("claude-haiku-5-5")})
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "probe of anthropic claude-haiku-5-5 (effort medium): it wrote all 1,024 tokens it is "
        "allowed, so it is asked once more with room for 4,096"
    ) in text
    caps = [r["max_tokens"] for r in models.clients["claude-haiku-5-5/effort medium"].requests]
    assert caps[:2] == [1024, 4096]
    assert set(caps[2:]) == {4096}
    tried = {t["label"]: t for t in _yaml(tmp_path)["settings"]["tried"]}
    assert tried["effort medium"]["settings"]["max_tokens"] == 4096


def test_a_setting_cut_again_is_left_out_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _AlwaysFills(_Reader):
        def chat(self, messages: Any, **kw: Any) -> Any:
            self.usage = (120, int(kw.get("max_tokens") or 0))
            return super().chat(messages, **kw)

    models = _PerSetting(**{"claude-haiku-5-5/effort high": _AlwaysFills("claude-haiku-5-5")})
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    block = _yaml(tmp_path)["settings"]
    left = {row["label"]: row["why"] for row in block["left_out"]}
    assert left == {
        "effort high": (
            "it thinks past the room iterate gives: its probe was cut at 2,048 tokens and "
            "again at 8,192"
        )
    }
    assert {t["label"] for t in block["tried"]} == {"thinking off", "effort low", "effort medium"}
    assert models.calls("claude-haiku-5-5/effort high") == 2


def test_the_ollama_default_never_searches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "iterate.llm.factory._ollama_show",
        lambda host, model, timeout: {"capabilities": ["completion", "tools", "thinking"]},
    )
    monkeypatch.setattr(
        "iterate.llm.factory.ollama_thinks",
        lambda *args, **kwargs: pytest.fail("the Ollama default asks for no model's settings"),
    )
    result, _, text = _searched(
        tmp_path, monkeypatch, ["--model", "gemma4:12b"], _PerSetting(), real_probe=True, env={}
    )
    assert result.exit_code == 0, result.output
    assert "settings search" not in text


# ─── Ctrl-C ──────────────────────────────────────────────────────────────────


class _Interrupts(_Reader):
    def chat(self, messages: Any, **kw: Any) -> Any:
        raise KeyboardInterrupt


def test_ctrl_c_in_the_search_after_a_screen_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # effort low is the model screen's own; effort medium is the search's first new one.
    models = _PerSetting(**{"claude-haiku-5-5/effort medium": _Interrupts("claude-haiku-5-5")})
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    assert result.exit_code == 130
    _stopped(result, tmp_path)
    assert (
        "stopped by hand during the settings search; nothing was written. The probes, the "
        "screen and the settings search made "
    ) in text
    assert _run_row(tmp_path, "stopped_code")[0] == "stopped_by_user"


def test_ctrl_c_in_the_search_on_a_pinned_run_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(**{"claude-haiku-5-5/effort medium": _Interrupts("claude-haiku-5-5")})
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 130
    _stopped(result, tmp_path)
    assert (
        "stopped by hand during the settings search; nothing was written. The probe and the "
        "settings search made "
    ) in text
    assert _run_row(tmp_path, "stopped_code")[0] == "stopped_by_user"


# ─── the help ────────────────────────────────────────────────────────────────


def test_the_flag_help_says_each_pin_takes_its_setting_out_of_the_search() -> None:
    import inspect

    source = inspect.getsource(cli_module.run)
    assert "Pins it, out of the settings search: every setting it tries is sent with this room" in (
        " ".join(source.replace('"', "").split())
    )
    assert "Pins it, out of the settings search, which then does not run" in " ".join(
        source.replace('"', "").split()
    )


# ─── an answer no probe measured, sized by its level ─────────────────────────


def _sizes(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    sizes: list[Any] = []
    real = cli_module._sized

    def spy(*args: Any, **kw: Any) -> Any:
        sizes.append(kw["answer"])
        return real(*args, **kw)

    monkeypatch.setattr(cli_module, "_sized", spy)
    return sizes


_OPUS = ["--target-backend", "anthropic", "--target-model", "claude-opus-5-5"]


def test_a_refused_claude_probe_is_sized_by_its_level_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_cli_settings import _Refusing

    sizes = _sizes(monkeypatch)
    models = _PerSetting(**{"claude-opus-5-5/effort low": _Refusing(model="claude-opus-5-5")})
    result, _, text = _searched(tmp_path, monkeypatch, _OPUS, models, real_probe=True)
    assert result.exit_code == 0, result.output
    assert "probe: Claude refused one training record (refusal)" in text
    assert {(s.typical, s.basis) for s in sizes} == {(128.0, "reckoned by its level")}


def test_a_refused_claude_probe_on_a_run_pinning_its_effort_is_sized_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_cli_settings import _Refusing

    sizes = _sizes(monkeypatch)
    models = _PerSetting(**{"claude-opus-5-5/effort medium": _Refusing(model="claude-opus-5-5")})
    result, _, _ = _searched(
        tmp_path,
        monkeypatch,
        [*_OPUS, "--target-effort", "medium", "--tuning-budget", "50"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert {s.typical for s in sizes} == {16.0}


def test_a_setting_whose_probe_gives_no_counts_is_sized_by_its_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Uncounted(_Reader):
        def chat(self, messages: Any, **kw: Any) -> Any:
            self.usage = (0, 0)
            return super().chat(messages, **kw)

    sizes = _sizes(monkeypatch)
    models = _PerSetting(**{"claude-haiku-5-5/effort high": _Uncounted("claude-haiku-5-5")})
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "probe of anthropic claude-haiku-5-5 (effort high): 1 call on a training record, no "
        "token counts with it, so an answer is taken as 512 tokens out of 2,048"
    ) in text
    assert (512.0, "reckoned by its level") in {(s.typical, s.basis) for s in sizes}


# ─── the choice over (model, setting) pairs ──────────────────────────────────


def test_a_better_pair_the_money_left_cannot_carry_gives_way_to_the_next_that_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort high's probe answers in 33 tokens, so its pass is let in; its pass then
    bills 30,000 tokens a call, and at that price what is left cannot carry its baseline
    and first experiment: the next pair that fits is chosen, and the better one named."""
    models = _PerSetting(
        **{"claude-haiku-5-5/effort high": _Reader("claude-haiku-5-5", later=(120, 30000))}
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "3"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "anthropic claude-haiku-5-5 (effort high) scored better, but what is left of your "
        "--tuning-budget of $3 cannot carry it through its baseline and first experiment at its "
        "own price: a --tuning-budget of about $"
    ) in text
    block = _yaml(tmp_path)["settings"]
    (passed,) = block["passed_over"]
    assert (passed["label"], passed["model"]) == ("effort high", "claude-haiku-5-5")
    assert passed["tuning_budget_needed_usd"] > 3
    assert block["chosen"]["label"] != "effort high"
    assert built["settings"].effort != "high"
    assert "Chosen as the best score what is left of your --tuning-budget carries" in text


def test_the_runs_row_holds_the_chosen_settings_room_after_a_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort medium": _Reader("claude-haiku-5-5"),
        }
    )
    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert _yaml(tmp_path)["call"]["max_tokens"] == 1024
    assert _run_row(tmp_path, "max_tokens") == (1024,)


def test_the_runs_row_holds_the_chosen_settings_room_on_a_pinned_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort high": _Reader("claude-haiku-5-5"),
        }
    )
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert _yaml(tmp_path)["call"]["max_tokens"] == 2048
    assert _run_row(tmp_path, "max_tokens") == (2048,)


class _UnpaidError(Exception):
    status_code = 402


class _SpendLimit(_Reader):
    """A model whose provider stops the account on the pass after its probe."""

    def chat(self, messages: Any, **kw: Any) -> Any:
        if self.calls >= 1:
            raise _UnpaidError("insufficient credit")
        return super().chat(messages, **kw)


def test_a_providers_spend_limit_mid_search_stops_the_run_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both of the top 2 are Anthropic's, so the limit leaves every pair out: the run
    goes on at the screen's own choice, which the stopped provider then refuses, and
    nothing is written."""
    models = _PerSetting(**{"claude-haiku-5-5/effort medium": _SpendLimit("claude-haiku-5-5")})
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    assert result.exit_code == 1
    _stopped(result, tmp_path)
    assert "the provider says this account's spend limit is reached (HTTP 402" in text
    assert "carries no model left" not in text


# ─── the money the run goes on with ──────────────────────────────────────────


def _dear_high() -> _PerSetting:
    """effort high's probe answers in 33 tokens, and its pass in 8,000 a record."""
    return _PerSetting(
        **{"claude-haiku-5-5/effort high": _Reader("claude-haiku-5-5", later=(120, 8000))}
    )


def test_the_search_holds_back_what_a_starting_setting_needs_so_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort high's pass bills far past its probe: the money check stops it with a
    starting setting's baseline and first experiment still held, and the run goes on at a
    setting it can carry, not refused once the money is gone. The pass's calls are
    counted on its line."""
    import re

    models = _dear_high()
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "0.4"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert "above your --tuning-budget" not in text
    assert "more is held for a starting setting's baseline and first experiment" in text
    found = re.search(
        r"settings search of anthropic claude-haiku-5-5 \(effort high\) on the first 100 "
        r"records: (\d+) calls, \$[\d.]+; left out: not screened whole",
        text,
    )
    assert found is not None
    assert int(found.group(1)) == models.calls("claude-haiku-5-5/effort high") - 1
    assert built["settings"].effort != "high"


def test_a_money_stop_in_the_search_is_lifted_before_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.prompt_runtime import TuningBudgetSpent

    seen: dict[str, Any] = {}
    real = cli_module._plan_tuning_ledger

    def spy(ledger: Any, plan: Any, **kw: Any) -> None:
        real(ledger, plan, **kw)
        seen["stopped"] = ledger.stopped()
        seen["cap"] = ledger.cap()
        try:
            ledger.admit(6)
        except TuningBudgetSpent as exc:
            seen["refused"] = str(exc)

    monkeypatch.setattr(cli_module, "_plan_tuning_ledger", spy)
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "0.4"], _dear_high(), real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert "not screened whole: the tuning budget ran out" in text
    assert seen["stopped"] is None
    assert seen["cap"] == pytest.approx(0.4)
    assert "refused" not in seen
    assert _run_row(tmp_path, "stopped_code") == (None,)


def test_a_pinned_run_whose_every_setting_serves_over_the_budget_is_refused_after_its_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every setting serves over $5 at its pass: each but the start is left out, the
    search stands at the start, and the run's own check refuses the baseline at the
    start's pass, the search's calls counted in the spend it names."""
    models = _PerSetting()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "5"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 2
    assert (
        "settings search: every other setting was left out, so anthropic claude-haiku-5-5 goes "
        "on at the setting it starts at"
    ) in text
    assert (
        "the baseline alone (the starting prompt on claude-haiku-5-5) costs about $20.80 a month "
        "at 1,000 requests an hour"
    ) in text
    assert "above your --serving-budget of $5" in text
    assert "The probe and the settings search made 400 calls" in text
    assert models.calls("claude-haiku-5-5/thinking off") == 1 + 99


def test_where_the_money_leaves_only_the_starting_setting_one_line_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "0.04"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "settings search: every other setting was left out, so anthropic claude-haiku-5-5 goes "
        "on at the setting it starts at"
    ) in text
    assert "settings search: anthropic claude-haiku-5-5 (effort low) left out: needs about $" in (
        text
    )
    assert "settings search of" not in text
    assert "settings: chosen" not in text
    assert {key for _, key in models.built} == {"claude-haiku-5-5/thinking off"}
    assert _run_row(tmp_path, "mark_requests") == (None,)
    # No pass was asked: the estimate is the probe's one record, said as that.
    assert "one answer: about 33 tokens (the probe's reply)" in text
    assert "the chosen setting's pass" not in text
    block = _yaml(tmp_path)["settings"]
    assert block["tried"] == []
    assert {left["label"] for left in block["left_out"]} == {
        "effort low",
        "effort medium",
        "effort high",
    }
    assert block["chosen"]["label"] == "thinking off"
    assert block["chosen_by"] == "the setting it starts at"
    board = text[text.index("tuning spend:") :]
    assert (
        "the settings search made no call and chose no setting: every other one was left out "
        "settings search: every other setting was left out, so anthropic claude-haiku-5-5 goes "
        "on at the setting it starts at: left out: anthropic claude-haiku-5-5 (effort high), no "
        "call: needs about $"
    ) in board
    assert "left out: anthropic claude-haiku-5-5 (effort low), no call: needs about $" in board


def test_a_refused_search_probes_pass_is_admitted_at_its_levels_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort high refuses its probe in 20 tokens: its pass is admitted at an answer
    sized by its level, 512 tokens, not at the refusal's price."""
    from iterate.core.spend import SpendLedger
    from iterate.schemas.llm import ChatResponse, Usage

    class _RefusesFirst(_Reader):
        def chat(self, messages: Any, **kw: Any) -> Any:
            if self.calls == 0:
                self.calls += 1
                return ChatResponse(
                    model=self.model,
                    content=None,
                    refusal="refusal",
                    usage=Usage(prompt_tokens=120, completion_tokens=20),
                )
            return super().chat(messages, **kw)

    admitted: list[tuple[int, Any]] = []
    real = SpendLedger.admit

    def spy(self: Any, calls: int, *a: Any, **kw: Any) -> None:
        admitted.append((calls, kw.get("each")))
        return real(self, calls, *a, **kw)

    monkeypatch.setattr(SpendLedger, "admit", spy)
    models = _PerSetting(**{"claude-haiku-5-5/effort high": _RefusesFirst("claude-haiku-5-5")})
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    level_call = (120 * 0.1 + 512 * 0.5) / 1e6
    passes = [each for calls, each in admitted if calls == 99 and each is not None]
    assert max(passes) == pytest.approx(level_call)


def test_the_marked_setting_s_own_call_is_the_first_average_the_loop_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low wins: its probe wrote 33 tokens and its pass 400 a record. Planning the
    ledger keeps the pass's own average, which the kernel's first admission reads."""
    seen: dict[str, Any] = {}
    real = cli_module._plan_tuning_ledger

    def spy(ledger: Any, plan: Any, **kw: Any) -> None:
        real(ledger, plan, **kw)
        seen["average"] = ledger.average_call_usd()

    monkeypatch.setattr(cli_module, "_plan_tuning_ledger", spy)
    models = _PerSetting(
        **{"claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(120, 400))}
    )
    result, built, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert built["settings"].effort == "low"
    assert seen["average"] == pytest.approx((120 * 0.1 + 400 * 0.5) / 1e6)


def test_a_paid_model_with_no_live_price_is_not_searched_and_its_line_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-opus-4-8"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert (
        "settings search: off. claude-opus-4-8 takes up to 6 settings, but with no live price "
        "the tuning spend cannot bound what a search spends"
    ) in text
    assert "pass one to search them" not in text


def test_a_starting_setting_the_screen_checked_costs_the_search_no_check_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    real = tuning.search_span

    def spy(shares: Any, times: Any, retried: float = 1.0) -> Any:
        seen.setdefault("shares", {s.name: s for s in shares})
        seen.setdefault("times", {t.name: t for t in times})
        return real(shares, times, retried)

    monkeypatch.setattr(tuning, "search_span", spy)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6, 9)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3,)),
        }
    )
    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    for name in (
        "anthropic claude-haiku-5-5 (thinking off)",
        "anthropic claude-sonnet-5-5 (between tool calls)",
    ):
        assert (seen["shares"][name].screen, seen["shares"][name].check) == (0.0, 0.0)
        assert (seen["times"][name].first, seen["times"][name].check) == (0.0, 0.0)
    assert seen["shares"]["anthropic claude-haiku-5-5 (effort low)"].check > 0


# ─── what the lines and the record say of a setting left out ─────────────────


class _AlwaysFills(_Reader):
    def chat(self, messages: Any, **kw: Any) -> Any:
        self.usage = (120, int(kw.get("max_tokens") or 0))
        return super().chat(messages, **kw)


def test_a_setting_left_out_at_its_probe_is_named_with_what_its_probe_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(**{"claude-haiku-5-5/effort high": _AlwaysFills("claude-haiku-5-5")})
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "settings search: anthropic claude-haiku-5-5 (effort high) left out at its probe "
        "(2 calls, $0.00514): it thinks past the room iterate gives"
    ) in text
    assert "answered from the cache, no call; left out" not in text
    assert (
        "left out: anthropic claude-haiku-5-5 (effort high), 2 calls, $0.00514: it thinks past"
    ) in text
    block = _yaml(tmp_path)["settings"]
    (left,) = block["left_out"]
    assert left["spent"]["calls"] == 2
    tried = sum(t["spent"]["calls"] for t in block["tried"])
    assert tried + left["spent"]["calls"] == block["spent"]["calls"]
    usd = sum(t["spent"]["usd"] for t in block["tried"]) + left["spent"]["usd"]
    assert usd == pytest.approx(block["spent"]["usd"], abs=1e-6)


def test_a_screen_the_tuning_budget_stopped_is_not_followed_by_a_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-sonnet-5-5/between tool calls": _Reader(
                "claude-sonnet-5-5", later=(120, 30000)
            ),
        }
    )
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "5"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        models,
    )
    _screened(result, tmp_path)
    assert "settings search: off, the tuning budget ran out during the model screen" in text
    assert "settings search of" not in text
    # effort low is the model screen's own; the search asks nothing more.
    for effort in ("medium", "high"):
        assert models.calls(f"claude-haiku-5-5/effort {effort}") == 0
    assert "settings" not in _yaml(tmp_path)
    # The screen asked Haiku 5.5 at two settings, so its average is the chosen one's alone.
    assert _run_row(tmp_path, "mark_requests")[0] is not None


_HAIKU_AND_OPUS = [
    *["--providers", "anthropic", "--tuning-budget", "2"],
    *["--target-model", "claude-haiku-5-5,claude-opus-5-5"],
]


def test_one_model_left_before_the_choice_is_told_of_its_settings_records_and_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opus is left out before any probe: the notice says what the search sends the one
    model left, and its start line has minutes from its probe's time."""
    result, _, text = _searched(tmp_path, monkeypatch, _HAIKU_AND_OPUS, _PerSetting())
    _screened(result, tmp_path)
    assert (
        "it gets the first 100 training records at each setting the settings search tries, "
        "and its top 2 settings 20 more"
    ) in text
    assert "settings search: 4 settings of anthropic claude-haiku-5-5 on the same 100 records" in (
        text
    )
    start = text[text.index("settings search: 4 settings") :]
    assert "under a minute" in start[: start.index("settings search of")]


def test_a_run_in_another_metric_is_not_told_the_spread_measured_in_f1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(**{"claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5")})
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--metric", "accuracy"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert "how far a setting of anthropic moves from itself is not measured in accuracy" in text
    assert "0.039" not in text
    assert _yaml(tmp_path)["settings"]["same_setting_spread"] == {
        "provider": "anthropic",
        "metric": "accuracy",
        "measured": False,
    }


def test_a_paid_settings_probe_time_is_shared_by_the_calls_a_pass_sends_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low takes 0.05 s a call. One experiment of about 1,100 calls one at a time
    would pass a 40 s session (about 55 s); a paid API's pass sends 8 at once, so it fits
    with room for a loaded machine."""
    import time

    from iterate.core import codegen

    monkeypatch.setattr(codegen, "PROMPT_SESSION_SECONDS", 40.0)

    class _Slow(_Reader):
        def chat(self, messages: Any, **kw: Any) -> Any:
            time.sleep(0.05)
            return super().chat(messages, **kw)

    models = _PerSetting(**{"claude-haiku-5-5/effort low": _Slow("claude-haiku-5-5")})
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    block = _yaml(tmp_path)["settings"]
    assert "effort low" in {t["label"] for t in block["tried"]}
    assert block["left_out"] == []


# ─── the run's hooks, on stubs ───────────────────────────────────────────────


def _hooks(models: dict[str, Any], **kw: Any) -> Any:
    base: dict[str, Any] = {
        "ledger": SimpleNamespace(budget=lambda: 5.0, spent=lambda: 1.0),
        "sample": None,
        "cache_path": None,
        "run": "r",
        "records": None,
        "wall": None,
        "max_iterations": 3,
        "patience": 2,
        "rows": None,
    }
    base.update(kw)
    return cli_module._SearchHooks(models, **base)


def test_the_carry_test_is_sized_and_priced_at_the_settings_own_probe() -> None:
    from iterate.core.tuning import AnswerSize

    searched = SimpleNamespace(paid=True, probe=SimpleNamespace(answer=AnswerSize(33.0, "x")))
    hooks = _hooks({"m": searched})
    seen: list[tuple[Any, ...]] = []

    def estimate(_searched: Any, settings: Any, answer: Any, in_factor: float, **kw: Any) -> Any:
        seen.append((answer, kw.get("measured")))
        return SimpleNamespace(priced=True, run_fits=lambda budget: False, needed=9.0)

    hooks._estimate = estimate
    setting = SimpleNamespace(model=SimpleNamespace(name="m"), name="m (effort high)")
    probed = settings_search.Probed(
        settings=None, answer=700.0, in_factor=1.1, seconds=1.0, calls=1, call_usd=0.03
    )
    why = hooks.carried(setting, probed)
    assert why is not None
    assert seen == [(AnswerSize(700.0, "its probe's reply"), 0.03)]


def test_the_time_rule_weighs_the_typical_experiment() -> None:
    searched = SimpleNamespace(
        name="m",
        free=True,
        asking=SimpleNamespace(settings=None),
        probe=SimpleNamespace(answer=None, in_factor=1.0),
    )
    hooks = _hooks({"m": searched})
    hooks._estimate = lambda *a, **kw: SimpleNamespace(experiment_calls=(10, 100, 1000))
    setting = SimpleNamespace(model=SimpleNamespace(name="m"))
    assert hooks.too_slow(setting, 17.0, alone=False) is None
    why = hooks.too_slow(setting, 20.0, alone=False)
    assert why is not None
    assert "one experiment of about 100 calls" in why


def test_the_starting_setting_is_never_left_out_by_the_money() -> None:
    searched = SimpleNamespace(paid=True, probe=SimpleNamespace(answer=None, in_factor=1.0))
    hooks = _hooks({"m": searched})
    hooks._estimate = lambda *a, **kw: SimpleNamespace(
        call=(0.01, 0.02),
        needed=10.0,
        spent=0.0,
        sample_records=100,
        check_records=120,
        call_weighed=0.01,
    )
    setting = SimpleNamespace(
        starting=True,
        kept=True,
        from_screen=False,
        settings=None,
        name="m (thinking off)",
        model=SimpleNamespace(name="m", call_usd=0.01),
    )
    start = hooks.share(setting)
    other = tuning.ScreenShare("m (effort low)", 0.0, 0.1, 0.1, 0.5)
    kept, out = tuning.fit_screen([start, other], budget=0.5)
    assert start in kept
    assert out == [other]


def test_a_setting_whose_serving_cannot_be_priced_is_left_out_under_a_serving_budget() -> None:
    from iterate.core.prompting import Prompt

    searched = SimpleNamespace(
        asking=SimpleNamespace(
            prompt=Prompt(system="s", user_template="{input}"),
            under_test=SimpleNamespace(name="anthropic"),
            model="claude-haiku-5-5",
        )
    )
    wall = SimpleNamespace(
        price=lambda facts: SimpleNamespace(
            usd_per_month=None, unpriced_because="no live price", host="api", fits=False
        ),
        budget=100.0,
        requests_per_hour=1000,
    )
    hooks = _hooks({"m": searched}, wall=wall)
    setting = SimpleNamespace(model=SimpleNamespace(name="m"), name="m (effort low)")
    usd, _, over = hooks.serving(setting, 100.0, 30.0)
    assert usd is None
    assert over is not None
    assert over.startswith("its serving cost cannot be priced (no live price)")


@dataclasses.dataclass(frozen=True)
class _Asked:
    settings: Any = None


def test_the_money_fallback_counts_each_pairs_cached_base_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def sized(records: Any, **kw: Any) -> Any:
        seen.append(kw)
        return SimpleNamespace(
            priced=True, run_fits=lambda budget: kw["cached_first"] == 100, needed=9.0
        )

    monkeypatch.setattr(cli_module, "_sized", sized)
    monkeypatch.setattr(cli_module, "_pass_size", lambda *a, **kw: None)
    pair = cli_module._Pair(
        name="m (effort high)",
        model=SimpleNamespace(paid=True, asking=_Asked(), plan=None),
        settings="high",
        probe=SimpleNamespace(answer=None, in_factor=1.0),
        call_usd=0.01,
        cached_first=100,
    )
    chosen, passed = cli_module._affordable_pair(
        [pair],
        SimpleNamespace(budget=lambda: 2.0, spent=lambda: 0.5),
        sample=None,
        records=SimpleNamespace(loop=[], rest=[]),
        cache_path=None,
        rows=None,
        run="r",
        max_iterations=3,
        patience=2,
    )
    assert chosen is pair
    assert passed == []
    assert seen[0]["cached_first"] == 100


# ─── a run ───────────────────────────────────────────────────────────────────


def test_only_the_top_2_models_settings_are_searched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6)),
        }
    )
    trio = [
        *["--providers", "anthropic", "--tuning-budget", "50"],
        *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5"],
    ]
    result, _, _ = _searched(tmp_path, monkeypatch, trio, models)
    _screened(result, tmp_path)
    assert _yaml(tmp_path)["settings"]["searched"] == [
        "anthropic claude-haiku-5-5",
        "anthropic claude-sonnet-5-5",
    ]
    assert {key for model, key in models.built if model == "claude-opus-5-5"} == {
        "claude-opus-5-5/effort low"
    }


def test_every_pass_of_a_pinned_search_is_admitted_at_a_price_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.spend import SpendLedger

    seen: list[tuple[int, float | None]] = []
    real = SpendLedger.admit

    def spy(self: Any, calls: int, *a: Any, **kw: Any) -> None:
        seen.append((calls, kw.get("each")))
        return real(self, calls, *a, **kw)

    monkeypatch.setattr(SpendLedger, "admit", spy)
    models = _PerSetting(**{"claude-haiku-5-5/effort low": _Verbose("claude-haiku-5-5", 300)})
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    passes = [each for calls, each in seen if calls == 99]
    assert len(passes) >= 2
    assert all(each is not None for each in passes)


def _stub_estimate(*a: Any, **kw: Any) -> Any:
    return SimpleNamespace(
        call=(0.01, 0.02),
        needed=10.0,
        spent=0.0,
        sample_records=100,
        check_records=120,
        call_weighed=0.01,
    )


def test_a_starting_setting_the_screen_answered_costs_the_search_no_pass() -> None:
    searched = SimpleNamespace(
        paid=True, checked=False, probe=SimpleNamespace(answer=None, in_factor=1.0)
    )
    hooks = _hooks({"m": searched})
    hooks._estimate = _stub_estimate

    def starting(from_screen: bool) -> Any:
        return SimpleNamespace(
            starting=True,
            kept=True,
            from_screen=from_screen,
            settings=None,
            name="m (thinking off)",
            model=SimpleNamespace(name="m", call_usd=0.01),
        )

    assert hooks.share(starting(True)).screen == pytest.approx(0.0)
    assert hooks.share(starting(False)).screen == pytest.approx(0.99)


def test_a_levels_seconds_are_reckoned_from_the_start_by_its_level_answer() -> None:
    from iterate.core.call_settings import CallSettings, ModelRules
    from iterate.core.tuning import AnswerSize

    rules = ModelRules(
        efforts=("low", "medium", "high", "xhigh", "max"),
        thinking_off="disabled",
        levels_known=True,
    )
    searched = SimpleNamespace(
        seconds=1.0,
        asking=SimpleNamespace(rules=rules),
        probe=SimpleNamespace(answer=AnswerSize(32.0, "the probe's reply")),
    )
    hooks = _hooks({"m": searched}, rows=SimpleNamespace(base=100, check=120))
    high = SimpleNamespace(
        starting=False,
        kept=False,
        screened=False,
        checked=False,
        from_screen=False,
        name="m (effort high)",
        model=SimpleNamespace(name="m"),
        settings=CallSettings(max_tokens=2048, thinking="adaptive", effort="high", tool="auto"),
    )
    # The 32-token start is mostly overhead: high's 512 is reckoned against 128, not 32.
    assert hooks.guess_seconds(high) == tuning.SettingTime("m (effort high)", 400.0, 80.0)
    searched.probe = SimpleNamespace(answer=AnswerSize(256.0, "the probe's reply"))
    assert hooks.guess_seconds(high) == tuning.SettingTime("m (effort high)", 200.0, 40.0)


class _GemmaWorst(_PerSetting):
    """gemma4 answers worst, so the top 2 are the Claude models."""

    def __call__(self, backend: str, *, model: str, api_key: str | None, **kw: Any) -> Any:
        client = super().__call__(backend, model=model, api_key=api_key, **kw)
        if model == "gemma4:12b":
            client.wrong = set(range(0, 200, 4))
        return client


def test_the_money_fallback_after_a_search_walks_on_to_the_models_past_the_top_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    offered: list[list[str]] = []
    real = cli_module._affordable_pair

    def spy(pairs: Any, *a: Any, **kw: Any) -> Any:
        offered.append([pair.name for pair in pairs])
        return real(pairs, *a, **kw)

    monkeypatch.setattr(cli_module, "_affordable_pair", spy)
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic,ollama", "--tuning-budget", "5"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5,gemma4:12b"],
        ],
        _GemmaWorst(),
    )
    _screened(result, tmp_path)
    assert "settings search: " in text
    (names,) = offered
    assert names[-1].startswith("ollama gemma4:12b (")
    assert all(name.startswith("anthropic ") for name in names[:-1])


def test_a_pinned_budget_that_cannot_carry_the_start_asks_no_other_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heavy = _Reader("claude-haiku-5-5")
    heavy.usage = (60000, 33)
    models = _PerSetting(**{"claude-haiku-5-5/thinking off": heavy})
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 2
    assert "settings search" not in text
    assert {key for _, key in models.built} == {"claude-haiku-5-5/thinking off"}
    assert "The probe made 1 call" in text


def test_a_model_with_two_settings_is_searched_after_a_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "iterate.llm.factory._ollama_show",
        lambda host, model, timeout: (
            {"thinking": {"values": [True, False], "default": True}} if "qwen3" in model else {}
        ),
    )
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama", "--target-model", "gemma4:12b,qwen3:14b"],
        models=_PerSetting(),  # type: ignore[arg-type]
    )
    _screened(result, tmp_path)
    assert (
        "settings search: 3 settings of ollama gemma4:12b and qwen3:14b on the same 24 records"
        in (text)
    )
    assert "neither of the top 2" not in text


class _CutsOnce(_Reader):
    """Writes all of its cap with no answer on its second call, once."""

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.seen = 0

    def chat(self, messages: Any, **kw: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, Usage

        with self._lock:
            self.seen += 1
            n = self.seen
        if n == 2:
            return ChatResponse(
                model=self.model,
                usage=Usage(prompt_tokens=120, completion_tokens=int(kw.get("max_tokens") or 0)),
                finish_reason="max_tokens",
            )
        return super().chat(messages, **kw)


def test_the_settings_block_keeps_each_settings_cuts_and_its_paired_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(**{"claude-haiku-5-5/effort low": _CutsOnce("claude-haiku-5-5")})
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    block = _yaml(tmp_path)["settings"]
    tried = {t["label"]: t for t in block["tried"]}
    assert tried["effort low"]["cut"] == 1
    assert tried["effort low"]["unanswered"] == 1
    assert {t["records_compared"] for t in block["tried"]} == {block["paired_records"]}


def test_the_settings_block_keeps_the_tie(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], _PerSetting(), real_probe=True
    )
    assert result.exit_code == 0, result.output
    block = _yaml(tmp_path)["settings"]
    assert block["tie"].startswith("an equal score over both chunks goes to the cheaper to serve")
    assert block["tie"] in text


def test_the_line_after_the_choice_names_the_chosen_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort medium": _Reader("claude-haiku-5-5"),
        }
    )
    pair = [
        *["--providers", "anthropic", "--tuning-budget", "50"],
        *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
    ]
    result, _, text = _searched(tmp_path, monkeypatch, pair, models)
    _screened(result, tmp_path)
    assert (
        "claude-haiku-5-5: tool auto (strict), thinks first at effort medium, up to 1,024 tokens"
        in (text)
    )
