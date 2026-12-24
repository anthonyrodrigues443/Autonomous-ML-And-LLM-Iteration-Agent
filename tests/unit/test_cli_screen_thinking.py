"""The model screen's thinking entrant (Tony's call 10, shipped once the A1 check met its
gate), a settings search that leaves every other setting out and says so once, and the
estimate after a search sized from the chosen setting's pass, not its probe. Round 3: such
a search marks the chosen model where it asked that model at another setting, the fits
leave every thinking entrant out before any model, and the lines before the probes say
"at most".

Every provider is the fixtures' (tests/fixtures/screen); every model under test is a
fake client per (model, setting) that reads the record it is asked."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from iterate.core import tuning
from tests.unit.test_cli_screen import _screened
from tests.unit.test_cli_screen_choice import _Reader, _run, _yaml
from tests.unit.test_cli_settings_search import (
    _HAIKU,
    _PAIR,
    _AlwaysFills,
    _PerSetting,
    _run_row,
    _searched,
    _Verbose,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_HAIKU_LOW_BEST = {
    "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
    "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5"),
    "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6)),
}


def _low_best() -> _PerSetting:
    return _PerSetting(
        **{
            key: _Reader(client.model, wrong=tuple(client.wrong))
            for key, client in _HAIKU_LOW_BEST.items()
        }
    )


# ─── a thinking entrant beside the thinking-off one ─────────────────────────────


def test_a_model_screened_with_thinking_off_is_asked_again_at_its_lowest_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _low_best()
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert (
        "probes: one call to each of 2 models on a training record, then one thinking to at most "
        "1 of them, counted under --tuning-budget $50"
    ) in text
    assert "probe of anthropic claude-haiku-5-5 (effort low): 1 call on a training record" in text
    assert (
        "the screen asks at most 1 of the models twice, once with thinking off and once "
        "thinking; the top 2 get 20 more each"
    ) in text
    assert (
        "model screen: the starting prompt on the same 100 training records for each of 2 "
        "models, and again thinking for 1 of them, then the top 2 on 20 more"
    ) in text
    assert (
        "screen of anthropic claude-haiku-5-5 (thinking off) on the first 100 records: 99 calls"
        in (text)
    )
    assert (
        "screen of anthropic claude-haiku-5-5 (effort low) on the first 100 records: 99 calls"
        in (text)
    )
    # Sonnet 5.5 starts thinking between tool calls: one entrant, named for its model.
    assert "screen of anthropic claude-sonnet-5-5 on the first 100 records: 99 calls" in text
    assert "chosen: anthropic claude-haiku-5-5 (effort low), 1.0000 on the first 100 records" in (
        text
    )
    board = text[text.index("model screen, ") :]
    assert "anthropic claude-haiku-5-5 (effort low): 1.0000" in board
    assert "anthropic claude-haiku-5-5 (thinking off): 0.98" in board
    screen = _yaml(tmp_path)["screen"]
    labels = {(row["model"], row.get("label")) for row in screen["ranked"]}
    assert labels == {
        ("claude-haiku-5-5", "effort low"),
        ("claude-haiku-5-5", "thinking off"),
        ("claude-sonnet-5-5", None),
    }
    assert screen["chosen"] == "anthropic claude-haiku-5-5 (effort low)"
    assert "asked again at the lowest level it thinks at" in screen["rule"]
    # Each row is that setting's own spend, so the rows add up to the model's.
    rows = {(r["model"], r.get("label")): r["spent"]["calls"] for r in screen["ranked"]}
    assert rows["claude-haiku-5-5", "effort low"] == 99 + 20
    assert rows["claude-haiku-5-5", "thinking off"] == 99


def test_the_top_2_are_two_models_each_by_its_best_entrant_and_both_are_searched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _low_best()
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    # Haiku at thinking off ranks second on the base rows, but the check goes to Sonnet.
    assert (
        "top-2 check, f1 of toxic over both chunks on the 120 records both answered: anthropic "
        "claude-haiku-5-5 (effort low) 1.0000, anthropic claude-sonnet-5-5"
    ) in text
    kept = _yaml(tmp_path)
    assert kept["screen"]["top_2"] == [
        "anthropic claude-haiku-5-5 (effort low)",
        "anthropic claude-sonnet-5-5",
    ]
    assert kept["settings"]["searched"] == [
        "anthropic claude-haiku-5-5",
        "anthropic claude-sonnet-5-5",
    ]


def test_the_search_reads_both_of_a_models_screen_entrants_from_the_cache_at_no_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _low_best()
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    for setting in ("thinking off", "effort low"):
        assert (
            f"settings search of anthropic claude-haiku-5-5 ({setting}) on the first 100 "
            "records: answered by the model screen, no call"
        ) in text
    # effort low: its probe, its pass and the check rows, all in the screen; the search
    # asked it nothing more and probed it no second time.
    assert models.calls("claude-haiku-5-5/effort low") == 1 + 99 + 20
    assert "probe of anthropic claude-haiku-5-5 (effort low)" in text
    assert text.count("probe of anthropic claude-haiku-5-5 (effort low)") == 1
    tried = {
        t["label"]: t
        for t in _yaml(tmp_path)["settings"]["tried"]
        if t["model"] == "claude-haiku-5-5"
    }
    assert tried["effort low"]["from_screen"] is True
    assert tried["effort low"]["spent"]["calls"] == 0


# ─── the time rule, and a search that leaves every other setting out ───────────


def test_ollama_thinking_on_is_left_out_of_the_screen_by_the_time_rule_after_one_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both Ollama models think on or off: each thinking entrant is probed once and left
    out by the time rule, so the search has no other setting left and says so once."""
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

    models = _PerSetting(**{f"{m}/thinking on": _Slow(m) for m in ("gemma4:12b", "qwen3:14b")})
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama", "--target-model", "gemma4:12b,qwen3:14b"],
        models=models,  # type: ignore[arg-type]
        rows=150,
    )
    _screened(result, tmp_path)
    for model in ("gemma4:12b", "qwen3:14b"):
        assert f"left out by its probe: ollama {model} (thinking on): at about " in text
        assert models.calls(f"{model}/thinking on") == 1
    assert "minutes of a session" in text
    # Left out before the screen's passes: each model has one entrant, named for itself.
    assert "screen of ollama gemma4:12b on the first 100 records: 99 calls, free" in text
    assert (
        "settings search: every other setting was left out, so the model screen's choice stands"
    ) in text
    assert "settings search, f1 of toxic on the" not in text
    assert "settings search of" not in text
    assert "settings: chosen" not in text
    assert text.count("chosen: ollama ") == 1
    assert _run_row(tmp_path, "mark_requests") == (None,)
    kept = _yaml(tmp_path)
    block = kept["settings"]
    assert block["tried"] == []
    assert block["chosen_by"] == "the model screen"
    assert {left["label"] for left in block["left_out"]} == {"thinking on"}
    assert all(
        left["why"].startswith("in the model screen, at about ") for left in block["left_out"]
    )
    assert all(left["spent"]["calls"] == 0 for left in block["left_out"])
    assert {(left["model"], left.get("label")) for left in kept["screen"]["left_out"]} >= {
        ("gemma4:12b", "thinking on"),
        ("qwen3:14b", "thinking on"),
    }
    end = text[text.index("tuning spend:") :]
    assert (
        "settings search: every other setting was left out, so the model screen's choice "
        "stands: left out: ollama gemma4:12b (thinking on), no call: in the model screen, at "
        "about "
    ) in end


# ─── the up-front fit ────────────────────────────────────────────────────────


def test_the_up_front_fit_counts_a_thinking_entrant_and_leaves_it_out_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._share
    sized: list[str] = []

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        found = real(free, seat, **kw)
        sized.append(found.name)
        if found.name.endswith("(effort low)"):
            return tuning.ScreenShare(found.name, 0.0, 4.0, 0.0, 6.0)
        return found

    monkeypatch.setattr(cli_module, "_share", share)
    models = _low_best()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        models,
    )
    _screened(result, tmp_path)
    assert "anthropic claude-haiku-5-5 (effort low)" in sized
    # Dearer by itself than Sonnet 5.5's whole share, it is left out first, and both
    # models are still screened.
    assert (
        "left out before any probe: anthropic claude-haiku-5-5 (effort low): needs about "
        "$10.00 for its probe, its screen, its baseline and its first experiment, and beside "
        "the others your --tuning-budget of $8 cannot carry it"
    ) in text
    assert "anthropic claude-sonnet-5-5: needs about" not in text
    assert "for each of 2 models, then the top 2" in text
    assert "asks 1 of the models twice" not in text
    assert "then one thinking to" not in text
    # Left out by the screen's money beside the other models, it is never probed in the
    # screen; the settings search weighs it under its own money rule, like effort medium
    # and high, and here tries it: its probe and its pass are the search's.
    assert "probe of anthropic claude-haiku-5-5 (effort low)" in text
    assert text.index("settings search: ") < text.index(
        "probe of anthropic claude-haiku-5-5 (effort low)"
    )
    assert models.calls("claude-haiku-5-5/effort low") >= 1 + 99
    block = _yaml(tmp_path)["settings"]
    tried = {row["label"]: row for row in block["tried"] if row["model"] == "claude-haiku-5-5"}
    assert tried["effort low"]["from_screen"] is False
    assert {"effort low", "effort medium", "effort high"} <= set(tried)
    assert not any(row["label"] == "effort low" for row in block["left_out"])


# ─── a pinned run ────────────────────────────────────────────────────────────


def test_a_pinned_run_has_no_screen_and_no_thinking_entrant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert "model screen" not in text
    assert "twice, once with thinking off" not in text
    # effort low is asked once the search starts, as the search's own setting.
    assert text.index("settings search: 4 settings") < text.index(
        "probe of anthropic claude-haiku-5-5 (effort low)"
    )


# ─── the mark where the screen asked a model at two settings ─────────────────


def test_a_model_the_screen_asked_at_two_settings_is_marked_at_its_chosen_settings_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screen's money runs out, so no search follows; Haiku 5.5 is chosen at thinking
    off, and its far dearer effort-low passes weigh nothing in its average from here."""
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Verbose("claude-haiku-5-5", 400),
            "claude-sonnet-5-5/between tool calls": _Reader(
                "claude-sonnet-5-5", later=(120, 30000)
            ),
        }
    )
    models.clients["claude-haiku-5-5/effort low"].wrong = {3, 6, 9}
    result, built, text = _searched(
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
    assert built["settings"].thinking == "disabled"
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    # Haiku 5.5 at $0.1 in and $0.5 out a million, 120 tokens in and 33 out a call.
    assert call_usd == pytest.approx((120 * 0.1 + 33 * 0.5) / 1e6, rel=1e-6)


# ─── the estimate after a search ─────────────────────────────────────────────


def test_the_estimate_after_a_search_is_sized_from_the_chosen_settings_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low's probe answers in 33 tokens and its passes in 400 a record: the
    estimate's answer, its baseline and the ledger's first average are the pass's."""
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(120, 400)),
        }
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert built["settings"].effort == "low"
    assert (
        "probe of anthropic claude-haiku-5-5 (effort low): 1 call on a training record, 33 tokens"
        in (text)
    )
    # The base sample: the probe's record at 33 tokens, the other 99 at 400.
    found = re.search(
        r"one answer: about ([\d,]+) tokens \(the chosen setting's pass on 100 training "
        r"records\), at most 512",
        text,
    )
    assert found is not None
    assert int(found.group(1).replace(",", "")) == round((33 + 99 * 400) / 100)
    assert "(the probe's reply)" not in text
    baseline = re.search(r"baseline: ([\d,]+) calls, \$([\d.]+)", text)
    assert baseline is not None
    each = float(baseline.group(2)) / int(baseline.group(1).replace(",", ""))
    assert each == pytest.approx((120 * 0.1 + 396.3 * 0.5) / 1e6, rel=0.03)
    # The ledger's first average: the pass's own dollars a record, 400 tokens out each.
    assert _run_row(tmp_path, "call_usd")[0] == pytest.approx((120 * 0.1 + 400 * 0.5) / 1e6)


def test_the_ledger_sizes_its_worst_calls_by_the_chosen_settings_pass_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low's passes bill 600 tokens in a record against its probe's 120: the input
    factor the ledger sizes every worst call by is the pass's, about 5 times the probe's."""
    planned: dict[str, Any] = {}
    real_plan, real_estimate = cli_module._plan_tuning_ledger, cli_module._tuning_estimate

    def plan(ledger: Any, tuning_plan: Any, **kw: Any) -> None:
        planned["in_factor"] = kw["in_factor"]
        real_plan(ledger, tuning_plan, **kw)

    def estimate(dataset: Any, **kw: Any) -> Any:
        planned["probe"] = kw["probe"].in_factor
        return real_estimate(dataset, **kw)

    monkeypatch.setattr(cli_module, "_plan_tuning_ledger", plan)
    monkeypatch.setattr(cli_module, "_tuning_estimate", estimate)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(600, 400)),
        }
    )
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    ratio = planned["in_factor"] / planned["probe"]
    assert ratio == pytest.approx((120 + 99 * 600) / 100 / 120, rel=0.1)
    assert _run_row(tmp_path, "in_factor")[0] == pytest.approx(planned["in_factor"])


def test_a_pinned_search_that_left_every_other_setting_out_sizes_from_the_starting_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", later=(120, 50)),
            **{
                f"claude-haiku-5-5/effort {e}": _AlwaysFills("claude-haiku-5-5")
                for e in ("low", "medium", "high")
            },
        }
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "settings search: every other setting was left out, so anthropic claude-haiku-5-5 goes "
        "on at the setting it starts at"
    ) in text
    assert "settings search, f1 of toxic on the" not in text
    assert "settings: chosen" not in text
    assert built["settings"].thinking == "disabled"
    assert "one answer: about 50 tokens (the chosen setting's pass on 100 training records)" in (
        text
    )
    # Its three probes, each cut and asked again, are marked out of its average.
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked == 1 + 99 + 3 * 2
    assert call_usd == pytest.approx((120 * 0.1 + 50 * 0.5) / 1e6, rel=1e-6)
    block = _yaml(tmp_path)["settings"]
    assert block["tried"] == []
    assert block["chosen_by"] == "the setting it starts at"
    assert {left["label"] for left in block["left_out"]} == {
        "effort low",
        "effort medium",
        "effort high",
    }
    # Its pass is in the cache: the session's first rank of it is free.
    assert "the settings search made " in text
    # The starting setting's pass is a row of its own, so the rows add up to the spend.
    assert [(row["label"], row["spent"]["calls"]) for row in block["starting"]] == [
        ("thinking off", 99)
    ]
    rows = [*block["starting"], *block["left_out"]]
    assert sum(row["spent"]["calls"] for row in rows) == block["spent"]["calls"]
    assert sum(row["spent"]["usd"] for row in rows) == pytest.approx(
        block["spent"]["usd"], abs=1e-5
    )
    end = text[text.index("tuning spend:") :]
    assert (
        "anthropic claude-haiku-5-5 (thinking off): 99 calls, $0.00366, the setting it starts at"
    ) in end


def test_with_no_search_the_estimate_is_the_probes_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{"claude-haiku-5-5/effort medium": _Reader("claude-haiku-5-5", later=(120, 400))}
    )
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--target-effort", "medium"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 0, result.output
    assert "settings search" not in text
    assert "chosen setting's pass" not in text
    assert "one answer: about 33 tokens (the probe's reply), at most 512" in text


class _Garbled(_Reader):
    """Answers a word no label matches on the comments ``garbled`` names, billed at
    ``later`` where given."""

    def __init__(self, model: str, garbled: set[int], later: tuple[int, int] | None = None) -> None:
        super().__init__(model, later=later)
        self.garbled = garbled

    def chat(self, messages: Any, **kw: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall, Usage

        found = re.search(r"comment (\d+)", messages[-1].content)
        if found is not None and int(found.group(1)) in self.garbled:
            with self._lock:
                self.calls += 1
            tokens = self.later or (120, 33)
            return ChatResponse(
                model=self.model,
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "maybe"})],
                usage=Usage(prompt_tokens=tokens[0], completion_tokens=tokens[1]),
            )
        return super().chat(messages, **kw)


def test_a_model_whose_thinking_off_entrant_is_left_out_stays_in_at_its_thinking_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Garbled("claude-haiku-5-5", set(range(1, 150, 3))),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5"),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6)),
        }
    )
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert "screen of anthropic claude-haiku-5-5 (thinking off) on the first 100 records" in text
    assert "left out: it left" in text
    screen = _yaml(tmp_path)["screen"]
    left = [row for row in screen["left_out"] if row["model"] == "claude-haiku-5-5"]
    assert [row["label"] for row in left] == ["thinking off"]
    assert left[0]["why"].startswith("it left ")
    assert screen["chosen"] == "anthropic claude-haiku-5-5 (effort low)"
    assert "left out by the screen: anthropic claude-haiku-5-5" not in text


# ─── a start its probe moved to a thinking setting ───────────────────────────


class _RefusesNone(_Reader):
    """gpt-6-luna as the effort-none test has it: a free 400 for effort none (the
    64-token request with thinking off), an answer at any other setting."""

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        if kwargs.get("max_tokens") == 64:
            import httpx
            import openai

            error = {
                "message": "Unsupported value: 'reasoning.effort'",
                "param": "reasoning.effort",
            }
            request = httpx.Request("POST", "https://api.openai.com/v1/responses")
            raise openai.BadRequestError(
                f"Error code: 400 - {{'error': {error}}}",
                response=httpx.Response(400, request=request),
                body=error,
            )
        return super().chat(messages, tools=tools, **kwargs)


def test_a_start_its_probe_moved_to_thinking_is_screened_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpt-6-luna refuses effort none, so its probe settles at effort low, the setting its
    thinking entrant would have asked: the screen asks it at that one setting."""
    models = _PerSetting(**{"gpt-6-luna/thinking off": _RefusesNone("gpt-6-luna")})
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "openai", "--tuning-budget", "5"],
            *["--target-model", "gpt-6-luna,gpt-4.1-mini"],
        ],
        models=models,  # type: ignore[arg-type]
        env={"OPENAI_API_KEY": "sk-o"},
        rows=150,
    )
    _screened(result, tmp_path)
    assert (
        "openai gpt-6-luna: its probe settled at effort low, which thinks, so the screen asks "
        "it at that one setting"
    ) in text
    assert "probe of openai gpt-6-luna (effort low)" not in text
    assert "and again thinking for" not in text
    screen = text[text.index("screen, f1 of toxic on the") : text.index("top-2 check")]
    assert screen.count("openai gpt-6-luna") == 1
    rows = _yaml(tmp_path)["screen"]["ranked"]
    luna = [row for row in rows if row["model"] == "gpt-6-luna"]
    assert len(luna) == 1
    assert luna[0].get("label") is None
    # Its probe at effort low, its 99 and the 20 check rows, all of one entrant.
    assert models.calls("gpt-6-luna/effort low") == 1 + 99 + 20
    assert luna[0]["spent"]["calls"] == 99 + 20
    assert built["settings"].effort == "low"


# ─── a search that left every other setting out in its pass ──────────────────

_START_CALL = (120 * 0.1 + 33 * 0.5) / 1e6


def test_a_pinned_search_whose_other_settings_fail_in_their_pass_marks_the_starting_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low, medium and high answer a third unusably at 1,000 tokens out a call, so
    each is left out after its pass: the search chose nothing, but the run's average is
    the starting setting's own, so a budget its baseline and first experiment fit is not
    refused for the passes it left out."""
    garbled = set(range(1, 150, 3))
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", later=(120, 33)),
            **{
                f"claude-haiku-5-5/effort {e}": _Garbled(
                    "claude-haiku-5-5", garbled, later=(120, 1000)
                )
                for e in ("low", "medium", "high")
            },
        }
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "0.4"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert (
        "settings search: every other setting was left out, so anthropic claude-haiku-5-5 goes "
        "on at the setting it starts at"
    ) in text
    assert "settings: chosen" not in text
    assert built["settings"].thinking == "disabled"
    assert built["settings_searched"] is False
    for level in ("low", "medium", "high"):
        assert models.calls(f"claude-haiku-5-5/effort {level}") > 1
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    assert call_usd == pytest.approx(_START_CALL, rel=1e-6)


def test_a_pinned_search_whose_other_pass_the_money_stops_goes_on_at_the_starting_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low's probe is cheap and its pass bills 50,000 tokens in a call: the money
    stops that pass part way, and medium and high are left out by the money, so the
    search stands. Its passes weigh nothing in the estimate the run then makes."""
    seen: dict[str, Any] = {}
    real = cli_module._tuning_estimate

    def estimate(dataset: Any, **kw: Any) -> Any:
        seen["average"] = kw["ledger"].average_call_usd()
        seen["dearest"] = kw["ledger"].dearest_reply_usd()
        return real(dataset, **kw)

    monkeypatch.setattr(cli_module, "_tuning_estimate", estimate)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(50000, 33)),
        }
    )
    result, _, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "0.3"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert "left out: not screened whole: the tuning budget ran out" in text
    assert "settings search: every other setting was left out" in text
    assert seen["average"] == pytest.approx(_START_CALL, rel=1e-6)
    assert seen["dearest"] == pytest.approx(0.0)
    assert _run_row(tmp_path, "mark_requests")[0] is not None


def test_a_screened_search_whose_other_settings_fail_in_their_pass_marks_the_chosen_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.5, screened at one setting, ranks first; every other setting of both
    models leaves half its records unanswered once its probe is in, so the search stands,
    and Sonnet's average is its own starting setting's from here."""
    half = set(range(0, 150, 2))
    others = [
        "claude-haiku-5-5/effort low",
        "claude-haiku-5-5/effort medium",
        "claude-haiku-5-5/effort high",
        "claude-sonnet-5-5/between tool calls, effort low",
        "claude-sonnet-5-5/between tool calls, effort medium",
        "claude-sonnet-5-5/effort low",
        "claude-sonnet-5-5/effort medium",
        "claude-sonnet-5-5/effort high",
    ]

    class _AfterProbe(_Garbled):
        def chat(self, messages: Any, **kw: Any) -> Any:
            if self.calls == 0:
                return _Reader.chat(self, messages, **kw)
            return super().chat(messages, **kw)

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6, 9)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5"),
            **{key: _AfterProbe(key.split("/")[0], half) for key in others},
        }
    )
    result, built, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert (
        "settings search: every other setting was left out, so the model screen's choice stands"
    ) in text
    assert built["settings"].thinking == "between_tools"
    assert models.calls("claude-sonnet-5-5/effort low") > 1
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    # Sonnet 5.5 at $2 in and $10 out a million, 120 tokens in and 33 out a call.
    assert call_usd == pytest.approx((120 * 2 + 33 * 10) / 1e6, rel=1e-6)


# ─── the money fallback over a model's two screen settings ───────────────────


def test_the_money_fallback_weighs_a_models_other_screen_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screen's money runs out on Sonnet's dear passes, so no search follows. Haiku
    5.5 scores best at effort low, whose passes bill 50,000 tokens in, too dear for what
    is left; at thinking off, ranked above Sonnet, it fits, and the run goes on there."""
    real = cli_module._sized
    dearest: list[float] = []

    def sized(records: Any, **kw: Any) -> Any:
        if kw["asking"].model == "claude-haiku-5-5":
            dearest.append(kw.get("dearest", 0.0))
        return real(records, **kw)

    monkeypatch.setattr(cli_module, "_sized", sized)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(50000, 33)),
            "claude-sonnet-5-5/between tool calls": _Reader(
                "claude-sonnet-5-5", wrong=(3, 6, 9, 12), later=(120, 30000)
            ),
        }
    )
    result, built, text = _searched(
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
    assert (
        "anthropic claude-haiku-5-5 (effort low) scored better, but what is left of your "
        "--tuning-budget of $5 cannot carry it"
    ) in text
    assert "chosen: anthropic claude-haiku-5-5 (thinking off), " in text
    assert built["settings"].thinking == "disabled"
    screen = _yaml(tmp_path)["screen"]
    assert screen["chosen"] == "anthropic claude-haiku-5-5 (thinking off)"
    assert [(p["model"], p.get("label")) for p in screen["passed_over"]] == [
        ("claude-haiku-5-5", "effort low")
    ]
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    assert call_usd == pytest.approx(_START_CALL, rel=1e-6)
    # The mark forgets the dearest reply effort low brought, so no setting is weighed
    # with it.
    assert dearest
    assert set(dearest) == {0.0}


# ─── a search the model screen answered whole ────────────────────────────────


def test_a_search_the_model_screen_answered_whole_says_so_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two Ollama models that think on or off, both fast: the screen asks all four
    settings and checks each model's best, so the search asks nothing; one line says the
    screen's choice stands, and the screen's ranking, check and choice are not said
    again."""
    monkeypatch.setattr(
        "iterate.llm.factory._ollama_show",
        lambda host, model, timeout: {"thinking": {"values": [True, False], "default": True}},
    )
    models = _PerSetting(
        **{
            "gemma4:12b/thinking on": _Reader("gemma4:12b", wrong=(3,)),
            "gemma4:12b/thinking off": _Reader("gemma4:12b", wrong=(3, 6, 9)),
            "qwen3:14b/thinking on": _Reader("qwen3:14b", wrong=(3, 6)),
            "qwen3:14b/thinking off": _Reader("qwen3:14b", wrong=(3, 6, 9, 12)),
        }
    )
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama", "--target-model", "gemma4:12b,qwen3:14b"],
        models=models,  # type: ignore[arg-type]
        rows=150,
    )
    _screened(result, tmp_path)
    assert {key: models.calls(key) for key in models.clients} == {
        "gemma4:12b/thinking on": 120,
        "gemma4:12b/thinking off": 100,
        "qwen3:14b/thinking on": 120,
        "qwen3:14b/thinking off": 100,
    }
    assert (
        "settings search: the model screen had answered every setting not left out, so its "
        "choice stands"
    ) in text
    assert "settings search, f1 of toxic on the 100 records" not in text
    assert "settings search top-2 check" not in text
    assert "settings: chosen" not in text
    assert text.count("chosen: ollama gemma4:12b (thinking on), ") == 1
    assert text.count("serving the starting prompt a month") == 1
    assert "no --serving-budget: --serving-budget " in text
    assert built["settings"].thinking == "adaptive"
    assert built["settings_searched"] is False
    block = _yaml(tmp_path)["settings"]
    assert block["chosen_by"] == "the model screen"
    assert block["chosen"]["label"] == "thinking on"
    assert {row["spent"]["calls"] for row in block["tried"]} == {0}
    assert (
        "the settings search made no call and chose no setting: the model screen had answered "
        "every one compared"
    ) in text


# ─── a run refused for want of a budget counts the thinking entrants ─────────


def test_the_refusal_with_no_budget_counts_the_thinking_entrants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._refuse_unbounded
    counted: list[list[str]] = []

    def refuse(shares: list[Any], **kw: Any) -> Any:
        counted.append([share.name for share in shares])
        return real(shares, **kw)

    monkeypatch.setattr(cli_module, "_refuse_unbounded", refuse)
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        ["--providers", "anthropic", "--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        _PerSetting(),
    )
    assert result.exit_code == 2, result.output
    assert counted == [
        [
            "anthropic claude-haiku-5-5",
            "anthropic claude-haiku-5-5 (effort low)",
            "anthropic claude-sonnet-5-5",
        ]
    ]
    assert (
        "a run that picks its model asks each of 2 candidates on 100 training records, at "
        "most 1 of them twice, once thinking, among them paid models of anthropic: about $"
    ) in text


# ─── the screen's money over two models' checks ──────────────────────────────


def test_the_screens_span_and_fit_take_one_check_of_each_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5 screened twice and Sonnet 5.5 once: the check goes to two models, so the
    least the screen can spend holds Sonnet's check, never Haiku's two."""
    fits: list[list[Any]] = []
    screened: list[list[Any]] = []
    real_fit, real_seats = cli_module._fit_tuning, cli_module._screen_seats

    def fit(free: Any, shares: Any, budget: float, **kw: Any) -> Any:
        fits.append(list(shares.values()))
        return real_fit(free, shares, budget, **kw)

    def seats(free: Any, ledger: Any, **kw: Any) -> Any:
        screened.append(list(kw["shares"]))
        return real_seats(free, ledger, **kw)

    monkeypatch.setattr(cli_module, "_fit_tuning", fit)
    monkeypatch.setattr(cli_module, "_screen_seats", seats)
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, _low_best())
    _screened(result, tmp_path)
    haiku, sonnet = "anthropic claude-haiku-5-5", "anthropic claude-sonnet-5-5"
    for shares in [*fits, *screened]:
        assert {share.name: share.group for share in shares} == {
            haiku: haiku,
            f"{haiku} (effort low)": haiku,
            sonnet: sonnet,
        }
    [shares] = screened
    checks = {share.name: share.check for share in shares}
    least = (
        sum(share.probe + share.screen for share in shares)
        + checks[sonnet]
        + min(checks[haiku], checks[f"{haiku} (effort low)"])
    )
    assert f"then the top 2 on 20 more: about {tuning.small_money(least)} to $" in text


# ─── round 2's mutations: each test fails one of them ────────────────────────


def test_one_model_left_by_the_up_front_fit_gets_no_thinking_entrant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._share

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        found = real(free, seat, **kw)
        if found.name == "anthropic claude-sonnet-5-5":
            return tuning.ScreenShare(found.name, 0.0, 40.0, 0.0, 60.0)
        return found

    monkeypatch.setattr(cli_module, "_share", share)
    models = _low_best()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        models,
    )
    assert result.exit_code == 0, result.output
    assert "left out before any probe: anthropic claude-sonnet-5-5: needs about $100.00" in text
    assert "twice, once with thinking off" not in text
    assert "then one thinking to" not in text


def test_the_screens_thinking_entrant_takes_the_runs_own_room_for_free_text() -> None:
    from types import SimpleNamespace

    from iterate.core.call_settings import AskedSettings, resolve
    from iterate.llm.claude_models import from_card
    from tests.unit.card_fixtures import card

    rules = from_card(card("claude-haiku-5-5"))  # type: ignore[arg-type]
    asked = AskedSettings()
    start = resolve(asked, rules, default_cap=64, think_cap=2048)
    seats = [
        SimpleNamespace(
            name=f"anthropic m{i}",
            asking=SimpleNamespace(settings=start, rules=rules, asked=asked, think_cap=2048),
            thinking=None,
        )
        for i in range(2)
    ]
    cli_module._screen_thinking(SimpleNamespace(seats=seats))  # type: ignore[arg-type]
    assert [seat.thinking.settings.max_tokens for seat in seats] == [2048, 2048]


def test_the_fit_after_the_probes_counts_a_thinking_entrant_and_leaves_it_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._measured_share

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        found = real(free, seat, **kw)
        if kw.get("thinking"):
            return tuning.ScreenShare(found.name, 0.0, 4.0, 0.0, 6.0)
        return found

    monkeypatch.setattr(cli_module, "_measured_share", share)
    models = _low_best()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        models,
    )
    _screened(result, tmp_path)
    assert (
        "left out by its probe: anthropic claude-haiku-5-5 (effort low): needs about $10.00"
    ) in text
    assert "screen of anthropic claude-haiku-5-5 (effort low)" not in text
    assert "for each of 2 models, then the top 2" in text


def test_the_fit_after_the_probes_sizes_a_thinking_entrant_at_its_own_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._measured_share
    shares: dict[str, Any] = {}

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        found = real(free, seat, **kw)
        shares[found.name] = found
        return found

    monkeypatch.setattr(cli_module, "_measured_share", share)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Verbose("claude-haiku-5-5", 400),
        }
    )
    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    off = shares["anthropic claude-haiku-5-5"]
    low = shares["anthropic claude-haiku-5-5 (effort low)"]
    # 400 tokens out a call against 33, at $0.1 in and $0.5 out a million.
    assert low.screen / off.screen == pytest.approx((12 + 200) / (12 + 16.5), rel=0.05)


def test_the_screens_runner_up_is_another_model_not_the_chosen_ones_other_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    # Sonnet 5.5 leaves a third unanswered and is left out: Haiku 5.5's two settings are
    # all the screen has left, and the one not chosen is no runner-up model.
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5"),
            "claude-sonnet-5-5/between tool calls": _Garbled(
                "claude-sonnet-5-5", set(range(1, 150, 3))
            ),
        }
    )
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    head = text[text.index("chosen: anthropic claude-haiku-5-5 (effort low)") :]
    head = head[: head.index("serving the starting prompt")]
    assert "runner-up" not in head
    assert _yaml(tmp_path)["screen"]["top_2"] == ["anthropic claude-haiku-5-5 (effort low)"]


def test_the_screens_choice_line_serves_a_thinking_entrant_at_its_own_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Verbose("claude-haiku-5-5", 400),
        }
    )
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    said = re.search(
        r"requests an hour: anthropic claude-haiku-5-5 \(effort low\) about \$([\d,]+\.\d\d)", text
    )
    board = re.search(
        r"anthropic claude-haiku-5-5 \(effort low\): [^$]*?\$[\d.]+; serves for about "
        r"\$([\d,.]+) a month",
        text[text.index("model screen, f1") :],
    )
    off = re.search(
        r"anthropic claude-haiku-5-5 \(thinking off\): [^$]*?\$[\d.]+; serves for about "
        r"\$([\d,.]+) a month",
        text[text.index("model screen, f1") :],
    )
    assert said is not None
    assert board is not None
    assert off is not None
    assert said.group(1) == board.group(1)
    assert said.group(1) != off.group(1)


def test_a_thinking_setting_the_screen_left_out_is_not_named_again_by_the_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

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

    models = _PerSetting(**{f"{m}/thinking on": _Slow(m) for m in ("gemma4:12b", "qwen3:14b")})
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama", "--target-model", "gemma4:12b,qwen3:14b"],
        models=models,  # type: ignore[arg-type]
        rows=150,
    )
    _screened(result, tmp_path)
    assert "left out by its probe: ollama gemma4:12b (thinking on): at about " in text
    assert "settings search: ollama gemma4:12b (thinking on) left out" not in text
    assert "settings search: ollama qwen3:14b (thinking on) left out" not in text


def _pinned_stands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, str]:

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", later=(120, 50)),
            **{
                f"claude-haiku-5-5/effort {e}": _AlwaysFills("claude-haiku-5-5")
                for e in ("low", "medium", "high")
            },
        }
    )
    return _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )


def test_a_search_that_chose_nothing_does_not_tell_the_session_it_chose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _pinned_stands(tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    assert "every other setting was left out" in text
    assert built["settings_searched"] is False


def test_the_spend_summary_says_a_search_that_chose_nothing_chose_no_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _pinned_stands(tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    assert "and chose no setting: every other one was left out" in text
    assert "before the setting was chosen" not in text


def test_a_run_that_picks_sizes_its_estimate_from_the_chosen_settings_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(120, 400)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6)),
        }
    )
    result, built, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert built["settings"].effort == "low"
    assert (
        "one answer: about 396 tokens (the chosen setting's pass on 100 training records)"
    ) in text


def test_a_run_that_picks_with_no_search_sizes_its_estimate_from_the_screen_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Verbose("claude-haiku-5-5", 400),
            "claude-sonnet-5-5/between tool calls": _Reader(
                "claude-sonnet-5-5", later=(120, 30000)
            ),
        }
    )
    models.clients["claude-haiku-5-5/effort low"].wrong = {3, 6, 9}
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
    assert "one answer: about 33 tokens (the chosen setting's pass on 100 training records)" in (
        text
    )
    assert "(the probe's reply)" not in text


def test_the_search_holds_a_screened_thinking_setting_at_its_own_probe_and_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._SearchHooks.share
    shares: dict[str, Any] = {}

    def share(self: Any, setting: Any) -> Any:
        found = real(self, setting)
        shares[found.name] = found
        return found

    monkeypatch.setattr(cli_module._SearchHooks, "share", share)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(120, 33)),
        }
    )
    # effort low's probe answers in 500 tokens, its passes in 33.
    models.clients["claude-haiku-5-5/effort low"].usage = (120, 500)
    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    low = shares["anthropic claude-haiku-5-5 (effort low)"]
    off = shares["anthropic claude-haiku-5-5 (thinking off)"]
    # The screen asked effort low the check rows too: nothing is left for the search.
    assert (low.screen, low.check) == (0.0, 0.0)
    assert off.check > 0.0
    # Its rest is sized at its own probe, 500 tokens out, not the starting setting's 33.
    assert low.rest > 3 * off.rest


def test_a_search_whose_other_setting_is_left_out_on_the_check_rows_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _GarbledLate(_Reader):
        """Right on the first 85 records it is asked, then a word no label matches: 15
        of the base sample and every check row, past 1 in 5 only over both chunks."""

        def __init__(self, model: str) -> None:
            super().__init__(model)
            self.order: dict[int, int] = {}

        def chat(self, messages: Any, **kw: Any) -> Any:

            from iterate.schemas.llm import ChatResponse, ToolCall, Usage

            found = re.search(r"comment (\d+)", messages[-1].content)
            assert found is not None
            with self._lock:
                index = self.order.setdefault(int(found.group(1)), len(self.order) + 1)
            if index <= 85:
                return super().chat(messages, **kw)
            with self._lock:
                self.calls += 1
            return ChatResponse(
                model=self.model,
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "maybe"})],
                usage=Usage(prompt_tokens=120, completion_tokens=33),
            )

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6, 9)),
            "claude-haiku-5-5/effort low": _GarbledLate("claude-haiku-5-5"),
            **{
                f"claude-haiku-5-5/effort {e}": _AlwaysFills("claude-haiku-5-5")
                for e in ("medium", "high")
            },
        }
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert len(models.clients["claude-haiku-5-5/effort low"].order) == 120
    assert (
        "settings search: every other setting was left out, so anthropic claude-haiku-5-5 goes "
        "on at the setting it starts at"
    ) in text
    assert "settings: chosen" not in text
    assert built["settings"].thinking == "disabled"
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    assert call_usd == pytest.approx(_START_CALL, rel=1e-6)


def test_the_passs_answer_size_is_over_the_records_it_has_tokens_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    class _Unmetered(_Reader):
        """400 tokens out after its probe, but no usage on every seventh comment."""

        def chat(self, messages: Any, **kw: Any) -> Any:
            found = re.search(r"comment (\d+)", messages[-1].content)
            assert found is not None
            reply = super().chat(messages, **kw)
            if self.calls > 1 and int(found.group(1)) % 7 == 0:
                from iterate.schemas.llm import Usage

                return reply.model_copy(
                    update={"usage": Usage(prompt_tokens=0, completion_tokens=0)}
                )
            return reply

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6)),
            "claude-haiku-5-5/effort low": _Unmetered("claude-haiku-5-5", later=(120, 400)),
        }
    )
    result, built, text = _searched(
        tmp_path, monkeypatch, [*_HAIKU, "--tuning-budget", "2"], models, real_probe=True
    )
    assert result.exit_code == 0, result.output
    assert built["settings"].effort == "low"
    found = re.search(
        r"one answer: about ([\d,]+) tokens \(the chosen setting's pass on (\d+) training records\)",
        text,
    )
    assert found is not None
    n = int(found.group(2))
    assert n < 100
    assert int(found.group(1).replace(",", "")) == round((33 + (n - 1) * 400) / n)


def test_a_model_passed_over_at_one_of_its_two_screen_settings_is_named_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", later=(5000, 33)),
            "claude-haiku-5-5/effort low": _Garbled("claude-haiku-5-5", set(range(1, 150, 3))),
            **{
                f"claude-haiku-5-5/effort {e}": _AlwaysFills("claude-haiku-5-5")
                for e in ("medium", "high")
            },
        }
    )
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic,deepseek", "--tuning-budget", "0.5"],
            *["--target-model", "claude-haiku-5-5,deepseek-flash"],
        ],
        models=models,  # type: ignore[arg-type]
        env={"ANTHROPIC_API_KEY": "sk-ant", "DEEPSEEK_API_KEY": "sk-d"},
        rows=150,
    )
    _screened(result, tmp_path)
    assert "every other setting was left out" in text
    assert "anthropic claude-haiku-5-5 (thinking off) scored better, but what is left" in text
    screen = _yaml(tmp_path)["screen"]
    assert [(p["model"], p.get("label")) for p in screen["passed_over"]] == [
        ("claude-haiku-5-5", "thinking off")
    ]


def test_the_up_front_fit_sizes_a_thinking_entrant_by_its_level_under_a_pinned_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned --target-max-tokens of 100 is the thinking entrant's room too: reckoned by
    its level, its answer is the 128 tokens of the lowest level, held to that room."""

    real = cli_module._sized
    answers: list[Any] = []

    def sized(records: Any, **kw: Any) -> Any:
        settings = kw["asking"].settings
        if settings.thinking == "adaptive" and settings.effort == "low":
            answers.append(kw["answer"])
        return real(records, **kw)

    monkeypatch.setattr(cli_module, "_sized", sized)
    result, _, _ = _searched(
        tmp_path, monkeypatch, [*_PAIR, "--target-max-tokens", "100"], _low_best()
    )
    _screened(result, tmp_path)
    assert answers, "the thinking entrant was never sized"
    assert answers[0].typical == pytest.approx(100.0)


def test_the_search_times_an_unchecked_screened_thinking_setting_at_its_own_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    class _Slow(_Reader):
        def chat(self, messages: Any, **kw: Any) -> Any:
            time.sleep(0.02)
            return super().chat(messages, **kw)

    real = cli_module._SearchHooks.guess_seconds
    seen: dict[str, tuple[Any, Any, float | None]] = {}

    def guess(self: Any, setting: Any) -> Any:
        found = real(self, setting)
        seen[setting.name] = (found, setting, self._model(setting).seconds)
        return found

    monkeypatch.setattr(cli_module._SearchHooks, "guess_seconds", guess)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Slow("claude-haiku-5-5", wrong=(3, 6)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5"),
        }
    )
    result, _, _ = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    found, setting, model_seconds = seen["anthropic claude-haiku-5-5 (effort low)"]
    assert setting.screened
    assert not setting.checked
    assert setting.seconds is not None
    assert setting.seconds != model_seconds
    # Answered by the screen on the base rows; only its check rows are left, each at the
    # seconds the screen measured it at.
    assert found.first == pytest.approx(0.0)
    assert found.check == pytest.approx(20 * setting.seconds)


def test_every_other_setting_left_out_in_its_pass_stops_the_search_before_its_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    half = set(range(0, 150, 2))
    others = [
        "claude-haiku-5-5/effort low",
        "claude-haiku-5-5/effort medium",
        "claude-haiku-5-5/effort high",
        "claude-sonnet-5-5/between tool calls, effort low",
        "claude-sonnet-5-5/between tool calls, effort medium",
        "claude-sonnet-5-5/effort low",
        "claude-sonnet-5-5/effort medium",
        "claude-sonnet-5-5/effort high",
    ]
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6)),
            **{key: _Garbled(key.split("/")[0], half) for key in others},
        }
    )
    real_chat = _Garbled.chat

    def after_probe(self: Any, messages: Any, **kw: Any) -> Any:
        # Its probe answers usably; its passes leave half the records unanswered.
        if self.calls == 0:
            return _Reader.chat(self, messages, **kw)
        return real_chat(self, messages, **kw)

    monkeypatch.setattr(_Garbled, "chat", after_probe)
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert (
        "settings search: every other setting was left out, so the model screen's choice stands"
    ) in text
    search = text[text.index("settings search: ") : text.index("every other setting was left out")]
    assert "on 20 more records" not in search
    assert "settings search top-2 check" not in text


def test_a_thinking_entrant_the_screen_chose_with_no_search_after_is_the_runs_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screen's money runs out, so no search follows; Haiku 5.5 ranked best at effort
    low, so the run goes on there, marked and sized at that setting."""
    import sqlite3

    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", later=(120, 200)),
            "claude-sonnet-5-5/between tool calls": _Reader(
                "claude-sonnet-5-5", later=(120, 30000)
            ),
        }
    )
    result, built, text = _searched(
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
    assert built["settings"].effort == "low"
    assert built["settings"].max_tokens == 512
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    assert call_usd == pytest.approx((120 * 0.1 + 200 * 0.5) / 1e6, rel=0.05)
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        (cap,) = conn.execute(
            "SELECT max_tokens FROM tuning_prices WHERE model = 'claude-haiku-5-5'"
        ).fetchone()
    finally:
        conn.close()
    assert cap == 512


# ─── round 3: the mark where the search stands after asking the chosen model ───

_SEARCH_OTHERS = [
    "claude-haiku-5-5/effort low",
    "claude-haiku-5-5/effort medium",
    "claude-haiku-5-5/effort high",
    "claude-sonnet-5-5/between tool calls, effort low",
    "claude-sonnet-5-5/between tool calls, effort medium",
    "claude-sonnet-5-5/effort low",
    "claude-sonnet-5-5/effort medium",
    "claude-sonnet-5-5/effort high",
]


def test_a_pinned_search_that_stands_at_its_probes_keeps_them_out_of_the_loops_average(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effort low, medium and high are each cut at their probe and again at four times
    the room: the search asked only probes and chose nothing, and the run's average and
    dearest reply are the starting setting's own from here."""
    seen: dict[str, Any] = {}
    real = cli_module._tuning_estimate

    def estimate(dataset: Any, **kw: Any) -> Any:
        seen["average"] = kw["ledger"].average_call_usd()
        seen["dearest"] = kw["ledger"].dearest_reply_usd()
        return real(dataset, **kw)

    monkeypatch.setattr(cli_module, "_tuning_estimate", estimate)
    result, _, text = _pinned_stands(tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    assert "settings search: anthropic claude-haiku-5-5 (effort high) left out at its probe" in text
    assert seen["average"] == pytest.approx((120 * 0.1 + 50 * 0.5) / 1e6, rel=1e-6)
    assert seen["dearest"] == pytest.approx(0.0)


def test_a_screened_search_that_stands_at_its_probes_marks_and_weighs_the_chosen_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.5, screened at its one setting, ranks first; every other setting of both
    models is cut at its probe and again at four times the room, so the search stands
    having asked Sonnet only probes. Sonnet is weighed and goes on at its own call, with
    no probe's reply as its dearest."""
    real = cli_module._sized
    dearest: list[float] = []

    def sized(records: Any, **kw: Any) -> Any:
        if kw["asking"].model == "claude-sonnet-5-5" and "dearest" in kw:
            dearest.append(kw["dearest"])
        return real(records, **kw)

    monkeypatch.setattr(cli_module, "_sized", sized)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", wrong=(3, 6, 9)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5"),
            **{key: _AlwaysFills(key.split("/")[0]) for key in _SEARCH_OTHERS},
        }
    )
    result, built, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert (
        "settings search: every other setting was left out, so the model screen's choice stands"
    ) in text
    assert built["settings"].thinking == "between_tools"
    for key in _SEARCH_OTHERS[3:]:
        assert models.calls(key) == 2
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    # Sonnet 5.5 at $2 in and $10 out a million, 120 tokens in and 33 out a call.
    assert call_usd == pytest.approx((120 * 2 + 33 * 10) / 1e6, rel=1e-6)
    assert dearest
    assert set(dearest) == {0.0}


def test_one_model_left_after_the_probes_stands_at_its_starting_pass_not_its_thinking_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5's effort low is probed beside the models and cut twice; the fit after the
    probes then leaves Sonnet 5.5 out, so Haiku is searched alone, which stands at its
    probes. The mark is at the starting setting's own pass call, with none of effort
    low's probes in it."""
    real = cli_module._measured_share

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        found = real(free, seat, **kw)
        if found.name == "anthropic claude-sonnet-5-5":
            return tuning.ScreenShare(found.name, 0.0, 40.0, 0.0, 60.0, group=found.group)
        return found

    seen: dict[str, Any] = {}
    real_estimate = cli_module._tuning_estimate

    def estimate(dataset: Any, **kw: Any) -> Any:
        seen["average"] = kw["ledger"].average_call_usd()
        return real_estimate(dataset, **kw)

    monkeypatch.setattr(cli_module, "_measured_share", share)
    monkeypatch.setattr(cli_module, "_tuning_estimate", estimate)
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", later=(120, 50)),
            **{
                f"claude-haiku-5-5/effort {e}": _AlwaysFills("claude-haiku-5-5")
                for e in ("low", "medium", "high")
            },
        }
    )
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        models,
    )
    assert result.exit_code == 0, result.output
    assert "chosen: anthropic claude-haiku-5-5, the one model left of 2 listed" in text
    assert "every other setting was left out, so anthropic claude-haiku-5-5 goes on" in text
    assert models.calls("claude-haiku-5-5/effort low") == 2
    marked, call_usd = _run_row(tmp_path, "mark_requests", "call_usd")
    assert marked is not None
    # Haiku 5.5 at $0.10 in and $0.50 out a million, 120 tokens in and 50 out a pass call.
    assert call_usd == pytest.approx((120 * 0.1 + 50 * 0.5) / 1e6, rel=1e-6)
    assert seen["average"] == pytest.approx(call_usd, rel=1e-6)


def test_the_search_asked_a_model_beside_its_start_by_a_probe_or_a_pass_of_its_own() -> None:
    from types import SimpleNamespace

    def setting(model: str, *, starting: bool = False, calls: int = 0, probes: int = 0) -> Any:
        return SimpleNamespace(
            model=SimpleNamespace(name=model),
            starting=starting,
            calls=calls,
            probe_calls=probes,
        )

    search = cli_module._SearchRun(
        found=SimpleNamespace(
            settings=[
                setting("a", starting=True, calls=99),
                setting("a", probes=2),
                setting("b", starting=True, calls=99),
                setting("b"),
                setting("c", calls=40),
            ]
        ),
        hooks=None,  # type: ignore[arg-type]
        models={},
        before={},
        after={},
        metric="f1",
        pairs=[],
    )
    assert search.asked_beside("a")
    # Its other setting was answered by the model screen: the search asked it nothing.
    assert not search.asked_beside("b")
    assert search.asked_beside("c")
    assert not search.asked_beside("d")


# ─── round 3: a thinking entrant leaves the fit before any model ─────────────


def _dear_sonnet(found: Any, screen: float) -> Any:
    if found.name == "anthropic claude-sonnet-5-5":
        return tuning.ScreenShare(found.name, 0.0, screen, 0.0, 4.0, group=found.group)
    if found.name.endswith("(effort low)"):
        return tuning.ScreenShare(found.name, 0.0, 1.0, 0.0, 0.5, group=found.group)
    return found


def test_the_up_front_fit_leaves_a_thinking_entrant_out_before_a_dearer_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.5 needs about $7.50 by itself and Haiku 5.5's effort low $1.50; $8 carries
    both models but not the thinking entrant too, so it goes and both are screened."""
    real = cli_module._share

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        return _dear_sonnet(real(free, seat, **kw), 3.5)

    monkeypatch.setattr(cli_module, "_share", share)
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        _low_best(),
    )
    _screened(result, tmp_path)
    assert (
        "left out before any probe: anthropic claude-haiku-5-5 (effort low): needs about $1.50 "
        "for its probe, its screen, its baseline and its first experiment, and beside the "
        "others your --tuning-budget of $8 cannot carry it; a thinking setting is left out "
        "before any model"
    ) in text
    assert "anthropic claude-sonnet-5-5: needs about" not in text
    assert "for each of 2 models, then the top 2" in text


def test_the_fit_after_the_probes_leaves_a_thinking_entrant_out_before_a_dearer_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module._measured_share

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        return _dear_sonnet(real(free, seat, **kw), 3.5)

    monkeypatch.setattr(cli_module, "_measured_share", share)
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        _low_best(),
    )
    _screened(result, tmp_path)
    assert (
        "left out by its probe: anthropic claude-haiku-5-5 (effort low): needs about $1.50 for "
        "its screen, its baseline and its first experiment, and beside the others your "
        "--tuning-budget of $8 cannot carry it; a thinking setting is left out before any model"
    ) in text
    assert "left out by its probe: anthropic claude-sonnet-5-5" not in text
    assert "screen of anthropic claude-sonnet-5-5 on the first 100 records" in text


def test_a_model_the_fit_leaves_out_after_the_thinking_entrants_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.5 needs $100 by itself and Haiku 5.5's effort low $11: effort low goes
    first and does not make room, so Sonnet goes too, and its line says the thinking
    settings went first. $8 cannot carry effort low beside Haiku alone either, so it
    stays out, and with one model left its own line is still said."""
    real = cli_module._share

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        found = real(free, seat, **kw)
        if found.name == "anthropic claude-sonnet-5-5":
            return tuning.ScreenShare(found.name, 0.0, 40.0, 0.0, 60.0, group=found.group)
        if found.name.endswith("(effort low)"):
            return tuning.ScreenShare(found.name, 0.0, 7.0, 0.0, 4.0, group=found.group)
        return found

    monkeypatch.setattr(cli_module, "_share", share)
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        ],
        _low_best(),
    )
    assert result.exit_code == 0, result.output
    assert (
        "left out before any probe: anthropic claude-sonnet-5-5: needs about $100.00 for its "
        "probe, its screen, its baseline and its first experiment, and beside the others your "
        "--tuning-budget of $8 cannot carry it, even with the thinking settings left out first"
    ) in text
    assert (
        "left out before any probe: anthropic claude-haiku-5-5 (effort low): needs about "
        "$11.00 for its probe, its screen, its baseline and its first experiment, and beside "
        "the others your --tuning-budget of $8 cannot carry it; a thinking setting is left out "
        "before any model"
    ) in text
    assert "chosen: anthropic claude-haiku-5-5, the one model left of 2 listed" in text


def test_a_thinking_entrant_a_model_that_never_fit_left_out_comes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opus 5.5 needs more than $5 by itself: Haiku 5.5's effort low goes first and makes
    no room, then Opus goes, and with Opus out $5 carries effort low again, so it is
    screened beside Haiku and Sonnet and no line says the thinking settings went."""
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "5"],
            *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5"],
        ],
        _low_best(),
    )
    _screened(result, tmp_path)
    assert "left out before any probe: anthropic claude-opus-5-5: needs about $" in text
    assert "left out before any probe: anthropic claude-sonnet-5-5" not in text
    assert "anthropic claude-haiku-5-5 (effort low): needs about" not in text
    assert "even with the thinking settings left out first" not in text
    assert "the screen asks at most 1 of the models twice" in text


def test_a_model_the_fit_leaves_out_with_no_thinking_entrant_says_nothing_of_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.5 and Opus 5.5 start thinking: neither has a thinking entrant, so a model
    the fit leaves out is named as before."""
    real = cli_module._share

    def share(free: Any, seat: Any, **kw: Any) -> Any:
        found = real(free, seat, **kw)
        if found.name == "anthropic claude-opus-5-5":
            return tuning.ScreenShare(found.name, 0.0, 40.0, 0.0, 60.0, group=found.group)
        return found

    monkeypatch.setattr(cli_module, "_share", share)
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "8"],
            *["--target-model", "claude-opus-5-5,claude-sonnet-5-5"],
        ],
        _PerSetting(),
    )
    assert result.exit_code == 0, result.output
    assert (
        "left out before any probe: anthropic claude-opus-5-5: needs about $100.00 for its "
        "probe, its screen, its baseline and its first experiment, and beside the others your "
        "--tuning-budget of $8 cannot carry it"
    ) in text
    assert "even with the thinking settings left out first" not in text
    assert "a thinking setting is left out before any model" not in text


def _fit_alone(
    shares: list[tuple[str, str | None, Any, Any]], budget: float
) -> tuple[Any, dict[str, Any]]:
    """`_fit_tuning` over bare seats: each a model's name, its thinking entrant's name or
    None, and the two shares."""
    from types import SimpleNamespace

    seats = [
        SimpleNamespace(
            name=name,
            candidate=SimpleNamespace(leave_out=lambda why, n=name: (n, why)),
            thinking=SimpleNamespace(name=thinking, left_out=None, fit_out=False)
            if thinking
            else None,
        )
        for name, thinking, _, _ in shares
    ]
    free = SimpleNamespace(
        seats=list(seats),
        found=SimpleNamespace(kept=[s.candidate for s in seats], left_out=[]),
    )
    by_name = {name: share for name, _, share, _ in shares}
    by_name |= {thinking: share for _, thinking, _, share in shares if thinking}
    cli_module._fit_tuning(free, by_name, budget)  # type: ignore[arg-type]
    return free, {seat.name: seat for seat in seats}


def _paid(name: str, screen: float, rest: float, group: str) -> Any:
    return tuning.ScreenShare(name, 0.0, screen, 0.0, rest, group=group)


def test_a_model_left_out_beside_a_free_thinking_entrant_says_the_paid_ones_went() -> None:
    """A free thinking entrant is never left out, since it frees no money: a model the fit
    leaves out after the paid ones says the paid thinking settings went first."""
    gemma, gemma_on = "ollama gemma4:12b", "ollama gemma4:12b (thinking on)"
    haiku, low = "anthropic claude-haiku-5-5", "anthropic claude-haiku-5-5 (effort low)"
    opus = "anthropic claude-opus-5-5"
    free, seats = _fit_alone(
        [
            (
                gemma,
                gemma_on,
                tuning.ScreenShare(gemma, 0, 0, 0, 0, free=True, group=gemma),
                tuning.ScreenShare(gemma_on, 0, 0, 0, 0, free=True, group=gemma),
            ),
            (haiku, low, _paid(haiku, 0.5, 0.5, haiku), _paid(low, 1.0, 0.5, haiku)),
            (opus, None, _paid(opus, 40, 60, opus), None),
        ],
        1.2,
    )
    [(name, why)] = free.found.left_out
    assert name == opus
    assert why.endswith(", even with the paid thinking settings left out first")
    assert seats[haiku].thinking.left_out is not None
    assert seats[gemma].thinking.left_out is None


def test_a_model_left_out_where_a_paid_thinking_entrant_came_back_says_nothing_of_them() -> None:
    """Mini's effort low is too dear to come back, but Haiku's does once Opus is out:
    Opus's line does not say the thinking settings were left out."""
    haiku, low = "anthropic claude-haiku-5-5", "anthropic claude-haiku-5-5 (effort low)"
    mini, mini_low = "openai gpt-5-mini", "openai gpt-5-mini (effort low)"
    opus = "anthropic claude-opus-5-5"
    free, seats = _fit_alone(
        [
            (haiku, low, _paid(haiku, 0.5, 0.5, haiku), _paid(low, 1.0, 0.5, haiku)),
            (mini, mini_low, _paid(mini, 0.5, 0.5, mini), _paid(mini_low, 5.0, 3.0, mini)),
            (opus, None, _paid(opus, 40, 60, opus), None),
        ],
        3.0,
    )
    [(name, why)] = free.found.left_out
    assert name == opus
    assert why.endswith("cannot carry it")
    assert seats[haiku].thinking.left_out is None
    assert seats[mini].thinking.left_out is not None


# ─── round 3: the lines before the probes say "at most" ──────────────────────


def test_the_lines_before_the_probes_say_at_most_since_a_probe_can_move_a_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpt-6-luna is counted as asked twice before its probe, which settles its start at
    effort low: the screen then asks no model twice, as the lines before the probes allow."""
    models = _PerSetting(**{"gpt-6-luna/thinking off": _RefusesNone("gpt-6-luna")})
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "openai", "--tuning-budget", "5"],
            *["--target-model", "gpt-6-luna,gpt-4.1-mini"],
        ],
        models=models,  # type: ignore[arg-type]
        env={"OPENAI_API_KEY": "sk-o"},
        rows=150,
    )
    _screened(result, tmp_path)
    assert (
        "the screen asks at most 1 of the models twice, once with thinking off and once thinking"
    ) in text
    assert (
        "probes: one call to each of 2 models on a training record, then one thinking to at most "
        "1 of them, counted under --tuning-budget $5"
    ) in text
    assert text.index("the screen asks at most 1") < text.index("its probe settled at effort low")
    assert "and again thinking for" not in text
