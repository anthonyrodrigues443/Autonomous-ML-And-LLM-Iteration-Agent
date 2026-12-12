"""The model screen priced from each entrant's first pass, as the settings search prices
a setting: the tokens in and out the pass averaged a record, never the probe's one record.
A tie, a leave-out over --serving-budget, the choice line, the board, prompts.yaml, the
run's own check, v0, the session's wall, the estimate and the money fallback all read
that pass; a model no pass priced, the one left after the probes, keeps its probe.

Every provider is the fixtures' (tests/fixtures/screen); every model under test is a
fake client that reads the record it is asked."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from iterate.core import tuning
from tests.unit.test_cli_screen import _Models, _screen, _screened, _stopped
from tests.unit.test_cli_screen_choice import _Reader, _run, _yaml
from tests.unit.test_cli_settings_search import _PAIR, _Asked, _PerSetting, _searched

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_DEEPSEEK = {"DEEPSEEK_API_KEY": "sk-d"}
_PICK = ["--providers", "deepseek", "--tuning-budget", "2"]
_OVER = "a month at 1,000 requests an hour at the tokens its pass averaged a record"


def _flash(probe: tuple[int, int], later: tuple[int, int], **kw: Any) -> _Reader:
    """deepseek-flash billed ``probe`` on its probe and ``later`` on every call after."""
    reader = _Reader("deepseek-flash", later=later, **kw)
    reader.usage = probe
    return reader


def test_a_model_whose_probe_serves_over_the_budget_and_its_pass_under_is_screened_and_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """flash's probe read 2,000 tokens, $466.91 a month, over $250; its pass averaged
    198.3 a record, $72.34. It is screened, kept and chosen, and every serving figure
    the run prints and records for it is its pass's."""
    models = _Models(
        **{
            "deepseek-flash": _flash((2000, 33), (120, 33)),
            "deepseek-v4-pro": _Reader("deepseek-v4-pro", wrong=(1, 2, 4, 5)),
        }
    )
    result, built, _ = _run(
        tmp_path, monkeypatch, [*_PICK, "--serving-budget", "250"], env=_DEEPSEEK, models=models
    )
    text = _screened(result, tmp_path)
    assert "left out by its probe" not in text
    assert "$466.91" not in text
    assert "chosen: deepseek deepseek-flash, 1.0000 on the first 24 records" in text
    assert (
        "serving the starting prompt a month at 1,000 requests an hour: deepseek deepseek-flash "
        "about $72.34, deepseek deepseek-v4-pro about $211.03."
    ) in text
    assert "serves for about $72.34 a month (chosen)" in text
    assert built["model"] == "deepseek-flash"
    ranked = {row["model"]: row for row in _yaml(tmp_path)["screen"]["ranked"]}
    assert ranked["deepseek-flash"]["serving_usd_per_month"] == pytest.approx(72.34)
    assert ranked["deepseek-v4-pro"]["serving_usd_per_month"] == pytest.approx(211.03)


def test_a_starting_setting_whose_pass_serves_over_the_budget_is_left_out_by_the_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5 with thinking off: its probe $20.80, under $700, its pass 19,801 tokens
    in a record, $1,457.53. Left out by the screen before the check, with that figure and
    its spend; its thinking entrant at effort low is still screened, and kept."""
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", later=(20000, 33)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5"),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6)),
        }
    )
    result, _, text = _searched(tmp_path, monkeypatch, [*_PAIR, "--serving-budget", "700"], models)
    _screened(result, tmp_path)
    why = f"serves for about $1,457.53 {_OVER}, above your --serving-budget of $700"
    assert (
        "screen of anthropic claude-haiku-5-5 (thinking off) on the first 100 records: 99 calls, $"
    ) in text
    assert f"; left out: {why}" in text
    assert (
        "screen of anthropic claude-haiku-5-5 (effort low) on the first 100 records: 99 calls"
        in (text)
    )
    assert models.calls("claude-haiku-5-5/thinking off") == 1 + 99
    screen = _yaml(tmp_path)["screen"]
    assert {
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "label": "thinking off",
        "why": why,
    } in screen["left_out"]
    labels = {(row["model"], row.get("label")) for row in screen["ranked"]}
    assert ("claude-haiku-5-5", "effort low") in labels
    assert ("claude-haiku-5-5", "thinking off") not in labels


def test_a_tie_on_score_goes_to_the_cheaper_to_serve_at_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both answer every record alike. At their probes flash serves for $55.19 and
    v4-pro for $211.03; at their passes flash's 963.3 tokens in a record make it $239.88,
    so the tie goes to v4-pro."""
    models = _Models(
        **{
            "deepseek-flash": _flash((120, 33), (1000, 33)),
            "deepseek-v4-pro": _Reader("deepseek-v4-pro"),
        }
    )
    result, built, _ = _run(tmp_path, monkeypatch, _PICK, env=_DEEPSEEK, models=models)
    text = _screened(result, tmp_path)
    assert (
        "chosen: deepseek deepseek-v4-pro, 1.0000 on the first 24 records; runner-up deepseek "
        "deepseek-flash, 1.0000 on the first 24 records"
    ) in text
    assert "an equal score goes to the cheaper to serve" in text
    assert (
        "deepseek deepseek-v4-pro about $211.03, deepseek deepseek-flash about $239.88. Chosen on "
        "score alone: cost only breaks a tie"
    ) in text
    assert "$55.19" not in text
    assert built["model"] == "deepseek-v4-pro"


def test_with_no_search_the_runs_check_v0_the_wall_and_the_estimate_read_the_screen_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two models that each take one setting: no settings search after the screen. flash
    answered its probe in 33 tokens and its pass in 58.9 a record; everything after the
    choice is sized from that pass, read free from the cache."""
    checked: list[Any] = []
    real = cli_module._refuse_over_budget

    def spy(*args: Any, **kwargs: Any) -> None:
        checked.append(kwargs.get("probe"))
        real(*args, **kwargs)

    monkeypatch.setattr(cli_module, "_refuse_over_budget", spy)
    models = _Models(
        **{
            "deepseek-flash": _flash((120, 33), (120, 60)),
            "deepseek-v4-pro": _Reader("deepseek-v4-pro", wrong=(1, 2, 4, 5)),
        }
    )
    result, built, _ = _run(
        tmp_path, monkeypatch, [*_PICK, "--serving-budget", "500"], env=_DEEPSEEK, models=models
    )
    text = _screened(result, tmp_path)
    source = "the chosen setting's pass on 24 training records"
    assert (
        "settings search: neither of the top 2 takes a setting but the one it starts at, so "
        "there is none to search"
    ) in text
    assert f"one answer: about 59 tokens ({source}), at most 64" in text
    (probe,) = checked
    assert probe.source == source
    assert probe.tokens_out == pytest.approx(58.875)
    assert built["loop"]["wall"].facts_of.keywords["probe"] == probe
    v0 = _yaml(tmp_path)["versions"][0]["serving"]
    assert v0["usd_per_month"] == pytest.approx(77.85)
    assert any(source in line for line in v0["basis"])


def test_the_screen_block_names_the_pass_and_leaves_a_model_out_in_its_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _Models(**{"deepseek-flash": _Reader("deepseek-flash", wrong=(1,))})
    result, _, text = _run(
        tmp_path, monkeypatch, [*_PICK, "--serving-budget", "100"], env=_DEEPSEEK, models=models
    )
    _screened(result, tmp_path)
    why = f"serves for about $211.03 {_OVER}, above your --serving-budget of $100"
    assert f"left out by the screen: deepseek deepseek-v4-pro: {why}" in text
    screen = _yaml(tmp_path)["screen"]
    assert {"provider": "deepseek", "model": "deepseek-v4-pro", "why": why} in screen["left_out"]
    assert (
        "Each model's serving price is read from its first pass, at the tokens it averaged a "
        "record; one over --serving-budget there was left out before the check."
    ) in screen["rule"]
    assert [row["model"] for row in screen["ranked"]] == ["deepseek-flash"]


def test_when_every_model_serves_over_the_budget_at_its_pass_the_run_is_refused_after_the_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each probe serves under $250 and each pass, at 2,880 tokens in a record, over it:
    both are left out by the screen, and the refusal names what the probes and the screen
    spent."""
    models = _Models(
        **{
            "deepseek-flash": _flash((120, 33), (3000, 33)),
            "deepseek-v4-pro": _Reader("deepseek-v4-pro", later=(3000, 33)),
        }
    )
    result, _, _ = _run(
        tmp_path, monkeypatch, [*_PICK, "--serving-budget", "250"], env=_DEEPSEEK, models=models
    )
    said = _stopped(result, tmp_path)
    assert "no model is left to pick from: " in said
    assert f"deepseek deepseek-flash: serves for about $659.63 {_OVER}" in said
    assert f"deepseek deepseek-v4-pro: serves for about $2,870.56 {_OVER}" in said
    assert "The probes and the screen made 48 calls, $" in said
    assert models.clients["deepseek-flash"].calls == 24


def test_one_model_left_after_the_probes_is_priced_at_its_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No screen pass prices it: its board row and the run's own check read its probe,
    $55.19 a month, and a budget under that is the run's own refusal after the probe."""
    alone = {"without": ("deepseek-v4-pro",)}
    result, _, _ = _screen(tmp_path, monkeypatch, _PICK, env=_DEEPSEEK, lists=alone)
    text = _screened(result, tmp_path)
    assert "chosen: deepseek deepseek-flash, the one model left of 1 listed" in text
    (row,) = _yaml(tmp_path)["screen"]["ranked"]
    assert row["serving_usd_per_month"] == pytest.approx(55.19)
    result, _, _ = _screen(
        tmp_path, monkeypatch, [*_PICK, "--serving-budget", "50"], env=_DEEPSEEK, lists=alone
    )
    said = _stopped(result, tmp_path)
    assert "no model is left to pick from" not in said
    assert (
        "the baseline alone (the starting prompt on deepseek-flash) costs about $55.19 a month "
        "at 1,000 requests an hour on deepseek deepseek-flash, above your --serving-budget of "
        "$50. Raise the budget, or lower --requests-per-hour. The probes made 1 call, $"
    ) in said


def _fits_a_short_answer(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The estimate as a budget that carries an answer under 100 tokens and no longer;
    keeps what each estimate was sized from."""
    seen: list[dict[str, Any]] = []

    def sized(records: Any, **kw: Any) -> Any:
        seen.append(kw)
        short = kw["answer"].typical < 100
        return SimpleNamespace(priced=True, run_fits=lambda budget: short, needed=9.0)

    monkeypatch.setattr(cli_module, "_sized", sized)
    return seen


_LONG_PROBE = SimpleNamespace(answer=tuning.AnswerSize(184.0, "the probe's reply"), in_factor=1.4)
_SHORT_PASS = cli_module._PassSize(
    tuning.AnswerSize(33.0, "the chosen setting's pass on 100 training records"), 1.2, 472.4
)


def test_the_money_fallback_sizes_a_pair_from_its_pass_not_its_long_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _fits_a_short_answer(monkeypatch)
    asked: list[tuple[Any, Any]] = []

    def pass_size(asking: Any, settings: Any, rows: Any, **kw: Any) -> Any:
        asked.append((settings, kw["run"]))
        return _SHORT_PASS

    monkeypatch.setattr(cli_module, "_pass_size", pass_size)
    pair = cli_module._Pair(
        name="m (effort low)",
        model=SimpleNamespace(paid=True, asking=_Asked(), plan=None),
        settings="low",
        probe=_LONG_PROBE,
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
    assert asked == [("low", "r")]
    assert seen[0]["answer"] is _SHORT_PASS.answer
    assert seen[0]["in_factor"] == _SHORT_PASS.in_factor
    monkeypatch.setattr(cli_module, "_pass_size", lambda *a, **kw: None)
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
    assert chosen is None
    assert passed == [(pair, 9.0)]
    assert seen[-1]["answer"] is _LONG_PROBE.answer


def test_the_money_fallback_after_the_screen_sizes_each_entrant_from_its_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entrant at effort low, on a model that starts with thinking off, is sized from
    effort low's own pass, not the starting setting's."""
    seen = _fits_a_short_answer(monkeypatch)
    asked: list[tuple[Any, Any]] = []

    def pass_size(asking: Any, settings: Any, rows: Any, **kw: Any) -> Any:
        asked.append((settings, kw["run"]))
        return _SHORT_PASS if settings == "low" else None

    monkeypatch.setattr(cli_module, "_pass_size", pass_size)
    monkeypatch.setattr(
        cli_module,
        "_seat_best",
        lambda seat, ledger, totals, entrant: ("low", _LONG_PROBE, 0.01, 99),
    )
    seat = SimpleNamespace(
        candidate=SimpleNamespace(paid=True, model="m"),
        asking=_Asked(settings="off"),
        plan=None,
        scope="s",
        two_entrants=False,
        best_entrant="",
    )
    free = SimpleNamespace(
        entrants={"m": seat}, seats=[seat], records=SimpleNamespace(loop=[], rest=[])
    )
    ledger = SimpleNamespace(
        budget=lambda: 2.0, spent=lambda: 0.5, dearest_reply_usd=lambda scope, model: 0.0
    )
    picked, passed = cli_module._affordable(
        free,  # type: ignore[arg-type]
        ledger,  # type: ignore[arg-type]
        SimpleNamespace(ranked=[SimpleNamespace(name="m")]),
        sample=None,  # type: ignore[arg-type]
        cache_path=None,  # type: ignore[arg-type]
        rows=None,  # type: ignore[arg-type]
        run="r",
        max_iterations=3,
        patience=2,
    )
    assert asked == [("low", "r")]
    assert picked is seat
    assert passed == []
    assert seen[0]["answer"] is _SHORT_PASS.answer
    assert seen[0]["in_factor"] == _SHORT_PASS.in_factor


def test_the_screen_and_the_settings_search_price_one_pair_alike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5 with thinking off: its probe wrote 33 tokens, $20.80 a month, its pass
    49.8 a record, $26.95. The screen's board and the settings search's both say $26.95,
    read from the same cached pass through the same price."""
    models = _PerSetting(
        **{
            "claude-haiku-5-5/thinking off": _Reader("claude-haiku-5-5", later=(120, 50)),
            "claude-haiku-5-5/effort low": _Reader("claude-haiku-5-5", wrong=(3,)),
            "claude-sonnet-5-5/between tool calls": _Reader("claude-sonnet-5-5", wrong=(3, 6)),
        }
    )
    result, _, text = _searched(tmp_path, monkeypatch, _PAIR, models)
    _screened(result, tmp_path)
    assert "anthropic claude-haiku-5-5 (thinking off) about $20.80" not in text
    assert (
        "anthropic claude-haiku-5-5 (thinking off): 1.0000, 1.0000 both chunks on 120 records; "
        "119 calls, $0.0044; serves for about $26.95 a month (chosen)"
    ) in text
    kept = _yaml(tmp_path)
    (screened,) = [
        row
        for row in kept["screen"]["ranked"]
        if row["model"] == "claude-haiku-5-5" and row.get("label") == "thinking off"
    ]
    (searched,) = [
        row
        for row in kept["settings"]["tried"]
        if row["model"] == "claude-haiku-5-5" and row["label"] == "thinking off"
    ]
    assert screened["serving_usd_per_month"] == pytest.approx(26.95)
    assert searched["serving_usd_per_month"] == screened["serving_usd_per_month"]
