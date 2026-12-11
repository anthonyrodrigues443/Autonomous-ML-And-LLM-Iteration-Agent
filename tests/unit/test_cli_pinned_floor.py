"""A pinned prompt run under --serving-budget is held to the free floor a run that picks
is held to: refused before the Researcher, the ledger and the probe when even its fewest
tokens serve over the budget, with nothing spent. A model the wall cannot price, and a
budget between the floor and every setting's pass, go on to the run's own check.

Every provider is the fixtures' (tests/fixtures/screen); every model under test is a
fake client that reads the record it is asked."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from tests.unit.test_cli_run import _refused
from tests.unit.test_cli_screen import _Models, _screen
from tests.unit.test_cli_settings_search import _HAIKU, _PerSetting, _searched

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_FLOOR = (
    "even at its fewest tokens (the starting prompt and a typical record at 6 characters a "
    "token, one token out, no tool prompt), the starting prompt on "
)


def _no_researcher(monkeypatch: pytest.MonkeyPatch) -> None:
    def asked(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("the floor refuses before the Researcher is asked")

    monkeypatch.setattr(cli_module, "_resolve_setup", asked)


def test_a_pinned_run_under_its_free_floor_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5's floor on these records is $1.39 a month at 1,000 requests an hour: a
    budget of $1 refuses it with no model built, no probe, no spend row and no folder."""
    _no_researcher(monkeypatch)
    models = _PerSetting()
    result, _, _ = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "1"],
        models,
        real_probe=True,
    )
    said = _refused(result, tmp_path)
    assert result.exit_code == 2
    assert (
        f"{_FLOOR}claude-haiku-5-5 serves for about $1.39 a month at 1,000 requests an hour, "
        "above your --serving-budget of $1. Raise the budget, or lower --requests-per-hour. "
        "Nothing was spent."
    ) in said
    assert models.built == []
    assert "probe" not in said


def test_a_run_that_pins_the_model_and_its_effort_is_refused_by_the_floor_with_no_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _PerSetting()
    result, _, _ = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--target-effort", "low", "--tuning-budget", "2", "--serving-budget", "1"],
        models,
        real_probe=True,
    )
    said = _refused(result, tmp_path)
    assert f"{_FLOOR}claude-haiku-5-5 serves for about $1.39 a month" in said
    assert said.endswith("Nothing was spent.")
    assert "the baseline alone" not in said
    assert models.built == []


@pytest.mark.parametrize(
    "flags",
    [
        ["--target-backend", "ollama", "--target-model", "gemma4:12b"],
        ["--model", "gemma4:12b"],
    ],
    ids=["named-by-target-model", "the-ollama-default"],
)
def test_a_pinned_local_model_under_its_one_box_is_refused_naming_the_cheapest_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    """On a local model the floor is the box: one GPU that holds the weights, at any
    tokens, so the line names it and says no request rate helps."""
    _no_researcher(monkeypatch)
    models = _Models()
    result, _, _ = _screen(
        tmp_path, monkeypatch, [*flags, "--serving-budget", "100"], models=models
    )
    said = _refused(result, tmp_path)
    assert (
        f"{_FLOOR}gemma4:12b serves for about $383.98 a month at 1,000 requests an hour, above "
        "your --serving-budget of $100; the cheapest machine that could hold it is aws "
        "g4dn.xlarge at $383.98 a month, so no request rate fits this budget. Raise the "
        "budget. Nothing was spent."
    ) in said
    assert "lower --requests-per-hour" not in said
    assert models.built == []


def test_a_model_the_wall_cannot_price_is_not_refused_by_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local model with no size in its name has no box to price: the floor says
    nothing, and the run's own check after the probe says the budget cannot be held."""
    result, _, text = _screen(
        tmp_path, monkeypatch, ["--model", "tinyllama:latest", "--serving-budget", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "even at its fewest tokens" not in text
    assert (
        "the serving budget cannot be checked against the baseline: tinyllama:latest runs "
        "locally and its size is not in its name, so no GPU can be sized"
    ) in text
    assert "probe: 1 call on a training record" in text


def test_a_budget_over_the_floor_and_under_every_pass_is_refused_after_the_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The band the floor leaves: $2 is over Haiku 5.5's $1.39 floor, so the run probes
    and searches every setting, and its own check refuses it after, naming that spend."""
    models = _PerSetting()
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_HAIKU, "--tuning-budget", "2", "--serving-budget", "2"],
        models,
        real_probe=True,
    )
    assert result.exit_code == 2
    assert "even at its fewest tokens" not in text
    assert (
        "the baseline alone (the starting prompt on claude-haiku-5-5) costs about $20.80 a month "
        "at 1,000 requests an hour"
    ) in text
    assert "above your --serving-budget of $2" in text
    assert "The probe and the settings search made 400 calls" in text
