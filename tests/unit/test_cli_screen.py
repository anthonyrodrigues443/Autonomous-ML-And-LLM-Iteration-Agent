"""A prompt run that picks its model, up to the screen: the trigger, the keys, the free
stages, the line naming who gets records, a probe per candidate, the measured cuts, and
the stop before anything is written while more than one model is left. A pinned run
prints what it printed before, with its memory named by its provider and model.

Every provider is the fixtures' (tests/fixtures/screen); every model under test is a
fake client the probe asks."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from tests.unit import screen_fixtures as fx
from tests.unit.test_cli_run import _plain, _ProbeClient, _prompt_run, _refused

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


class _Models:
    """Every model under test the run builds: the client named for it, else one that
    answers "toxic" in 33 tokens. Keeps what each was built with."""

    def __init__(self, **clients: Any) -> None:
        self.clients = clients
        self.built: list[tuple[str, str, str | None]] = []

    def __call__(self, backend: str, *, model: str, api_key: str | None, **kw: Any) -> Any:
        self.built.append((backend, model, api_key))
        return self.clients.get(model) or _ProbeClient(model=model)


class _Cut(_ProbeClient):
    """A model that writes all of a 64-token cap, and answers in 100 with room for more."""

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        self.usage = (120, 64) if kwargs.get("max_tokens") == 64 else (120, 100)
        return super().chat(messages, tools=tools, **kwargs)


class _AlwaysCut(_ProbeClient):
    """A model that writes all of whatever cap it is asked at."""

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        self.usage = (120, int(kwargs.get("max_tokens") or 64))
        return super().chat(messages, tools=tools, **kwargs)


def _quota() -> Exception:
    """DeepSeek's answer to a key whose account is out of credit."""
    import httpx
    from openai import RateLimitError

    request = httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    body = {
        "error": {
            "message": "You exceeded your current quota",
            "type": "insufficient_quota",
            "code": "insufficient_quota",
        }
    }
    return RateLimitError(
        "quota", response=httpx.Response(429, request=request, json=body), body=body["error"]
    )


def _screen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    *,
    models: _Models | None = None,
    env: dict[str, str] | None = None,
    saved: dict[str, Any] | None = None,
    lists: dict[str, Any] | None = None,
    down: tuple[str, ...] = (),
) -> tuple[Any, dict[str, Any], str]:
    from iterate.llm import factory

    fx.serve_pages(monkeypatch, down=down)
    fx.serve_lists(monkeypatch, **(lists or {}))
    built = models or _Models()
    monkeypatch.setattr(factory, "build_target_client", built)
    result, captured = _prompt_run(tmp_path, monkeypatch, extra, env=env, saved=saved)
    captured["models"] = built
    return result, captured, " ".join(_plain(result.output).split())


def _stopped(result: Any, tmp_path: Path) -> str:
    """A run stopped once its probes were made: no run folder, the memory where it was,
    and the run's spend closed."""
    assert result.exit_code == 1, result.output
    assert not (tmp_path / ".iterate" / "runs").exists()
    assert sorted(p.name for p in tmp_path.glob("m*")) == ["m.db"]
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        closed = conn.execute("SELECT closed_at FROM tuning_runs").fetchall()
    finally:
        conn.close()
    assert len(closed) == 1
    assert closed[0][0] is not None
    return " ".join(_plain(result.output).split())


_OLLAMA = ["--providers", "ollama"]


# ─── when a run picks ─────────────────────────────────────────────────────────


def test_providers_with_no_target_model_screen_the_models_they_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _screen(tmp_path, monkeypatch, _OLLAMA)
    _stopped(result, tmp_path)
    assert (
        "model screen: iterate picks the model among the providers you allow (ollama, from --providers)"
        in text
    )
    assert (
        "left out before any probe: ollama nomic-embed-text:latest: Ollama says it cannot write text or call a tool"
        in text
    )
    assert (
        "probe of ollama gemma4:12b: 1 call on a training record, 33 tokens out of 64, free" in text
    )
    assert "probe of ollama qwen3:14b: 1 call on a training record" in text
    assert "the screen that picks among them is not built yet; pin one with --target-model" in text
    assert "The probes made 2 calls, with no API fees." in text
    assert [m for _, m, _ in built["models"].built] == ["gemma4:12b", "qwen3:14b"]
    assert built["loop"].get("target") is None


def test_a_saved_list_screens_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, _, text = _screen(tmp_path, monkeypatch, [], saved={"allowed": ["ollama"]})
    _stopped(result, tmp_path)
    assert "(ollama, saved by iterate setup)" in text


def test_with_no_list_saved_the_screen_names_ollama_as_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _screen(tmp_path, monkeypatch, ["--target-model", "gemma4:12b,qwen3:14b"])
    _stopped(result, tmp_path)
    assert "(ollama, the default with no list saved)" in text


def test_with_no_list_and_no_target_flags_the_run_is_as_before_with_one_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _screen(tmp_path, monkeypatch, ["--model", "gemma4:12b"])
    assert result.exit_code == 0, result.output
    assert "model screen" not in text
    assert "model under test: ollama gemma4:12b at http://localhost:11434" in text
    assert (
        "to let iterate pick the model, allow providers with `iterate setup` or pass --providers"
        in text
    )
    assert built["model"] == "gemma4:12b"


def test_one_target_model_pins_with_no_hint_and_no_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _screen(
        tmp_path, monkeypatch, ["--model", "g", "--target-model", "gemma4:12b", *_OLLAMA]
    )
    assert result.exit_code == 0, result.output
    assert "model screen" not in text
    assert "to let iterate pick" not in text
    assert "probe: 1 call on a training record, 33 tokens out of 64, free" in text
    assert built["model"] == "gemma4:12b"


def test_target_model_a_b_narrows_the_screen_and_one_left_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = _ProbeClient(model="qwen3:14b", error=RuntimeError("model not loaded"))
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        ["--target-model", "gemma4:12b,qwen3:14b", *_OLLAMA],
        models=_Models(**{"qwen3:14b": broken}),
    )
    assert result.exit_code == 0, result.output
    assert "narrowed to gemma4:12b, qwen3:14b" in text
    assert (
        "left out by its probe: ollama qwen3:14b: probe: ollama qwen3:14b did not answer one "
        "training record, asked twice (RuntimeError: model not loaded). The probe spent nothing."
    ) in text
    assert "chosen: ollama gemma4:12b, the one model left of 2 listed" in text
    assert "model under test: ollama gemma4:12b at http://localhost:11434" in text
    assert built["model"] == "gemma4:12b"
    assert built["loop"]["target"].name == "prompt ollama/gemma4:12b"


def test_a_name_no_allowed_provider_serves_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(tmp_path, monkeypatch, ["--target-model", "gemma4:12b,llama9", *_OLLAMA])
    assert (
        "--target-model names llama9, which ollama does not serve this key. Check the names "
        "in each provider's model list"
    ) in _refused(result, tmp_path)


def test_a_name_meant_for_a_provider_whose_list_was_not_read_is_called_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic,openai", "--tuning-budget", "1"],
            *["--target-model", "claude-haiku-5-5,gpt-4.1-mini"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant", "OPENAI_API_KEY": "sk-o"},
        lists={"broken": ("anthropic",)},
    )
    text = _refused(result, tmp_path)
    assert "anthropic left out: its model list could not be read (ConnectError)" in text
    assert (
        "--target-model names claude-haiku-5-5, which openai does not serve this key; "
        "anthropic could not be checked, its model list or price page unread. Run again, or "
        "check the names in each provider's model list"
    ) in text


def test_names_no_provider_could_be_read_for_are_called_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "1"],
            *["--target-model", "claude-haiku-5-5,claude-opus-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        lists={"broken": ("anthropic",)},
    )
    assert (
        "--target-model names claude-haiku-5-5, claude-opus-5, which could not be checked: "
        "anthropic left out, its model list or price page unread. Run again, or check the "
        "names in each provider's model list"
    ) in _refused(result, tmp_path)


@pytest.mark.parametrize("named", ["gemma4:12b,", "gemma4:12b, gemma4:12b"])
def test_one_name_with_commas_pins_that_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    result, built, text = _screen(tmp_path, monkeypatch, ["--target-model", named, *_OLLAMA])
    assert result.exit_code == 0, result.output
    assert "model screen" not in text
    assert "model under test: ollama gemma4:12b at http://localhost:11434" in text
    assert built["model"] == "gemma4:12b"
    assert built["loop"]["target"].name == "prompt ollama/gemma4:12b"


def test_commas_and_no_name_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, _, _ = _screen(tmp_path, monkeypatch, ["--target-model", " , ", *_OLLAMA])
    assert "--target-model names no model" in _refused(result, tmp_path)


def test_a_screen_refuses_one_address_for_every_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        [*_OLLAMA, "--target-model", "a,b", "--target-base-url", "http://x:1"],
    )
    assert "--target-base-url names where one model under test is served" in _refused(
        result, tmp_path
    )


# ─── keys ─────────────────────────────────────────────────────────────────────


def test_a_key_a_provider_refuses_refuses_the_run_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek,groq", "--tuning-budget", "1"],
        env={"DEEPSEEK_API_KEY": "sk-d", "GROQ_API_KEY": "gsk-wrong"},
        lists={"refused": ("groq",)},
    )
    text = _refused(result, tmp_path)
    assert "https://api.groq.com/openai/v1 refused the groq key from GROQ_API_KEY" in text
    assert "gsk-wrong" not in text


def test_a_provider_with_no_key_is_left_out_with_a_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    result, _, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama,openai"],
        lists={"asked": asked},
    )
    _stopped(result, tmp_path)
    assert "openai left out: no key, set OPENAI_API_KEY" in text
    assert asked == []


def test_with_no_provider_ready_the_run_is_refused_naming_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(tmp_path, monkeypatch, ["--providers", "openai,vllm"])
    assert (
        "none of the providers this run may pick from is ready: openai (no key, set "
        "OPENAI_API_KEY), vllm (no base URL saved)"
    ) in _refused(result, tmp_path)


def test_the_exported_target_key_is_not_read_in_a_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "1"],
        env={"ITERATE_TARGET_API_KEY": "the-one-model-key", "DEEPSEEK_API_KEY": "sk-deep"},
        lists={"asked": asked, "without": ("deepseek-v4-pro",)},
    )
    assert result.exit_code == 0, result.output
    assert "ITERATE_TARGET_API_KEY is exported and not read" in text
    assert asked == ["deepseek:sk-deep"]
    assert [key for _, _, key in built["models"].built] == ["sk-deep"]
    assert built["api_key"] == "sk-deep"


# ─── money before any call ────────────────────────────────────────────────────


def test_a_paid_screen_with_no_tuning_budget_is_refused_with_its_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, _ = _screen(
        tmp_path, monkeypatch, ["--providers", "openai"], env={"OPENAI_API_KEY": "sk-o"}
    )
    text = _refused(result, tmp_path)
    assert "a run that picks its model asks each of 4 candidates on 24 training records" in text
    assert "among them paid models of openai: about $" in text
    assert "and only --tuning-budget bounds it. Pass --tuning-budget" in text
    assert built["models"].built == []


def test_a_free_screen_needs_no_tuning_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(tmp_path, monkeypatch, _OLLAMA)
    _stopped(result, tmp_path)


def test_the_serving_floor_leaves_out_a_model_for_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "openai", "--tuning-budget", "5", "--serving-budget", "30"],
        env={"OPENAI_API_KEY": "sk-o"},
    )
    text = " ".join(_plain(result.output).split())
    assert result.exit_code == 0, result.output
    assert (
        "left out before any probe: openai gpt-4o: even at its fewest tokens it serves for "
        "about $32.85 a month at 1,000 requests an hour, above your --serving-budget of $30"
    ) in text
    # The ones left were probed; two then were over at the tokens their probes measured.
    assert [m for _, m, _ in built["models"].built] == ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini"]
    assert (
        "left out by its probe: openai gpt-4.1-mini: serves for about $73.58 a month at 1,000 "
        "requests an hour at the tokens its probe measured, above your --serving-budget of $30"
    ) in text
    assert "chosen: openai gpt-4o-mini" in text
    # The run's spend line is the chosen model's own; the next says what the probes of the
    # models not chosen spent, and the run's total.
    assert (
        "tuning spend: $0.0000378 on openai gpt-4o-mini, 1 call, 120 tokens in and 33 out, "
        "calls to the model under test and 2 calls, $0.000605, to probe 2 other models before "
        "this one was chosen; $0.000643 of $5 in all"
    ) in text


def test_a_serving_budget_alone_leaves_out_a_model_with_no_live_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "ollama,anthropic", "--serving-budget", "1000"],
            *["--target-model", "claude-haiku-5-5,gemma4:12b"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        down=("haiku-5-5",),
    )
    assert result.exit_code == 0, result.output
    assert "anthropic claude-haiku-5-5: no live price (" in text
    assert "so no budget can count it" in text


def test_when_no_model_fits_the_serving_budget_the_run_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "openai", "--tuning-budget", "5", "--serving-budget", "1"],
        env={"OPENAI_API_KEY": "sk-o"},
    )
    text = _refused(result, tmp_path)
    assert "no model is left to pick from: " in text
    assert "openai gpt-4o-mini: even at its fewest tokens it serves for about $" in text
    assert built["models"].built == []


def test_the_tuning_budget_leaves_out_the_dearest_first_with_its_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "0.6"],
            *["--target-model", "claude-haiku-5-5,claude-opus-5-5,claude-sonnet-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    assert result.exit_code in (0, 1), result.output
    assert "left out before any probe: anthropic claude-opus-5-5: needs about $" in text
    assert "and beside the others your --tuning-budget of $0.60 cannot carry it" in text
    assert "claude-opus-5-5" not in [m for _, m, _ in built["models"].built]


# ─── the notice, the probes and the stop ─────────────────────────────────────


def test_the_notice_names_every_provider_that_gets_records_and_how_many(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama,deepseek", "--tuning-budget", "2"],
        env={"DEEPSEEK_API_KEY": "sk-d"},
    )
    _stopped(result, tmp_path)
    assert (
        "records go to 2 providers before the model is chosen: ollama, 1 training record to "
        "each of its 2 models; deepseek, 1 training record to each of its 2 models, the label "
        "never sent. The holdout goes only to the model chosen. Pin one with --target-model, "
        "or narrow with --providers"
    ) in text
    # Printed before the first probe is sent.
    assert text.index("records go to") < text.index("probe of ")


def test_a_probe_cut_at_the_cap_is_asked_again_with_room_to_think(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = _Cut(model="deepseek-flash")
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env={"DEEPSEEK_API_KEY": "sk-d"},
        models=_Models(**{"deepseek-flash": cut}),
        lists={"without": ("deepseek-v4-pro",)},
    )
    assert result.exit_code == 0, result.output
    assert (
        "probe of deepseek deepseek-flash: it wrote all 64 tokens an answer is allowed, so it is asked again with room for 512"
        in text
    )
    assert [r["max_tokens"] for r in cut.requests] == [64, 512]
    assert "100 tokens out of 512" in text
    # Chosen, it is asked at 512 from here on, and its spend is sized at 512.
    assert built["loop"]["target"].settings.max_tokens == 512
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        priced = conn.execute("SELECT max_tokens FROM tuning_prices").fetchall()
        run = conn.execute("SELECT max_tokens FROM tuning_runs").fetchall()
    finally:
        conn.close()
    assert priced == [(512,)]
    assert run == [(512,)]


def test_a_cut_probe_with_the_cap_named_is_left_out_not_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = _Cut(model="gemma4:12b")
    result, _, text = _screen(
        tmp_path,
        monkeypatch,
        [*_OLLAMA, "--target-max-tokens", "64"],
        models=_Models(**{"gemma4:12b": cut}),
    )
    assert result.exit_code == 0, result.output
    assert "chosen: ollama qwen3:14b" in text
    assert [r["max_tokens"] for r in cut.requests] == [64]
    assert (
        "left out by its probe: ollama gemma4:12b: probe: ollama gemma4:12b wrote all 64 tokens"
        in text
    )


def test_every_probe_failing_refuses_the_run_with_what_the_probes_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no = RuntimeError("down")
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        _OLLAMA,
        models=_Models(
            **{"gemma4:12b": _ProbeClient(error=no), "qwen3:14b": _ProbeClient(error=no)}
        ),
    )
    assert result.exit_code == 2, result.output
    text = " ".join(_plain(result.output).split())
    assert "no model is left to pick from: ollama nomic-embed-text:latest" in text
    assert "The probes made 0 calls, so nothing was spent." in text
    assert not (tmp_path / ".iterate" / "runs").exists()


def test_a_paid_probe_that_fails_counts_once_among_the_models_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = _ProbeClient(model="deepseek-v4-pro", error=RuntimeError("down"))
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env={"DEEPSEEK_API_KEY": "sk-d"},
        models=_Models(**{"deepseek-v4-pro": broken}),
    )
    assert result.exit_code == 0, result.output
    assert (
        "left out by its probe: deepseek deepseek-v4-pro: probe: deepseek deepseek-v4-pro" in text
    )
    assert "chosen: deepseek deepseek-flash, the one model left of 2 listed" in text
    assert built["model"] == "deepseek-flash"


@pytest.mark.parametrize("providers", ["deepseek,ollama", "ollama,deepseek"])
def test_one_providers_spend_limit_leaves_its_models_out_and_the_rest_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, providers: str
) -> None:
    limited = _ProbeClient(model="deepseek-flash", error=_quota())
    pro = _ProbeClient(model="deepseek-v4-pro")
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", providers, "--tuning-budget", "2"],
            *["--target-model", "deepseek-flash,deepseek-v4-pro,gemma4:12b"],
        ],
        env={"DEEPSEEK_API_KEY": "sk-d"},
        models=_Models(**{"deepseek-flash": limited, "deepseek-v4-pro": pro}),
    )
    assert result.exit_code == 0, result.output
    limit = (
        "was not sent: the provider says this account's spend limit is reached "
        "(HTTP 429: insufficient_quota). The probe spent nothing."
    )
    assert (
        f"left out by its probe: deepseek deepseek-flash: the probe, one call to deepseek deepseek-flash on a training record, {limit}"
        in text
    )
    # DeepSeek's other model is never sent its probe; Ollama's is asked as before.
    assert (
        f"left out by its probe: deepseek deepseek-v4-pro: the probe, one call to deepseek deepseek-v4-pro on a training record, {limit}"
        in text
    )
    assert pro.requests == []
    assert (
        "probe of ollama gemma4:12b: 1 call on a training record, 33 tokens out of 64, free" in text
    )
    assert "chosen: ollama gemma4:12b, the one model left of 3 listed" in text
    assert built["model"] == "gemma4:12b"
    # The model chosen does not inherit the other provider's stop.
    assert "the provider stopped the calls" not in text
    assert "base baseline 0.7000" in text
    rows = (
        sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
        .execute("SELECT model, stopped_code FROM tuning_runs")
        .fetchall()
    )
    assert rows == [("gemma4:12b", None)]


def test_the_spend_line_is_the_chosen_models_and_names_what_the_other_probes_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "ollama,deepseek", "--tuning-budget", "2"],
            *["--target-model", "gemma4:12b,deepseek-flash"],
        ],
        env={"DEEPSEEK_API_KEY": "sk-d"},
        models=_Models(**{"deepseek-flash": _AlwaysCut(model="deepseek-flash")}),
    )
    assert result.exit_code == 0, result.output
    assert built["model"] == "gemma4:12b"
    assert (
        "tuning spend: no API fees on ollama gemma4:12b, 1 call, 120 tokens in and 33 out, "
        "calls to the model under test and 2 calls, $0.000763, to probe 1 other model before "
        "this one was chosen; $0.000763 of $2 in all"
    ) in text
    kept = yaml.safe_load((tmp_path / ".iterate" / "runs" / "t" / "prompts.yaml").read_text())
    assert kept["tuning"]["counts"] == (
        "calls to the model under test, and the probes of the other models before it was chosen"
    )


def test_the_measured_fit_counts_what_the_probes_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits: list[tuple[float, bool]] = []
    real = cli_module._fit_tuning

    def fit(free: Any, shares: Any, budget: float, **kw: Any) -> None:
        fits.append((kw.get("spent", 0.0), kw.get("probed", False)))
        real(free, shares, budget, **kw)

    monkeypatch.setattr(cli_module, "_fit_tuning", fit)
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env={"DEEPSEEK_API_KEY": "sk-d"},
    )
    _stopped(result, tmp_path)
    probes = (120 * 0.3 + 33 * 1.2) / 1e6 + (120 * 1.32 + 33 * 3.96) / 1e6
    assert fits[0] == (0.0, False)
    assert fits[1][1] is True
    assert fits[1][0] == pytest.approx(probes)


def test_the_interim_stop_shows_each_model_left_and_closes_the_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env={"DEEPSEEK_API_KEY": "sk-d"},
    )
    text = _stopped(result, tmp_path)
    assert "2 models are left after the probes:" in text
    assert "deepseek deepseek-flash ($0.3/$1.2 per 1M): probe 33 tokens out of 64, $" in text
    assert "a month" in text
    assert "The probes made 2 calls, $" in text
    rows = (
        sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
        .execute("SELECT model, requests, usd FROM tuning_spend ORDER BY model")
        .fetchall()
    )
    assert [(m, n) for m, n, _ in rows] == [("deepseek-flash", 1), ("deepseek-v4-pro", 1)]
    # Each probe is priced at its own model's row.
    flash, pro = (usd for _, _, usd in rows)
    assert flash == pytest.approx((120 * 0.3 + 33 * 1.2) / 1e6)
    assert pro == pytest.approx((120 * 1.32 + 33 * 3.96) / 1e6)


def test_a_paid_single_survivor_goes_on_with_the_estimate_and_its_ledger_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env={"DEEPSEEK_API_KEY": "sk-d"},
        lists={"without": ("deepseek-v4-pro",)},
    )
    assert result.exit_code == 0, result.output
    assert "chosen: deepseek deepseek-flash, the one model left of 1 listed" in text
    assert "tuning spend estimate, calls to deepseek deepseek-flash only" in text
    assert built["model"] == "deepseek-flash"
    assert built["api_key"] == "sk-d"
    row = (
        sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
        .execute("SELECT provider, model, usd_per_1m_in, usd_per_1m_out FROM tuning_runs")
        .fetchone()
    )
    assert tuple(row) == ("deepseek", "deepseek-flash", 0.3, 1.2)
    assert built["loop"]["target"].name == "prompt deepseek/deepseek-flash"


# ─── the pinned path ──────────────────────────────────────────────────────────


def test_a_pinned_claude_alias_keeps_its_history_under_its_full_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-4-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        models=_Models(**{"claude-haiku-4-5": _ProbeClient(model="claude-haiku-4-5")}),
    )
    assert result.exit_code == 0, result.output
    # Asked as typed, kept under the ID the Models API returns.
    assert built["model"] == "claude-haiku-4-5"
    assert built["loop"]["target"].name == "prompt anthropic/claude-haiku-4-5-20251001"
    assert "Running on prompt anthropic/claude-haiku-4-5-20251001;" in text
    assert "model screen" not in text
    assert "records go to" not in text


def test_a_pinned_ollama_name_with_no_tag_keeps_its_history_under_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, _ = _screen(
        tmp_path, monkeypatch, ["--model", "gemma4", "--target-model", "gemma4"]
    )
    assert result.exit_code == 0, result.output
    assert built["loop"]["target"].name == "prompt ollama/gemma4:latest"


def test_a_metric_the_researcher_picks_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    picked: list[str] = []

    def researcher(**kwargs: Any) -> Any:
        picked.append("picked")
        return SimpleNamespace(metric="roc_auc", render=lambda: "", starting_model=None)

    monkeypatch.setattr(cli_module, "_resolve_setup", researcher)
    result, built, _ = _screen(tmp_path, monkeypatch, ["--model", "g", "--target-model", "g"])
    assert picked == ["picked"]
    assert "'roc_auc' needs probabilities" in _refused(result, tmp_path)
    assert built["models"].built == []


@pytest.mark.parametrize(
    ("name", "extra", "env"),
    [
        (
            "claude-budget",
            [
                *["--target-backend", "anthropic", "--target-model", "claude-haiku-5-5"],
                *["--tuning-budget", "2"],
            ],
            {"ANTHROPIC_API_KEY": "sk-ant"},
        ),
        (
            "budget-too-small",
            [
                *["--target-backend", "openai", "--target-model", "gpt-4.1-mini"],
                *["--tuning-budget", "0.0001"],
            ],
            {"OPENAI_API_KEY": "sk-o"},
        ),
        ("ollama-default", ["--model", "gemma4:12b"], {}),
    ],
)
def test_a_pinned_run_prints_what_it_printed_before_but_its_memory_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, extra: list[str], env: Any
) -> None:
    """The text origin/main printed for the same run (masked the same way), kept in
    tests/fixtures/screen: the one line that changes names the memory, and a run with
    no list and no target flags gains the hint."""
    import re

    result, _ = _prompt_run(
        tmp_path, monkeypatch, extra, env=env, probe_client=_ProbeClient(model="m")
    )
    text = _plain(result.output).replace(str(tmp_path), "<tmp>")
    text = re.sub(r"\d{8}-\d{6}", "<stamp>", text)
    text = re.sub(r"runs/[0-9a-z_-]+", "runs/<id>", text)
    now = f"exit {result.exit_code}\n{text}"
    before = (fx.SCREEN / f"pinned-main-{name}.txt").read_text()
    hint = (
        " to let iterate pick the model, allow providers with `iterate setup` or pass --providers"
    )
    assert (
        re.sub(r"Running on prompt [^;]*;", "Running on prompt;", now.replace(hint, "")) == before
    )


# ─── Claude in a screen ──────────────────────────────────────────────────────


def _counted(monkeypatch: pytest.MonkeyPatch) -> None:
    from iterate.llm import factory

    count = fx.any_shape_counter()
    monkeypatch.setattr(
        factory,
        "count_tokens",
        lambda provider, model, messages, **kw: count(
            type("C", (), {"model": model})(), messages, []
        ),
    )


def test_a_claude_screen_prunes_older_models_on_what_a_record_costs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _counted(monkeypatch)
    result, built, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "anthropic", "--tuning-budget", "50"],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    text = _stopped(result, tmp_path)
    assert "left out before any probe: anthropic claude-opus-4-7: an older opus model: " in text
    assert (
        "left out before any probe: anthropic claude-haiku-4-5-20251001: an older haiku model: claude-haiku-5-5 costs no more"
        in text
    )
    probed = sorted(m for _, m, _ in built["models"].built)
    assert probed == sorted(
        [
            "claude-fable-5-2",
            "claude-mythos-5-2",
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-sonnet-5",
        ]
    )
    assert "anthropic, 1 training record to each of its 7 models" in text
    assert "anthropic claude-mythos-5-2 ($8/$40 per 1M, limited availability)" in text


def test_anthropics_free_count_is_sent_the_probes_record_and_said_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from iterate.llm import factory

    count = fx.any_shape_counter()
    sent: list[str] = []
    said_first: list[bool] = []

    def counting(provider: Any, model: str, messages: Any, **kw: Any) -> int:
        sent.append(messages[-1].content)
        said_first.append("free token count" in sys.stdout.buffer.getvalue().decode())
        return count(type("C", (), {"model": model})(), messages, [])

    monkeypatch.setattr(factory, "count_tokens", counting)
    haiku = _ProbeClient(model="claude-haiku-5-5")
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "50"],
            *["--target-model", "claude-haiku-5-5,claude-haiku-4-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        models=_Models(**{"claude-haiku-5-5": haiku}),
    )
    text = _stopped(result, tmp_path)
    assert len(sent) == 4
    assert set(sent) == {request["user"] for request in haiku.requests}
    assert all(said_first)
    assert (
        "Anthropic's free token count gets 1 training record, the one the probes send, to "
        "price a record on each of 2 Claude models, the label never sent"
    ) in text
    assert (
        "anthropic, 1 training record to each of its 2 models and to its free token count"
    ) in text


def _sized_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The first size each candidate's share is reckoned at, by model."""
    sized: dict[str, Any] = {}
    real = cli_module._sized

    def spy(records: Any, **kw: Any) -> Any:
        sized.setdefault(kw["plan"].model, kw)
        return real(records, **kw)

    monkeypatch.setattr(cli_module, "_sized", spy)
    return sized


def test_a_claude_share_is_sized_from_its_count_and_its_request_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import tuning

    _counted(monkeypatch)
    sized = _sized_calls(monkeypatch)
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "50"],
            *["--target-model", "claude-haiku-5-5,claude-haiku-4-5,claude-sonnet-5-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    _stopped(result, tmp_path)
    new, old = sized["claude-haiku-5-5"], sized["claude-haiku-4-5-20251001"]
    # Each counted on its own tokenizer, not both at the densest guess.
    assert new["in_factor"] != pytest.approx(old["in_factor"])
    assert new["answer"] == tuning.ASSUMED_ANSWER_CLAUDE_FORCED
    assert sized["claude-sonnet-5-5"]["answer"] == tuning.ASSUMED_ANSWER_AUTO


def test_a_claude_models_price_row_is_sized_from_its_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import spend

    _counted(monkeypatch)
    opened: list[Any] = []
    real = spend.SpendLedger.open.__func__  # type: ignore[attr-defined]

    def open_(cls: Any, *a: Any, **kw: Any) -> Any:
        opened.append(kw.get("prices"))
        return real(cls, *a, **kw)

    monkeypatch.setattr(spend.SpendLedger, "open", classmethod(open_))
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "50"],
            *["--target-model", "claude-haiku-5-5,claude-haiku-4-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    _stopped(result, tmp_path)
    rows = {row.model: row.in_factor for row in opened[0]}
    assert rows["claude-haiku-5-5"] is not None
    assert rows["claude-haiku-4-5-20251001"] is not None
    assert rows["claude-haiku-5-5"] != pytest.approx(rows["claude-haiku-4-5-20251001"])


def test_claude_models_the_serving_floor_leaves_out_are_never_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm import factory

    counted: list[str] = []
    monkeypatch.setattr(
        factory, "count_tokens", lambda provider, model, *a, **kw: counted.append(model) or 0
    )
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "anthropic", "--tuning-budget", "50", "--serving-budget", "0.5"],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    assert result.exit_code == 2, result.output
    assert counted == []
    assert "free token count" not in text
    assert built["models"].built == []


def test_a_count_that_fails_keeps_every_claude_model_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, _ = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "50"],
            *["--serving-budget", "100000"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    text = _stopped(result, tmp_path)
    probed = [m for _, m, _ in built["models"].built]
    assert {"claude-opus-4-5-20251101", "claude-haiku-4-5-20251001", "claude-opus-5"} <= set(probed)
    assert "an older" not in text
    assert (
        "as their free token counts did not answer, so they were not weighed against the "
        "other models of their lines"
    ) in text


def test_claude_models_the_run_names_are_counted_and_none_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _counted(monkeypatch)
    result, built, _ = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "50"],
            *["--target-model", "claude-opus-4-6,claude-opus-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    text = _stopped(result, tmp_path)
    assert sorted(m for _, m, _ in built["models"].built) == ["claude-opus-4-6", "claude-opus-5"]
    assert "an older opus model" not in text
    assert "free token count gets 1 training record" in text


def test_a_paid_screen_with_no_tuning_budget_is_refused_before_any_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm import factory

    counted: list[str] = []
    monkeypatch.setattr(
        factory, "count_tokens", lambda provider, model, *a, **kw: counted.append(model) or 0
    )
    result, built, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "anthropic"],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    text = _refused(result, tmp_path)
    assert "a run that picks its model asks each of 17 candidates" in text
    assert "only --tuning-budget bounds it" in text
    assert counted == []
    assert "free token count" not in text
    assert built["models"].built == []


def test_the_count_line_names_only_the_claude_models_it_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm import factory

    counted: list[str] = []
    monkeypatch.setattr(
        factory, "count_tokens", lambda provider, model, *a, **kw: counted.append(model) or 0
    )
    result, _, _ = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "anthropic", "--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        down=("haiku-5-5", "sonnet-5-5"),
    )
    text = _stopped(result, tmp_path)
    assert counted == []
    assert "free token count" not in text
    assert "anthropic claude-haiku-5-5 (not priced)" in text
    # Billed at no price iterate could read, the probes' calls are not called free.
    assert "The probes made 2 calls, with no live price to count it." in text


def test_settings_a_candidate_refuses_leave_it_out_and_the_rest_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, built, text = _screen(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "50", "--target-effort", "none"],
            *["--target-model", "claude-opus-5-5,claude-haiku-5-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    assert result.exit_code == 0, result.output
    assert (
        "left out before any probe: anthropic claude-opus-5-5: --target-effort none: this model "
        "cannot turn its thinking off; the lowest effort it takes is low"
    ) in text
    assert built["model"] == "claude-haiku-5-5"
    assert built["loop"]["target"].name == "prompt anthropic/claude-haiku-5-5"


class _ForcedRefused(_ProbeClient):
    """A Claude that answers Anthropic's free 400 to a forced answer tool."""

    def __init__(self, settings: Any, **kw: Any) -> None:
        super().__init__(**kw)
        self.settings = settings


def test_a_candidate_that_refuses_a_forced_tool_is_asked_auto_once_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm import factory
    from tests.unit.test_cli_run import _forced_tool_400

    asked: list[str] = []

    def build(backend: str, *, model: str, settings: Any = None, **kw: Any) -> Any:
        asked.append(f"{model}:{settings.tool}")
        forced = model == "claude-sonnet-5" and settings.tool == "forced"
        return _ProbeClient(model=model, error=_forced_tool_400() if forced else None)

    fx.serve_pages(monkeypatch)
    fx.serve_lists(monkeypatch)
    monkeypatch.setattr(factory, "build_target_client", build)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "anthropic", "--tuning-budget", "50"],
            *["--target-model", "claude-sonnet-5,claude-haiku-5-5"],
        ],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    text = _stopped(result, tmp_path)
    assert (
        "probe: claude-sonnet-5 does not take a forced answer tool (a 400, not billed), so the "
        "run asks it with tool_choice auto and a strict answer tool, up to 512 tokens"
    ) in text
    assert asked.index("claude-sonnet-5:forced") < asked.index("claude-sonnet-5:auto")
    assert "2 models are left after the probes:" in text


def test_the_notice_for_one_model_names_it_alone() -> None:
    from iterate.core.candidates import Candidate

    seat = cli_module._Seat(Candidate("ollama", "gemma4:12b", free=True), None, "ollama|x")  # type: ignore[arg-type]
    assert cli_module._notice_line([seat], each=1).startswith(
        "records go to 1 provider before the model is chosen: ollama, 1 training record to its "
        "model, the label never sent."
    )
    assert "100 training records to its model" in cli_module._notice_line([seat], each=100)


def test_the_notice_names_anthropics_free_count_even_with_no_claude_model_left() -> None:
    from iterate.core.candidates import Candidate

    seat = cli_module._Seat(Candidate("ollama", "gemma4:12b", free=True), None, "ollama|x")  # type: ignore[arg-type]
    assert cli_module._notice_line([seat], each=1, counted=True).startswith(
        "records go to 2 providers before the model is chosen: ollama, 1 training record to its "
        "model; anthropic, 1 training record to its free token count, the label never sent."
    )
    claude = cli_module._Seat(Candidate("anthropic", "claude-haiku-5-5"), None, "anthropic|x")  # type: ignore[arg-type]
    assert (
        "anthropic, 100 training records to its model, and 1 of them to its free token count"
        in cli_module._notice_line([claude], each=100, counted=True)
    )


def test_a_model_of_the_same_name_on_another_provider_is_another_models_spend() -> None:
    plan = cli_module._TuningPlan("groq", "openai/gpt-oss-20b", budget=2.0, free=False)
    rows = [
        ("groq|api.groq.com/openai/v1", 0.0001),
        ("together|api.together.xyz/v1", 0.0002),
    ]
    totals = {
        "requests": 2,
        "prompt_tokens": 240,
        "completion_tokens": 66,
        "usd": 0.0003,
        "by_model": [
            {
                "scope": scope,
                "model": "openai/gpt-oss-20b",
                "requests": 1,
                "prompt_tokens": 120,
                "completion_tokens": 33,
                "usd": usd,
            }
            for scope, usd in rows
        ],
    }
    spend = cli_module._TuningSpend(
        plan=plan, totals=totals, budget=2.0, scope="groq|api.groq.com/openai/v1"
    )
    assert cli_module._tuning_lines(spend, "max_iterations") == [
        "tuning spend: $0.0001 on groq openai/gpt-oss-20b, 1 call, 120 tokens in and 33 out, "
        "calls to the model under test",
        "  and 1 call, $0.0002, to probe 1 other model before this one was chosen; $0.0003 of "
        "$2 in all",
    ]


def test_a_probes_cost_is_its_own_providers_for_a_model_two_providers_serve(
    tmp_path: Path,
) -> None:
    from iterate.core.prompt_runtime import AnswerCache
    from iterate.core.spend import PriceRow, SpendLedger

    groq, together = "groq|api.groq.com/openai/v1", "together|api.together.xyz/v1"
    model = "openai/gpt-oss-20b"
    ledger = SpendLedger.open(
        AnswerCache(tmp_path / "a.db"),
        "r",
        provider="",
        model="",
        usd_per_1m_in=None,
        usd_per_1m_out=None,
        prices_read_on=None,
        budget_usd=1.0,
        cap_usd=1.0,
        reserve_usd=0.0,
        call_usd=None,
        prices=[
            PriceRow(groq, model, "groq", 0.075, 0.30),
            PriceRow(together, model, "together", 0.05, 0.20),
        ],
    )
    try:
        ledger.record(groq, model, 1000, 100)
        ledger.record(together, model, 1000, 100)
        assert cli_module._spend_of(ledger, together, model)[1] == pytest.approx(
            (1000 * 0.05 + 100 * 0.20) / 1e6
        )
    finally:
        ledger.close()


def test_the_measured_fit_names_no_probe_for_a_model_already_probed() -> None:
    from iterate.core import tuning
    from iterate.core.candidates import Candidate, Found

    cheap = cli_module._Seat(Candidate("deepseek", "deepseek-flash"), None, "d")  # type: ignore[arg-type]
    dear = cli_module._Seat(Candidate("deepseek", "deepseek-v4-pro"), None, "d")  # type: ignore[arg-type]
    found = Found(kept=[cheap.candidate, dear.candidate])
    free = cli_module._FreeScreen(None, found, [cheap, dear], None, None, "")  # type: ignore[arg-type]
    shares = {
        cheap.name: tuning.ScreenShare(cheap.name, 0.0, 0.1, 0.05, 0.2),
        dear.name: tuning.ScreenShare(dear.name, 0.0, 0.5, 0.2, 2.0),
    }
    cli_module._fit_tuning(free, shares, 1.0, spent=0.01, probed=True)
    (out,) = found.left_out
    assert out.model == "deepseek-v4-pro"
    assert out.left_out_because == (
        "needs about $2.70 for its screen, its baseline and its first experiment, and beside "
        "the others your --tuning-budget of $1 cannot carry it"
    )
    assert [seat.name for seat in free.seats] == ["deepseek deepseek-flash"]


def test_config_says_a_run_that_picks_does_not_read_the_exported_target_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from iterate import userconfig
    from iterate.cli import app

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("ITERATE_TARGET_API_KEY", "sk-the-one-model")
    runner = CliRunner(env={"COLUMNS": "1000"})
    unlisted = " ".join(_plain(runner.invoke(app, ["config"]).output).split())
    assert "the next prompt run sends it as the key of the model under test" in unlisted
    userconfig.save_user_config({"backend": "ollama"}, allowed=("ollama", "deepseek"), providers={})
    listed = " ".join(_plain(runner.invoke(app, ["config"]).output).split())
    assert "the next prompt run sends it" not in listed
    assert (
        "a prompt run that pins one model with --target-model sends it as that model's key, "
        "in place of the ones above; a run that picks its model does not read it"
    ) in listed


def test_setup_and_config_say_a_run_with_no_target_model_sends_records_to_each_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from iterate.cli import app

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    runner = CliRunner(env={"COLUMNS": "1000"})
    setup = runner.invoke(app, ["setup"], input="ollama\n\nlocal\nn\nollama, groq\n\n")
    assert setup.exit_code == 0, setup.output
    said = " ".join(_plain(setup.output).split())
    assert (
        "A prompt run sends your records, training and holdout, to the provider of the model "
        "under test, and only a provider on this list can be one. With no --target-model, "
        "--target-backend or address for one model under test, it tries every model on the "
        "list that fits your budgets: each one's provider gets training records, and the "
        "holdout goes only to the model chosen. One --target-model sends them to its own "
        "provider only; --target-model a,b,c tries those names on every provider here that "
        "serves one. The harness, --backend, is apart from this list."
    ) in said
    assert "keep ollama on the list" not in said
    saved = (tmp_path / "iterate" / "config.toml").read_text()
    assert (
        "# prompt runs: the only providers the model under test comes from, so the\n"
        "# only ones a run that picks sends records to; with no --target-model,\n"
        "# --target-backend or --target-base-url a run picks its model among theirs.\n"
        "# The harness (--backend) is apart from this list"
    ) in saved
    config = " ".join(_plain(runner.invoke(app, ["config"]).output).split())
    assert (
        "a prompt run with no --target-model, --target-backend or --target-base-url picks its "
        "model among these"
    ) in config
    helped = " ".join(_plain(runner.invoke(app, ["run", "--help"]).output).split())
    assert (
        "With no --target-model, --target-backend or --target-base-url the run picks its model "
        "among theirs"
    ) in helped
    assert (
        "Left out, with no --target-backend or --target-base-url and a list of allowed "
        "providers, the run picks among all their models."
    ) in helped
