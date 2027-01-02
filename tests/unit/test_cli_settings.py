"""A pinned prompt run on the settings each provider takes: the model's rules read from
its own page, each free 400 the probe meets settled in one more call and kept, the
estimate sized for a model that thinks first, and Groq's requests left today."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from iterate.core import api_prices
from tests.unit.test_cli_run import (
    _GROQ_KEY,
    _QWEN,
    _ProbeClient,
    _prompt_run,
    _said,
    _spend_rows,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "settings"
_OPENAI_KEY = {"OPENAI_API_KEY": "sk-test"}


@pytest.fixture(autouse=True)
def _the_probe_answers_without_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """As in test_cli_run: the probe answers 16 tokens for nothing, unless a test hands
    `_prompt_run` a probe client, which puts the real probe back."""
    from iterate import cli as cli_module
    from iterate.core import tuning

    def stubbed(*args: Any, **kwargs: Any) -> Any:
        return cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"),
            in_factor=1.0,
            cost="The probe made 1 call.",
        )

    monkeypatch.setattr(cli_module, "_probe_target", stubbed)


def _serve_openai(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """OpenAI's model pages and price page as saved on 2026-12-10; every other page down."""
    fetched: list[str] = []

    def read(url: str, client: object) -> str | api_prices.NoLivePrice:
        fetched.append(url)
        prefix = "https://developers.openai.com/api/docs/models/"
        if url.startswith(prefix):
            path = FIXTURES / "openai-models" / url.removeprefix(prefix)
            if path.exists():
                return path.read_text()
        if url == api_prices.PAGES["openai"]:
            return (FIXTURES / "pages" / "openai-pricing.md").read_text()
        if url == api_prices.REASONING_PAGES["groq"]:
            return (FIXTURES / "pages" / "groq-reasoning.md").read_text()
        return api_prices.PageUnreadable(f"no test reads {url}")

    monkeypatch.setattr(api_prices, "_read_page", read)
    real_price = api_prices.read

    def price(provider: str, model: str, *, client: object = None) -> Any:
        if provider != "openai":
            return real_price(provider, model)
        url = api_prices.PAGES["openai"]
        text = (FIXTURES / "pages" / "openai-pricing.md").read_text()
        return api_prices._host(provider, model, url, api_prices._openai(text, model, url))

    monkeypatch.setattr(api_prices, "read", price)
    return fetched


class _Refuses(_ProbeClient):
    """OpenAI's model that refuses one field iterate sends with its free 400, until the
    field is changed; ``refused(kwargs)`` says whether a request sends it."""

    def __init__(self, param: str, refused: Any, **kw: Any) -> None:
        super().__init__(**kw)
        self.param, self.refused = param, refused

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        if self.refused(kwargs):
            self.requests.append({**kwargs, "user": messages[-1].content, "refused": True})
            import openai

            error = {"message": f"Unsupported value: '{self.param}'", "param": self.param}
            request = httpx.Request("POST", "https://api.openai.com/v1/responses")
            raise openai.BadRequestError(
                f"Error code: 400 - {{'error': {error}}}",
                response=httpx.Response(400, request=request),
                body=error,
            )
        return super().chat(messages, tools=tools, **kwargs)


def test_a_temperature_the_model_refuses_is_settled_in_one_more_call_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpt-5.5's rule for a temperature at effort none is not documented: the probe's
    free 400 settles it, and the run asks at the model's own from then on."""
    _serve_openai(monkeypatch)
    client = _Refuses("temperature", lambda kw: kw.get("temperature") is not None)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-5.5"],
        env=_OPENAI_KEY,
        probe_client=client,
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert (
        "probe: gpt-5.5 does not take a temperature at effort none (a 400, not billed); asked "
        "at its own"
    ) in said
    assert [r.get("refused", False) for r in client.requests] == [True, False]
    assert built["settings"].temperature is None
    assert built["settings"].thinking == "disabled"
    # The 400 is not billed: one request counted, the one that answered.
    assert [row[1] for row in _spend_rows(tmp_path)] == [1]


def test_effort_none_refused_moves_the_probe_up_one_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_openai(monkeypatch)
    client = _Refuses("reasoning.effort", lambda kw: kw.get("max_tokens") == 64)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6-luna"],
        env=_OPENAI_KEY,
        probe_client=client,
    )
    assert result.exit_code == 0, result.output
    assert (
        "probe: gpt-6-luna does not take effort none (a 400, not billed); asked at effort "
        "low, up to 512 tokens"
    ) in _said(result)
    settings = built["settings"]
    assert (settings.thinking, settings.effort, settings.max_tokens, settings.temperature) == (
        "adaptive",
        "low",
        512,
        None,
    )
    assert len(client.requests) == 2


def test_a_forced_tool_the_model_refuses_is_settled_on_any_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_openai(monkeypatch)
    seen: list[Any] = []

    def forced(kw: dict[str, Any]) -> bool:
        seen.append(kw)
        return len(seen) == 1

    client = _Refuses("tool_choice", forced)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-5.4-mini", "--tuning-budget", "1"],
        env=_OPENAI_KEY,
        probe_client=client,
    )
    assert result.exit_code == 0, result.output
    assert "probe: gpt-5.4-mini does not take a forced answer tool (a 400, not billed)" in _said(
        result
    )
    assert (built["settings"].tool, built["settings"].strict) == ("auto", True)


def test_a_field_refused_again_after_it_was_settled_is_never_asked_a_third_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_openai(monkeypatch)
    client = _Refuses("temperature", lambda kw: True)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-5.5", "--tuning-budget", "1"],
        env=_OPENAI_KEY,
        probe_client=client,
    )
    assert result.exit_code != 0
    assert len(client.requests) == 2
    assert _spend_rows(tmp_path) == []


@pytest.mark.parametrize("effort", ["high", "none"])
def test_a_pinned_effort_the_model_refuses_is_refused_not_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, effort: str
) -> None:
    """``none`` is a pin too: a run told to think not at all is never moved up to think."""
    _serve_openai(monkeypatch)
    client = _Refuses("reasoning.effort", lambda kw: True)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "openai", "--target-model", "gpt-6-luna"],
            *["--target-effort", effort, "--tuning-budget", "1"],
        ],
        env=_OPENAI_KEY,
        probe_client=client,
    )
    assert result.exit_code != 0
    assert f"--target-effort {effort}: the model refuses it" in _said(result)
    assert "asked at effort" not in _said(result)
    assert len(client.requests) == 1


def test_target_effort_is_checked_against_an_openai_models_own_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_openai(monkeypatch)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-5.5", "--target-effort", "max"],
        env=_OPENAI_KEY,
    )
    assert "--target-effort max: this model takes low, medium, high, xhigh or none" in _said(result)
    assert built["probed"] == []
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-5.5", "--target-effort", "high"],
        env=_OPENAI_KEY,
    )
    assert result.exit_code == 0, result.output
    # The Responses wire takes tool_choice, so the line names the tool, as Claude's does.
    assert "gpt-5.5: tool auto (strict), thinks first at effort high, up to 512 tokens" in _said(
        result
    )
    assert "rules from https://developers.openai.com/api/docs/models/gpt-5.5.md" in _said(result)


def test_target_effort_is_opened_for_groq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_openai(monkeypatch)
    result, built = _prompt_run(
        tmp_path, monkeypatch, [*_QWEN, "--target-effort", "medium"], env=_GROQ_KEY
    )
    assert result.exit_code == 0, result.output
    settings = built["settings"]
    assert (settings.thinking, settings.effort, settings.temperature) == ("adaptive", "medium", 0.0)


def test_a_model_that_thinks_first_is_sized_at_128_tokens_out_before_its_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate import cli as cli_module
    from iterate.core import tuning

    sizes: list[Any] = []
    real = cli_module._sized

    def spy(*args: Any, **kw: Any) -> Any:
        sizes.append(kw["answer"])
        return real(*args, **kw)

    monkeypatch.setattr(cli_module, "_sized", spy)
    _serve_openai(monkeypatch)
    from tests.unit import screen_fixtures as fx

    fx.serve_lists(monkeypatch, served={"openai": ("gpt-6.2-sol", "gpt-4.1")})
    monkeypatch.setattr(
        "iterate.llm.factory.build_target_client", lambda *a, **kw: _ProbeClient(model="m")
    )
    _prompt_run(
        tmp_path, monkeypatch, ["--providers", "openai", "--tuning-budget", "5"], env=_OPENAI_KEY
    )
    assert tuning.ASSUMED_ANSWER_AUTO in sizes
    assert tuning.ASSUMED_ANSWER in sizes
    assert 128.0 in {size.typical for size in sizes}


# ─── Groq's requests left today ──────────────────────────────────────────────


class _Counted(_ProbeClient):
    def __init__(self, left: int, **kw: Any) -> None:
        super().__init__(**kw)
        self.left = left

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        reply = super().chat(messages, tools=tools, **kwargs)
        return reply.model_copy(update={"requests_left": self.left})


def test_a_groq_run_whose_calls_pass_the_requests_left_today_gets_a_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        probe_client=_Counted(40),
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "groq says this key has 40 requests left today: the run's estimated" in said
    assert "calls pass them, and past them every call is refused until the limit resets" in said
    # Said before anything is written.
    assert said.index("requests left today") < said.index("Running on prompt")


def test_a_groq_run_inside_its_requests_left_gets_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        probe_client=_Counted(1_000_000),
    )
    assert result.exit_code == 0, result.output
    assert "requests left today" not in _said(result)


def test_a_pinned_deepseek_run_reads_its_levels_from_the_key_checks_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DeepSeek's free /models list, which the key check already reads, gives its levels:
    the run starts with its thinking off, and `--target-effort high` thinks with no
    temperature, which DeepSeek would ignore."""
    import json
    from types import SimpleNamespace

    from iterate.llm import factory

    rows = json.loads((FIXTURES / "pages" / "deepseek-models.json").read_text())["data"]
    listed = [factory._openai_listed(SimpleNamespace(model_extra={}, **row)) for row in rows]
    monkeypatch.setattr(factory, "_list_models", lambda provider, timeout, model: listed)
    pinned = ["--target-backend", "deepseek", "--target-model", "deepseek-flash"]
    key = {"DEEPSEEK_API_KEY": "sk-d"}
    result, built = _prompt_run(tmp_path, monkeypatch, pinned, env=key)
    assert result.exit_code == 0, result.output
    assert (built["settings"].thinking, built["settings"].temperature) == ("disabled", 0.0)
    result, built = _prompt_run(
        tmp_path, monkeypatch, [*pinned, "--target-effort", "high"], env=key
    )
    assert result.exit_code == 0, result.output
    settings = built["settings"]
    assert (settings.thinking, settings.effort, settings.temperature) == ("adaptive", "high", None)
    result, _ = _prompt_run(tmp_path, monkeypatch, [*pinned, "--target-effort", "medium"], env=key)
    assert "--target-effort medium: this model takes low, high, max or none" in _said(result)


def test_the_pinned_gpt_4x_golden_text_holds_with_its_page_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kept text for gpt-4.1-mini under a budget too small, with its model page and
    the price page served as saved: the page says it does not think, so it is asked as
    it is without one, and nothing it prints changes."""
    import re

    from iterate.adapters.compute import confine
    from tests.unit import screen_fixtures as fx

    monkeypatch.setattr(confine, "sandbox_available", lambda: True)
    fetched = _serve_openai(monkeypatch)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "openai", "--target-model", "gpt-4.1-mini"],
            *["--tuning-budget", "0.0001"],
        ],
        env={"OPENAI_API_KEY": "sk-o"},
        probe_client=_ProbeClient(model="m"),
    )
    assert "https://developers.openai.com/api/docs/models/gpt-4.1-mini.md" in fetched
    from tests.unit.test_cli_run import _plain

    text = _plain(result.output).replace(str(tmp_path), "<tmp>")
    # A newer typer puts dots behind it.
    text = text.replace("LINK]...", "LINK]")
    text = re.sub(r"\d{8}-\d{6}", "<stamp>", text)
    text = re.sub(r"by code in \d+ s", "by code in <n> s", text)
    now = f"exit {result.exit_code}\n{text}"
    before = (fx.SCREEN / "pinned-main-budget-too-small.txt").read_text()
    hint = (
        " to let iterate pick the model, allow providers with `iterate setup` or pass --providers"
    )
    assert (
        re.sub(r"Running on prompt [^;]*;", "Running on prompt;", now.replace(hint, "")) == before
    )


def test_a_claude_probe_400_on_its_thinking_is_not_moved_up_a_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude's levels come from its Models API card, and Day 8b settles only its forced
    tool: a 400 naming its thinking refuses the probe, asked once."""
    client = _Refuses("thinking", lambda kw: True)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-haiku-5-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        probe_client=client,
    )
    assert result.exit_code != 0
    assert "does not take effort" not in _said(result)
    assert len(client.requests) == 1


# ─── what review found ───────────────────────────────────────────────────────


def test_a_cap_under_sixteen_is_refused_on_the_responses_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API raises a cap under 16 to 16, so the run's own cap, which sizes the worst
    call and the probe's cut check, would sit under what a reply can bill."""
    _serve_openai(monkeypatch)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [
            *["--target-backend", "openai", "--target-model", "gpt-6-luna"],
            *["--target-max-tokens", "8", "--tuning-budget", "1"],
        ],
        env=_OPENAI_KEY,
    )
    assert result.exit_code != 0
    assert "--target-max-tokens 8: OpenAI's Responses API takes 16 tokens or more" in _said(result)
    assert built["probed"] == []


def test_a_second_effort_refused_moves_the_probe_up_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpt-6.2's pages list no level: the API's own list is asked low first, and each
    free 400 moves it one level up."""
    _serve_openai(monkeypatch)
    sent: list[Any] = []

    def low_and_medium(kw: dict[str, Any]) -> bool:
        sent.append(kw)
        return len(sent) <= 2

    client = _Refuses("reasoning.effort", low_and_medium)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6.2-sol"],
        env=_OPENAI_KEY,
        probe_client=client,
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "probe: gpt-6.2-sol does not take effort low (a 400, not billed); asked at" in said
    assert "probe: gpt-6.2-sol does not take effort medium (a 400, not billed); asked at" in said
    assert built["settings"].effort == "high"
    assert len(client.requests) == 3


def test_an_effort_move_keeps_a_temperature_the_probe_left_to_the_model() -> None:
    """Groq takes a temperature on every request by its docs; where one 400 said
    otherwise, an effort moved up after it does not send it again."""
    from iterate import cli as cli_module
    from iterate.core.call_settings import AskedSettings, ModelRules, resolve

    rules = ModelRules(
        efforts=("low", "medium", "high"),
        thinking_off="cannot",
        temperature="always",
        levels_known=True,
    )
    start = resolve(AskedSettings(), rules, default_cap=64, think_cap=512)
    asking = cli_module._Asking(
        under_test=None,  # type: ignore[arg-type]
        backend="groq",
        model="openai/gpt-oss-20b",
        prompt=None,  # type: ignore[arg-type]
        columns=[],
        labels=["toxic", "clean"],
        numeric=None,
        settings=start,
        default_cap=64,
        rules=rules,
        asked=AskedSettings(),
        think_cap=512,
    )
    dropped, _ = cli_module._settled_refusal(asking, "temperature")
    assert dropped.temperature is None
    import dataclasses

    higher, line = cli_module._settled_refusal(
        dataclasses.replace(asking, settings=dropped), "effort"
    )
    assert (higher.effort, higher.temperature) == ("medium", None)
    assert "asked at effort medium" in line


class _Refusing(_ProbeClient):
    """A model whose safety check declines the probe's record, with its token counts."""

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, Usage

        self.requests.append(kwargs)
        return ChatResponse(
            model=self.model,
            content=None,
            refusal="refusal",
            usage=Usage(prompt_tokens=120, completion_tokens=300, thinking_tokens=290),
        )


def test_a_refused_probe_of_a_model_that_thinks_first_is_sized_at_128_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal says nothing of how long an answer runs: a model that thinks first is
    sized as one, and the line names the model that refused, not Claude."""
    from iterate import cli as cli_module

    sizes: list[Any] = []
    real = cli_module._sized

    def spy(*args: Any, **kw: Any) -> Any:
        sizes.append(kw["answer"])
        return real(*args, **kw)

    monkeypatch.setattr(cli_module, "_sized", spy)
    _serve_openai(monkeypatch)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6.2-sol"],
        env=_OPENAI_KEY,
        probe_client=_Refusing(model="gpt-6.2-sol"),
    )
    assert result.exit_code == 0, result.output
    assert "probe: gpt-6.2-sol refused one training record (refusal)" in _said(result)
    assert {size.typical for size in sizes} == {128.0}


def test_a_probe_with_no_counts_sizes_a_model_that_thinks_first_at_128(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_openai(monkeypatch)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6.2-sol", "--tuning-budget", "5"],
        env=_OPENAI_KEY,
        probe_client=_ProbeClient(usage=(0, 0)),
    )
    assert result.exit_code == 0, result.output
    assert "no token counts with it, so an answer is taken as 128 tokens out of 512" in _said(
        result
    )


def test_a_probe_with_no_counts_sizes_by_the_thinking_whatever_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No 10a path thinks first with the tool forced; the settings search may, and its
    answers are sized by the thinking."""
    import dataclasses

    from iterate.core import call_settings

    real = call_settings._thinks_first

    def forced(*args: Any, **kw: Any) -> Any:
        return dataclasses.replace(real(*args, **kw), tool="forced", strict=False)

    monkeypatch.setattr(call_settings, "_thinks_first", forced)
    _serve_openai(monkeypatch)
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6.2-sol", "--tuning-budget", "5"],
        env=_OPENAI_KEY,
        probe_client=_ProbeClient(usage=(0, 0)),
    )
    assert result.exit_code == 0, result.output
    assert "no token counts with it, so an answer is taken as 128 tokens out of 512" in _said(
        result
    )


def test_a_screen_share_sizes_a_model_that_thinks_first_whatever_its_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from iterate import cli as cli_module
    from iterate.core import tuning
    from iterate.core.call_settings import CallSettings

    seen: list[Any] = []

    class _SizedError(Exception):
        pass

    def sized(*args: Any, **kw: Any) -> Any:
        seen.append(kw["answer"])
        raise _SizedError

    monkeypatch.setattr(cli_module, "_sized", sized)
    monkeypatch.setattr(tuning, "call_tokens_in", lambda *a: 100.0)
    forced = CallSettings(max_tokens=512, temperature=None, effort="low", thinking="adaptive")
    asking = SimpleNamespace(
        settings=forced,
        prompt=SimpleNamespace(system="s", rendered_for=lambda *a: "r"),
        tool=SimpleNamespace(name="answer", description="d", parameters={}),
        columns=["text"],
    )
    seat = SimpleNamespace(
        name="openai gpt-x",
        candidate=SimpleNamespace(paid=True, provider="openai"),
        asking=asking,
        counted_in=None,
        plan=None,
    )
    free = SimpleNamespace(typical="t", records=SimpleNamespace(loop=1, rest=1))
    with pytest.raises(_SizedError):
        cli_module._share(
            free,  # type: ignore[arg-type]
            seat,  # type: ignore[arg-type]
            sample=SimpleNamespace(first={}),  # type: ignore[arg-type]
            cache_path=Path("x"),
            max_iterations=1,
            patience=1,
        )
    assert [size.typical for size in seen] == [128.0]


def _left_line(low: int, high: int, left: int) -> str | None:
    from types import SimpleNamespace

    from iterate import cli as cli_module

    return cli_module._requests_left_line(
        SimpleNamespace(provider="groq"),  # type: ignore[arg-type]
        SimpleNamespace(calls=(low, high)),  # type: ignore[arg-type]
        SimpleNamespace(requests_left=left),  # type: ignore[arg-type]
    )


def test_the_requests_left_line_says_may_pass_when_only_the_high_end_passes() -> None:
    said = _left_line(30, 60, 40)
    assert said is not None
    assert "estimated 30 to 60 calls may pass them" in said
    below = _left_line(30, 60, 20)
    assert below is not None
    assert "estimated 30 to 60 calls pass them" in below


def test_the_requests_left_line_is_silent_when_the_most_calls_equal_what_is_left() -> None:
    assert _left_line(30, 60, 60) is None
    assert _left_line(30, 60, 59) is not None


def test_a_groq_model_whose_page_lists_no_level_is_sent_no_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Groq's reasoning page names minimax-m2.7 as reasoning with no effort table; the
    API's own list is OpenAI's, and Groq takes low to high only on the models it names."""
    _serve_openai(monkeypatch)
    pinned = ["--target-backend", "groq", "--target-model", "minimaxai/minimax-m2.7"]
    result, built = _prompt_run(tmp_path, monkeypatch, pinned, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    settings = built["settings"]
    assert (settings.thinking, settings.effort, settings.tool) == ("adaptive", None, "auto")
    from iterate.llm.openai_compatible import thinking_fields

    assert thinking_fields("groq", settings) == {}
    result, _ = _prompt_run(
        tmp_path, monkeypatch, [*pinned, "--target-effort", "low"], env=_GROQ_KEY
    )
    assert result.exit_code != 0
    assert (
        "--target-effort low: its provider lists no effort level for this model, which thinks "
        "at its own"
    ) in _said(result)
