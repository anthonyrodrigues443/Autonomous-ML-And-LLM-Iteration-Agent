"""A prompt run that picks its model, from the screen on: the screen of the starting
prompt on the session's own rows, the top-2 check, the choice line, the money rules
after and during the screen, a stop by hand, and the leaderboard in the end lines and in
prompts.yaml. The chosen model's first rank of the starting prompt comes from the cache.

Every provider is the fixtures' (tests/fixtures/screen); every model under test is a
fake client that reads the record it is asked."""

from __future__ import annotations

import re
import sqlite3
import threading
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from iterate.core.tuning import small_money
from tests.unit import screen_fixtures as fx
from tests.unit.test_cli_run import _on_a_terminal, _plain, _ProbeClient, _prompt_run
from tests.unit.test_cli_screen import _Models, _quota, _screened, _stopped

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_DEEPSEEK = {"DEEPSEEK_API_KEY": "sk-d"}
_FLASH = (120 * 0.3 + 33 * 1.2) / 1e6
_PRO = (120 * 1.32 + 33 * 3.96) / 1e6


def _truth(i: int) -> str:
    return "toxic" if i % 3 == 0 else "clean"


class _Reader(_ProbeClient):
    """A model that reads the comment it is asked: right on all but the comments
    ``wrong`` names, billed at ``usage`` on its first call (the probe) and at ``later``
    after it. ``raises`` maps a call's number, from 1, to what it raises instead."""

    def __init__(
        self,
        model: str,
        *,
        wrong: tuple[int, ...] | range = (),
        later: tuple[int, int] | None = None,
        raises: dict[int, BaseException] | None = None,
    ) -> None:
        super().__init__(model=model)
        self.wrong = set(wrong)
        self.later = later
        self.raises = raises or {}
        self.calls = 0
        self._lock = threading.Lock()

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall, Usage

        with self._lock:
            self.calls += 1
            n = self.calls
        user = messages[-1].content
        self.requests.append({**kwargs, "user": user})
        if n in self.raises:
            raise self.raises[n]
        found = re.search(r"comment (\d+)", user)
        assert found is not None, user
        i = int(found.group(1))
        right = _truth(i)
        value = ("clean" if right == "toxic" else "toxic") if i in self.wrong else right
        tokens = self.usage if n == 1 or self.later is None else self.later
        return ChatResponse(
            model=self.model,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": value})],
            usage=Usage(prompt_tokens=tokens[0], completion_tokens=tokens[1]),
        )


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    *,
    models: _Models,
    env: dict[str, str] | None = None,
    rows: int = 30,
    **stub: Any,
) -> tuple[Any, dict[str, Any], str]:
    from iterate.llm import factory

    fx.serve_pages(monkeypatch)
    fx.serve_lists(monkeypatch)
    monkeypatch.setattr(factory, "build_target_client", models)
    result, built = _prompt_run(tmp_path, monkeypatch, extra, env=env, rows=rows, **stub)
    built["models"] = models
    return result, built, " ".join(_plain(result.output).split())


def _yaml(tmp_path: Path) -> dict[str, Any]:
    import yaml

    loaded: dict[str, Any] = yaml.safe_load(
        (tmp_path / ".iterate" / "runs" / "t" / "prompts.yaml").read_text()
    )
    return loaded


def _spend(tmp_path: Path) -> dict[str, tuple[int, float | None]]:
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        rows = conn.execute("SELECT model, requests, usd FROM tuning_spend").fetchall()
    finally:
        conn.close()
    return {str(m): (int(n), usd) for m, n, usd in rows}


def _closed(tmp_path: Path) -> tuple[Any, ...]:
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        return tuple(
            conn.execute("SELECT closed_at, stopped_code, stopped_why FROM tuning_runs").fetchone()
        )
    finally:
        conn.close()


_TWO_OLLAMA = ["--providers", "ollama", "--target-model", "gemma4:12b,qwen3:14b"]


# ─── the screen and the choice ────────────────────────────────────────────────


def test_the_better_model_on_the_base_sample_is_chosen_and_named_with_the_runner_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemma, qwen = _Reader("gemma4:12b"), _Reader("qwen3:14b", wrong=range(0, 30, 2))
    result, built, _ = _run(
        tmp_path,
        monkeypatch,
        _TWO_OLLAMA,
        models=_Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen}),
    )
    text = _screened(result, tmp_path)
    assert "screen of ollama gemma4:12b on the first 24 records: 23 calls, free" in text
    assert "screen of ollama qwen3:14b on the first 24 records: 23 calls, free" in text
    assert (
        "screen, f1 of toxic on the 24 records every model answered: ollama gemma4:12b 1.0000; ollama qwen3:14b"
        in text
    )
    assert (
        "chosen: ollama gemma4:12b, 1.0000 on the first 24 records; runner-up ollama qwen3:14b"
        in text
    )
    assert (
        "serving the starting prompt a month at 1,000 requests an hour: ollama gemma4:12b "
        "about $383.98, ollama qwen3:14b about $383.98. Chosen on score alone: cost only "
        "breaks a tie"
    ) in text
    assert built["model"] == "gemma4:12b"
    assert built["loop"]["target"].name == "prompt ollama/gemma4:12b"
    # The probe's record was asked once, by the probe; the screen asked the other 23.
    assert gemma.calls == qwen.calls == 24
    assert len({r["user"] for r in gemma.requests}) == 24


def test_with_no_serving_budget_the_choice_suggests_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        _TWO_OLLAMA,
        models=_Models(**{"gemma4:12b": _Reader("gemma4:12b")}),
    )
    assert result.exit_code == 0, result.output
    assert (
        "no --serving-budget: --serving-budget 390 would hold every tuned prompt to about what "
        "this one costs to serve"
    ) in text
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        [*_TWO_OLLAMA, "--serving-budget", "500"],
        models=_Models(**{"gemma4:12b": _Reader("gemma4:12b")}),
    )
    assert result.exit_code == 0, result.output
    assert "no --serving-budget" not in text


def test_the_top_2_are_checked_on_the_rows_past_the_base_sample_and_win_on_both_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """120 training rows: every model on the first 100, the top 2 on the next 20. The
    model first on the base sample is wrong on every check record; the second wins over
    both chunks."""
    from iterate.adapters.data.tabular import load_csv
    from iterate.core import codegen, slices

    gemma, qwen = _Reader("gemma4:12b"), _Reader("qwen3:14b")
    models = _Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen})
    # The rows as the session draws them from the eval set _prompt_run writes.
    lines = ["text,label"] + [f"comment {i},{_truth(i)}" for i in range(150)]
    (tmp_path / "eval.csv").write_text("\n".join(lines), encoding="utf-8")
    dataset = load_csv(tmp_path / "eval.csv", target="label", task="classification")
    frame = codegen.kernel_train_frame(dataset)
    order = slices.slice_order(frame["label"].tolist(), kind="classification")
    texts = frame["text"].tolist()
    base = [int(texts[p].split()[-1]) for p in order[:100]]
    checked = [int(texts[p].split()[-1]) for p in order[100:120]]
    gemma.wrong = set(checked)
    qwen.wrong = set(base[1:3])
    result, _, text = _run(tmp_path, monkeypatch, _TWO_OLLAMA, models=models, rows=150)
    _screened(result, tmp_path)
    assert (
        "model screen: the starting prompt on the same 100 training records for each of 2 models, then the top 2 on 20 more"
        in text
    )
    assert "screen of ollama gemma4:12b on 20 more records: 20 calls, free" in text
    assert (
        "top-2 check, f1 of toxic over both chunks on the 120 records both answered: ollama qwen3:14b"
    ) in text
    assert "chosen: ollama qwen3:14b" in text
    assert "and 1.0000 over both chunks" not in text.split("chosen:")[1].split(";")[0]
    assert gemma.calls == qwen.calls == 120
    kept = _yaml(tmp_path)["screen"]
    assert kept["base_records"] == 100
    assert kept["check_records"] == 120
    assert kept["top_2"] == ["ollama qwen3:14b", "ollama gemma4:12b"]
    first, second = kept["ranked"]
    assert (first["model"], second["model"]) == ("qwen3:14b", "gemma4:12b")
    assert first["records_compared_both"] == 120
    assert second["score_first_chunk"] == pytest.approx(1.0)


def test_the_chosen_models_first_rank_of_the_start_is_served_from_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core import codegen
    from iterate.core.prompt_runtime import TUNING_RUN_ENV
    from iterate.schemas.experiment import Candidate
    from tests.unit.prompt_fixtures import keep_import_hooks

    gemma, qwen = _Reader("gemma4:12b"), _Reader("qwen3:14b", wrong=(3, 6))
    models = _Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen})
    handed: dict[str, bytes] = {}

    def keep_inputs(target: Any) -> None:
        job = target.build_code_job(
            Candidate(description="x", changes={"code": "pass"}, rationale="r")
        )
        handed.update(job.inputs)

    result, _, _ = _run(
        tmp_path, monkeypatch, _TWO_OLLAMA, models=models, rows=150, on_target=keep_inputs
    )
    _screened(result, tmp_path)
    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in handed.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    keep_import_hooks(monkeypatch)
    ns: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), ns)
    calls, built = gemma.calls, len(models.built)

    score = ns["rank"](ns["BASE"])
    check = ns["_ask"](
        ns["BASE"],
        ns["_pristine_inputs"]["X_train"]
        .iloc[ns["_order"][ns["_base_n"] : ns["_check_n"]]]
        .to_dict(orient="records"),
        cached_only=True,
    )

    assert score == pytest.approx(1.0)
    assert (ns["_base_n"], ns["_check_n"]) == (100, 120)
    assert ns["NO_REPLY"] not in check
    assert (gemma.calls, len(models.built)) == (calls, built)


def test_one_model_left_goes_on_with_no_screen_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemma = _Reader("gemma4:12b")
    broken = _ProbeClient(model="qwen3:14b", error=RuntimeError("model not loaded"))
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        _TWO_OLLAMA,
        models=_Models(**{"gemma4:12b": gemma, "qwen3:14b": broken}),
    )
    assert result.exit_code == 0, result.output
    assert "chosen: ollama gemma4:12b, the one model left of 2 listed" in text
    assert "model screen: the starting prompt" not in text
    assert "model screen, f1" not in text
    assert gemma.calls == 1
    kept = _yaml(tmp_path)["screen"]
    assert kept["rule"] == (
        "One model was left after the probes, so there was no screen pass, and its serving "
        "price is read from its probe's one record."
    )
    assert kept["top_2"] == ["ollama gemma4:12b"]
    assert [row["model"] for row in kept["ranked"]] == ["gemma4:12b"]


# ─── the leaderboard ──────────────────────────────────────────────────────────


def test_the_end_lines_and_prompts_yaml_carry_the_leaderboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flash, pro = _Reader("deepseek-flash", wrong=(1, 2)), _Reader("deepseek-v4-pro")
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env=_DEEPSEEK,
        models=_Models(**{"deepseek-flash": flash, "deepseek-v4-pro": pro}),
    )
    text = _screened(result, tmp_path)
    assert (
        "chosen: deepseek deepseek-v4-pro, 1.0000 on the first 24 records; runner-up deepseek deepseek-flash"
        in text
    )
    spend = _spend(tmp_path)
    assert spend["deepseek-v4-pro"][0] == spend["deepseek-flash"][0] == 24
    assert (
        "model screen, f1 of toxic on the 24 of the first 24 training records every model answered:"
    ) in text
    # The leaderboard names what the screen spent, the probe apart.
    assert (
        f"deepseek deepseek-v4-pro: 1.0000; 23 calls, {small_money(23 * _PRO)}; serves for about $"
    ) in text
    assert "a month (chosen)" in text
    # The spend lines keep the split: the chosen model's own, then the others'.
    assert (f"tuning spend: {small_money(24 * _PRO)} on deepseek deepseek-v4-pro, 24 calls") in text
    assert (
        f"and 24 calls, {small_money(24 * _FLASH)}, to probe and screen 1 other model "
        "before this one was chosen"
    ) in text
    kept = _yaml(tmp_path)
    screen = kept["screen"]
    assert screen["chosen"] == "deepseek deepseek-v4-pro"
    assert screen["top_2"] == ["deepseek deepseek-v4-pro", "deepseek deepseek-flash"]
    assert screen["paired_records"] == 24
    assert screen["base_records"] == screen["check_records"] == 24
    assert screen["rule"].startswith(
        "Every model was asked the starting prompt on the same first 24 training records"
    )
    assert "Cost is never a weight on the score." in screen["rule"]
    best, runner = screen["ranked"]
    assert best["model"] == "deepseek-v4-pro"
    assert best["spent"]["calls"] == 23
    assert best["spent"]["usd"] == pytest.approx(23 * _PRO, abs=1e-6)
    assert best["spent"]["tokens_in"] == 23 * 120
    price = best["price"]
    assert (price["usd_per_1m_in"], price["usd_per_1m_out"]) == (1.32, 3.96)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(price["read_on"]))
    assert best["serving_usd_per_month"] > 0
    assert best["free"] is False
    assert runner["unanswered"] == 0
    assert runner["score_first_chunk"] < best["score_first_chunk"]
    assert screen["probes"]["calls"] == 2
    assert screen["probes"]["usd"] == pytest.approx(_FLASH + _PRO, abs=1e-6)
    assert kept["tuning"]["counts"] == (
        "calls to the model under test, and the probes and the screen of the other models "
        "before it was chosen"
    )


def test_v0_carries_its_serving_price_when_no_prompt_beats_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env=_DEEPSEEK,
        models=_Models(),
    )
    _screened(result, tmp_path)
    kept = _yaml(tmp_path)
    v0 = kept["versions"][0]
    assert v0["best"] is True
    assert "serving" not in kept
    assert v0["serving"]["usd_per_month"] > 0
    assert v0["serving"]["requests_per_hour"] == 1000
    assert v0["serving"]["on"]
    assert any(
        "the chosen setting's pass on 24 training records" in line
        for line in v0["serving"]["basis"]
    )
    assert not any("the probe's call" in line for line in v0["serving"]["basis"])


def test_a_pinned_run_keeps_its_prompts_yaml_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        [
            "--target-backend",
            "deepseek",
            "--target-model",
            "deepseek-flash",
            "--tuning-budget",
            "2",
        ],
        env=_DEEPSEEK,
        models=_Models(),
    )
    assert result.exit_code == 0, result.output
    kept = _yaml(tmp_path)
    assert "screen" not in kept
    assert "serving" not in kept["versions"][0]


# ─── money ────────────────────────────────────────────────────────────────────


def test_the_screens_estimate_holds_what_the_models_were_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flash, pro = _Reader("deepseek-flash"), _Reader("deepseek-v4-pro", wrong=(3,))
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env=_DEEPSEEK,
        models=_Models(**{"deepseek-flash": flash, "deepseek-v4-pro": pro}),
        rows=150,
    )
    _screened(result, tmp_path)
    found = re.search(
        r"then the top 2 on 20 more: about \$([0-9.]+)(?: to \$([0-9.]+))? at the sizes the "
        r"probes measured",
        text,
    )
    assert found is not None, text
    low = float(found.group(1))
    high = float(found.group(2) or found.group(1))
    # Each model: the probe, 99 more of the base sample, and the 20 check rows.
    assert flash.calls == pro.calls == 120
    screened = 119 * (_FLASH + _PRO)
    assert low * 0.98 <= screened <= high * 1.02


def test_a_better_model_the_budget_cannot_carry_gives_way_to_the_next_that_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The better model's calls after its probe bill far more than the probe measured, so
    once screened what is left cannot carry it through its baseline and first experiment."""
    flash = _Reader("deepseek-flash", wrong=(1, 2))
    pro = _Reader("deepseek-v4-pro", later=(5000, 33))
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "0.5"],
        env=_DEEPSEEK,
        models=_Models(**{"deepseek-flash": flash, "deepseek-v4-pro": pro}),
    )
    _screened(result, tmp_path)
    found = re.search(
        r"deepseek deepseek-v4-pro scored better, but what is left of your --tuning-budget of "
        r"\$0\.50 cannot carry it through its baseline and first experiment: a --tuning-budget "
        r"of about \$([0-9.,]+) would carry it",
        text,
    )
    assert found is not None, text
    needed = float(found.group(1).replace(",", ""))
    assert needed > 0.5
    assert (
        "chosen: deepseek deepseek-flash, 0.8889 on the first 24 records; above it deepseek "
        "deepseek-v4-pro, 1.0000 on the first 24 records"
    ) in text
    assert "Chosen as the best score what is left of your --tuning-budget carries" in text
    assert "Chosen on score alone" not in text
    assert "deepseek deepseek-v4-pro: 1.0000; 23 calls" in text
    assert f"(passed over: a --tuning-budget of about ${found.group(1)} would carry it)" in text
    assert built["model"] == "deepseek-flash"
    screen = _yaml(tmp_path)["screen"]
    assert screen["chosen"] == "deepseek deepseek-flash"
    assert screen["top_2"] == ["deepseek deepseek-flash", "deepseek deepseek-v4-pro"]
    assert screen["passed_over"] == [
        {
            "provider": "deepseek",
            "model": "deepseek-v4-pro",
            "tuning_budget_needed_usd": pytest.approx(needed, rel=0.01),
        }
    ]
    assert screen["rule"].endswith(
        "A model ranked higher that what was left of the tuning budget could not carry through "
        "its baseline and first experiment was passed over for the next one it carries."
    )


def test_a_providers_spend_limit_mid_screen_leaves_its_models_out_and_the_screen_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemma = _Reader("gemma4:12b", wrong=(1,))
    flash = _Reader("deepseek-flash", raises={3: _quota()})
    pro = _Reader("deepseek-v4-pro")
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "ollama,deepseek", "--tuning-budget", "2"],
            *["--target-model", "gemma4:12b,deepseek-flash,deepseek-v4-pro"],
        ],
        env=_DEEPSEEK,
        models=_Models(**{"gemma4:12b": gemma, "deepseek-flash": flash, "deepseek-v4-pro": pro}),
    )
    _screened(result, tmp_path)
    # How many calls were billed before the limit's reply came back depends on the calls in flight.
    assert re.search(
        r"screen of deepseek deepseek-flash on the first 24 records: \d+ calls?, \$[0-9.]+; left "
        r"out: its provider's spend limit stopped the screen",
        text,
    )
    assert (
        "left out by the screen: deepseek deepseek-flash, deepseek-v4-pro: its provider's spend "
        "limit stopped the screen (the provider says this account's spend limit is reached "
        "(HTTP 429: insufficient_quota))"
    ) in text
    # Probed before the limit hit, and never asked again.
    assert pro.calls == 1
    assert "chosen: ollama gemma4:12b" in text
    assert built["model"] == "gemma4:12b"


def _three() -> tuple[list[str], dict[str, _Reader]]:
    models = {
        "gemma4:12b": _Reader("gemma4:12b"),
        # Billed far above what its probe measured: the budget runs out in its pass.
        "deepseek-flash": _Reader("deepseek-flash", later=(30000, 33)),
        "deepseek-v4-pro": _Reader("deepseek-v4-pro"),
    }
    flags = [
        *["--providers", "ollama,deepseek", "--tuning-budget", "0.105"],
        *["--target-model", "gemma4:12b,deepseek-flash,deepseek-v4-pro"],
    ]
    return flags, models


def test_money_out_mid_screen_with_no_one_to_ask_chooses_among_those_screened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags, readers = _three()
    result, built, text = _run(
        tmp_path, monkeypatch, flags, env=_DEEPSEEK, models=_Models(**readers)
    )
    _screened(result, tmp_path)
    assert (
        "the tuning budget ran out during the screen, and with no one to ask for more the run "
        "chooses among the models screened so far"
    ) in text
    assert "deepseek deepseek-flash: not screened whole: the tuning budget ran out" in text
    assert "deepseek deepseek-v4-pro: not screened: the tuning budget ran out first" in text
    assert readers["deepseek-v4-pro"].calls == 1
    assert "chosen: ollama gemma4:12b" in text
    assert built["model"] == "gemma4:12b"
    # The screen's stop is lifted for the free model chosen, so its loop is not stopped.
    assert _closed(tmp_path)[1:] == (None, None)
    assert _yaml(tmp_path)["screen"]["stopped"].startswith(
        "the tuning budget ran out during the screen, so the run chose among the models "
        "screened so far"
    )


def test_money_out_mid_screen_on_a_terminal_asks_for_tuning_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    _on_a_terminal(monkeypatch)
    flags, readers = _three()
    real = CliRunner.invoke

    def typed(self: Any, app: Any, args: Any = None, **kw: Any) -> Any:
        return real(self, app, args, input="tuning $5\n", **kw)

    monkeypatch.setattr(CliRunner, "invoke", typed)
    result, built, text = _run(
        tmp_path, monkeypatch, flags, env=_DEEPSEEK, models=_Models(**readers)
    )
    _screened(result, tmp_path)
    assert 'Type "tuning $N" to raise it and go on with the screen, or "stop"' in text
    assert re.search(
        r"tuning budget is now \$5 \(\$0\.0[0-9]+ spent so far\); the screen goes on", text
    )
    assert "ran out during the screen" not in text
    # Every model was screened whole, the cut one going on from what the cache held.
    assert readers["deepseek-flash"].calls == 24
    assert readers["deepseek-v4-pro"].calls == 24
    assert "screen of deepseek deepseek-v4-pro on the first 24 records: 23 calls" in text
    # All three are right on every record: the equal score goes to the cheapest to serve at
    # the tokens its pass averaged a record, where flash's 30,000 a record outweigh its probe.
    assert built["model"] == "deepseek-v4-pro"


def test_a_stop_by_hand_mid_screen_closes_the_spend_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    class _Slow(_Reader):
        """Every call takes a moment, as a real one does."""

        def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
            time.sleep(0.02)
            return super().chat(messages, tools=tools, **kwargs)

    gemma = _Slow("gemma4:12b", raises={5: KeyboardInterrupt()})
    result, built, _ = _run(
        tmp_path,
        monkeypatch,
        _TWO_OLLAMA,
        models=_Models(**{"gemma4:12b": gemma}),
    )
    assert result.exit_code == 130, result.output
    text = _stopped(result, tmp_path)
    assert (
        "stopped by hand during the screen; nothing was written. The probes and the screen made"
        in text
    )
    closed_at, code, why = _closed(tmp_path)
    assert closed_at is not None
    assert (code, why) == ("stopped_by_user", "the run was stopped by hand")
    assert built["loop"].get("target") is None
    # The calls not yet sent were dropped: only the ones in flight finished.
    assert gemma.calls < 24


def test_the_screen_counts_each_reply_at_its_own_models_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flash, pro = _Reader("deepseek-flash"), _Reader("deepseek-v4-pro", later=(240, 33))
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env=_DEEPSEEK,
        models=_Models(**{"deepseek-flash": flash, "deepseek-v4-pro": pro}),
    )
    _screened(result, tmp_path)
    spend = _spend(tmp_path)
    assert spend["deepseek-flash"][1] == pytest.approx(24 * _FLASH)
    assert spend["deepseek-v4-pro"][1] == pytest.approx(_PRO + 23 * (240 * 1.32 + 33 * 3.96) / 1e6)


# ─── the words ────────────────────────────────────────────────────────────────


def test_the_notice_names_the_check_rows_the_top_2_get() -> None:
    from iterate.core.candidates import Candidate

    seats = [
        cli_module._Seat(Candidate("ollama", name, free=True), None, "ollama|x")  # type: ignore[arg-type]
        for name in ("gemma4:12b", "qwen3:14b")
    ]
    assert cli_module._notice_line(seats, each=100, more=100).startswith(
        "records go to 1 provider before the model is chosen: ollama, 100 training records to "
        "each of its 2 models; the top 2 get 100 more each, the label never sent."
    )
    assert "the top 2 get" not in cli_module._notice_line(seats, each=24, more=0)


@pytest.mark.parametrize(
    ("usd", "said"),
    [(383.98, "390"), (55.19, "56"), (1240.0, "1300"), (0.452, "0.46"), (7.0, "7"), (100.0, "100")],
)
def test_the_serving_budget_suggested_is_a_little_above_the_winners_price(
    usd: float, said: str
) -> None:
    assert cli_module._round_up(usd) == said
    assert float(said) >= usd


def test_the_spend_line_says_probe_and_screen_only_when_a_screen_ran() -> None:
    plan = cli_module._TuningPlan("ollama", "gemma4:12b", budget=2.0, free=True)
    totals = {
        "requests": 48,
        "prompt_tokens": 5760,
        "completion_tokens": 1584,
        "usd": 0.002,
        "by_model": [
            {
                "scope": scope,
                "model": model,
                "requests": 24,
                "prompt_tokens": 2880,
                "completion_tokens": 792,
                "usd": usd,
            }
            for scope, model, usd in (
                ("ollama|localhost:11434", "gemma4:12b", None),
                ("deepseek|api.deepseek.com/v1", "deepseek-flash", 0.002),
            )
        ],
    }
    for screened, said in (
        (True, "to probe and screen 1 other model"),
        (False, "to probe 1 other model"),
    ):
        spend = cli_module._TuningSpend(
            plan=plan,
            totals=totals,
            budget=2.0,
            scope="ollama|localhost:11434",
            screened=screened,
        )
        assert said in cli_module._tuning_lines(spend, "max_iterations")[1]
        counts = cli_module._tuning_block(spend)["counts"]
        assert ("and the screen" in counts) is screened


def _board(**kw: Any) -> Any:
    """A board of one screened row; a keyword the row has sets the row's."""
    own = {k: kw.pop(k) for k in list(kw) if k in cli_module._BoardRow.__dataclass_fields__}
    row = cli_module._BoardRow(
        **{
            "name": "ollama gemma4:12b",
            "provider": "ollama",
            "model": "gemma4:12b",
            "first": 0.8125,
            "both": 0.8,
            "compared": 96,
            "compared_both": 196,
            "unanswered": 2,
            "calls": 200,
            "tokens_in": 24_000,
            "tokens_out": 6_600,
            "usd": None,
            "serving_usd": 383.98,
            "serving_on": "aws g4dn.xlarge",
            "usd_per_1m_in": None,
            "usd_per_1m_out": None,
            "read_on": None,
            "free": True,
            "chosen": True,
            **own,
        }
    )
    fields: dict[str, Any] = {
        "rows": [row],
        "top2": ("ollama gemma4:12b", "ollama qwen3:14b"),
        "left_out": [("ollama", "nomic-embed-text:latest", "Ollama says it cannot write text")],
        "probes": {"calls": 2, "tokens_in": 240, "tokens_out": 66, "usd": None},
        "metric": "f1",
        "chosen": "ollama gemma4:12b",
        "base_rows": 100,
        "check_rows": 200,
        "paired": 96,
        "screened": True,
        "requests_per_hour": 1000,
        "checked": True,
        "head_to_head": True,
        **kw,
    }
    return cli_module._Board(**fields)


def test_the_leaderboard_lines_name_each_score_spend_and_serving_price() -> None:
    lines = cli_module._board_lines(_board())
    assert lines == [
        "model screen, f1 on the 96 of the first 100 training records every model answered, "
        "and for the top 2 over both chunks:",
        "  ollama gemma4:12b: 0.8125, 0.8000 both chunks on 196 records, 2 unanswered; 200 "
        "calls, free; serves for about $383.98 a month  (chosen)",
    ]
    assert cli_module._board_lines(_board(screened=False)) == []
    alone = cli_module._board_lines(_board(checked=False, head_to_head=False, unanswered=0))
    assert alone[0].endswith("every model answered:")
    assert "both chunks" not in alone[1]
    head = cli_module._board_lines(_board(checked=False, base_rows=196, check_rows=196))
    assert head[0].endswith("every model answered, and for the top 2 head to head:")
    assert "0.8000 head to head on 196 records" in head[1]


def test_a_paid_model_the_cache_answered_whole_says_nothing_was_spent_not_no_price() -> None:
    cached = cli_module._board_lines(_board(free=False, calls=0, usd=None))
    assert "0 calls, $0.00;" in cached[1]
    unpriced = cli_module._board_lines(_board(free=False, calls=12, usd=None))
    assert "12 calls, no live price;" in unpriced[1]
    assert cli_module._pass_money(free=False, usd=None, calls=0) == "$0.00"
    assert cli_module._pass_money(free=False, usd=None, calls=3) == "no live price"
    assert cli_module._pass_money(free=True, usd=None, calls=3) == "free"


def test_the_screen_block_keeps_the_rule_the_left_out_and_a_money_stop() -> None:
    block = cli_module._screen_block(_board(stopped="the tuning budget of $1 is spent"))
    assert block["rule"] == (
        "Every model was asked the starting prompt on the same first 100 training records and "
        "compared on the records every model answered usably; the top 2 were asked 100 more, "
        "and the higher score over both chunks was chosen. An equal score goes to the cheaper "
        "to serve, then to the one ranked first. Each model's serving price is read from its "
        "first pass, at the tokens it averaged a record; one over --serving-budget there was "
        "left out before the check. Cost is never a weight on the score. A model that left "
        "more than 1 record in 5 unanswered was left out."
    )
    assert block["stopped"] == (
        "the tuning budget ran out during the screen, so the run chose among the models "
        "screened so far (the tuning budget of $1 is spent)"
    )
    assert block["left_out"] == [
        {
            "provider": "ollama",
            "model": "nomic-embed-text:latest",
            "why": "Ollama says it cannot write text",
        }
    ]
    assert block["ranked"][0]["unanswered"] == 2
    assert block["ranked"][0]["serving_usd_per_month"] == pytest.approx(383.98)
    assert block["ranked"][0]["spent"]["usd"] is None
    assert block["probes"] == {"calls": 2, "tokens_in": 240, "tokens_out": 66, "usd": None}


# ─── more of the screen through the run command ───────────────────────────────


def test_every_model_left_out_by_the_screen_refuses_the_run_with_what_it_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mute(name: str) -> _Reader:
        reader = _Reader(name)
        # The probe answers; every screen call after it is turned down as sent.
        reader.raises = {n: RuntimeError("Error code: 400 bad request") for n in range(2, 999)}
        return reader

    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        _TWO_OLLAMA,
        models=_Models(**{"gemma4:12b": mute("gemma4:12b"), "qwen3:14b": mute("qwen3:14b")}),
    )
    text = _stopped(result, tmp_path)
    assert "no model is left to pick from:" in text
    assert "more than 1 in 5" in text
    assert "The probes and the screen made" in text
    assert "with no API fees." in text


def test_a_numeric_answer_is_screened_on_the_runs_own_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.schemas.llm import ChatResponse, ToolCall, Usage

    class _Number(_Reader):
        def __init__(self, model: str, shift: int) -> None:
            super().__init__(model)
            self.shift = shift

        def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
            with self._lock:
                self.calls += 1
            found = re.search(r"comment (\d+)", messages[-1].content)
            assert found is not None
            value = str((int(found.group(1)) % 7 + self.shift) % 7)
            return ChatResponse(
                model=self.model,
                tool_calls=[ToolCall(id="1", name="answer", arguments={"value": value})],
                usage=Usage(prompt_tokens=120, completion_tokens=33),
            )

    result, built, text = _run(
        tmp_path,
        monkeypatch,
        [*_TWO_OLLAMA, "--metric", "rmse"],
        models=_Models(
            **{"gemma4:12b": _Number("gemma4:12b", 1), "qwen3:14b": _Number("qwen3:14b", 0)}
        ),
        label=lambda i: str(i % 7),
    )
    _screened(result, tmp_path)
    # Lower is better: the model that reads every number right is chosen, at rmse 0.
    found = re.search(
        r"screen, rmse on the 24 records every model answered: ollama gemma4:12b ([0-9.]+); "
        r"ollama qwen3:14b 0\.0000",
        text,
    )
    assert found is not None, text
    assert float(found.group(1)) > 0
    assert "chosen: ollama qwen3:14b, 0.0000 on the first 24 records" in text
    assert built["model"] == "qwen3:14b"


def test_the_notice_names_the_check_rows_on_a_set_with_room_for_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _run(tmp_path, monkeypatch, _TWO_OLLAMA, models=_Models(), rows=150)
    _screened(result, tmp_path)
    assert (
        "records go to 1 provider before the model is chosen: ollama, 100 training records to "
        "each of its 2 models; the top 2 get 20 more each, the label never sent."
    ) in text
    # A screen of free models prints no dollars.
    assert (
        "model screen: the starting prompt on the same 100 training records for each of 2 "
        "models, then the top 2 on 20 more"
    ) in text
    assert "at the sizes the probes measured" not in text


def test_the_screen_block_lists_every_model_left_out_before_and_by_the_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama"],
        models=_Models(
            **{
                "gemma4:12b": _Reader("gemma4:12b", wrong=range(0, 30, 4)),
                "qwen3:14b": _Reader("qwen3:14b"),
            }
        ),
    )
    _screened(result, tmp_path)
    screen = _yaml(tmp_path)["screen"]
    assert screen["left_out"] == [
        {
            "provider": "ollama",
            "model": "nomic-embed-text:latest",
            "why": "Ollama says it cannot write text or call a tool",
        }
    ]
    assert [row["model"] for row in screen["ranked"]] == ["qwen3:14b", "gemma4:12b"]
    assert [row["free"] for row in screen["ranked"]] == [True, True]
    assert screen["ranked"][0]["spent"]["usd"] is None


def test_typing_stop_when_the_money_runs_out_chooses_among_those_screened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    _on_a_terminal(monkeypatch)
    flags, readers = _three()
    real = CliRunner.invoke

    def typed(self: Any, app: Any, args: Any = None, **kw: Any) -> Any:
        return real(self, app, args, input="more please\nstop\n", **kw)

    monkeypatch.setattr(CliRunner, "invoke", typed)
    result, built, text = _run(
        tmp_path, monkeypatch, flags, env=_DEEPSEEK, models=_Models(**readers)
    )
    _screened(result, tmp_path)
    assert 'type "tuning $N", such as "tuning $5", or "stop"' in text
    assert "deepseek deepseek-v4-pro: not screened: the tuning budget ran out first" in text
    assert (
        "the tuning budget ran out during the screen, and you chose to stop, so the run "
        "chooses among the models screened so far"
    ) in text
    assert "no one to ask" not in text
    assert built["model"] == "gemma4:12b"


def test_a_raise_below_the_budget_is_refused_and_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    _on_a_terminal(monkeypatch)
    flags, readers = _three()
    real = CliRunner.invoke

    def typed(self: Any, app: Any, args: Any = None, **kw: Any) -> Any:
        return real(self, app, args, input="tuning $0.05\ntuning $5\n", **kw)

    monkeypatch.setattr(CliRunner, "invoke", typed)
    result, _, text = _run(tmp_path, monkeypatch, flags, env=_DEEPSEEK, models=_Models(**readers))
    _screened(result, tmp_path)
    assert "can only go up while the run runs" in text
    assert re.search(r"tuning budget is now \$5 \(\$0\.0[0-9]+ spent so far\)", text)
    assert readers["deepseek-v4-pro"].calls == 24


def test_with_no_live_price_and_no_budget_the_winner_is_not_priced_and_no_budget_suggested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm import factory

    monkeypatch.setattr(factory, "count_tokens", lambda *a, **kw: 0)
    fx.serve_pages(monkeypatch, down=("haiku-5-5", "sonnet-5-5"))
    fx.serve_lists(monkeypatch)
    haiku = _Reader("claude-haiku-5-5", wrong=(1,))
    sonnet = _Reader("claude-sonnet-5-5")
    models = _Models(**{"claude-haiku-5-5": haiku, "claude-sonnet-5-5": sonnet})
    monkeypatch.setattr(factory, "build_target_client", models)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--providers", "anthropic", "--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
        env={"ANTHROPIC_API_KEY": "sk-ant"},
    )
    text = _screened(result, tmp_path)
    assert "chosen: anthropic claude-sonnet-5-5" in text
    assert (
        "anthropic claude-sonnet-5-5 not priced, anthropic claude-haiku-5-5 (thinking off) not "
        "priced"
    ) in text
    assert "no --serving-budget:" not in text
    assert built["model"] == "claude-sonnet-5-5"
    screen = _yaml(tmp_path)["screen"]
    assert screen["ranked"][0]["serving_usd_per_month"] is None
    assert screen["ranked"][0]["spent"]["usd"] is None


# ─── the words the choice is said in, and the money after the screen ──────────


def _train_ids(tmp_path: Path, rows: int) -> list[int]:
    """The comment numbers of the training rows, in the session's order."""
    from iterate.adapters.data.tabular import load_csv
    from iterate.core import codegen, slices

    lines = ["text,label"] + [f"comment {i},{_truth(i)}" for i in range(rows)]
    (tmp_path / "eval.csv").write_text("\n".join(lines), encoding="utf-8")
    dataset = load_csv(tmp_path / "eval.csv", target="label", task="classification")
    frame = codegen.kernel_train_frame(dataset)
    order = slices.slice_order(frame["label"].tolist(), kind="classification")
    texts = frame["text"].tolist()
    return [int(texts[p].split()[-1]) for p in order]


class _Unsure(_Reader):
    """Answers a label outside the set on the comments ``unsure`` names."""

    def __init__(self, model: str, *, unsure: set[int], **kw: Any) -> None:
        super().__init__(model, **kw)
        self.unsure = unsure

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall, Usage

        found = re.search(r"comment (\d+)", messages[-1].content)
        assert found is not None
        if int(found.group(1)) not in self.unsure:
            return super().chat(messages, tools=tools, **kwargs)
        with self._lock:
            self.calls += 1
        self.requests.append({**kwargs, "user": messages[-1].content})
        return ChatResponse(
            model=self.model,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "maybe"})],
            usage=Usage(prompt_tokens=120, completion_tokens=33),
        )


_THREE_MODELS = [
    *["--providers", "ollama,deepseek", "--tuning-budget", "2"],
    *["--target-model", "gemma4:12b,qwen3:14b,deepseek-flash"],
]


def test_a_head_to_head_that_decides_the_choice_is_said_with_no_check_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No check rows: the top 2 are still compared on the records both answered, as the
    session's best() compares its own, and that comparison is printed and kept."""
    ids = _train_ids(tmp_path, 30)
    hard = set(ids[2:6])
    gemma = _Reader("gemma4:12b", wrong=tuple(hard))
    qwen = _Reader("qwen3:14b", wrong=(ids[7],))
    flash = _Unsure("deepseek-flash", unsure=hard, wrong=(ids[8], ids[9]))
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        _THREE_MODELS,
        env=_DEEPSEEK,
        models=_Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen, "deepseek-flash": flash}),
    )
    _screened(result, tmp_path)
    assert built["model"] == "qwen3:14b"
    found = re.search(
        r"top 2 head to head, f1 of toxic on the 24 records both answered: ollama qwen3:14b "
        r"([0-9.]+), ollama gemma4:12b ([0-9.]+)",
        text,
    )
    assert found is not None, text
    assert float(found.group(1)) > float(found.group(2))
    assert (
        f"chosen: ollama qwen3:14b, 0.9231 on the first 24 records and {found.group(1)} head "
        "to head on the 24 records both answered"
    ) in text
    assert "over both chunks" not in text
    kept = _yaml(tmp_path)["screen"]
    first, second = kept["ranked"][:2]
    assert first["score_both_chunks"] is None
    assert first["score_head_to_head"] == pytest.approx(float(found.group(1)))
    assert second["records_head_to_head"] == 24
    assert kept["rule"].startswith(
        "Every model was asked the starting prompt on the same first 24 training records and "
        "compared on the records every model answered usably; the higher score, the top 2 "
        "head to head on the records both answered, was chosen."
    )


def test_money_out_still_checks_the_top_2_when_both_are_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tony's call on 2026-12-10: the money runs out on the paid model, and the two free
    models at the top are still checked, since that costs nothing."""
    gemma, qwen = _Reader("gemma4:12b"), _Reader("qwen3:14b", wrong=(3, 6))
    flash = _Reader("deepseek-flash", later=(14000, 33))
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "ollama,deepseek", "--tuning-budget", "0.105"],
            *["--target-model", "gemma4:12b,qwen3:14b,deepseek-flash"],
        ],
        env=_DEEPSEEK,
        models=_Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen, "deepseek-flash": flash}),
        rows=150,
    )
    _screened(result, tmp_path)
    assert gemma.calls == qwen.calls == 120
    assert "the tuning budget ran out during the screen" in text
    assert "top-2 check, f1 of toxic over both chunks on the 120 records both answered" in text
    assert (
        "chosen: ollama gemma4:12b, 1.0000 on the first 100 records and 1.0000 over both chunks"
    ) in text
    ranked = _yaml(tmp_path)["screen"]["ranked"]
    assert [row["records_compared_both"] for row in ranked] == [120, 120]


def test_money_out_before_the_check_never_says_both_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One of the top 2 is paid, so the money running out on the third skips the check.
    How much the third spends before the stop depends on its calls in flight, so what is
    left may or may not carry the better of the two: either choice line says the models
    were screened before the money ran out."""
    gemma = _Reader("gemma4:12b", wrong=(3, 6))
    flash = _Reader("deepseek-flash")
    pro = _Reader("deepseek-v4-pro", later=(14000, 33))
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        [
            *["--providers", "ollama,deepseek", "--tuning-budget", "0.5"],
            *["--target-model", "gemma4:12b,deepseek-flash,deepseek-v4-pro"],
        ],
        env=_DEEPSEEK,
        models=_Models(**{"gemma4:12b": gemma, "deepseek-flash": flash, "deepseek-v4-pro": pro}),
        rows=150,
    )
    _screened(result, tmp_path)
    assert gemma.calls == flash.calls == 100
    assert 0 < pro.calls < 100
    assert "the tuning budget ran out during the screen" in text
    assert "top-2 check" not in text
    assert "both chunks" not in text
    assert ("of the models screened before it ran out" in text) or (
        "among the models screened before the tuning budget ran out" in text
    )
    kept = _yaml(tmp_path)["screen"]
    assert "the top 2 were to be asked 20 more, but the tuning budget ran out first" in kept["rule"]
    assert [row["score_both_chunks"] for row in kept["ranked"]] == [None, None]
    assert [row["records_compared_both"] for row in kept["ranked"]] == [None, None]


def test_the_notice_holds_when_one_of_the_top_2_is_left_out_on_its_check_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lead leaves more than 1 in 5 unanswered once its check rows are in: the other
    of the top 2 ranks first, and the third model is never asked the check rows."""
    ids = _train_ids(tmp_path, 150)
    base, check = ids[:100], ids[100:120]
    gemma = _Unsure("gemma4:12b", unsure=set(base[5:24]) | set(check[:7]))
    qwen = _Reader("qwen3:14b", wrong=(base[30], base[31]))
    flash = _Reader("deepseek-flash", wrong=(base[30], base[31], base[32]))
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        _THREE_MODELS,
        env=_DEEPSEEK,
        models=_Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen, "deepseek-flash": flash}),
        rows=150,
    )
    _screened(result, tmp_path)
    assert "the top 2 get 20 more each" in text
    asked = {int(re.findall(r"comment (\d+)", r["user"])[0]) for r in flash.requests}
    assert not asked & set(check)
    assert flash.calls == 100
    assert (
        "ollama gemma4:12b was left out on the check rows, so ollama qwen3:14b, the other of "
        "the top 2, ranks first"
    ) in text
    assert (
        "screen, f1 of toxic on the 100 records every model answered: ollama qwen3:14b 0.9706; "
        "deepseek deepseek-flash 0.9552"
    ) in text
    assert built["model"] == "qwen3:14b"
    assert "and ollama gemma4:12b was left out on them" in _yaml(tmp_path)["screen"]["rule"]


def test_a_free_model_listed_after_a_paid_one_is_screened_before_the_money_runs_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags, readers = _three()
    flags[1] = "deepseek,ollama"
    result, built, text = _run(
        tmp_path, monkeypatch, flags, env=_DEEPSEEK, models=_Models(**readers)
    )
    _screened(result, tmp_path)
    assert "screen of ollama gemma4:12b on the first 24 records: 23 calls, free" in text
    assert "deepseek deepseek-v4-pro: not screened: the tuning budget ran out first" in text
    assert built["model"] == "gemma4:12b"


def test_a_scripted_run_that_runs_out_mid_screen_asks_no_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags, readers = _three()
    result, _, text = _run(tmp_path, monkeypatch, flags, env=_DEEPSEEK, models=_Models(**readers))
    _screened(result, tmp_path)
    assert "with no one to ask for more" in text
    assert 'Type "tuning $N"' not in text


def test_a_line_that_is_not_a_raise_does_not_ask_the_pass_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    _on_a_terminal(monkeypatch)
    flags, readers = _three()
    real = CliRunner.invoke

    def typed(self: Any, app: Any, args: Any = None, **kw: Any) -> Any:
        return real(self, app, args, input="more please\nstop\n", **kw)

    monkeypatch.setattr(CliRunner, "invoke", typed)
    result, _, text = _run(tmp_path, monkeypatch, flags, env=_DEEPSEEK, models=_Models(**readers))
    _screened(result, tmp_path)
    assert text.count('Type "tuning $N" to raise it') == 1


def test_the_screen_block_keeps_each_count_the_tie_and_the_rate() -> None:
    board = _board(tie="an equal score goes to the cheaper to serve", read_on="2026-12-09")
    block = cli_module._screen_block(board)
    ranked = block["ranked"][0]
    assert (block["paired_records"], block["base_records"]) == (96, 100)
    assert (ranked["records_compared"], ranked["records_compared_both"]) == (96, 196)
    assert ranked["score_first_chunk"] == pytest.approx(0.8125)
    assert ranked["score_both_chunks"] == pytest.approx(0.8)
    assert "score_head_to_head" not in ranked
    assert ranked["price"]["read_on"] == "2026-12-09"
    assert block["tie"] == "an equal score goes to the cheaper to serve"
    assert block["requests_per_hour"] == 1000
    assert "passed_over" not in block


def test_v0_is_priced_at_the_runs_own_rate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2", "--requests-per-hour", "2000"],
        env=_DEEPSEEK,
        models=_Models(),
    )
    _screened(result, tmp_path)
    kept = _yaml(tmp_path)
    assert kept["versions"][0]["serving"]["requests_per_hour"] == 2000
    assert kept["screen"]["requests_per_hour"] == 2000


def test_the_fallback_counts_what_the_probes_and_the_screen_already_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The better model's rest alone fits the budget; with what the screen spent it does
    not."""
    flash = _Reader("deepseek-flash", wrong=(1, 2))
    pro = _Reader("deepseek-v4-pro", later=(5000, 33))
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "1.62"],
        env=_DEEPSEEK,
        models=_Models(**{"deepseek-flash": flash, "deepseek-v4-pro": pro}),
    )
    _screened(result, tmp_path)
    found = re.search(r"a --tuning-budget of about \$([0-9.,]+) would carry it", text)
    assert found is not None, text
    assert float(found.group(1)) > 1.62
    assert "chosen: deepseek deepseek-flash, 0.8889 on the first 24 records; above it" in text
    assert built["model"] == "deepseek-flash"


def test_the_winners_estimate_counts_the_base_sample_the_screen_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the screen the winner's starting prompt is in the cache on the base
    sample: the estimates that decide whether the budget carries it count those calls
    as free, as the session's first rank finds them."""
    from iterate.core import tuning

    seen: list[tuple[str, int]] = []
    real = tuning.estimate

    def spy(**kw: Any) -> Any:
        seen.append((kw["model"], kw.get("cached_first", 0)))
        return real(**kw)

    monkeypatch.setattr(tuning, "estimate", spy)
    result, built, _ = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "5"],
        env=_DEEPSEEK,
        models=_Models(
            **{
                "deepseek-flash": _Reader("deepseek-flash", wrong=(1, 2, 4, 5)),
                "deepseek-v4-pro": _Reader("deepseek-v4-pro"),
            }
        ),
        rows=300,
    )
    _screened(result, tmp_path)
    assert built["model"] == "deepseek-v4-pro"
    # The last two: the money check after the screen, then the run's own estimate.
    assert seen[-2:] == [("deepseek-v4-pro", 100), ("deepseek-v4-pro", 100)]


def test_a_budget_the_cached_base_sample_brings_in_reach_carries_the_better_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screen pays for the winner's first rank of the starting prompt, so the fit
    after the probes does not count it again in the winner's rest."""
    result, built, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "0.498"],
        env=_DEEPSEEK,
        models=_Models(
            **{
                "deepseek-flash": _Reader("deepseek-flash", wrong=(1, 2, 4, 5)),
                "deepseek-v4-pro": _Reader("deepseek-v4-pro"),
            }
        ),
        rows=300,
    )
    _screened(result, tmp_path)
    assert "left out by its probe" not in text
    assert built["model"] == "deepseek-v4-pro"


def test_one_model_left_the_budget_cannot_carry_gets_the_runs_own_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_cli_screen import _screen

    heavy = _ProbeClient(model="deepseek-flash", usage=(60000, 33))
    result, _, text = _screen(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "0.6"],
        env=_DEEPSEEK,
        models=_Models(**{"deepseek-flash": heavy}),
        lists={"without": ("deepseek-v4-pro",)},
    )
    assert result.exit_code != 0
    assert (
        "the baseline pass, the first experiment and room for the calls in flight come to about"
    ) in text
    assert "carries no model left" not in text
    assert "--target-model" not in text.split("come to about")[1]


def test_the_screens_stated_cost_holds_a_model_kept_with_unusable_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each unusable answer is asked again, so the high end of the screen's cost holds
    the retries of a model kept at the one-in-five edge."""
    ids = _train_ids(tmp_path, 30)
    flash = _Unsure("deepseek-flash", unsure=set(ids[1:5]))
    pro = _Reader("deepseek-v4-pro", wrong=(ids[6],))
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "deepseek", "--tuning-budget", "2"],
        env=_DEEPSEEK,
        models=_Models(**{"deepseek-flash": flash, "deepseek-v4-pro": pro}),
    )
    _screened(result, tmp_path)
    stated = re.search(r"each of 2 models: about \$([0-9.]+) to \$([0-9.]+) at the sizes", text)
    assert stated is not None, text
    spent = re.findall(
        r"screen of deepseek [^ ]+ on the first 24 records: (\d+) calls, \$([0-9.]+)", text
    )
    assert [int(calls) for calls, _ in spent] == [31, 23]
    assert sum(float(usd) for _, usd in spent) <= float(stated.group(2))


def test_a_typed_stop_in_the_loop_still_shows_the_leaderboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    class _Exited(SystemExit):
        pass

    def exit_now(code: int) -> None:
        raise _Exited(code)

    def typed_stop(loop: dict[str, Any], result: Any) -> None:
        loop["controller"].snapshot = lambda: result
        loop["controller"].on_stop_now()

    _on_a_terminal(monkeypatch)
    monkeypatch.setattr(os, "_exit", exit_now)
    _, _, text = _run(
        tmp_path,
        monkeypatch,
        _TWO_OLLAMA,
        models=_Models(**{"gemma4:12b": _Reader("gemma4:12b")}),
        on_loop=typed_stop,
    )
    assert "stopped — everything already saved is under .iterate/" in text
    assert "model screen, f1 of toxic on the 24 of the first 24 training records" in text


def test_the_rule_says_which_of_the_top_2_were_left_out_on_the_check_rows() -> None:
    one = cli_module._screen_block(_board(checked=False, dropped=("ollama gemma4:12b",)))
    assert (
        "the top 2 were asked 100 more, and ollama gemma4:12b was left out on them, so the "
        "other ranked first."
    ) in one["rule"]
    both = cli_module._screen_block(_board(checked=False, dropped=("a", "b")))
    assert "and a and b were left out on them, so the next ranked first." in both["rule"]
