"""The switch in a run, end to end on fakes: the pool each path carries, the loop asking
the best prompt at another (model, setting) and going on there when it wins, each
session's kernel at its own pair with only that provider's key, the record, the end
lines, the notebooks, the re-score and memory at the winner's pair.

The loop is the real one. Its Supervisor and its sessions are fakes: each session submits
one prompt at the pair the run is at, over the holdout as a kernel reads holdout.csv, as
submit() does. Every model under test is a fake client per (model, setting) that reads
the record it is asked, and answers better when the system prompt says TUNED."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sqlite3
import sys
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from iterate.core import codegen
from iterate.core.call_settings import label
from iterate.core.coder import Cell, CodingResult
from iterate.core.prompting import Prompt
from iterate.core.supervisor import SupervisorDecision
from tests.unit import test_cli_run
from tests.unit.test_cli_run import _ProbeClient
from tests.unit.test_cli_screen_choice import _run, _truth

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

TUNED = "TUNED"
# Wrong on half the comments with the starting prompt; a tuned prompt fixes some or all.
_HALF = frozenset(i for i in range(2000) if i % 4 in (1, 2))
_QUARTER = frozenset(i for i in range(2000) if i % 4 == 1)
_NONE: frozenset[int] = frozenset()

_HAIKU_SONNET = [
    *["--providers", "anthropic", "--tuning-budget", "50"],
    *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
]
_CLAUDE = {"ANTHROPIC_API_KEY": "sk-ant"}
_ACROSS = [
    *["--providers", "anthropic,deepseek", "--tuning-budget", "5"],
    *["--target-model", "claude-haiku-4-5,deepseek-flash"],
]
_TWO_KEYS = {"ANTHROPIC_API_KEY": "sk-ant-own-key", "DEEPSEEK_API_KEY": "sk-deep-own-key"}
_PINNED = [
    *["--target-backend", "anthropic", "--target-model", "claude-haiku-5-5"],
    *["--tuning-budget", "2"],
]
_OFF, _LOW = "claude-haiku-5-5/thinking off", "claude-haiku-5-5/effort low"
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_HAIKU_45, _FLASH = "claude-haiku-4-5-20251001/its one setting", "deepseek-flash/its one setting"


class _Reads(_ProbeClient):
    """A model that reads the comment it is asked: wrong on ``wrong`` with the starting
    prompt, and on ``tuned`` with a system prompt that says TUNED."""

    def __init__(
        self,
        model: str,
        *,
        wrong: frozenset[int] = _HALF,
        tuned: frozenset[int] = _HALF,
        usage: tuple[int, int] = (120, 33),
        tuned_usage: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(model=model, usage=usage)
        self.wrong, self.tuned = wrong, tuned
        self.tuned_usage = tuned_usage or usage
        self.calls = 0
        self._lock = threading.Lock()

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        from iterate.schemas.llm import ChatResponse, ToolCall, Usage

        with self._lock:
            self.calls += 1
        user = str(messages[-1].content)
        self.requests.append({**kwargs, "user": user})
        found = re.search(r"comment (\d+)", user)
        assert found is not None, user
        i = int(found.group(1))
        tuned = any(TUNED in str(m.content) for m in messages)
        wrong = self.tuned if tuned else self.wrong
        tokens = self.tuned_usage if tuned else self.usage
        right = _truth(i)
        value = ("clean" if right == "toxic" else "toxic") if i in wrong else right
        return ChatResponse(
            model=self.model,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": value})],
            usage=Usage(prompt_tokens=tokens[0], completion_tokens=tokens[1]),
        )


class _Pairs:
    """Every model under test the run builds, one client per (model, setting label), the
    same client each time; the rest answer half the comments wrong with any prompt. Keeps
    the key each was built with."""

    def __init__(self, **clients: _Reads) -> None:
        self.clients: dict[str, _Reads] = dict(clients)
        self.keys: dict[str, set[str | None]] = {}
        self._lock = threading.Lock()

    def __call__(self, backend: str, *, model: str, api_key: str | None, **kw: Any) -> Any:
        settings = kw.get("settings")
        key = f"{model}/{label(settings) if settings is not None else 'none'}"
        with self._lock:
            self.keys.setdefault(key, set()).add(api_key)
            if key not in self.clients:
                self.clients[key] = _Reads(model)
            return self.clients[key]

    def calls(self, key: str) -> int:
        found = self.clients.get(key)
        return found.calls if found is not None else 0

    def total(self) -> int:
        return sum(client.calls for client in self.clients.values())


class _Supervisor:
    def __init__(self) -> None:
        self.decided = 0

    def decide(self, **kwargs: Any) -> SupervisorDecision:
        self.decided += 1
        return SupervisorDecision(False, f"session {self.decided}", "try a prompt")


class _Submits:
    """A session that submits one prompt at the pair the run is at: over the holdout as a
    kernel reads holdout.csv, its prompt.json kept with the tokens it served."""

    def __init__(self, target: Any, system: str) -> None:
        self.target, self.system = target, system

    def run(self, *, experiment_id: str, **_: Any) -> CodingResult:
        prompt = Prompt(system=self.system, user_template="{input}")
        result = self.target.switch_pass(prompt, experiment_id=experiment_id)
        cells = [
            Cell("# the opening cell", "", "", None, "preamble"),
            Cell(f"answers = submit(Prompt(system={self.system!r}))", "", "", None, "agent"),
        ]
        return CodingResult(result=result, cells=cells)


def _looped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    *,
    models: _Pairs,
    env: dict[str, str],
    sessions: list[str],
    rows: int = 60,
) -> tuple[Any, dict[str, Any], str]:
    """A run whose loop is the real one, with a fake Supervisor, and a fake session per
    prompt in ``sessions``, each built through the run's own make_coder."""
    import iterate.core.agent_loop as loop_module

    real = loop_module.run_supervised
    loop: dict[str, Any] = {"coders": [], "kernels": []}
    stubbed = test_cli_run._stub_run_supervised

    def stub(mp: pytest.MonkeyPatch, **kw: Any) -> dict[str, Any]:
        captured = stubbed(mp, **kw)

        def run_supervised(
            *,
            make_coder: Any,
            supervisor: Any,
            summarizer: Any = None,
            researcher: Any = None,
            critic: Any = None,
            **rest: Any,
        ) -> Any:
            switcher = rest.get("switcher")
            loop["switcher"], loop["target"] = switcher, rest["target"]
            queue = list(sessions)

            def coder() -> _Submits:
                built = make_coder()
                loop["coders"].append(built)
                loop["kernels"].append(captured.get("kernel_kwargs"))
                hooks = switcher._hooks if switcher is not None else None
                at = cli_module._target_at(rest["target"], switcher, hooks)
                return _Submits(at, queue.pop(0))

            result = real(make_coder=coder, supervisor=_Supervisor(), **rest)
            loop["result"] = result
            return result

        mp.setattr(loop_module, "run_supervised", run_supervised)
        return captured

    monkeypatch.setattr(test_cli_run, "_stub_run_supervised", stub)
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        [*extra, "--notebooks", "all"],
        models=models,  # type: ignore[arg-type]
        env=env,
        rows=rows,
    )
    return result, loop, text


def _run_dir(tmp_path: Path) -> Path:
    (found,) = (tmp_path / ".iterate" / "runs").iterdir()
    return found


def _yaml(tmp_path: Path) -> dict[str, Any]:
    import yaml

    kept: dict[str, Any] = yaml.safe_load((_run_dir(tmp_path) / "prompts.yaml").read_text())
    return kept


def _kinds(loop: dict[str, Any]) -> list[str]:
    return [
        "switch" if "switch" in e.candidate.changes else "session" for e in loop["result"].history
    ]


def _won_on_haiku(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
) -> tuple[Any, dict[str, Any], str, _Pairs]:
    """Haiku 5.5 and Sonnet 5.5 picked between, their settings searched, Haiku thinking off
    chosen on a tie: a tuned prompt there sets a new best, and the runner-up, Haiku at
    effort low, answers it right on every record and wins the switch."""
    models = _Pairs(
        **{
            _OFF: _Reads("claude-haiku-5-5", tuned=_QUARTER),
            _LOW: _Reads("claude-haiku-5-5", tuned=_NONE),
        }
    )
    result, loop, text = _looped(
        tmp_path,
        monkeypatch,
        [*_HAIKU_SONNET, "--max-iterations", "3", *extra],
        models=models,
        env=_CLAUDE,
        sessions=[f"{TUNED} one", f"{TUNED} two"],
    )
    assert result.exit_code == 0, result.output
    return result, loop, text, models


# ─── the pool ─────────────────────────────────────────────────────────────────


def test_after_a_search_that_chose_the_pool_is_its_pairs_then_the_screens_other_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three models screened, the top 2 searched: the pool is the search's pairs in its
    order, then Opus 5.5, which the search did not ask, at the setting it was screened at."""
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        [*_HAIKU_SONNET[:-1], "claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5"],
        models=_Pairs(),  # type: ignore[arg-type]
        env=_CLAUDE,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    switcher = seen["switcher"]
    assert [p.name for p in switcher.pool] == [
        "anthropic claude-haiku-5-5 (thinking off)",
        "anthropic claude-haiku-5-5 (effort low)",
        "anthropic claude-haiku-5-5 (effort medium)",
        "anthropic claude-haiku-5-5 (effort high)",
        "anthropic claude-sonnet-5-5 (between tool calls)",
        "anthropic claude-sonnet-5-5 (between tool calls, effort low)",
        "anthropic claude-sonnet-5-5 (between tool calls, effort medium)",
        "anthropic claude-sonnet-5-5 (effort low)",
        "anthropic claude-sonnet-5-5 (effort medium)",
        "anthropic claude-sonnet-5-5 (effort high)",
        "anthropic claude-opus-5-5 (effort low)",
    ]
    assert switcher.at.name == "anthropic claude-haiku-5-5 (thinking off)"
    assert {p.memory_name for p in switcher.pool} == {
        "prompt anthropic/claude-haiku-5-5",
        "prompt anthropic/claude-sonnet-5-5",
        "prompt anthropic/claude-opus-5-5",
    }
    # Every pool model's price row is on the wall the loop prices its experiments with.
    rows = {(r.cloud, r.name) for r in seen["wall"].prices.api_models}
    assert {(p.provider, p.model) for p in switcher.pool} <= rows


def test_after_no_search_the_pool_is_the_screens_ranked_models_at_their_best_entrant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two models that take one setting each: no settings search runs, and the pool is
    the screen's ranking, here across two providers, the cheaper first on a tie."""
    seen: dict[str, Any] = {}
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        _ACROSS,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_TWO_KEYS,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    assert "neither of the top 2 takes a setting but the one it starts at" in text
    switcher = seen["switcher"]
    assert [(p.provider, p.model, p.memory_name) for p in switcher.pool] == [
        ("deepseek", "deepseek-flash", "prompt deepseek/deepseek-flash"),
        (
            "anthropic",
            "claude-haiku-4-5-20251001",
            "prompt anthropic/claude-haiku-4-5-20251001",
        ),
    ]
    assert switcher.at.model == "deepseek-flash"


def test_with_the_effort_pinned_on_a_pick_the_pool_is_the_screened_models_at_that_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        [*_HAIKU_SONNET, "--target-effort", "low"],
        models=_Pairs(),  # type: ignore[arg-type]
        env=_CLAUDE,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    pool = seen["switcher"].pool
    assert [p.model for p in pool] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert {p.settings.effort for p in pool} == {"low"}


@pytest.mark.parametrize(
    ("extra", "env"),
    [
        ([*_PINNED[:4], "--target-effort", "low", "--tuning-budget", "2"], _CLAUDE),
        (["--model", "gemma4:12b"], {}),
    ],
)
def test_one_pair_hands_the_loop_no_switcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], env: dict[str, str]
) -> None:
    """A run that pins its model and its effort, and the Ollama default: one pair, no
    switch, and the estimate says nothing of one."""
    seen: dict[str, Any] = {}
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        extra,
        models=_Pairs(),  # type: ignore[arg-type]
        env=env,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    assert seen["switcher"] is None
    assert "a switch, in place of an experiment" not in text


def test_the_estimate_names_switches_only_where_the_run_has_a_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        _HAIKU_SONNET,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_CLAUDE,
        rows=60,
    )
    assert result.exit_code == 0, result.output
    # 12 holdout records, then the 48 training rows the session ranks at both pairs.
    assert (
        "a switch, in place of an experiment: the best prompt asked at another of the 10 "
        "(model, setting) pairs the run may go on at, up to 108 calls: the holdout and a "
        "training chunk at that pair's own price, and the chunk again at the pair the run is "
        "at, under the same --tuning-budget"
    ) in text


# ─── the switch, end to end ───────────────────────────────────────────────────


def test_a_pick_of_two_models_switches_to_the_runner_up_when_it_wins_both_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, loop, text, models = _won_on_haiku(tmp_path, monkeypatch)
    assert _kinds(loop) == ["session", "switch", "session"]
    result, switcher = loop["result"], loop["switcher"]
    switch = result.history[1].candidate.changes["switch"]
    assert switch["trigger"] == "new_best"
    assert switch["to"]["name"] == "anthropic claude-haiku-5-5 (effort low)"
    assert switch["outcome"] == "switched"
    assert switch["holdout"][0] == pytest.approx(1.0)
    assert switch["holdout"][0] > switch["holdout"][1]
    assert switch["chunk"][0] > switch["chunk"][1]
    # No fresh chunk on 48 training rows: the second pass read the rows the session ranks.
    assert switch["rows"].startswith("the 48 training rows the session ranked and checked")
    assert result.best is result.history[1]
    assert switcher.at.name == "anthropic claude-haiku-5-5 (effort low)"
    # The first session ran as a run with no pool runs it; the one after the win ran at the
    # new pair, and its opening line says how it got there.
    assert loop["coders"][0]._preamble == loop["target"].session_preamble()
    assert "the loop switched" not in loop["coders"][0]._preamble
    preamble = loop["coders"][1]._preamble
    assert (
        "model: anthropic claude-haiku-5-5; settings: thinks first at effort low, up to 512 "
        "tokens (the loop switched to it at iteration 2: 1.000 on the holdout against"
    ) in preamble
    meta = json.loads(loop["coders"][1]._extra_inputs[codegen.META_JSON])
    assert meta["target_settings"]["effort"] == "low"
    first = json.loads(loop["coders"][0]._extra_inputs[codegen.META_JSON])
    assert first.get("target_settings", {}).get("thinking") != "adaptive"
    assert "switch to anthropic claude-haiku-5-5 (effort low)" in text
    # The switch's holdout pass and its training pass ran at the new pair.
    assert models.calls(_LOW) > 0


def test_prompts_yaml_names_the_pair_the_run_ended_at_and_its_switches_add_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, loop, _, _ = _won_on_haiku(tmp_path, monkeypatch)
    kept = _yaml(tmp_path)
    assert kept["model_under_test"] == "claude-haiku-5-5"
    assert kept["call"]["effort"] == "low"
    v0, v1, v2, v3 = kept["versions"]
    assert v0["pair"] == "anthropic claude-haiku-5-5 (thinking off)"
    assert v1["pair"] == "anthropic claude-haiku-5-5 (thinking off)"
    assert (v2["kind"], v2["pair"], v2["best"]) == (
        "switch",
        "anthropic claude-haiku-5-5 (effort low)",
        True,
    )
    assert v3["pair"] == "anthropic claude-haiku-5-5 (effort low)"
    block = kept["switches"]
    assert block["ended_at"] == "anthropic claude-haiku-5-5 (effort low)"
    assert block["same_pair_rate"] == "4 of 26 (15%)"
    (row,) = block["tried"]
    assert row["outcome"] == "switched"
    assert block["spent"]["calls"] == sum(r["calls"] for r in block["tried"])
    assert block["spent"]["usd"] == pytest.approx(sum(r["usd"] for r in block["tried"]))
    # The switch's calls: the holdout and the 48 training rows at the new pair, and the 48
    # at the incumbent, which this fake session never ranked, so none were cached.
    assert row["calls"] == 12 + 48 + 48
    assert loop["switcher"].rows[0].calls == row["calls"]


def test_the_end_lines_show_the_switch_table_and_the_pair_the_run_ended_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, text, _ = _won_on_haiku(tmp_path, monkeypatch)
    table = text[text.index("switches, f1 of toxic on the holdout") :]
    assert table.startswith(
        "switches, f1 of toxic on the holdout, then alone on a training chunk (in recorded runs "
        "replayed free, one pair asked against itself switched in 4 of 26 (15%) of tries): "
        "iteration 2, after a new best prompt: "
        "anthropic claude-haiku-5-5 (thinking off) to anthropic claude-haiku-5-5 (effort low): "
        "1.0000 against"
    )
    assert "on the 48 training rows the session ranked and checked; switched; 108 calls," in table
    assert "the run ended at anthropic claude-haiku-5-5 (effort low)" in table


def test_each_notebook_names_its_pair_and_a_switch_says_both_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _won_on_haiku(tmp_path, monkeypatch)
    folder = _run_dir(tmp_path) / "notebooks"
    heads = {}
    for path in sorted(folder.glob("iter_*.ipynb")):
        cells = json.loads(path.read_text())["cells"]
        heads[path.name[:7]] = ("".join(cells[0]["source"]), cells)
    assert (
        "**Model and settings:** anthropic claude-haiku-5-5 (thinking off)" in heads["iter_01"][0]
    )
    assert "**Model and settings:** anthropic claude-haiku-5-5 (effort low)" in heads["iter_02"][0]
    assert "**Model and settings:** anthropic claude-haiku-5-5 (effort low)" in heads["iter_03"][0]
    switch_cells = heads["iter_02"][1]
    said = "".join(switch_cells[1]["source"])
    assert said.startswith("## Switch")
    assert "On the holdout: 1.0000 here against" in said
    assert (
        "The run went on here: it beat the best on the holdout and on the 48 training rows "
        "the session ranked and checked."
    ) in said
    # No session ran and no Supervisor wrote its brief.
    assert "a switch, run by the harness with no session" in heads["iter_02"][0]
    assert "cell-by-cell session" not in heads["iter_02"][0]
    assert "cell-by-cell session" in heads["iter_01"][0]
    assert "".join(switch_cells[2]["source"]).startswith("## What the loop asked\n\n> ")
    assert "supervisor's brief" not in json.dumps(switch_cells)
    code = ["".join(c["source"]) for c in switch_cells if c["cell_type"] == "code"]
    assert code[-1] == "answers = submit(PROMPT)"
    assert f"system='{TUNED} one'" in code[-2]


def test_a_switch_winners_best_notebook_runs_all_from_the_cache_with_no_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, models = _won_on_haiku(tmp_path, monkeypatch)
    run_dir = _run_dir(tmp_path)
    notebook = json.loads((run_dir / "best.ipynb").read_text())
    meta = json.loads((run_dir / codegen.META_JSON).read_text())
    assert meta["target_model"] == "claude-haiku-5-5"
    assert meta["target_settings"]["effort"] == "low"
    before = models.total()
    monkeypatch.chdir(run_dir)
    monkeypatch.delenv("ITERATE_TUNING_RUN", raising=False)
    # The opening cell installs the session's missing-import watch and sets the thread
    # counts, which must not outlive this test.
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    for name in _THREAD_VARS:
        monkeypatch.setenv(name, os.environ.get(name, "1"))
    namespace: dict[str, Any] = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)
    assert models.total() == before
    assert len(namespace["answers"]) == 12


def _asks_with(folder: Path) -> str | None:
    """The effort the files beside a notebook ask their model at."""
    meta = json.loads((folder / codegen.META_JSON).read_text())
    effort: str | None = meta["target_settings"].get("effort")
    return effort


def test_a_try_a_bar_threw_out_at_another_pair_leaves_the_winners_files_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Try 1 ran with thinking off and the winner at effort low. Beside best.ipynb stands the
    meta.json of the winner, so the other notebook gets a folder of its own."""
    monkeypatch.setattr(cli_module, "_thrown_out", lambda result, judge: result.history[:1])
    _won_on_haiku(tmp_path, monkeypatch, "--notebooks", "best")
    run_dir = _run_dir(tmp_path)
    assert (run_dir / "best.ipynb").exists()
    assert not (run_dir / "thrown-out.ipynb").exists()
    assert (run_dir / "thrown-out" / "thrown-out.ipynb").exists()
    assert (_asks_with(run_dir), _asks_with(run_dir / "thrown-out")) == ("low", None)


def test_a_try_a_bar_threw_out_at_the_winners_own_pair_stands_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ran at effort low, and the run began with thinking off."""
    monkeypatch.setattr(cli_module, "_thrown_out", lambda result, judge: result.history[-1:])
    _won_on_haiku(tmp_path, monkeypatch, "--notebooks", "best")
    run_dir = _run_dir(tmp_path)
    assert (run_dir / "best.ipynb").exists()
    assert (run_dir / "thrown-out.ipynb").exists()
    assert not (run_dir / "thrown-out").exists()
    assert _asks_with(run_dir) == "low"


def test_a_try_that_a_typed_line_makes_the_best_gets_the_files_of_its_own_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import iterate.core.agent_loop as loop_module

    real, moves = loop_module.run_supervised, list[Any]()

    def run_supervised(**given: Any) -> Any:
        moves.append(given["on_best_moved"])
        return real(**given)

    monkeypatch.setattr(loop_module, "run_supervised", run_supervised)
    _, loop, _, _ = _won_on_haiku(tmp_path, monkeypatch)
    run_dir, result = _run_dir(tmp_path), loop["result"]
    assert _asks_with(run_dir) == "low"
    moves[0](best=result.history[0], baseline=result.baseline, run_id=result.run_id)
    assert _asks_with(run_dir) is None
    moves[0](best=result.history[-1], baseline=result.baseline, run_id=result.run_id)
    assert _asks_with(run_dir) == "low"


def test_a_try_that_a_typed_line_makes_the_best_is_delivered_at_its_own_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line is read as the run ends, behind a switch that won. What the bar refused was the
    switch's pair, so the prompt is not scored or handed over there."""
    import iterate.core.agent_loop as loop_module

    real = loop_module.run_supervised

    def run_supervised(**given: Any) -> Any:
        result = real(**given)
        return dataclasses.replace(result, best=result.history[0])

    monkeypatch.setattr(loop_module, "run_supervised", run_supervised)
    _, loop, text, models = _won_on_haiku(tmp_path, monkeypatch, "--loop-holdout", "6")
    kept, off = _yaml(tmp_path), "anthropic claude-haiku-5-5 (thinking off)"
    assert loop["result"].history[1].candidate.changes["pair"]["name"].endswith("(effort low)")
    assert [v["pair"] for v in kept["versions"] if v.get("best")] == [off]
    assert kept["switches"]["ended_at"] == off
    assert kept["call"].get("effort") is None
    assert f"the run ended at {off}" in text
    # The re-score over all 12 records misses the quarter that this pair gets wrong.
    assert kept["best_score_on_full_holdout"] < 1
    assert any("comment" in r["user"] for r in models.clients[_OFF].requests)


def test_a_typed_stop_behind_a_typed_bar_names_the_pair_of_the_try_that_is_the_best_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The switch to effort low won and lost a few clean ones. Inside the next session the
    person bars that and types stop."""
    import iterate.core.agent_loop as loop_module

    test_cli_run._keys(monkeypatch)
    monkeypatch.setattr(cli_module, "_eval_builder", lambda *_, **__: None)
    real, submits, chats = loop_module.run_supervised, _Submits.run, list[Any]()

    def run_supervised(**given: Any) -> Any:
        chats.append(given["controller"])
        return real(**given)

    def types(self: _Submits, **given: Any) -> Any:
        if self.system.endswith("two"):
            chats[0].submit_line("label = clean must not get worse")
            chats[0].checkpoint(SimpleNamespace(keepalive=lambda: None))
            chats[0].submit_line("stop")
        return submits(self, **given)

    monkeypatch.setattr(loop_module, "run_supervised", run_supervised)
    monkeypatch.setattr(_Submits, "run", types)
    toxic = frozenset(range(0, 2000, 3))
    a_quarter = frozenset(i for i in range(2000) if i % 3 and (i // 3) % 4 == 1)
    models = _Pairs(
        **{
            _OFF: _Reads(
                "claude-haiku-5-5", wrong=toxic, tuned=frozenset(i for i in toxic if (i // 3) % 5)
            ),
            _LOW: _Reads("claude-haiku-5-5", wrong=toxic, tuned=a_quarter),
        }
    )
    flags = [*_HAIKU_SONNET, "--metric", "accuracy", "--max-iterations", "4"]
    sessions = [f"{TUNED} one", f"{TUNED} two"]
    _, _, text = _looped(
        tmp_path, monkeypatch, flags, models=models, env=_CLAUDE, sessions=sessions, rows=600
    )
    assert "stopped before prompts.yaml was written" in text
    assert "Try 2 is thrown out, and try 1 is the best now." in text
    assert "the run ended at anthropic claude-haiku-5-5 (thinking off)" in text


def test_a_cross_provider_switch_hands_the_next_kernel_its_own_providers_key_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DeepSeek flash is chosen on a tie, being cheaper; Haiku 4.5 wins the switch. The
    session after it gets Anthropic's key and never DeepSeek's, and every host call to
    each model was made with its own provider's key."""
    models = _Pairs(
        **{
            _FLASH: _Reads("deepseek-flash", tuned=_QUARTER),
            _HAIKU_45: _Reads("claude-haiku-4-5-20251001", tuned=_NONE),
        }
    )
    result, loop, _ = _looped(
        tmp_path,
        monkeypatch,
        [*_ACROSS, "--max-iterations", "3"],
        models=models,
        env=_TWO_KEYS,
        sessions=[f"{TUNED} one", f"{TUNED} two"],
    )
    assert result.exit_code == 0, result.output
    assert _kinds(loop) == ["session", "switch", "session"]
    assert loop["switcher"].at.model == "claude-haiku-4-5-20251001"
    first, after = (coder._kernel._target_key for coder in loop["coders"])
    assert first == "sk-deep-own-key"
    assert after == "sk-ant-own-key"
    meta = json.loads(loop["coders"][1]._extra_inputs[codegen.META_JSON])
    assert (meta["target_backend"], meta["target_model"]) == (
        "anthropic",
        "claude-haiku-4-5-20251001",
    )
    assert models.keys[_FLASH] == {"sk-deep-own-key"}
    assert models.keys[_HAIKU_45] == {"sk-ant-own-key"}
    kept = _yaml(tmp_path)
    assert kept["model_under_test"] == "claude-haiku-4-5-20251001"
    # The winner is priced to serve at the model it won at, from the wall's row for it.
    host = kept["serving"]["chosen"]["host"]
    assert (host["cloud"], host["name"]) == ("anthropic", "claude-haiku-4-5-20251001")
    assert kept["tuning"]["counts"].endswith(", and the loop's at a pair it switched from or tried")
    # The spend lines name the model the run ended at, and the calls at the other one.
    text = " ".join(test_cli_run._plain(result.output).split())
    assert re.search(
        r"tuning spend: \$[0-9.]+ on anthropic claude-haiku-4-5-20251001, [1-9][0-9,]* calls", text
    )
    assert "and in the loop at a pair it switched from or tried" in text
    # The run's row moved to Haiku 4.5 at the switch, its mark the model's calls less the
    # pair's own, so a kernel's average is that pair's alone.
    switcher = loop["switcher"]
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        provider, model, mark_requests, mark_usd = conn.execute(
            "SELECT provider, model, mark_requests, mark_usd FROM tuning_runs"
        ).fetchone()
        requests, usd = conn.execute(
            "SELECT requests, usd FROM tuning_spend WHERE model = ?", (model,)
        ).fetchone()
    finally:
        conn.close()
    assert (provider, model) == ("anthropic", "claude-haiku-4-5-20251001")
    calls, spent = switcher.own(switcher.at)
    assert requests - mark_requests == calls
    assert (usd - mark_usd) / (requests - mark_requests) == pytest.approx(spent / calls)


def test_memory_files_each_experiment_under_its_pairs_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later run of DeepSeek flash reads none of what Haiku 4.5 ran, and the other way."""
    from iterate.core.memory import SqliteMemory

    models = _Pairs(
        **{
            _FLASH: _Reads("deepseek-flash", tuned=_QUARTER),
            _HAIKU_45: _Reads("claude-haiku-4-5-20251001", tuned=_NONE),
        }
    )
    result, _, _ = _looped(
        tmp_path,
        monkeypatch,
        [*_ACROSS, "--max-iterations", "3"],
        models=models,
        env=_TWO_KEYS,
        sessions=[f"{TUNED} one", f"{TUNED} two"],
    )
    assert result.exit_code == 0, result.output
    conn = sqlite3.connect(tmp_path / "m.db")
    try:
        filed = conn.execute("SELECT target_name FROM experiments ORDER BY created_at").fetchall()
    finally:
        conn.close()
    assert [name for (name,) in filed] == [
        "prompt deepseek/deepseek-flash",
        "prompt anthropic/claude-haiku-4-5-20251001",
        "prompt anthropic/claude-haiku-4-5-20251001",
    ]
    memory = SqliteMemory(tmp_path / "m.db")
    deepseek = memory.history("prompt deepseek/deepseek-flash")
    haiku = memory.history("prompt anthropic/claude-haiku-4-5-20251001")
    assert [e.candidate.description for e in deepseek] == ["session 1"]
    assert [e.candidate.description for e in haiku] == [
        "switch to anthropic claude-haiku-4-5-20251001 (its one setting)",
        "session 2",
    ]


def test_under_loop_holdout_the_winner_is_rescored_at_the_pair_it_won_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At effort low the tuned prompt answers every record right; at thinking off it would
    miss a quarter of them. The re-score over all 12 records is the winner's pair's."""
    _, _, text, models = _won_on_haiku(tmp_path, monkeypatch, "--loop-holdout", "6")
    kept = _yaml(tmp_path)
    assert kept["best_score_on_full_holdout"] == pytest.approx(1.0)
    assert kept["full_holdout_records"] == 12
    assert "re-scoring the winning prompt on all 12 holdout records" in text
    asked = {r["user"] for r in models.clients[_LOW].requests if "comment" in r["user"]}
    assert len(asked) >= 12


def test_a_pinned_model_switches_among_its_own_settings_on_a_fresh_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """320 training rows: the session ranks and checks on the first 200, so the second
    pass reads the next 100, which neither setting was picked on."""
    models = _Pairs(
        **{
            _OFF: _Reads("claude-haiku-5-5", tuned=_QUARTER),
            _LOW: _Reads("claude-haiku-5-5", tuned=_NONE),
        }
    )
    result, loop, _ = _looped(
        tmp_path,
        monkeypatch,
        [*_PINNED, "--max-iterations", "3"],
        models=models,
        env=_CLAUDE,
        sessions=[f"{TUNED} one", f"{TUNED} two"],
        rows=400,
    )
    assert result.exit_code == 0, result.output
    assert _kinds(loop) == ["session", "switch", "session"]
    switcher = loop["switcher"]
    assert {p.model for p in switcher.pool} == {"claude-haiku-5-5"}
    assert len(switcher.pool) == 4
    (row,) = switcher.rows
    assert row.won
    assert row.fresh is True
    assert row.rows == "training rows 200 to 300, which neither pair was picked on"
    assert {key.split("/")[0] for key in models.clients} == {"claude-haiku-5-5"}
    # One model, one key: every kernel keeps it.
    assert {coder._kernel._target_key for coder in loop["coders"]} == {"sk-ant"}


def test_a_tuned_prompt_over_the_serving_budget_is_asked_once_at_a_pair_it_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thinking off is chosen, its score the best on the starting prompt. The tuned prompt
    beats the baseline there but answers in 300 tokens, about $118 a month against a $50
    budget, so the wall stamps it. Effort low answered the starting prompt in 10 tokens
    to thinking off's 33, so the prompt is estimated at about $42 there, under the
    budget: it is asked once at effort low, and on the training rows it answers every
    record right, where the best so far, the starting prompt at thinking off, misses a
    quarter of them; the run goes on there."""
    models = _Pairs(
        **{
            _OFF: _Reads("claude-haiku-5-5", wrong=_QUARTER, tuned=_NONE, tuned_usage=(120, 300)),
            _LOW: _Reads("claude-haiku-5-5", tuned=_NONE, usage=(120, 10)),
        }
    )
    result, loop, text = _looped(
        tmp_path,
        monkeypatch,
        [*_PINNED, "--serving-budget", "50", "--max-iterations", "2"],
        models=models,
        env=_CLAUDE,
        sessions=[f"{TUNED} one"],
    )
    assert result.exit_code == 0, result.output
    assert _kinds(loop) == ["session", "switch"]
    session, switch = loop["result"].history
    assert session.candidate.changes["over_budget"] == pytest.approx(118.3, abs=0.1)
    row = switch.candidate.changes["switch"]
    assert (row["trigger"], row["outcome"]) == ("over_budget", "switched")
    assert row["to"]["name"] == "anthropic claude-haiku-5-5 (effort low)"
    assert row["chunk"][0] == pytest.approx(1.0)
    assert row["chunk"][1] < 0.9
    assert row["why"] == (
        "it beat the best on the holdout and on the 48 training rows the session ranked and checked"
    )
    assert row["prompt_from"] == 1
    assert "over_budget" not in switch.candidate.changes
    assert loop["result"].best is switch
    assert (
        "iteration 2, the prompt serves over the budget where it was tuned: anthropic "
        "claude-haiku-5-5 (thinking off) to anthropic claude-haiku-5-5 (effort low)"
    ) in text
    kept = _yaml(tmp_path)
    assert kept["call"]["effort"] == "low"
    assert kept["versions"][1]["over_budget"].startswith("costs about $118 a month")
    assert kept["versions"][2]["best"] is True
    assert "since it out-scored the best but serves over the serving budget there" in (
        switch.hypothesis
    )


# ─── the hooks ────────────────────────────────────────────────────────────────


def test_a_pairs_requests_left_today_count_down_from_its_probe_with_every_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Groq's daily figure, read at the probe: every call to the model since counts it
    down, so a switch that would pass it is passed over before any call."""
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        _ACROSS,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_TWO_KEYS,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    switcher = seen["switcher"]
    hooks = switcher._hooks
    haiku = switcher.pool[1]
    own = hooks.of(haiku)
    calls = cli_module._model_rows(hooks._ledger, haiku.scope, haiku.model)[0]
    assert calls > 1
    assert hooks.requests_left(haiku) is None
    monkeypatch.setitem(
        hooks._by_name,
        haiku.name,
        cli_module.dataclasses.replace(
            own, probe=cli_module.dataclasses.replace(own.probe, requests_left=500)
        ),
    )
    assert hooks.requests_left(haiku) == 500 - (calls - 1)


def test_the_time_rule_reads_each_pairs_own_seconds_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        _ACROSS,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_TWO_KEYS,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    switcher = seen["switcher"]
    hooks = switcher._hooks
    haiku = switcher.pool[1]
    paced = hooks.pace(haiku)
    assert paced is not None
    each, calls = paced
    # Timed by its own screen pass, and one experiment's calls from its own estimate.
    assert each == pytest.approx(hooks.of(haiku).model.seconds)
    assert calls > 100
    monkeypatch.setattr(hooks.of(haiku).model, "seconds", 10.0)
    assert switcher._time(haiku) is not None
    assert "past the 30 minutes of a session" in str(switcher._time(haiku))


def test_after_no_search_a_model_joins_the_pool_once_at_its_best_entrant_money_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Haiku 5.5 screened twice, thinking off and at effort low: it joins once, at the first
    of its entrants in the screen's order the money fallback did not pass over."""
    haiku, gemma = SimpleNamespace(name="haiku"), SimpleNamespace(name="gemma")
    free = SimpleNamespace(
        seats=[haiku, gemma],
        entrants={"haiku (effort low)": haiku, "haiku": haiku, "gemma": gemma, "gone": None},
    )
    outcome = SimpleNamespace(
        ranked=[SimpleNamespace(name=n) for n in ("haiku (effort low)", "gemma", "haiku")],
        standings=[],
    )
    monkeypatch.setattr(
        cli_module,
        "_pool_seat",
        lambda seat, ledger, totals, standings, entrant=None: SimpleNamespace(name=entrant),
    )
    pool = cli_module._screen_pool(free, outcome, None, None, passed=set())  # type: ignore[arg-type]
    assert [p.name for p in pool] == ["haiku (effort low)", "gemma"]
    pool = cli_module._screen_pool(
        free,  # type: ignore[arg-type]
        outcome,
        None,  # type: ignore[arg-type]
        None,
        passed={"haiku (effort low)"},
    )
    assert [p.name for p in pool] == ["gemma", "haiku"]


def test_the_pool_leaves_out_a_pair_over_the_serving_budget_and_one_the_money_passed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    def pair(name: str, *, over: str | None = None, scope: str = "a") -> Any:
        setting = SimpleNamespace(over=over) if over is not None else None
        return cli_module._Pair(
            name=name,
            model=SimpleNamespace(scope=scope),  # type: ignore[arg-type]
            settings=None,  # type: ignore[arg-type]
            probe=None,  # type: ignore[arg-type]
            call_usd=None,
            cached_first=0,
            setting=setting,
        )

    ledger = SimpleNamespace(scope_stopped=lambda scope: scope == "stopped")
    kept = cli_module._pool_of(
        [
            pair("passed"),
            pair("chosen"),
            pair("over", over="serves for about $120 a month"),
            pair("chosen"),
            pair("stopped", scope="stopped"),
            pair("last"),
        ],
        ledger,  # type: ignore[arg-type]
        passed=["passed"],
    )
    assert [p.name for p in kept] == ["chosen", "last"]


# ─── the money, the keys and the record, as the review found them ─────────────


class _ByModel(_Pairs):
    """One behaviour per model, whatever the setting."""

    def __init__(self, **by_model: dict[str, Any]) -> None:
        super().__init__()
        self.by_model = by_model

    def __call__(self, backend: str, *, model: str, api_key: str | None, **kw: Any) -> Any:
        settings = kw.get("settings")
        key = f"{model}/{label(settings) if settings is not None else 'none'}"
        with self._lock:
            self.keys.setdefault(key, set()).add(api_key)
            if key not in self.clients:
                self.clients[key] = _Reads(model, **self.by_model.get(model, {}))
            return self.clients[key]


_OLLAMA = [
    *["--providers", "anthropic,ollama", "--tuning-budget", "5"],
    *["--target-model", "claude-haiku-4-5,gemma4:12b"],
]


def test_a_switch_from_a_paid_model_to_a_free_one_says_what_it_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 4.5 is chosen on a tie, cheaper to serve; gemma4:12b wins the switch. The
    training rows asked again at Haiku 4.5 were paid for, so the line says the dollars."""
    from iterate.core.tuning import small_money

    models = _ByModel(
        **{"claude-haiku-4-5-20251001": {"tuned": _QUARTER}, "gemma4:12b": {"tuned": _NONE}}
    )
    result, loop, text = _looped(
        tmp_path,
        monkeypatch,
        [*_OLLAMA, "--max-iterations", "3"],
        models=models,
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        sessions=[f"{TUNED} one", f"{TUNED} two"],
    )
    assert result.exit_code == 0, result.output
    (row,) = loop["switcher"].rows
    assert row.won
    assert row.to.free
    assert row.usd > 0
    assert f"; switched; {row.calls:,} calls, {small_money(row.usd)};" in text
    assert f"; switched; {row.calls:,} calls, free" not in text
    assert _yaml(tmp_path)["switches"]["tried"][0]["usd"] == pytest.approx(row.usd, abs=1e-6)


def test_a_free_chosen_model_with_a_paid_pool_names_what_a_switch_spends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gemma4:12b is chosen, with no API fees and no estimate; a switch to Haiku 4.5
    spends --tuning-budget, so the line still says so."""
    three = frozenset(i for i in range(2000) if i % 4 in (0, 1, 2))
    models = _ByModel(**{"claude-haiku-4-5-20251001": {"wrong": three}})
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        _OLLAMA,
        models=models,  # type: ignore[arg-type]
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        rows=60,
    )
    assert result.exit_code == 0, result.output
    assert "chosen: ollama gemma4:12b" in text
    assert (
        "a switch, in place of an experiment: the best prompt asked at another of the 2 "
        "(model, setting) pairs the run may go on at, up to 108 calls: the holdout and a "
        "training chunk at that pair's own price, and the chunk again at the pair the run is "
        "at, under the same --tuning-budget"
    ) in text


def test_the_notice_names_the_training_records_a_switch_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """320 training rows: the screen sends the first 100 to each model and the next 100 to
    the top 2, and a switch reads the 100 after them at both pairs. On 48 rows the screen
    sends every one, and a switch reads only those."""
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        _ACROSS,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_TWO_KEYS,
        rows=400,
    )
    assert result.exit_code == 0, result.output
    assert (
        "The holdout goes to the model chosen, and to another model the screen kept only when "
        "the loop tries the best prompt there; each such try also sends 100 more training "
        "records to that model and to the one the run is at. Pin one with --target-model"
    ) in text
    assert cli_module._notice_line([], each=100, more=100, switch_rows=0).endswith(
        "best prompt there; each such try also sends that model the 100 more the top 2 get, "
        "where it was not one of them. Pin one with --target-model, or narrow with --providers"
    )
    assert "each such try" not in cli_module._notice_line([], each=48, more=0, switch_rows=0)


def test_a_settings_pairs_requests_left_count_down_from_the_calls_at_its_own_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each setting is probed at its first pass, after the earlier settings' passes: the
    figure its key had left then is counted down by the calls since, not by every call."""
    at_probe: dict[str, int] = {}
    real = cli_module._SearchHooks.probe

    def probe(self: Any, setting: Any) -> Any:
        found = real(self, setting)
        model = self._model(setting)
        at_probe[setting.name] = cli_module._model_rows(
            self.ledger, model.scope, model.asking.model
        )[0]
        return found

    monkeypatch.setattr(cli_module._SearchHooks, "probe", probe)
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        _PINNED,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_CLAUDE,
        rows=400,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    switcher = seen["switcher"]
    hooks = switcher._hooks
    checked = []
    for pair in switcher.pool:
        own = hooks.of(pair)
        if own.setting is None or own.setting.name not in at_probe:
            continue
        now = cli_module._model_rows(hooks._ledger, pair.scope, pair.model)[0]
        monkeypatch.setitem(
            hooks._by_name,
            pair.name,
            cli_module.dataclasses.replace(
                own, probe=cli_module.dataclasses.replace(own.probe, requests_left=1000)
            ),
        )
        assert hooks.requests_left(pair) == 1000 - (now - at_probe[own.setting.name])
        checked.append(at_probe[own.setting.name])
    assert len(checked) == 3
    assert min(checked) > 1


@pytest.mark.parametrize(
    ("extra", "env", "rows"), [(_PINNED, _CLAUDE, 400), (_ACROSS, _TWO_KEYS, 60)]
)
def test_a_lost_switch_leaves_the_calls_the_runs_average_counts_as_they_were(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    env: dict[str, str],
    rows: int,
) -> None:
    """A pinned run's average counts the chosen setting's calls after its mark; a pick
    with no search, every call of the model chosen. A switch that loses marks the ledger
    at the pair again, and that count must not move."""
    counts: list[tuple[int, float]] = []

    def at_the_loop(kw: dict[str, Any], _: Any) -> None:
        switcher = kw["switcher"]
        hooks, at = switcher._hooks, switcher.at
        counts.append(hooks._ledger.counted(at.scope, at.model))
        hooks.moved(at, own=switcher.own(at), call_usd=switcher.call_usd(at))
        counts.append(hooks._ledger.counted(at.scope, at.model))

    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        extra,
        models=_Pairs(),  # type: ignore[arg-type]
        env=env,
        rows=rows,
        on_loop=at_the_loop,
    )
    assert result.exit_code == 0, result.output
    before, after = counts
    assert after == (before[0], pytest.approx(before[1]))


def test_a_switch_stopped_by_hand_counts_in_the_switches_block_and_the_tuning_line() -> None:
    from tests.unit.test_switch_loop import A, C, FakeHooks, _loop, _sessions, _switcher

    class Stops(FakeHooks):
        def holdout(self, pair: Any, prompt: Any, **kw: Any) -> Any:
            self._pay(pair, 12, kw.get("call_usd"))
            raise KeyboardInterrupt

    switcher = _switcher(Stops(), pool=(A, C))
    result, _, _ = _loop(switcher, _sessions(0.60), iterations=3)
    assert result.stopped_because == "interrupted"
    block = cli_module._switches_block(switcher)
    assert block["spent"]["calls"] == 12
    assert block["tried"][0]["why"] == "stopped by hand"
    assert cli_module._switched_away(switcher)


def test_the_switch_rule_names_the_over_budget_trigger() -> None:
    from tests.unit.test_switch_loop import FakeHooks, _switcher

    rule = cli_module._switch_rule(_switcher(FakeHooks()))
    assert (
        "Once, a tuned prompt the wall stamped over --serving-budget that out-scored the best "
        "is asked in place of the best prompt, at the first pair estimated to serve it under "
        "the budget, under the same bar."
    ) in rule


# ─── the wiring the mutation pass found untested ──────────────────────────────


def test_the_time_rule_reads_a_searched_pairs_own_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        _HAIKU_SONNET,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_CLAUDE,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    switcher = seen["switcher"]
    hooks = switcher._hooks
    pair = next(p for p in switcher.pool if hooks.of(p).setting is not None)
    own = hooks.of(pair)
    monkeypatch.setattr(own.setting, "seconds", 10.0)
    monkeypatch.setattr(own.model, "seconds", 0.001)
    paced = hooks.pace(pair)
    assert paced is not None
    assert paced[0] == pytest.approx(10.0)


def test_a_pairs_tally_before_the_loop_counts_its_probe() -> None:
    from types import SimpleNamespace

    setting = SimpleNamespace(calls=10, probe_calls=1, usd=0.01, probe_usd=0.001)
    pair = SimpleNamespace(setting=setting)
    assert cli_module._own_tally(pair) == (11, pytest.approx(0.011))  # type: ignore[arg-type]


def test_the_switches_block_adds_up_every_row_won_or_lost() -> None:
    from tests.unit.test_switch_loop import A, B, C, FakeHooks, _loop, _sessions, _switcher

    hooks = FakeHooks({B.name: 0.65, C.name: 0.66}, {B.name: 4, C.name: 4, A.name: 5})
    switcher = _switcher(hooks)
    _loop(switcher, _sessions(0.60, 0.58, 0.59), iterations=5)
    assert [row.won for row in switcher.rows] == [False, False]
    block = cli_module._switches_block(switcher)
    assert block["spent"]["calls"] == sum(row.calls for row in switcher.rows) > 0
    assert block["spent"]["usd"] == pytest.approx(sum(row.usd for row in switcher.rows))
    assert block["spent"]["usd"] > 0


def test_a_switch_notebooks_opening_cell_names_its_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _won_on_haiku(tmp_path, monkeypatch)
    (path,) = (_run_dir(tmp_path) / "notebooks").glob("iter_02*.ipynb")
    cells = json.loads(path.read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert (
        "model: anthropic claude-haiku-5-5; settings: thinks first at effort low, up to 512 "
        "tokens (the loop asked the best prompt here at iteration 2)"
    ) in code


def test_after_a_switch_the_run_row_holds_the_new_pairs_cap_and_input_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, loop, _, _ = _won_on_haiku(tmp_path, monkeypatch)
    switcher = loop["switcher"]
    hooks = switcher._hooks
    size = hooks._pass(switcher.at)
    assert size is not None
    conn = sqlite3.connect(tmp_path / ".iterate" / "prompt-answers.db")
    try:
        max_tokens, in_factor = conn.execute(
            "SELECT max_tokens, in_factor FROM tuning_runs"
        ).fetchone()
    finally:
        conn.close()
    assert max_tokens == switcher.at.settings.max_tokens == 512
    assert in_factor == pytest.approx(size.in_factor)
    assert size.in_factor != pytest.approx(hooks.of(switcher.at).probe.in_factor)


def test_what_is_left_for_a_switch_is_read_against_a_raised_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        _ACROSS,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_TWO_KEYS,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    hooks = seen["switcher"]._hooks
    monkeypatch.setattr(hooks._ledger, "cap", lambda: 7.0)
    assert hooks.left() == pytest.approx(7.0 - hooks._ledger.spent())


def test_a_session_at_a_pair_is_priced_at_the_pairs_own_call_when_dearer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        _ACROSS,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_TWO_KEYS,
        rows=60,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    switcher = seen["switcher"]
    hooks = switcher._hooks
    haiku = switcher.pool[1]
    cheap, dear = hooks.session_usd(haiku, 0.0), hooks.session_usd(haiku, 1.0)
    assert cheap is not None
    assert dear is not None
    assert dear == pytest.approx(hooks._estimate(haiku, 1.0).experiment_calls[1] * 1.0)
    assert dear > cheap


def test_under_loop_holdout_a_cross_model_winner_is_rescored_at_its_own_models_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans: list[Any] = []
    real = cli_module._rescore_skipped

    def spy(ledger: Any, plan: Any, submitted: Any, full_target: Any) -> Any:
        plans.append(plan)
        return real(ledger, plan, submitted, full_target)

    monkeypatch.setattr(cli_module, "_rescore_skipped", spy)
    models = _Pairs(
        **{
            _FLASH: _Reads("deepseek-flash", tuned=_QUARTER),
            _HAIKU_45: _Reads("claude-haiku-4-5-20251001", tuned=_NONE),
        }
    )
    result, loop, _ = _looped(
        tmp_path,
        monkeypatch,
        [*_ACROSS, "--max-iterations", "3", "--loop-holdout", "6"],
        models=models,
        env=_TWO_KEYS,
        sessions=[f"{TUNED} one", f"{TUNED} two"],
    )
    assert result.exit_code == 0, result.output
    assert loop["switcher"].at.model == "claude-haiku-4-5-20251001"
    (plan,) = plans
    assert (plan.provider, plan.model) == ("anthropic", "claude-haiku-4-5-20251001")
    assert (plan.row.cloud, plan.row.name) == ("anthropic", "claude-haiku-4-5-20251001")


@pytest.mark.parametrize(
    ("extra", "rows"),
    [
        (_HAIKU_SONNET, 60),
        (_PINNED, 400),
    ],
)
def test_a_pool_that_lacks_the_chosen_pair_hands_the_loop_no_switcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], rows: int
) -> None:
    real = cli_module._pool_of
    monkeypatch.setattr(cli_module, "_pool_of", lambda *a, **kw: real(*a, **kw)[1:])
    seen: dict[str, Any] = {}
    result, _, _ = _run(
        tmp_path,
        monkeypatch,
        extra,
        models=_Pairs(),  # type: ignore[arg-type]
        env=_CLAUDE,
        rows=rows,
        on_loop=lambda kw, r: seen.update(kw),
    )
    assert result.exit_code == 0, result.output
    assert seen["switcher"] is None


def test_the_summary_marks_a_switch_row_stayed_or_switched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost switch can show a higher holdout score than the best (it won the holdout,
    then lost the training rows); its row says it stayed. One that cost too much says so
    beside it."""
    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

    def scored(iteration: int, name: str, f1: float, changes: dict[str, Any]) -> Experiment:
        return Experiment(
            candidate=Candidate(description=name, changes=changes, rationale="r"),
            target="t",
            hypothesis="h",
            status="completed",
            iteration=iteration,
            result=ExperimentResult(
                experiment_id=f"e{iteration}",
                metrics=Metrics(
                    values={"f1": f1}, primary="f1", direction="maximize", n_samples=240
                ),
            ),
        )

    monkeypatch.setenv("COLUMNS", "200")
    best = scored(1, "Baseline Evaluation", 0.7619, {"prompt": "p"})
    lost = scored(2, "switch to claude-haiku-4-5", 0.7660, {"switch": {"outcome": "stayed"}})
    won = scored(3, "switch to gpt-4.1-mini", 0.7600, {"switch": {"outcome": "switched"}})
    dear = {"over_budget": 1412.4, "switch": {"outcome": "stayed"}}
    both = scored(4, "switch to gpt-4.1", 0.7700, dear)
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"f1": 0.7364}, primary="f1", direction="maximize", n_samples=240),
    )
    result = RunResult(
        baseline=baseline,
        history=[best, lost, won, both],
        best=best,
        stopped_because="max_iterations",
    )
    with cli_module.console.capture() as captured:
        cli_module._render_summary(result, "f1")
    rows = {
        words[0]: line
        for line in captured.get().splitlines()
        if (words := line.split()) and words[0].isdigit()
    }
    marks = {
        iteration: [mark for mark in ("← best", "stayed", "switched") if mark in row]
        for iteration, row in rows.items()
    }
    assert marks == {"1": ["← best"], "2": ["stayed"], "3": ["switched"], "4": ["stayed"]}
    assert "over the serving budget: $1,412 a month, stayed" in rows["4"]
