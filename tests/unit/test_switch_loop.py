"""The switch in the loop, on fakes: when the loop asks the best prompt at another (model,
setting) pair in place of a session, the checks before any call, the two passes and the
bar, what a switch counts for, and where the run goes on."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from iterate.adapters.data.tabular import dataset_from_frames
from iterate.core import codegen, evals
from iterate.core.agent_loop import run_supervised
from iterate.core.call_settings import CallSettings
from iterate.core.coder import Cell, CodingResult
from iterate.core.interactive import RunController
from iterate.core.memory import InMemoryMemory
from iterate.core.prompt_runtime import NO_REPLY
from iterate.core.prompting import Prompt
from iterate.core.serving import Priced, Wall
from iterate.core.supervisor import SupervisorDecision, best_of_run
from iterate.core.switch import Chunks, Pair, Switcher, make_switcher
from iterate.core.terminator import Composite, MaxIterations, Patience
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.serving import ServingFacts
from tests.unit import evals_fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from iterate.core.orchestrator import RunResult

pytestmark = pytest.mark.unit

HIGH = CallSettings(max_tokens=2048, temperature=None, effort="high", thinking="adaptive")
MEDIUM = CallSettings(max_tokens=1024, temperature=None, effort="medium", thinking="adaptive")
ONE = CallSettings(max_tokens=64)
CLAUDE, OPENAI = "anthropic|api.anthropic.com", "openai|api.openai.com/v1"
A = Pair(
    "claude-haiku-5-5 (effort high)",
    "anthropic",
    "claude-haiku-5-5",
    CLAUDE,
    HIGH,
    call_usd=0.0002,
    memory_name="prompt anthropic/claude-haiku-5-5",
)
B = Pair(
    "claude-haiku-5-5 (effort medium)",
    "anthropic",
    "claude-haiku-5-5",
    CLAUDE,
    MEDIUM,
    call_usd=0.0001,
    memory_name="prompt anthropic/claude-haiku-5-5",
)
C = Pair(
    "gpt-4.1-mini (its one setting)",
    "openai",
    "gpt-4.1-mini",
    OPENAI,
    ONE,
    call_usd=0.00005,
    memory_name="prompt openai/gpt-4.1-mini",
)
START = Prompt(system="Say yes or no.", user_template="{input}")
HOLDOUT = 30
ROWS = 50


def _chunks(rows: int = ROWS) -> Chunks:
    def accuracy(truth: Sequence[Any], answers: Sequence[Any]) -> float:
        return sum(t == a for t, a in zip(truth, answers, strict=True)) / len(truth)

    return Chunks(
        rows=[{"input": f"row {i}"} for i in range(rows)],
        truth=["yes"] * rows,
        base=10,
        check=20,
        score=accuracy,
    )


def _prompt_json(prompt: Prompt, tokens: tuple[float, float] = (100.0, 10.0)) -> str:
    return json.dumps(
        {
            **prompt.as_dict(),
            "records_measured": HOLDOUT,
            "tokens_in_per_record": tokens[0],
            "tokens_out_per_record": tokens[1],
        }
    )


def _result(
    score: float, prompt: Prompt | None = None, tokens: tuple[float, float] = (100.0, 10.0)
) -> ExperimentResult:
    artifacts = {codegen.PROMPT_JSON: _prompt_json(prompt, tokens)} if prompt is not None else {}
    return ExperimentResult(
        experiment_id="x",
        metrics=Metrics(
            values={"f1": score}, primary="f1", direction="maximize", n_samples=HOLDOUT
        ),
        artifacts=artifacts,
    )


class FakeHooks:
    """The run's side of a switch, scripted per pair: its holdout score, how many rows of
    a training chunk it answers right, and what it spends a call."""

    def __init__(
        self,
        holdout: Mapping[str, float] | None = None,
        right: Mapping[str, int | list[int]] | None = None,
        *,
        tokens: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        self.holdout_scores = dict(holdout or {})
        self.right = dict(right or {})
        self.tokens = dict(tokens or {})
        self.asked: list[tuple[str, str, int]] = []
        self.spent: dict[tuple[str, str], tuple[int, float]] = {}
        self.cached: dict[str, int] = {}
        self.budget_left: float | None = None
        self.sessions: dict[str, float | None] = {}
        self.paces: dict[str, tuple[float, int]] = {}
        self.serving: float | None = None
        self.passes: dict[str, tuple[float, float]] = {}
        self.rates: dict[str, float] = {}
        self.requests: dict[str, int] = {}
        self.experiment_calls: dict[str, int] = {}
        self.moves: list[tuple[str, tuple[int, float], float | None]] = []
        self.lines: list[str] = []
        self.interrupt_on: str | None = None

    def _pay(self, pair: Pair, calls: int, call_usd: float | None) -> None:
        had = self.spent.get((pair.scope, pair.model), (0, 0.0))
        self.spent[pair.scope, pair.model] = (had[0] + calls, had[1] + calls * (call_usd or 0.0))

    def holdout(
        self, pair: Pair, prompt: Prompt, *, call_usd: float | None, experiment_id: str
    ) -> ExperimentResult:
        if self.interrupt_on == pair.name:
            raise KeyboardInterrupt
        self.asked.append(("holdout", pair.name, HOLDOUT))
        self._pay(pair, HOLDOUT, call_usd)
        return _result(
            self.holdout_scores[pair.name], prompt, self.tokens.get(pair.name, (100.0, 10.0))
        )

    def chunk(
        self,
        pair: Pair,
        prompt: Prompt,
        rows: Sequence[Mapping[str, Any]],
        *,
        call_usd: float | None,
    ) -> list[str]:
        self.asked.append(("chunk", pair.name, len(rows)))
        self._pay(pair, len(rows), call_usd)
        right = self.right[pair.name]
        if isinstance(right, list):
            right = right.pop(0)
        return ["yes"] * right + ["no"] * (len(rows) - right)

    def uncached(self, pair: Pair, prompt: Prompt, rows: Sequence[Mapping[str, Any]] | None) -> int:
        size = HOLDOUT if rows is None else len(rows)
        return max(0, size - self.cached.get(pair.name, 0))

    def spend(self, pair: Pair) -> tuple[int, float]:
        return self.spent.get((pair.scope, pair.model), (0, 0.0))

    def left(self) -> float | None:
        return self.budget_left

    def session_usd(self, pair: Pair, call_usd: float | None) -> float | None:
        return self.sessions.get(pair.name, 0.0)

    def pace(self, pair: Pair) -> tuple[float, int] | None:
        return self.paces.get(pair.name)

    def serving_budget(self) -> float | None:
        return self.serving

    def pass_tokens(self, pair: Pair) -> tuple[float, float] | None:
        return self.passes.get(pair.name)

    def serving_usd(self, pair: Pair, tokens_in: float, tokens_out: float) -> float | None:
        rate = self.rates.get(pair.name)
        return None if rate is None else rate * (tokens_in + tokens_out)

    def requests_left(self, pair: Pair) -> int | None:
        return self.requests.get(pair.name)

    def session_calls(self, pair: Pair) -> int | None:
        return self.experiment_calls.get(pair.name, 0)

    def moved(self, pair: Pair, *, own: tuple[int, float], call_usd: float | None) -> None:
        self.moves.append((pair.name, own, call_usd))

    def say(self, line: str) -> None:
        self.lines.append(line)


def _switcher(
    hooks: FakeHooks,
    pool: Sequence[Pair] = (A, B, C),
    *,
    at: Pair = A,
    patience: int = 3,
    rows: int = ROWS,
) -> Switcher:
    switcher = make_switcher(
        pool, at=at, hooks=hooks, chunks=_chunks(rows), starting_prompt=START, patience=patience
    )
    assert switcher is not None
    return switcher


class _Target:
    name = "prompt anthropic/claude-haiku-5-5"

    def baseline(self) -> ExperimentResult:
        return _result(0.50)

    def run(self, candidate: object) -> ExperimentResult:  # pragma: no cover - unused
        raise NotImplementedError


class _Supervisor:
    def __init__(self) -> None:
        self.decided = 0
        self.histories: list[list[str]] = []

    def decide(self, *, history: list[Experiment], **kwargs: Any) -> SupervisorDecision:
        self.decided += 1
        self.histories.append([e.candidate.description for e in history])
        return SupervisorDecision(False, f"session {self.decided}", "try a prompt")


class _Coder:
    def __init__(
        self, score: float, prompt: Prompt, tokens: tuple[float, float] = (100.0, 10.0)
    ) -> None:
        self.score, self.prompt, self.tokens = score, prompt, tokens
        self.started: list[tuple[str | None, float | None]] = []

    def run(
        self, *, starting_code: str | None = None, starting_score: float | None = None, **_: Any
    ) -> CodingResult:
        self.started.append((starting_code, starting_score))
        cells = [
            Cell("# preamble", "", "", None, "preamble"),
            Cell(f"submit({self.prompt.system!r})", "", "", None, "agent"),
        ]
        return CodingResult(result=_result(self.score, self.prompt, self.tokens), cells=cells)


def _sessions(*scores: float) -> list[_Coder]:
    return [_Coder(score, Prompt(f"tuned {i}", "{input}")) for i, score in enumerate(scores, 1)]


def _loop(
    switcher: Switcher | None,
    coders: list[_Coder],
    *,
    iterations: int,
    patience: int = 10,
    memory: InMemoryMemory | None = None,
    wall: Wall | None = None,
    **more: Any,
) -> tuple[RunResult, _Supervisor, list[_Coder]]:
    built: list[_Coder] = []
    queue = list(coders)

    def make_coder() -> _Coder:
        built.append(queue.pop(0))
        return built[-1]

    supervisor = _Supervisor()
    result = run_supervised(
        target=_Target(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=supervisor,  # type: ignore[arg-type]
        make_coder=make_coder,  # type: ignore[arg-type]
        terminator=Composite(MaxIterations(iterations), Patience(patience)),
        memory=memory if memory is not None else InMemoryMemory(),
        data_summary="d",
        wall=wall,
        switcher=switcher,
        **more,
    )
    return result, supervisor, built


def _kinds(result: RunResult) -> list[str]:
    return ["switch" if "switch" in e.candidate.changes else "session" for e in result.history]


# ─── the trigger ──────────────────────────────────────────────────────────


def test_after_a_new_best_the_next_iteration_asks_the_runner_up_with_no_supervisor_or_coder() -> (
    None
):
    hooks = FakeHooks({B.name: 0.55}, {B.name: 3, A.name: 5})
    result, supervisor, built = _loop(_switcher(hooks), _sessions(0.60, 0.58), iterations=3)
    assert _kinds(result) == ["session", "switch", "session"]
    assert supervisor.decided == 2
    assert len(built) == 2
    switch = result.history[1]
    assert switch.candidate.changes["pair"]["name"] == B.name
    assert switch.candidate.changes["prompt"] == Prompt("tuned 1", "{input}").as_dict()
    assert hooks.asked == [("holdout", B.name, HOLDOUT)]


def test_the_baseline_is_not_a_new_best() -> None:
    hooks = FakeHooks()
    result, supervisor, _ = _loop(_switcher(hooks), _sessions(0.40), iterations=1)
    assert _kinds(result) == ["session"]
    assert supervisor.decided == 1
    assert hooks.asked == []


def test_after_two_experiments_with_no_gain_the_next_pair_down_is_asked() -> None:
    hooks = FakeHooks({B.name: 0.40})
    result, _, _ = _loop(_switcher(hooks), _sessions(0.45, 0.48), iterations=3)
    assert _kinds(result) == ["session", "session", "switch"]
    switch = result.history[2].candidate.changes["switch"]
    assert switch["trigger"] == "no_gain"
    assert switch["to"]["name"] == B.name
    assert switch["prompt_from"] == 0


def test_a_pair_already_asked_with_the_best_prompt_is_never_asked_again() -> None:
    hooks = FakeHooks({B.name: 0.40, C.name: 0.41})
    result, _, _ = _loop(_switcher(hooks), _sessions(0.45, 0.48, 0.47, 0.46), iterations=6)
    assert _kinds(result) == ["session", "session", "switch", "session", "session", "switch"]
    assert [result.history[i].candidate.changes["pair"]["name"] for i in (2, 5)] == [B.name, C.name]


@pytest.mark.parametrize(("patience", "kinds"), [(2, ["session", "switch"]), (1, ["session"])])
def test_the_no_gain_trigger_fires_after_one_under_patience_2_and_never_under_patience_1(
    patience: int, kinds: list[str]
) -> None:
    hooks = FakeHooks({B.name: 0.40})
    result, _, _ = _loop(
        _switcher(hooks, patience=patience), _sessions(0.45), iterations=5, patience=patience
    )
    assert _kinds(result) == kinds
    assert result.stopped_because == "patience"


def test_the_revert_after_a_switch_and_a_new_best_asks_the_pair_the_run_came_from() -> None:
    hooks = FakeHooks({B.name: 0.65, A.name: 0.70}, {B.name: 6, A.name: 4})
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60, 0.68), iterations=4)
    assert _kinds(result) == ["session", "switch", "session", "switch"]
    assert result.history[1].candidate.changes["switch"]["outcome"] == "switched"
    assert result.history[2].candidate.changes["pair"]["name"] == B.name
    assert result.history[3].candidate.changes["pair"]["name"] == A.name


# ─── the bar ──────────────────────────────────────────────────────────────


def test_a_switch_that_wins_the_holdout_and_loses_the_fresh_chunk_is_not_the_best() -> None:
    hooks = FakeHooks({B.name: 0.65}, {B.name: 4, A.name: 5})
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    switch = result.history[1]
    assert switch.candidate.changes["switch"]["chunk"] == [0.4, 0.5]
    assert result.best is result.history[0]


def test_a_switch_that_wins_both_passes_is_the_best_and_the_run_goes_on_at_its_pair() -> None:
    hooks = FakeHooks({B.name: 0.65}, {B.name: 6, A.name: 5})
    switcher = _switcher(hooks)
    result, _, built = _loop(switcher, _sessions(0.60, 0.62), iterations=3)
    switch = result.history[1]
    assert result.best is switch
    assert switcher.at == B
    assert switch.candidate.changes["switch"]["rows"].startswith("training rows 20 to 30")
    assert hooks.asked == [
        ("holdout", B.name, HOLDOUT),
        ("chunk", B.name, 10),
        ("chunk", A.name, 10),
    ]
    # The next session starts from the best's code, at the switch's score, at the new pair.
    assert built[1].started == [("submit('tuned 1')", 0.65)]
    assert result.history[2].candidate.changes["pair"]["name"] == B.name
    assert switcher.opening() == (
        "model: anthropic claude-haiku-5-5; settings: thinks first at effort medium, up to "
        "1,024 tokens (the loop switched to it at iteration 2: 0.650 on the holdout against "
        "0.600 at effort high)"
    )


def test_a_switch_asks_the_starting_prompt_nothing_again() -> None:
    """What it gets wrong stays what it got wrong on the model the run began with."""
    hooks = FakeHooks({B.name: 0.65}, {B.name: 6, A.name: 5})
    asked: list[str] = []
    result, *_ = _loop(
        _switcher(hooks),
        _sessions(0.60, 0.62),
        iterations=3,
        before_the_first_try=lambda: asked.append(f"after {len(hooks.asked)} calls"),
    )
    assert _kinds(result) == ["session", "switch", "session"]
    assert result.best is result.history[1]
    assert asked == ["after 0 calls"]


def test_a_switch_that_loses_the_holdout_makes_no_second_pass() -> None:
    hooks = FakeHooks({B.name: 0.55}, {B.name: 9, A.name: 1})
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert hooks.asked == [("holdout", B.name, HOLDOUT)]
    assert result.history[1].candidate.changes["switch"]["chunk"] is None
    assert result.best is result.history[0]
    # The ledger is marked again where the run goes on: a dearer setting's replies of the
    # same model weigh nothing in its average.
    assert hooks.moves == [(A.name, (0, 0.0), A.call_usd)]


@pytest.mark.parametrize(
    ("rates", "switched"),
    [
        ({A.name: 2.0, B.name: 1.0}, True),
        ({A.name: 1.0, B.name: 1.0}, False),
        ({A.name: 1.0, B.name: 2.0}, False),
    ],
)
def test_an_equal_score_on_both_passes_goes_to_the_cheaper_and_at_an_equal_price_stays(
    rates: dict[str, float], switched: bool
) -> None:
    hooks = FakeHooks({B.name: 0.60}, {B.name: 5, A.name: 5})
    hooks.rates = rates
    switcher = _switcher(hooks)
    result, _, _ = _loop(switcher, _sessions(0.60), iterations=2)
    assert (result.best is result.history[1]) is switched
    assert (switcher.at == B) is switched


def test_a_switch_the_wall_stamps_over_the_serving_budget_never_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = FakeHooks({B.name: 0.90}, {B.name: 10, A.name: 0})
    wall = _wall(10.0, _facts)
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60), iterations=2, wall=wall)
    switch = result.history[1]
    assert "over_budget" in switch.candidate.changes
    assert switch.candidate.changes["switch"]["outcome"] == "stayed"
    assert [kind for kind, *_ in hooks.asked] == ["holdout"]
    assert result.best is result.history[0]


def _facts(experiment: Experiment) -> ServingFacts:
    pair = experiment.candidate.changes.get("pair") or {}
    tokens = 100.0 if pair.get("name") == B.name else 1.0
    return ServingFacts(
        family="prompt", provider="anthropic", model="m", tokens_in=tokens, tokens_out=0.0
    )


def _wall(budget: float, facts: Callable[[Experiment], ServingFacts]) -> Wall:
    """A wall whose prices are never read: `_price_by_tokens` prices a token at $1."""
    return Wall(requests_per_hour=1000, prices=None, budget=budget, facts_of=facts)  # type: ignore[arg-type]


def _price_by_tokens(self: Wall, facts: ServingFacts, *, budget: float | None = None) -> Priced:
    usd = (facts.tokens_in or 0.0) + (facts.tokens_out or 0.0)
    limit = self.budget if budget is None else budget
    return Priced(usd, limit is None or usd <= limit, host="api")


# ─── the fresh chunk ──────────────────────────────────────────────────────


def test_each_winning_switch_moves_the_next_one_to_the_next_chunk() -> None:
    hooks = FakeHooks({B.name: 0.65, A.name: 0.70}, {B.name: [6, 6], A.name: [5, 7]})
    switcher = _switcher(hooks)
    result, _, _ = _loop(switcher, _sessions(0.60, 0.68), iterations=4)
    switches = [result.history[i].candidate.changes["switch"] for i in (1, 3)]
    assert [s["outcome"] for s in switches] == ["switched", "switched"]
    assert switches[0]["rows"].startswith("training rows 20 to 30")
    assert switches[1]["rows"].startswith("training rows 30 to 40")
    assert switcher.at == A


def test_a_losing_switch_leaves_the_chunk_for_the_next() -> None:
    hooks = FakeHooks({B.name: 0.65, C.name: 0.66}, {B.name: 4, C.name: 4, A.name: 5})
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60, 0.58, 0.59), iterations=5)
    switches = [
        e.candidate.changes["switch"] for e in result.history if "switch" in e.candidate.changes
    ]
    assert [s["rows"].split(",")[0] for s in switches] == ["training rows 20 to 30"] * 2


def test_with_no_rows_for_a_fresh_chunk_the_second_pass_reads_the_rows_the_session_ranked() -> None:
    hooks = FakeHooks({B.name: 0.65}, {B.name: 15, A.name: 10})
    result, _, _ = _loop(_switcher(hooks, rows=25), _sessions(0.60), iterations=2)
    switch = result.history[1].candidate.changes["switch"]
    assert switch["fresh"] is False
    assert switch["rows"] == (
        "the 20 training rows the session ranked and checked, since no fresh chunk is left"
    )
    assert switch["chunk"] == [0.75, 0.5]
    assert ("chunk", B.name, 20) in hooks.asked


# ─── the counters ─────────────────────────────────────────────────────────


def test_a_switch_takes_an_iteration_and_counts_for_patience() -> None:
    hooks = FakeHooks({B.name: 0.55})
    result, _, _ = _loop(
        _switcher(hooks, patience=2), _sessions(0.60, 0.59, 0.58), iterations=10, patience=2
    )
    assert _kinds(result) == ["session", "switch", "session"]
    assert result.stopped_because == "patience"


def test_a_winning_switch_resets_patience() -> None:
    """Without the reset the run would stop at iteration 3, the second no gain after the
    new best of iteration 1."""
    hooks = FakeHooks({B.name: 0.65, C.name: 0.50}, {B.name: 6, A.name: 5})
    result, _, _ = _loop(
        _switcher(hooks, patience=2), _sessions(0.60, 0.59), iterations=10, patience=2
    )
    assert _kinds(result) == ["session", "switch", "session", "switch"]
    assert result.stopped_because == "patience"
    # The no-gain switch asks the prompt the won switch carried, from iteration 1.
    last = result.history[3].candidate.changes["switch"]
    assert (last["trigger"], last["prompt_from"], last["to"]["name"]) == ("no_gain", 1, C.name)


# ─── the checks before any call ───────────────────────────────────────────


def test_a_pair_the_money_cannot_carry_is_skipped_with_its_line_and_the_next_is_asked() -> None:
    hooks = FakeHooks({C.name: 0.55})
    hooks.budget_left = 0.10
    hooks.sessions = {B.name: 0.50, C.name: 0.01}
    _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert hooks.asked == [("holdout", C.name, HOLDOUT)]
    assert hooks.lines == [
        f"switch: {B.name} not asked: what is left of the tuning budget, $0.10, does not "
        "carry the switch (50 calls, about $0.006) and one session at it after (about $0.50)"
    ]


def test_a_pair_too_slow_for_a_session_is_skipped() -> None:
    hooks = FakeHooks({C.name: 0.55})
    hooks.paces = {B.name: (2.0, 1500)}
    _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert hooks.asked == [("holdout", C.name, HOLDOUT)]
    assert hooks.lines == [
        f"switch: {B.name} not asked: at about 2.0 s a record, one experiment of about 1,500 "
        "calls takes about 50 minutes, past the 30 minutes of a session"
    ]


def test_a_pair_whose_serving_estimate_is_over_the_budget_is_skipped_with_its_figure() -> None:
    hooks = FakeHooks({C.name: 0.55})
    hooks.serving = 100.0
    hooks.passes = {A.name: (100.0, 10.0), B.name: (100.0, 20.0), C.name: (50.0, 5.0)}
    hooks.rates = {A.name: 0.5, B.name: 0.5, C.name: 0.5}
    _loop(
        _switcher(hooks), [_Coder(0.60, Prompt("tuned 1", "{input}"), (200.0, 20.0))], iterations=2
    )
    # 200 in and 40 out a record at medium (the prompt's tokens at high times the passes'
    # ratio), $120 at 0.5 a token: over $100. gpt-4.1-mini, 100 in and 10 out: $55.
    assert hooks.lines == [
        f"switch: {B.name} not asked: the prompt would serve there for about $120.00 a month "
        f"(its tokens at {A.name}, scaled by the two pairs' passes on the starting prompt), "
        "above your --serving-budget of $100"
    ]
    assert hooks.asked == [("holdout", C.name, HOLDOUT)]


def test_a_pair_whose_key_has_too_few_requests_left_today_is_skipped() -> None:
    """Effort medium is the model the run is at: one count carries its 40 calls and the
    10 chunk calls at effort high."""
    hooks = FakeHooks({C.name: 0.55})
    hooks.requests = {B.name: 49}
    _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert hooks.lines == [
        f"switch: {B.name} not asked: anthropic says its key has 49 requests left today, "
        "fewer than the 50 calls the switch and one experiment there after it make"
    ]
    assert hooks.asked == [("holdout", C.name, HOLDOUT)]


def test_when_no_pair_passes_the_iteration_is_a_session() -> None:
    hooks = FakeHooks()
    hooks.requests = {B.name: 0, C.name: 0}
    result, supervisor, _ = _loop(_switcher(hooks), _sessions(0.60, 0.61), iterations=2)
    assert _kinds(result) == ["session", "session"]
    assert supervisor.decided == 2
    assert len(hooks.lines) == 2


def test_cached_answers_are_not_counted_against_the_money_or_the_requests() -> None:
    hooks = FakeHooks({B.name: 0.55})
    hooks.cached = {B.name: 30}
    hooks.requests = {B.name: 10}
    _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert hooks.lines == []
    assert hooks.asked[0] == ("holdout", B.name, HOLDOUT)


# ─── the over-budget trigger ──────────────────────────────────────────────


def _stamping_wall(budget: float = 50.0) -> Wall:
    """The session of iteration 2 at effort high serves for $1,000 a month; anything else
    for $1."""

    def facts(experiment: Experiment) -> ServingFacts:
        pair = experiment.candidate.changes.get("pair") or {}
        dear = pair.get("name") == A.name and experiment.iteration == 2
        return ServingFacts(
            family="prompt",
            provider="anthropic",
            model="m",
            tokens_in=1000.0 if dear else 1.0,
            tokens_out=0.0,
        )

    return _wall(budget, facts)


def test_a_stamped_prompt_that_out_scored_the_best_is_asked_once_at_a_pair_under_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = FakeHooks({B.name: 0.75, C.name: 0.74}, {C.name: 7, A.name: 5})
    hooks.serving = 50.0
    hooks.passes = {A.name: (100.0, 1.0), B.name: (100.0, 1.0), C.name: (10.0, 1.0)}
    hooks.rates = {B.name: 1.0, C.name: 1.0}
    switcher = _switcher(hooks)
    result, _, _ = _loop(switcher, _sessions(0.45, 0.70), iterations=3, wall=_stamping_wall())
    assert _kinds(result) == ["session", "session", "switch"]
    stamped, switch = result.history[1], result.history[2]
    assert "over_budget" in stamped.candidate.changes
    record = switch.candidate.changes["switch"]
    assert record["trigger"] == "over_budget"
    assert record["to"]["name"] == C.name
    assert record["prompt_from"] == 2
    assert switch.candidate.changes["prompt"] == Prompt("tuned 2", "{input}").as_dict()
    assert record["outcome"] == "switched"
    assert result.best is switch
    assert switcher.at == C
    # Effort medium's estimate for the prompt: 100 in and 10 out a record, $110.
    assert hooks.lines == [
        f"switch: {B.name} not asked: the prompt would serve there for about $110.00 a month "
        f"(its tokens at {A.name}, scaled by the two pairs' passes on the starting prompt), "
        "above your --serving-budget of $50"
    ]


def test_a_stamped_prompt_that_did_not_out_score_the_best_is_never_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = FakeHooks({B.name: 0.40})
    result, _, _ = _loop(
        _switcher(hooks), _sessions(0.45, 0.48), iterations=3, wall=_stamping_wall()
    )
    assert "over_budget" in result.history[1].candidate.changes
    switch = result.history[2].candidate.changes
    assert switch["switch"]["trigger"] == "no_gain"
    assert switch["prompt"] == START.as_dict()


# ─── Ctrl-C and the record ────────────────────────────────────────────────


def test_ctrl_c_during_a_switch_ends_the_run_interrupted_marked_at_the_best_pair() -> None:
    memory = InMemoryMemory()
    hooks = FakeHooks()
    hooks.interrupt_on = B.name
    switcher = _switcher(hooks)
    result, _, _ = _loop(switcher, _sessions(0.60), iterations=5, memory=memory)
    assert result.stopped_because == "interrupted"
    assert memory._runs[result.run_id]["stopped_because"] == "interrupted"
    assert switcher.at == A
    assert hooks.moves == []
    assert len(result.history) == 1


def test_memory_files_each_experiment_under_its_own_pairs_model() -> None:
    memory = InMemoryMemory()
    hooks = FakeHooks({C.name: 0.65}, {C.name: 6, A.name: 5})
    result, supervisor, _ = _loop(
        _switcher(hooks, pool=(A, C)), _sessions(0.60, 0.70), iterations=3, memory=memory
    )
    assert [e.candidate.description for e in memory.history(A.memory_name)] == ["session 1"]
    assert [e.candidate.description for e in memory.history(C.memory_name)] == [
        f"switch to {C.name}",
        "session 2",
    ]
    # Inside the run the Supervisor reads the whole run, in order.
    assert supervisor.histories[-1] == ["session 1", f"switch to {C.name}"]
    assert result.history[2].candidate.changes["pair"]["name"] == C.name


def test_each_switch_leaves_a_row_whose_spend_adds_up_and_the_ledger_marked_where_the_run_is() -> (
    None
):
    hooks = FakeHooks({B.name: 0.65}, {B.name: 6, A.name: 5})
    switcher = _switcher(hooks)
    result, _, _ = _loop(switcher, _sessions(0.60), iterations=2)
    row = result.history[1].candidate.changes["switch"]
    # 30 holdout and 10 chunk calls at medium's $0.0001, 10 chunk calls at high's $0.0002.
    assert row["calls"] == 50
    assert row["usd"] == pytest.approx(40 * 0.0001 + 10 * 0.0002)
    assert switcher.own(B) == (40, pytest.approx(0.004))
    assert hooks.moves == [(B.name, (40, pytest.approx(0.004)), pytest.approx(0.0001))]
    assert row["same_pair_rate"] == "4 of 26 (15%)"


def test_one_pair_makes_no_switcher() -> None:
    hooks = FakeHooks()
    assert (
        make_switcher([A], at=A, hooks=hooks, chunks=_chunks(), starting_prompt=START, patience=3)
        is None
    )
    assert (
        make_switcher(
            [A, A], at=A, hooks=hooks, chunks=_chunks(), starting_prompt=START, patience=3
        )
        is None
    )


def test_a_failed_holdout_pass_loses_the_switch_and_the_run_goes_on() -> None:
    class Failing(FakeHooks):
        def holdout(self, pair: Pair, prompt: Prompt, **_: Any) -> ExperimentResult:
            raise RuntimeError("the provider is down")

    hooks = Failing()
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60, 0.61), iterations=3)
    switch = result.history[1]
    assert switch.status == "failed"
    assert switch.candidate.changes["switch"]["why"] == (
        "its holdout pass failed: RuntimeError: the provider is down"
    )
    assert _kinds(result) == ["session", "switch", "session"]


def test_a_chunk_answer_the_provider_never_gave_is_left_out_of_both_scores() -> None:
    class Holes(FakeHooks):
        def chunk(
            self, pair: Pair, prompt: Prompt, rows: Sequence[Mapping[str, Any]], **kw: Any
        ) -> list[str]:
            answers = super().chunk(pair, prompt, rows, **kw)
            return [NO_REPLY, *answers[1:]] if pair == B else answers

    hooks = Holes({B.name: 0.65}, {B.name: 5, A.name: 5})
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert result.history[1].candidate.changes["switch"]["chunk"] == [
        pytest.approx(4 / 9),
        pytest.approx(4 / 9),
    ]


# ─── the bar against the best (prompt, pair) ──────────────────────────────


class _ByPrompt(FakeHooks):
    """Training answers per (pair, system prompt): how many rows each answers right; the
    prompts each pass and each money count was asked with are kept."""

    def __init__(self, holdout: Mapping[str, float], right: Mapping[tuple[str, str], int]) -> None:
        super().__init__(holdout)
        self.by_prompt = dict(right)
        self.chunk_prompts: list[tuple[str, str]] = []
        self.counted: list[tuple[str, str]] = []

    def chunk(
        self, pair: Pair, prompt: Prompt, rows: Sequence[Mapping[str, Any]], **kw: Any
    ) -> list[str]:
        self.asked.append(("chunk", pair.name, len(rows)))
        self.chunk_prompts.append((pair.name, prompt.system))
        self._pay(pair, len(rows), kw.get("call_usd"))
        right = self.by_prompt[pair.name, prompt.system]
        return ["yes"] * right + ["no"] * (len(rows) - right)

    def uncached(self, pair: Pair, prompt: Prompt, rows: Sequence[Mapping[str, Any]] | None) -> int:
        if rows is not None:
            self.counted.append((pair.name, prompt.system))
        return super().uncached(pair, prompt, rows)


def test_the_over_budget_switch_is_judged_on_the_training_rows_against_the_best_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing beat the baseline, so the best is the starting prompt at effort high: it
    answers 9 of the 10 fresh rows. The stamped prompt answers 5 at gpt-4.1-mini (and 3
    at effort high, which is not the bar): the switch loses."""
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = _ByPrompt(
        {C.name: 0.74},
        {(C.name, "tuned 2"): 5, (A.name, "tuned 2"): 3, (A.name, START.system): 9},
    )
    hooks.serving = 50.0
    hooks.passes = {A.name: (100.0, 1.0), C.name: (10.0, 1.0)}
    hooks.rates = {C.name: 1.0, A.name: 1.0}
    switcher = _switcher(hooks, pool=(A, C))
    result, _, _ = _loop(switcher, _sessions(0.45, 0.70), iterations=3, wall=_stamping_wall())
    row = result.history[2].candidate.changes["switch"]
    assert row["trigger"] == "over_budget"
    assert hooks.chunk_prompts == [(C.name, "tuned 2"), (A.name, START.system)]
    assert (C.name, "tuned 2") in hooks.counted
    assert (A.name, START.system) in hooks.counted
    assert (A.name, "tuned 2") not in hooks.counted
    assert row["chunk"] == [0.5, 0.9]
    assert row["outcome"] == "stayed"
    assert row["why"] == "it beat the best on the holdout but not on training rows 20 to 30"
    assert switcher.at == A


def test_a_pair_whose_key_cannot_carry_one_experiment_after_the_switch_is_skipped() -> None:
    hooks = FakeHooks({C.name: 0.55})
    hooks.requests = {B.name: 0, C.name: 49}
    hooks.experiment_calls = {C.name: 10}
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60, 0.61), iterations=2)
    assert hooks.lines[1] == (
        f"switch: {C.name} not asked: openai says its key has 49 requests left today, fewer "
        "than the 50 calls the switch and one experiment there after it make"
    )
    assert _kinds(result) == ["session", "session"]


def test_a_switch_whose_incumbent_key_cannot_carry_its_chunk_is_not_asked() -> None:
    hooks = FakeHooks({C.name: 0.55})
    hooks.requests = {A.name: 9}
    result, _, _ = _loop(_switcher(hooks, pool=(A, C)), _sessions(0.60, 0.61), iterations=2)
    assert hooks.lines == [
        f"switch: {C.name} not asked: anthropic says the key of {A.name}, where the run is, "
        "has 9 requests left today, fewer than the 10 calls the switch makes there"
    ]
    assert hooks.asked == []
    assert _kinds(result) == ["session", "session"]


def _quoting() -> Chunks:
    chunks = _chunks()
    return Chunks(
        rows=[{"input": f"the comment number {i}"} for i in range(ROWS)],
        truth=chunks.truth,
        base=chunks.base,
        check=chunks.check,
        score=chunks.score,
    )


def test_a_training_row_a_prompt_quotes_is_left_out_of_the_second_pass() -> None:
    """The tuned prompt carries row 21 as a worked example: the fresh chunk is read
    without it at both pairs, and the money and the requests count 9 rows."""
    hooks = FakeHooks({B.name: 0.65}, {B.name: 6, A.name: 5})
    hooks.requests = {B.name: 30 + 9 + 9}
    switcher = make_switcher(
        (A, B, C), at=A, hooks=hooks, chunks=_quoting(), starting_prompt=START, patience=3
    )
    quoting = _Coder(0.60, Prompt("tuned 1\nExample: the comment number 21 -> yes", "{input}"))
    result, _, _ = _loop(switcher, [quoting], iterations=2)
    assert hooks.lines == []
    assert hooks.asked == [
        ("holdout", B.name, HOLDOUT),
        ("chunk", B.name, 9),
        ("chunk", A.name, 9),
    ]
    row = result.history[1].candidate.changes["switch"]
    assert row["rows"] == (
        "training rows 20 to 30, which neither pair was picked on, less 1 a prompt quotes "
        "word for word"
    )
    assert row["why"] == "it beat the best on the holdout and on training rows 20 to 30"


def test_ctrl_c_in_a_switchs_training_pass_keeps_its_row_with_what_it_spent() -> None:
    class Stops(FakeHooks):
        def chunk(
            self, pair: Pair, prompt: Prompt, rows: Sequence[Mapping[str, Any]], **kw: Any
        ) -> list[str]:
            self._pay(pair, 3, kw.get("call_usd"))
            raise KeyboardInterrupt

    hooks = Stops({B.name: 0.65})
    switcher = _switcher(hooks)
    result, _, _ = _loop(switcher, _sessions(0.60), iterations=5)
    assert result.stopped_because == "interrupted"
    (row,) = switcher.rows
    assert (row.why, row.won, row.calls) == ("stopped by hand", False, 33)
    assert row.usd == pytest.approx(33 * B.call_usd)  # type: ignore[operator]
    assert switcher.own(B) == (33, pytest.approx(33 * B.call_usd))  # type: ignore[operator]
    assert hooks.moves == []
    assert switcher.at == A


def test_a_switch_won_on_the_price_tie_says_so() -> None:
    hooks = FakeHooks({B.name: 0.60}, {B.name: 5, A.name: 5})
    hooks.rates = {A.name: 2.0, B.name: 1.0}
    switcher = _switcher(hooks)
    result, _, _ = _loop(switcher, _sessions(0.60), iterations=2)
    row = result.history[1].candidate.changes["switch"]
    assert row["outcome"] == "switched"
    assert row["why"] == (
        "it tied the best on the holdout and on training rows 20 to 30, and serves for less there"
    )
    opening = switcher.opening()
    assert opening is not None
    assert opening.endswith(
        "0.600 on the holdout against 0.600 at effort high; it serves for less here)"
    )


def test_a_switch_won_on_the_holdout_tie_and_lost_on_the_rows_says_so() -> None:
    hooks = FakeHooks({B.name: 0.60}, {B.name: 4, A.name: 5})
    hooks.rates = {A.name: 2.0, B.name: 1.0}
    result, _, _ = _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert result.history[1].candidate.changes["switch"]["why"] == (
        "it tied the best on the holdout and serves for less there, but not on training rows "
        "20 to 30"
    )


def test_the_rows_a_switch_read_keep_their_thousands() -> None:
    from iterate.core.switch import where_read

    assert where_read("training rows 1,000 to 1,100, which neither pair was picked on") == (
        "training rows 1,000 to 1,100"
    )
    assert where_read(
        "the 1,200 training rows the session ranked and checked, since no fresh chunk is left"
    ) == ("the 1,200 training rows the session ranked and checked")


# ─── the checks and counts the mutation pass found untested ───────────────


def test_with_patience_5_the_no_gain_trigger_still_fires_after_two() -> None:
    hooks = FakeHooks({B.name: 0.40})
    result, _, _ = _loop(
        _switcher(hooks, patience=5), _sessions(0.45, 0.48), iterations=3, patience=5
    )
    assert _kinds(result) == ["session", "session", "switch"]


def test_a_pair_a_check_held_back_is_not_checked_again_for_the_same_prompt() -> None:
    hooks = FakeHooks({C.name: 0.40})
    hooks.requests = {B.name: 0}
    result, _, _ = _loop(_switcher(hooks), _sessions(0.45, 0.48, 0.47, 0.46, 0.44), iterations=6)
    assert _kinds(result) == ["session", "session", "switch", "session", "session", "session"]
    assert len(hooks.lines) == 1


def test_the_over_budget_trigger_passes_over_a_pair_it_cannot_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = FakeHooks({B.name: 0.75, C.name: 0.74}, {C.name: 7, A.name: 5})
    hooks.serving = 50.0
    hooks.passes = {A.name: (100.0, 1.0), B.name: (100.0, 1.0), C.name: (10.0, 1.0)}
    hooks.rates = {C.name: 1.0}
    result, _, _ = _loop(
        _switcher(hooks), _sessions(0.45, 0.70), iterations=3, wall=_stamping_wall()
    )
    record = result.history[2].candidate.changes["switch"]
    assert (record["trigger"], record["to"]["name"]) == ("over_budget", C.name)
    assert hooks.lines == [
        f"switch: {B.name} not asked: its serving cost there cannot be estimated"
    ]


def test_after_the_over_budget_trigger_finds_no_pair_the_no_gain_trigger_is_tried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stamped prompt serves over the budget at B too; the starting prompt does not,
    and two experiments in a row made no gain: the no-gain switch runs this iteration."""
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = FakeHooks({B.name: 0.40})
    hooks.serving = 50.0
    hooks.passes = {A.name: (10.0, 1.0), B.name: (10.0, 1.0)}
    hooks.rates = {B.name: 1.0}
    result, _, _ = _loop(
        _switcher(hooks, pool=(A, B)), _sessions(0.45, 0.70), iterations=3, wall=_stamping_wall()
    )
    assert _kinds(result) == ["session", "session", "switch"]
    switch = result.history[2].candidate.changes
    assert switch["switch"]["trigger"] == "no_gain"
    assert switch["prompt"] == START.as_dict()


def test_a_stamped_session_that_only_ties_the_best_is_never_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = FakeHooks({B.name: 0.40})
    result, _, _ = _loop(
        _switcher(hooks), _sessions(0.45, 0.50), iterations=3, wall=_stamping_wall()
    )
    assert "over_budget" in result.history[1].candidate.changes
    switch = result.history[2].candidate.changes
    assert switch["switch"]["trigger"] == "no_gain"
    assert switch["prompt"] == START.as_dict()


def test_a_chunk_that_ends_at_the_last_training_row_is_fresh() -> None:
    hooks = FakeHooks({B.name: 0.65}, {B.name: 6, A.name: 5})
    result, _, _ = _loop(_switcher(hooks, rows=30), _sessions(0.60), iterations=2)
    switch = result.history[1].candidate.changes["switch"]
    assert switch["fresh"] is True
    assert switch["rows"].startswith("training rows 20 to 30")


def test_a_pairs_search_calls_count_in_its_average() -> None:
    hooks = FakeHooks()
    switcher = make_switcher(
        (A, B, C),
        at=A,
        hooks=hooks,
        chunks=_chunks(),
        starting_prompt=START,
        patience=3,
        own={B.name: (100, 0.05)},
    )
    assert switcher is not None
    assert switcher.own(B) == (100, 0.05)
    assert switcher.call_usd(B) == pytest.approx(0.0005)


def test_a_switcher_whose_pair_is_not_in_its_pool_is_none() -> None:
    hooks = FakeHooks()
    assert (
        make_switcher(
            [B, C], at=A, hooks=hooks, chunks=_chunks(), starting_prompt=START, patience=3
        )
        is None
    )


class _Paired(_Target):
    """A target whose paired scores differ from the whole holdout's: ``pairs`` maps a
    result's own score to (its score, the bar) on the records both answered."""

    def __init__(self, pairs: dict[float, tuple[float, float]]) -> None:
        self.pairs = pairs

    def paired_scores(
        self, result: ExperimentResult, against: ExperimentResult
    ) -> tuple[float, float] | None:
        assert result.metrics is not None
        return self.pairs.get(round(result.metrics.primary_value, 4))


def _loop_at(
    target: _Target, switcher: Switcher | None, coders: list[_Coder], iterations: int, **kw: Any
) -> RunResult:
    queue = list(coders)
    return run_supervised(
        target=target,  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(),  # type: ignore[arg-type]
        make_coder=lambda: queue.pop(0),  # type: ignore[arg-type]
        terminator=Composite(MaxIterations(iterations), Patience(10)),
        memory=InMemoryMemory(),
        data_summary="d",
        switcher=switcher,
        **kw,
    )


def test_a_switch_is_judged_on_the_holdout_records_both_pairs_answered() -> None:
    """Over the whole holdout the switch scores 0.65 to the best's 0.60; on the records
    both answered, 0.55 to 0.60: it loses, and makes no second pass."""
    hooks = FakeHooks({B.name: 0.65}, {B.name: 6, A.name: 5})
    result = _loop_at(_Paired({0.65: (0.55, 0.60)}), _switcher(hooks), _sessions(0.60), 2)
    row = result.history[1].candidate.changes["switch"]
    assert row["holdout"] == [0.55, 0.60]
    assert row["outcome"] == "stayed"
    assert hooks.asked == [("holdout", B.name, 30)]


def test_a_stamped_session_is_weighed_on_the_records_both_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Wall, "price", _price_by_tokens)
    hooks = FakeHooks({B.name: 0.40})
    result = _loop_at(
        _Paired({0.70: (0.48, 0.50)}),
        _switcher(hooks),
        _sessions(0.45, 0.70),
        3,
        wall=_stamping_wall(),
    )
    assert "over_budget" in result.history[1].candidate.changes
    switch = result.history[2].candidate.changes
    assert switch["switch"]["trigger"] == "no_gain"
    assert switch["prompt"] == START.as_dict()


def _mae(score: float, prompt: Prompt | None = None) -> ExperimentResult:
    return _result(score, prompt).model_copy(
        update={
            "metrics": Metrics(
                values={"mae": score}, primary="mae", direction="minimize", n_samples=HOLDOUT
            )
        }
    )


class _Minimize(_Target):
    def baseline(self) -> ExperimentResult:
        return _mae(0.50)


class _MaeCoder(_Coder):
    def run(self, **kw: Any) -> CodingResult:
        done = super().run(**kw)
        return CodingResult(result=_mae(self.score, self.prompt), cells=done.cells)


class _MaeHooks(FakeHooks):
    def holdout(
        self, pair: Pair, prompt: Prompt, *, call_usd: float | None, experiment_id: str
    ) -> ExperimentResult:
        got = super().holdout(pair, prompt, call_usd=call_usd, experiment_id=experiment_id)
        return _mae(self.holdout_scores[pair.name], prompt).model_copy(
            update={"artifacts": got.artifacts}
        )


def test_on_a_metric_to_minimize_a_lower_holdout_score_wins_the_switch() -> None:
    hooks = _MaeHooks({B.name: 0.30}, {B.name: 6, A.name: 5})
    base = _chunks()
    chunks = Chunks(base.rows, base.truth, base.base, base.check, base.score, sign=-1.0)
    switcher = make_switcher(
        (A, B, C), at=A, hooks=hooks, chunks=chunks, starting_prompt=START, patience=3
    )
    result = _loop_at(_Minimize(), switcher, [_MaeCoder(0.40, Prompt("tuned 1", "{input}"))], 2)
    row = result.history[1].candidate.changes["switch"]
    assert row["holdout"] == [0.30, 0.40]
    assert row["outcome"] == "switched"
    assert result.best is result.history[1]


def test_after_a_switch_the_supervisor_reads_this_run_alone() -> None:
    from iterate.schemas.experiment import Candidate, Experiment

    memory = InMemoryMemory()
    old = memory.start_run(C.memory_name, _result(0.5))
    memory.record(
        old,
        Experiment(
            candidate=Candidate(
                description="earlier at mini", changes={"code": "x"}, rationale="r"
            ),
            target=C.memory_name,
            hypothesis="h",
            status="completed",
            result=_result(0.5),
        ),
    )
    hooks = FakeHooks({C.name: 0.65}, {C.name: 6, A.name: 5})
    _, supervisor, _ = _loop(
        _switcher(hooks, pool=(A, C)), _sessions(0.60, 0.70), iterations=3, memory=memory
    )
    assert supervisor.histories[-1] == ["session 1", f"switch to {C.name}"]


def test_a_pair_whose_key_has_exactly_the_calls_the_switch_makes_left_is_asked() -> None:
    """30 holdout and 10 chunk calls at effort medium, 10 at effort high: one model, one
    count of 50."""
    hooks = FakeHooks({B.name: 0.55})
    hooks.requests = {B.name: 50}
    _loop(_switcher(hooks), _sessions(0.60), iterations=2)
    assert hooks.lines == []
    assert hooks.asked[0] == ("holdout", B.name, 30)


# ─── a typed line moves the best ─────────────────────────────────────────────

_ROWS = pd.DataFrame({"t": [f"row {n}" for n in range(60)], "y": ["bad", "good"] * 30})
_SEEN = evals.look_by_names(dataset_from_frames(_ROWS, _ROWS.copy(), "y"), asked="sort these")


def _finds(good: int, bad: int, prompt: Prompt | None = None) -> ExperimentResult:
    """A pass with its answers kept, right on so many of the 30 rows of each label."""
    left, said = {"good": good, "bad": bad}, []
    for label in _SEEN.dataset.test_target:
        left[label] -= 1
        said.append(label if left[label] >= 0 else {"good": "bad", "bad": "good"}[label])
    result = fx.passed(said, (good + bad) / 60, metric="accuracy").result
    assert result is not None
    kept = {} if prompt is None else {codegen.PROMPT_JSON: _prompt_json(prompt)}
    return result.model_copy(update={"artifacts": result.artifacts | kept})


def _typed_run(
    typed: dict[int, str],
    base: tuple[int, int],
    sessions: list[tuple[int, int]],
    switched: tuple[int, int],
) -> tuple[Any, list[str]]:
    """Four iterations with lines ``typed`` inside a session, by its number, and at which pair
    each session stood. The rest is how many of the good and the bad ones each pass finds."""
    chat = RunController(reply=lambda _: None)

    class _Kept(_Target):
        def baseline(self) -> ExperimentResult:
            return _finds(*base)

    class _Moves(FakeHooks):
        def holdout(
            self, pair: Pair, prompt: Prompt, *, call_usd: float | None, experiment_id: str
        ) -> ExperimentResult:
            return _finds(*switched, prompt)

    class _Session(_Coder):
        def run(self, **_: Any) -> CodingResult:
            stood.append(switcher.at.name)
            if len(stood) in typed:
                chat.submit_line(typed[len(stood)])
            cells = [Cell("submit()", "", "", None, "agent")]
            result = _finds(*sessions[len(stood) - 1], self.prompt)
            return CodingResult(result=result, cells=cells)

    stood: list[str] = []
    switcher = _switcher(_Moves(right={B.name: 9, A.name: 5}), (A, B), patience=10)
    result = run_supervised(
        target=_Kept(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=_Supervisor(),  # type: ignore[arg-type]
        make_coder=lambda: _Session(0.0, Prompt("p", "{input}")),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(4),
        memory=InMemoryMemory(),
        data_summary="d",
        switcher=switcher,
        judge=evals.Judge(evals.Evals("accuracy"), _SEEN),
        controller=chat,
        family="prompt",
    )
    return result, stood


def test_after_a_typed_bar_the_run_goes_on_at_the_pair_of_the_try_that_is_the_best_now() -> None:
    """Try 1 ran at A, and the switch to B won by losing the good ones. The person bars that
    while the next session is at work, so what they get must not stand at B's settings."""
    sessions = [(30, 15), (18, 30), (30, 12)]
    result, stood = _typed_run({2: "y = good must not get worse"}, (30, 10), sessions, (18, 30))

    assert _kinds(result) == ["session", "switch", "session", "session"]
    assert result.best is not None
    assert result.best.iteration == 1
    assert stood == [A.name, B.name, A.name]


def test_a_best_that_a_typed_line_threw_out_asks_no_switch_until_it_counts_again() -> None:
    """Try 1 wins by losing good ones, which the person bars at once and takes back later. The
    starting prompt is not asked elsewhere in between, and try 1's is once it is the best again."""
    typed = {1: "y = good must not get worse", 2: "undo"}
    sessions = [(19, 30), (20, 10), (20, 10), (20, 10)]
    result, stood = _typed_run(typed, (28, 8), sessions, (28, 12))

    assert _kinds(result) == ["session", "session", "switch", "session"]
    assert result.history[2].candidate.changes["switch"]["prompt_from"] == 1
    assert result.best is not None
    assert result.best.iteration == 1
    assert set(stood) == {A.name}


def test_a_switch_that_did_not_stay_does_not_count_again_when_its_bar_goes() -> None:
    def tries(**changes: Any) -> list[Experiment]:
        """A session, and a switch that a bar kept from its second pass."""
        each = [{"code": "x = 1"}, {"switch": {"outcome": "stayed"}}]
        return [
            Experiment(
                target="t",
                hypothesis="h",
                iteration=n,
                candidate=Candidate(description="x", changes=one | changes, rationale="r"),
                result=_result(0.8),
            )
            for n, one in enumerate(each, 1)
        ]

    barred, free = tries(failed_eval="finds clearly fewer"), tries()
    now = evals.what_moves(barred, free, (None, free[0]), "the base")
    assert now == "Try 1 counts again, and try 1 is the best now."


@pytest.mark.parametrize(("switched", "best"), [(0.667, 1), (0.817, 2), (0.9, 2)])
def test_a_switch_that_won_is_weighed_against_what_counts_now(switched: float, best: int) -> None:
    """It won while a typed bar kept try 1 out. On a tie it stays, for it serves for less."""

    def scored(number: int, score: float, **changes: Any) -> Experiment:
        how = Candidate(description="x", changes={"code": "x = 1", **changes}, rationale="r")
        done = _result(score)
        return Experiment(target="t", hypothesis="h", iteration=number, candidate=how, result=done)

    tries = [scored(1, 0.817), scored(2, switched, switch={"outcome": "switched"})]
    found = best_of_run(tries, _result(0.6))
    assert found is not None
    assert found.iteration == best


def test_a_switcher_follows_the_best_to_its_pair_and_says_why() -> None:
    hooks = FakeHooks({B.name: 0.65}, {B.name: 6, A.name: 5})
    switcher = _switcher(hooks)
    result, *_ = _loop(switcher, _sessions(0.60), iterations=2)
    first, switch = result.history
    assert switcher.at == B
    moves = len(hooks.moves)

    switcher.follow(switch)
    assert (switcher.at, len(hooks.moves)) == (B, moves)
    switcher.follow(first)
    assert (switcher.at, hooks.moves[-1][0]) == (A, A.name)
    assert switcher.opening() is None
    switcher.follow(switch)
    assert switcher.at == B
    assert "a typed line made iteration 2 the best again" in str(switcher.opening())
    switcher.follow(None)
    assert switcher.at == A
