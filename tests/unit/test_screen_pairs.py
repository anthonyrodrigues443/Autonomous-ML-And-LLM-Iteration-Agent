"""What the screen gained for the settings search: an entrant the model screen answered
already, read from the cache alone and asked first; an entrant left out alone by its own
ask; entrants grown while one leads its model; a serving price read by name; and each
entrant's calls, seconds, tokens and cuts."""

from __future__ import annotations

from typing import Any

import pytest

from iterate.core import screen
from iterate.core.prompt_runtime import NO_REPLY, AskStats
from tests.unit.test_screen import (
    PROMPT,
    ROWS,
    TRUTH,
    _entrant,
    _Model,
    _right,
    _run,
    _wrong_on,
)

pytestmark = pytest.mark.unit


class _Cached(_Model):
    """A model whose first pass the model screen answered: every record in its cache,
    and a cached-only read fills its stats as the real one does."""

    def __init__(self, answer: Any) -> None:
        super().__init__(answer)
        self.cached = {i: answer(i) for i in range(20)}
        self.cached_reads = 0

    def __call__(self, prompt: Any, rows: Any, *, stats: Any = None, **kw: Any) -> list[str]:
        if kw.get("cached_only"):
            self.cached_reads += 1
            if stats is not None:
                stats.served_records += len(rows)
                stats.served_prompt_tokens += 100 * len(rows)
                stats.served_completion_tokens += 30 * len(rows)
        return super().__call__(prompt, rows, stats=stats, **kw)


def test_an_entrant_the_screen_answered_is_read_from_the_cache_alone_with_no_call() -> None:
    cached = _Cached(_wrong_on(1))
    fresh = _Model(_right)
    out = _run(
        [
            screen.Entrant("fresh", "x", fresh, serving_usd=10.0),
            screen.Entrant("cached", "x", cached, serving_usd=10.0, cached=True),
        ]
    )
    assert cached.asked == []
    assert cached.cached_reads == 1
    by = {s.name: s for s in out.standings}
    assert by["cached"].calls == 0
    assert by["cached"].served == 10
    assert by["cached"].tokens_out == 300
    assert out.chosen is not None
    assert out.chosen.name == "fresh"


def test_an_entrant_answered_already_is_asked_before_the_money_stops_any_pass() -> None:
    order: list[str] = []

    class _Seen(_Model):
        def __init__(self, name: str, answer: Any) -> None:
            super().__init__(answer)
            self.name = name

        def __call__(self, prompt: Any, rows: Any, **kw: Any) -> list[str]:
            order.append(self.name)
            return super().__call__(prompt, rows, **kw)

    _run(
        [
            screen.Entrant("paid", "x", _Seen("paid", _right)),
            screen.Entrant("free", "y", _Seen("free", _right), free=True),
            screen.Entrant("cached", "z", _Seen("cached", _right), cached=True),
        ],
        check=10,
    )
    assert order == ["cached", "free", "paid"]


def test_a_cached_entrants_check_rows_are_asked_through_its_ask() -> None:
    cached = _Cached(_right)
    out = _run([screen.Entrant("a", "x", cached, cached=True), _entrant("b", _Model(_wrong_on(2)))])
    assert out.checked
    assert cached.asked == []


def test_an_entrant_whose_ask_raises_left_out_is_left_out_alone_and_the_screen_goes_on() -> None:
    def refuses(prompt: Any, rows: Any, **kw: Any) -> list[str]:
        raise screen.LeftOutError("the model refuses the effort it sends")

    out = _run(
        [
            _entrant("a", _Model(_right)),
            screen.Entrant("b", "b", refuses),
            _entrant("c", _Model(_wrong_on(1))),
        ]
    )
    by = {s.name: s for s in out.standings}
    assert by["b"].left_out == "the model refuses the effort it sends"
    assert [s.name for s in out.ranked] == ["a", "c"]


def test_grow_adds_entrants_after_the_first_passes_while_one_leads() -> None:
    asked: list[tuple[str, ...]] = []
    grown: list[str] = []

    def grow(lead: Any) -> list[screen.Entrant]:
        asked.append(("a", "b"))
        if lead(["a", "b"]) == "b" and not grown:
            grown.append("c")
            return [_entrant("c", _Model(_right))]
        return []

    out = _run(
        [_entrant("a", _Model(_wrong_on(1, 2))), _entrant("b", _Model(_wrong_on(1)))], grow=grow
    )
    assert grown == ["c"]
    assert len(asked) == 2
    assert out.chosen is not None
    assert out.chosen.name == "c"
    assert {s.name for s in out.standings} == {"a", "b", "c"}


def test_lead_ties_go_to_the_cheaper_to_serve_then_the_earlier() -> None:
    led: list[str | None] = []

    def grow(lead: Any) -> list[screen.Entrant]:
        led.append(lead(["a", "b"]))
        led.append(lead(["a", "c"]))
        led.append(lead([]))
        led.append(lead(["missing"]))
        return []

    _run(
        [
            _entrant("a", _Model(_right), serving=20.0),
            _entrant("b", _Model(_right), serving=5.0),
            _entrant("c", _Model(_right), serving=20.0),
        ],
        grow=grow,
    )
    assert led == ["b", "a", None, None]


def test_grow_is_not_asked_once_the_money_ran_out() -> None:
    from iterate.core.prompt_runtime import TuningBudgetSpent

    asked: list[int] = []

    def spent(prompt: Any, rows: Any, **kw: Any) -> list[str]:
        if kw.get("cached_only"):
            return [NO_REPLY] * len(rows)
        raise TuningBudgetSpent("the tuning budget of $1 cannot pay for another call")

    def grow(lead: Any) -> list[screen.Entrant]:
        asked.append(1)
        return []

    _run([_entrant("a", _Model(_right)), screen.Entrant("b", "b", spent)], grow=grow)
    assert asked == []


def test_one_entrant_and_grow_still_asks_and_scores_it() -> None:
    model = _Model(_wrong_on(1))
    out = _run([_entrant("a", model)], grow=lambda lead: [])
    assert out.asked
    assert out.chosen is not None
    assert out.chosen.first == pytest.approx(0.9)
    assert len(model.asked) == 10


def test_priced_gives_an_entrants_serving_price_by_name_for_a_tie() -> None:
    prices = {"a": 50.0, "b": 5.0}
    out = _run(
        [_entrant("a", _Model(_right), serving=1.0), _entrant("b", _Model(_right), serving=99.0)],
        priced=prices.get,
    )
    assert out.chosen is not None
    assert out.chosen.name == "b"


def test_each_entrant_keeps_its_first_passes_calls_seconds_tokens_and_cuts() -> None:
    def cuts(prompt: Any, rows: Any, *, stats: Any = None, **kw: Any) -> list[str]:
        if stats is not None:
            stats.calls += len(rows)
            stats.cut += 1
            stats.served_records += len(rows)
            stats.served_prompt_tokens += 10 * len(rows)
            stats.served_completion_tokens += 3 * len(rows)
        return [TRUTH[int(str(r["text"]).split()[-1])] for r in rows]

    out = _run([screen.Entrant("a", "a", cuts), _entrant("b", _Model(_right))], check=20)
    a = next(s for s in out.standings if s.name == "a")
    assert a.calls == 10
    assert a.seconds >= 0.0
    assert (a.tokens_in, a.tokens_out, a.served) == (100, 30, 10)
    # The cut is counted in both passes; the tokens only in the first.
    assert a.cut == 2


def test_the_stats_a_cached_only_read_fills_are_its_served_tokens() -> None:
    stats = AskStats()
    cached = _Cached(_right)
    cached(PROMPT, ROWS[:4], stats=stats, cached_only=True)
    assert (stats.served_records, stats.served_completion_tokens) == (4, 120)


# ─── a model asked at two settings (call 10) ──────────────────────────────────


def _group(name: str, group: str, model: _Model) -> Any:
    return screen.Entrant(name, "x", model, serving_usd=10.0, group=group)


def test_with_two_entrants_of_one_model_the_top_2_are_two_models_each_by_its_best() -> None:
    thinking, off, other = _Model(_right), _Model(_wrong_on(1)), _Model(_wrong_on(1, 2))
    out = _run(
        [
            _group("a (thinking off)", "a", off),
            _group("a (effort low)", "a", thinking),
            _group("b", "b", other),
        ],
        by_model=True,
    )
    # a's thinking off ranks second on the base rows, but the check goes to b, the other
    # model: a is checked at its best entrant alone.
    assert out.top2 == ("a (effort low)", "b")
    assert off.asked == list(range(10))
    assert other.asked == list(range(20))
    assert thinking.asked == list(range(20))
    assert out.checked
    assert [s.name for s in out.ranked] == ["a (effort low)", "b", "a (thinking off)"]


def test_without_by_model_the_top_2_may_be_two_entrants_of_one_model() -> None:
    thinking, off, other = _Model(_right), _Model(_wrong_on(1)), _Model(_wrong_on(1, 2))
    out = _run(
        [
            _group("a (thinking off)", "a", off),
            _group("a (effort low)", "a", thinking),
            _group("b", "b", other),
        ]
    )
    assert out.top2 == ("a (effort low)", "a (thinking off)")
    assert other.asked == list(range(10))
