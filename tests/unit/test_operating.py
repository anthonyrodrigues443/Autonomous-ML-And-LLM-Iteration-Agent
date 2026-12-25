"""The harness's own calls: each role's wrapper counts every call it passes through,
the tally sums them by (iteration, role, model) and prices them at the price read when
the run started, the store writes them to the run's memory db as totals, and the
read-only readers give `iterate cost` a run and its tuning spend back.

No network and no key: prices come from fake readers, clients are fakes."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import sys
import threading
import time
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from iterate.core import api_prices, operating
from iterate.core.api_prices import read as read_live
from iterate.core.memory import SqliteMemory, record_stop
from iterate.core.operating import (
    CODER,
    CRITIC,
    LINKER,
    RESEARCHER,
    SETUP,
    SUMMARIZER,
    SUPERVISOR,
    CostError,
    Harness,
    HarnessPrice,
    OperatingStore,
    OperatingTally,
    RoleClient,
    RunCost,
    TuningSpendRead,
    TuningUnread,
    harness_price,
    read_run,
    read_tuning,
)
from iterate.core.prompt_runtime import AnswerCache
from iterate.core.spend import SpendLedger
from iterate.core.summarizer import Summarizer
from iterate.core.tuning import per_call_usd
from iterate.llm.ollama_client import OllamaClient
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, Message, ToolCall, Usage
from iterate.schemas.serving import Host
from tests.unit.ollama_fixtures import GARBLED_CELLS, in_turn, stand_in

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path
    from types import CodeType, FrameType

pytestmark = pytest.mark.unit

PRICED = HarnessPrice.priced(
    0.40, 1.60, source="https://example.test/pricing.md", read_on="2026-12-19"
)
MODEL = "gpt-4.1-mini"


def _harness(price: HarnessPrice = PRICED, **more: Any) -> Harness:
    return Harness(backend="openai", provider="openai", model=MODEL, price=price, **more)


def _reply(
    tokens_in: int = 0,
    tokens_out: int = 0,
    *,
    cached: int = 0,
    cache_writes: int = 0,
    thinking: int = 0,
    rate: float = 1.0,
    calls: list[ToolCall] | None = None,
) -> ChatResponse:
    return ChatResponse(
        model=MODEL,
        tool_calls=calls or [],
        usage=Usage(
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
            cached_tokens=cached,
            cache_write_tokens=cache_writes,
            thinking_tokens=thinking,
            rate=rate,
        ),
    )


class _Client:
    """A harness client that answers from a list, or raises what the list holds."""

    def __init__(self, *replies: Any, model: str = MODEL) -> None:
        self._replies = list(replies)
        self._model = model
        self.asked: list[tuple[list[Message], dict[str, Any]]] = []

    @property
    def model(self) -> str:
        return self._model

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        self.asked.append((messages, kwargs))
        found = self._replies.pop(0)
        if isinstance(found, BaseException):
            raise found
        return found  # type: ignore[no-any-return]


def _messages() -> list[Message]:
    return [Message(role="user", content="hello")]


def _usage_rows(path: Path) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT run_id, iteration, role, model, calls, failed, no_usage, tokens_in, "
            "tokens_out, tokens_cached, tokens_thinking, usd FROM operating_usage "
            "ORDER BY iteration, role"
        ).fetchall()
    finally:
        conn.close()


# ─── The wrapper ─────────────────────────────────────────────────────────────


def test_the_wrapper_passes_every_argument_through_and_returns_the_reply_unchanged() -> None:
    first, second = _reply(10, 2), _reply(20, 3)
    inner = _Client(first, second)
    tally = OperatingTally(_harness())
    client = RoleClient(inner, SUPERVISOR, tally)

    assert client.model == MODEL
    assert client.chat(_messages()) is first
    tools: list[Any] = []
    assert client.chat(_messages(), tools=tools, temperature=0.2, max_tokens=64) is second

    assert inner.asked[0][1] == {}
    assert inner.asked[1][1] == {"tools": tools, "temperature": 0.2, "max_tokens": 64}
    assert inner.asked[1][1]["tools"] is tools


def test_a_call_that_raises_is_counted_failed_and_the_same_exception_comes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([10.0, 12.5])
    monkeypatch.setattr(operating, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    boom = RuntimeError("Server error '500'")
    tally = OperatingTally(_harness())
    client = RoleClient(_Client(boom), CODER, tally)

    with pytest.raises(RuntimeError) as caught:
        client.chat(_messages())

    assert caught.value is boom
    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 1, 0)
    assert (counts.tokens_in, counts.tokens_out) == (0, 0)
    assert counts.seconds == pytest.approx(2.5)
    assert counts.usd == pytest.approx(0.0)


def test_a_call_ollama_was_asked_again_is_one_call_with_the_seconds_of_every_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool call Ollama could not read comes back with no token counts, so the tokens
    are those of the reply that could be read."""
    clock = iter([10.0, 45.0])
    monkeypatch.setattr(operating, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    read = {"message": {"content": "ok"}, "prompt_eval_count": 389, "eval_count": 116}
    stand_in(monkeypatch, in_turn((500, GARBLED_CELLS[0]), (200, json.dumps(read))))
    tally = OperatingTally(_harness())

    RoleClient(OllamaClient(model="gemma4:12b"), CODER, tally).chat(_messages())

    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 0, 0)
    assert (counts.tokens_in, counts.tokens_out) == (389, 116)
    assert counts.seconds == pytest.approx(35.0)


def test_a_call_ollama_could_read_on_no_try_is_one_failed_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([10.0, 70.0])
    monkeypatch.setattr(operating, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    stand_in(monkeypatch, in_turn(*((500, body) for body in GARBLED_CELLS)))
    tally = OperatingTally(_harness())

    with pytest.raises(httpx.HTTPStatusError):
        RoleClient(OllamaClient(model="gemma4:12b"), CODER, tally).chat(_messages())

    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 1, 0)
    assert (counts.tokens_in, counts.tokens_out) == (0, 0)
    assert counts.seconds == pytest.approx(60.0)


@pytest.mark.parametrize("cut", [KeyboardInterrupt(), SystemExit(1)])
def test_a_call_a_ctrl_c_cut_off_is_counted_failed_and_the_interrupt_goes_on(
    cut: BaseException, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C raises KeyboardInterrupt on the thread the call runs on; the call was
    made, so it is a failed call with its seconds, and the interrupt is not swallowed."""
    clock = iter([10.0, 11.5])
    monkeypatch.setattr(operating, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    tally = OperatingTally(_harness())
    client = RoleClient(_Client(cut), SUPERVISOR, tally)

    with pytest.raises(type(cut)) as caught:
        client.chat(_messages())

    assert caught.value is cut
    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 1, 0)
    assert counts.seconds == pytest.approx(1.5)


@pytest.mark.parametrize("raised", [RuntimeError, KeyboardInterrupt])
def test_a_failed_call_is_counted_with_the_tokens_of_a_reply_billed_before_it(
    raised: type[BaseException], tmp_path: Path
) -> None:
    """At $0.40 in and $1.60 out, 2.5 times over: 1,000 tokens in, 100 of them written to
    the cache at a quarter more, and 29,000 out. The next call is counted beside it."""
    error = raised("Server error '500'")
    billed = _reply(1_000, 29_000, cached=300, cache_writes=100, thinking=28_000, rate=2.5)
    error.usage = billed.usage  # type: ignore[attr-defined]
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(), memory_path=db)
    tally.at("run-1")
    client = RoleClient(_Client(error, _reply(10, 2)), CODER, tally)

    with pytest.raises(raised) as caught:
        client.chat(_messages())
    client.chat(_messages())
    tally.close()

    assert caught.value is error
    usd = 2.5 * (1_025 * 0.40 + 29_000 * 1.60) / 1e6 + (10 * 0.40 + 2 * 1.60) / 1e6
    assert _usage_rows(db) == [
        ("run-1", 0, CODER, MODEL, 2, 1, 0, 1_010, 29_002, 300, 28_000, pytest.approx(usd))
    ]


@pytest.mark.parametrize("usage", [None, "a page of words", Usage()], ids=["none", "words", "zero"])
def test_a_failed_call_that_says_no_tokens_is_failed_and_nothing_else(usage: object) -> None:
    error = RuntimeError("Server error '500'")
    error.usage = usage  # type: ignore[attr-defined]
    tally = OperatingTally(_harness())
    with pytest.raises(RuntimeError):
        RoleClient(_Client(error), CODER, tally).chat(_messages())
    counts = tally.totals()
    assert (counts.calls, counts.failed, counts.no_usage) == (1, 1, 0)
    assert (counts.tokens_in, counts.tokens_out, counts.usd) == (0, 0, 0.0)


def test_every_call_a_role_makes_is_counted_with_its_rejected_and_retried_replies() -> None:
    """The Summarizer nudges a reply with no tool call and asks again: both replies were
    billed, so both are counted, not only the one it acted on."""
    rejected = _reply(1_000, 40)
    accepted = _reply(
        1_200, 60, calls=[ToolCall(id="d", name="summarize_experiment", arguments={})]
    )
    tally = OperatingTally(_harness())
    summarizer = Summarizer(RoleClient(_Client(rejected, accepted), SUMMARIZER, tally), metric="f1")

    summarizer.summarize(_session_experiment())

    counts = tally.by_role()[SUMMARIZER]
    assert (counts.calls, counts.tokens_in, counts.tokens_out) == (2, 2_200, 100)


def test_a_failed_call_inside_a_role_that_swallows_it_is_still_counted() -> None:
    tally = OperatingTally(_harness())
    summarizer = Summarizer(
        RoleClient(_Client(RuntimeError("backend down")), SUMMARIZER, tally), metric="f1"
    )

    summarizer.summarize(_session_experiment())

    assert (tally.totals().calls, tally.totals().failed) == (1, 1)


def test_a_reply_with_no_usage_is_a_call_with_unknown_tokens_never_a_free_one() -> None:
    tally = OperatingTally(_harness())
    no_counts = _reply(0, 0)
    no_usage_at_all = SimpleNamespace(usage=None, content="ok")
    client = RoleClient(_Client(no_counts, no_usage_at_all, _reply(100, 10)), CRITIC, tally)

    client.chat(_messages())
    assert client.chat(_messages()) is no_usage_at_all
    client.chat(_messages())

    counts = tally.totals()
    assert (counts.calls, counts.no_usage, counts.failed) == (3, 2, 0)
    assert (counts.tokens_in, counts.tokens_out) == (100, 10)


@pytest.mark.parametrize(("tokens_in", "tokens_out"), [(1_500, 0), (0, 40)])
def test_a_reply_with_one_count_at_zero_is_counted_by_the_other(
    tokens_in: int, tokens_out: int
) -> None:
    """An empty answer still read its prompt, and Ollama can report no prompt tokens when
    its cache served the whole prompt: one count above zero is usage, not a reply with
    none."""
    tally = OperatingTally(_harness())
    RoleClient(_Client(_reply(tokens_in, tokens_out)), CODER, tally).chat(_messages())

    counts = tally.totals()
    assert (counts.calls, counts.no_usage) == (1, 0)
    assert (counts.tokens_in, counts.tokens_out) == (tokens_in, tokens_out)
    assert counts.usd == pytest.approx(per_call_usd(tokens_in, tokens_out, 0.40, 1.60))


def test_a_recording_error_never_breaks_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    tally = OperatingTally(_harness())

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the tally broke")

    monkeypatch.setattr(tally, "record", broken)
    answer = _reply(5, 5)
    client = RoleClient(_Client(answer, ValueError("bad request")), RESEARCHER, tally)

    assert client.chat(_messages()) is answer
    with pytest.raises(ValueError, match="bad request"):
        client.chat(_messages())


def test_a_reply_whose_usage_cannot_be_read_still_comes_back() -> None:
    class Odd:
        @property
        def usage(self) -> Any:
            raise AttributeError("gone")

    odd = Odd()
    tally = OperatingTally(_harness())

    assert RoleClient(_Client(odd), SUPERVISOR, tally).chat(_messages()) is odd
    assert tally.totals().no_usage == 1


# ─── Dollars ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        (HarnessPrice.free(), 0.0),
        (PRICED, per_call_usd(10_000, 2_000, 0.40, 1.60)),
        (HarnessPrice.unpriced("the page did not answer"), None),
    ],
)
def test_free_priced_and_unpriced_harnesses(price: HarnessPrice, expected: float | None) -> None:
    tally = OperatingTally(_harness(price))
    tally.iteration(2)
    RoleClient(_Client(_reply(10_000, 2_000)), CODER, tally).chat(_messages())

    assert tally.totals().usd == expected
    assert tally.usd(2) == expected
    assert tally.usd(3) == (None if expected is None else 0.0)
    assert tally.totals().tokens_in == 10_000


def test_thinking_is_billed_once_as_output() -> None:
    """Every client counts thinking inside its completion tokens."""
    tally = OperatingTally(_harness())
    RoleClient(_Client(_reply(1_000, 500, thinking=300)), CODER, tally).chat(_messages())

    counts = tally.totals()
    assert (counts.tokens_out, counts.tokens_thinking) == (500, 300)
    assert counts.usd == pytest.approx(per_call_usd(1_000, 500, 0.40, 1.60))


def test_cache_hits_are_billed_at_the_full_input_price_and_their_count_kept() -> None:
    tally = OperatingTally(_harness())
    RoleClient(_Client(_reply(10_000, 100, cached=8_000)), CODER, tally).chat(_messages())

    counts = tally.totals()
    assert (counts.tokens_in, counts.tokens_cached) == (10_000, 8_000)
    assert counts.usd == pytest.approx(per_call_usd(10_000, 100, 0.40, 1.60))


def test_a_token_written_to_the_cache_costs_a_quarter_more_and_no_count_shown_changes() -> None:
    """OpenAI's price for one is 1.25 times the input price, in place of it. 6,000 of these
    10,000 cost what 7,500 do."""
    tally = OperatingTally(_harness())
    reply = _reply(10_000, 100, cached=4_000, cache_writes=6_000)
    RoleClient(_Client(reply), CODER, tally).chat(_messages())

    counts = tally.totals()
    assert (counts.tokens_in, counts.tokens_out, counts.tokens_cached) == (10_000, 100, 4_000)
    assert counts.usd == pytest.approx(per_call_usd(11_500, 100, 0.40, 1.60))


def test_a_cache_write_is_counted_at_the_rate_its_reply_was_billed_at() -> None:
    tally = OperatingTally(_harness())
    reply = _reply(1_000, 100, cache_writes=1_000, rate=2.5)
    RoleClient(_Client(reply), CODER, tally).chat(_messages())

    assert tally.totals().usd == pytest.approx(per_call_usd(1_250, 100, 0.40, 1.60, 2.5))


def test_no_more_cache_writes_are_priced_than_the_tokens_sent() -> None:
    tally = OperatingTally(_harness())
    RoleClient(_Client(_reply(1_000, 0, cache_writes=9_000)), CODER, tally).chat(_messages())

    assert tally.totals().usd == pytest.approx(per_call_usd(1_250, 0, 0.40, 1.60))


def test_cache_writes_from_before_the_price_was_read_are_in_the_dollars_the_run_keeps(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(HarnessPrice.unpriced(operating.NOT_READ)), memory_path=db)
    RoleClient(_Client(_reply(10_000, 100, cache_writes=8_000)), CODER, tally).chat(_messages())
    tally.set_price(PRICED)
    tally.at("run1")

    (row,) = _usage_rows(db)
    assert row[7:] == (10_000, 100, 0, 0, pytest.approx(per_call_usd(12_000, 100, 0.40, 1.60)))


def test_a_reply_billed_at_a_rate_is_counted_at_it() -> None:
    tally = OperatingTally(_harness())
    RoleClient(_Client(_reply(1_000, 100, rate=2.5)), CODER, tally).chat(_messages())

    assert tally.totals().usd == pytest.approx(per_call_usd(1_000, 100, 0.40, 1.60, 2.5))


def test_a_price_set_after_the_calls_prices_them() -> None:
    """The Linker can call before the price is read."""
    tally = OperatingTally(_harness(HarnessPrice.unpriced(operating.NOT_READ)))
    RoleClient(_Client(_reply(2_000, 300)), LINKER, tally).chat(_messages())
    assert tally.totals().usd is None

    tally.set_price(PRICED)

    assert tally.totals().usd == pytest.approx(per_call_usd(2_000, 300, 0.40, 1.60))


def test_calls_are_keyed_by_iteration_role_and_model() -> None:
    tally = OperatingTally(_harness())
    RoleClient(_Client(_reply(10, 1)), SETUP, tally).chat(_messages())
    tally.iteration(1)
    RoleClient(_Client(_reply(20, 2)), SUPERVISOR, tally).chat(_messages())
    coder = RoleClient(_Client(_reply(30, 3), _reply(40, 4), model="other"), CODER, tally)
    coder.chat(_messages())
    coder.chat(_messages())

    keys = [(row.iteration, row.role, row.model, row.counts.calls) for row in tally.rows()]
    assert keys == [(0, SETUP, MODEL, 1), (1, CODER, "other", 2), (1, SUPERVISOR, MODEL, 1)]
    assert list(tally.by_role()) == [SETUP, SUPERVISOR, CODER]


# ─── The lock ────────────────────────────────────────────────────────────────


def test_two_threads_counting_at_once_lose_no_call() -> None:
    import sys

    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        tally = OperatingTally(_harness())
        usage = _reply(3, 2).usage

        def count() -> None:
            for _ in range(3_000):
                tally.record(CODER, MODEL, usage, 0.001)

        threads = [threading.Thread(target=count) for _ in range(2)]
        for thread in threads:
            thread.start()
        for _ in range(200):
            tally.totals()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(before)

    counts = tally.totals()
    assert (counts.calls, counts.tokens_in, counts.tokens_out) == (6_000, 18_000, 12_000)


def test_a_count_waits_for_a_reader_holding_the_tally() -> None:
    tally = OperatingTally(_harness())
    done = threading.Event()

    def count() -> None:
        tally.record(CODER, MODEL, _reply(1, 1).usage, 0.0)
        done.set()

    with tally._lock:
        thread = threading.Thread(target=count)
        thread.start()
        assert not done.wait(0.2)
    assert done.wait(5)
    thread.join()
    assert tally.totals().calls == 1


@pytest.mark.parametrize("read", ["totals", "by_role", "usd"])
def test_a_read_holds_the_tally_while_another_thread_books_a_new_key(
    read: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typed stop reads the tally on the chat thread while the loop thread may book a
    call under a key it has not seen. The read walks the sums under the lock, so the new
    key waits for it; unlocked, the walk would find the sums grown under it."""
    tally = OperatingTally(_harness())
    tally.record(CODER, MODEL, _reply(10, 1).usage, 1.0)
    tally.record(SUPERVISOR, MODEL, _reply(20, 2).usage, 1.0)
    walking, booked = threading.Event(), threading.Event()
    add = operating._Sum.add

    def paused(self: Any, other: Any) -> None:
        if not walking.is_set():
            walking.set()
            booked.wait(0.5)
        add(self, other)

    def book() -> None:
        walking.wait(5)
        tally.record(CRITIC, MODEL, _reply(30, 3).usage, 1.0)
        booked.set()

    monkeypatch.setattr(operating._Sum, "add", paused)
    booker = threading.Thread(target=book)
    booker.start()
    found = getattr(tally, read)(*((0,) if read == "usd" else ()))
    booker.join(5)

    assert not booker.is_alive()
    if read == "usd":
        assert found == pytest.approx(per_call_usd(10 + 20, 1 + 2, 0.40, 1.60))
    else:
        assert (found.calls if read == "totals" else len(found)) == 2
    assert tally.totals().calls == 3


# ─── The store ───────────────────────────────────────────────────────────────


def test_calls_before_the_run_id_wait_in_memory_and_land_once_at_the_run_id(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(think=True, coder_model=MODEL), memory_path=db)
    RoleClient(_Client(_reply(100, 10)), LINKER, tally).chat(_messages())
    RoleClient(_Client(_reply(200, 20)), SETUP, tally).chat(_messages())
    assert not db.exists()

    tally.at("run1")
    assert tally.flush()
    assert tally.flush()

    assert _usage_rows(db) == [
        (
            "run1",
            0,
            LINKER,
            MODEL,
            1,
            0,
            0,
            100,
            10,
            0,
            0,
            pytest.approx(per_call_usd(100, 10, 0.4, 1.6)),
        ),
        (
            "run1",
            0,
            SETUP,
            MODEL,
            1,
            0,
            0,
            200,
            20,
            0,
            0,
            pytest.approx(per_call_usd(200, 20, 0.4, 1.6)),
        ),
    ]
    conn = sqlite3.connect(db)
    run = conn.execute(
        "SELECT backend, provider, model, coder_model, think, price_state, usd_per_1m_in, "
        "usd_per_1m_out, price_source, price_read_on, price_reason FROM operating_runs "
        "WHERE run_id = 'run1'"
    ).fetchone()
    conn.close()
    assert run == (
        "openai",
        "openai",
        MODEL,
        MODEL,
        1,
        "priced",
        0.40,
        1.60,
        "https://example.test/pricing.md",
        "2026-12-19",
        None,
    )


def test_the_runs_row_keeps_when_the_tally_was_built_not_when_the_loop_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command builds the tally before its first harness call, so the calls made
    before the loop fall inside the run's own time."""
    clock = ["2026-12-19T10:00:00+00:00"]
    monkeypatch.setattr(operating, "_now", lambda: clock[0])
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(), memory_path=db)
    clock[0] = "2026-12-19T10:14:00+00:00"
    RoleClient(_Client(_reply(100, 10)), SETUP, tally).chat(_messages())
    tally.at("run1")
    clock[0] = "2026-12-19T10:20:00+00:00"
    tally.set_tuning("token1", tmp_path / "prompt-answers.db")

    conn = sqlite3.connect(db)
    found = conn.execute("SELECT created_at, tuning_run FROM operating_runs").fetchall()
    conn.close()
    assert found == [("2026-12-19T10:00:00+00:00", "token1")]


def test_each_call_is_written_as_it_lands_once_the_run_has_an_id(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(HarnessPrice.free()), memory_path=db)
    tally.at("run1")
    tally.iteration(1)
    coder = RoleClient(_Client(_reply(10, 1), _reply(20, 2)), CODER, tally)

    coder.chat(_messages())
    assert _usage_rows(db) == [("run1", 1, CODER, MODEL, 1, 0, 0, 10, 1, 0, 0, 0.0)]
    coder.chat(_messages())
    assert _usage_rows(db) == [("run1", 1, CODER, MODEL, 2, 0, 0, 30, 3, 0, 0, 0.0)]


def test_an_unpriced_harness_writes_no_dollars(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(HarnessPrice.unpriced("regional host")), memory_path=db)
    tally.at("run1")
    RoleClient(_Client(_reply(10, 1)), SETUP, tally).chat(_messages())

    assert _usage_rows(db)[0][-1] is None


def test_the_same_totals_written_twice_are_one_row(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    store = OperatingStore(db)
    row = operating.UsageRow(1, CODER, MODEL, operating.CallCounts(calls=3, tokens_in=30, usd=0.5))

    assert store.write("run1", (_harness(), "2026-12-19T00:00:00+00:00"), [row])
    assert store.write("run1", (_harness(), "2026-12-19T00:00:00+00:00"), [row])

    assert _usage_rows(db) == [("run1", 1, CODER, MODEL, 3, 0, 0, 30, 0, 0, 0, 0.5)]
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM operating_runs").fetchone() == (1,)
    conn.close()


def test_a_locked_db_never_fails_a_call_and_catches_up_on_the_next_write(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(), store=OperatingStore(db, timeout=0.05))
    tally.at("run1")
    tally.iteration(1)
    first, second = _reply(10, 1), _reply(20, 2)
    coder = RoleClient(_Client(first, second), CODER, tally)

    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        assert coder.chat(_messages()) is first
        assert not tally.flush()
        assert holder.execute("SELECT COUNT(*) FROM operating_usage").fetchone() == (0,)
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    assert coder.chat(_messages()) is second
    assert _usage_rows(db) == [
        (
            "run1",
            1,
            CODER,
            MODEL,
            2,
            0,
            0,
            30,
            3,
            0,
            0,
            pytest.approx(per_call_usd(30, 3, 0.4, 1.6)),
        )
    ]


def test_a_write_behind_a_busy_db_gives_up_within_the_stores_own_wait(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    store = OperatingStore(db, timeout=0.05)
    assert store.write("run1", None, [])
    row = operating.UsageRow(1, CODER, MODEL, operating.CallCounts(calls=1, tokens_in=10))
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    started = time.monotonic()
    try:
        assert not store.write("run1", None, [row])
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    assert time.monotonic() - started < 2.0


def test_a_busy_db_holds_a_call_and_a_stop_up_for_about_a_second(tmp_path: Path) -> None:
    """The waits the product ships with, not a test's own: a call's write and a hard
    stop's record of the run's end each give up on a held db in about a second."""
    db = tmp_path / "memory.db"
    memory = SqliteMemory(db)
    run_id = memory.start_run("churn", _result(0.5))
    tally = OperatingTally(_harness(), memory_path=db)
    tally.at(run_id)
    answer = _reply(10, 1)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        started = time.monotonic()
        assert RoleClient(_Client(answer), CODER, tally).chat(_messages()) is answer
        call = time.monotonic() - started
        started = time.monotonic()
        assert record_stop(db, run_id, "stopped-by-user") is False
        stop = time.monotonic() - started
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    memory.close()

    assert call < 3.0
    assert stop < 3.0


def test_a_write_refused_at_its_commit_gives_the_db_back(tmp_path: Path) -> None:
    """A reader holds the db while a call's row is written: the write gets as far as its
    commit, is refused, and must let go of the db, or the run's own memory could never
    write to it again."""
    db = tmp_path / "memory.db"
    memory = SqliteMemory(db)
    run_id = memory.start_run("churn", _result(0.5))
    tally = OperatingTally(_harness(), store=OperatingStore(db, timeout=0.05))
    tally.at(run_id)
    reader = sqlite3.connect(db, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM runs").fetchall()
    try:
        RoleClient(_Client(_reply(10, 1)), CODER, tally).chat(_messages())
        assert not tally.flush()
    finally:
        reader.execute("COMMIT")
        reader.close()

    other = sqlite3.connect(db, timeout=0, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    other.execute("ROLLBACK")
    other.close()
    memory.finish_run(run_id, "patience")
    memory.close()
    assert tally.flush()
    assert _usage_rows(db)[0][4] == 1


class _CutOff(OperatingStore):
    """A store whose next write a Ctrl-C cuts off part way: the transaction it opened is
    rolled back, and the KeyboardInterrupt goes on past `write`, which catches Exception
    only."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.armed = False

    def write(self, run_id: str, run: Any, rows: Any) -> bool:
        if self.armed:
            self.armed = False
            conn = self._connection()
            with conn:
                conn.execute("SELECT COUNT(*) FROM operating_usage")
                raise KeyboardInterrupt
        return super().write(run_id, run, rows)


def test_a_write_a_ctrl_c_cut_off_goes_out_with_the_next_write(tmp_path: Path) -> None:
    """The reply is lost to the role, as a Ctrl-C does, but the call was counted, so its
    row waits for the next write, the flush at the end of the run."""
    db = tmp_path / "memory.db"
    store = _CutOff(db)
    tally = OperatingTally(_harness(), store=store)
    tally.at("run1")
    tally.iteration(1)
    coder = RoleClient(_Client(_reply(10, 1), _reply(20, 2)), CODER, tally)
    coder.chat(_messages())
    store.armed = True

    with pytest.raises(KeyboardInterrupt):
        coder.chat(_messages())

    assert _usage_rows(db)[0][4] == 1
    tally.close()
    assert _usage_rows(db)[0][4:9] == (2, 0, 0, 30, 3)


@contextlib.contextmanager
def _a_ctrl_c_before(code: CodeType, line: int) -> Generator[None, None, None]:
    """Raises KeyboardInterrupt once, as ``line`` of ``code`` is about to run."""
    landed = False

    def on_line(frame: FrameType, event: str, arg: object) -> Any:
        nonlocal landed
        if event == "line" and frame.f_lineno == line and not landed:
            landed = True
            raise KeyboardInterrupt
        return on_line

    def on_call(frame: FrameType, event: str, arg: object) -> Any:
        return on_line if frame.f_code is code else None

    before = sys.gettrace()
    sys.settrace(on_call)
    try:
        yield
    finally:
        sys.settrace(before)


@pytest.mark.parametrize("cut", ["a count", "the run id"])
def test_a_ctrl_c_at_any_line_of_a_count_or_of_the_run_id_loses_no_counted_call(
    tmp_path: Path, cut: str
) -> None:
    """A Ctrl-C can land between any two lines. A call's row is marked to be written
    before the call is counted, and a run has its id only once its row and its earlier
    calls are marked: wherever the Ctrl-C lands, the close writes every call the end line
    counts, and a run left with no id says and writes nothing."""
    code = (OperatingTally.record if cut == "a count" else OperatingTally.at).__code__
    lines = sorted({at for _, _, at in code.co_lines() if at and at > code.co_firstlineno})
    usage = _reply(10, 1).usage
    assert len(lines) > 4
    for line in lines:
        db = tmp_path / f"{line}.db"
        tally = OperatingTally(_harness(), memory_path=db)
        tally.record(LINKER, MODEL, usage, 1.0)
        if cut == "a count":
            tally.at("run1")
            tally.iteration(1)
        with _a_ctrl_c_before(code, line), contextlib.suppress(KeyboardInterrupt):
            if cut == "a count":
                tally.record(SUPERVISOR, MODEL, usage, 1.0)
            else:
                tally.at("run1")
        tally.close()

        if tally.run_id is None:
            assert not db.exists(), line
            continue
        assert db.exists(), line
        counted = [
            (row.iteration, row.role, row.counts.calls, row.counts.tokens_in)
            for row in tally.rows()
            if row.counts.calls
        ]
        written = [(row[1], row[2], row[4], row[7]) for row in _usage_rows(db) if row[4]]
        assert written == counted, line
        conn = sqlite3.connect(db)
        assert conn.execute("SELECT run_id FROM operating_runs").fetchall() == [("run1",)], line
        conn.close()


def test_a_stop_that_lands_inside_a_write_writes_its_rows_before_the_process_ends(
    tmp_path: Path,
) -> None:
    """A second Ctrl-C runs the stop from a signal handler inside a write on the thread
    that is writing, and os._exit then ends the process before that write can finish: the
    stop's flush must write the rows that write held, and never wait on it."""
    db = tmp_path / "memory.db"
    at_the_exit: list[list[tuple[Any, ...]]] = []
    ended: list[bool] = []

    class _Ended(BaseException):
        pass

    class _Landing(OperatingStore):
        armed = False

        def write(self, run_id: str, run: Any, rows: Any) -> bool:
            if _Landing.armed:
                _Landing.armed = False
                tally.flush()
                at_the_exit.append(_usage_rows(db))
                raise _Ended
            return super().write(run_id, run, rows)

    tally = OperatingTally(_harness(), store=_Landing(db))

    def stopped_inside_a_write() -> None:
        tally.at("run1")
        tally.iteration(1)
        coder = RoleClient(_Client(_reply(10, 1), _reply(20, 2)), CODER, tally)
        coder.chat(_messages())
        _Landing.armed = True
        try:
            coder.chat(_messages())
        except _Ended:
            ended.append(True)

    worker = threading.Thread(target=stopped_inside_a_write, daemon=True)
    worker.start()
    worker.join(5)

    assert not worker.is_alive()
    assert ended == [True]
    assert [[row[4:9] for row in rows] for rows in at_the_exit] == [[(2, 0, 0, 30, 3)]]


def test_a_run_row_the_db_refused_goes_out_with_the_next_write(tmp_path: Path) -> None:
    """A db busy as the run starts refuses the run's own row with the rest; the next write
    carries it, so `iterate cost` finds the harness and its price."""
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(), store=OperatingStore(db, timeout=0.05))
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        tally.at("run1")
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    tally.iteration(1)

    RoleClient(_Client(_reply(10, 1)), CODER, tally).chat(_messages())

    conn = sqlite3.connect(db)
    found = conn.execute("SELECT run_id, model, price_state, usd_per_1m_in FROM operating_runs")
    assert found.fetchall() == [("run1", MODEL, "priced", 0.40)]
    conn.close()
    assert _usage_rows(db)[0][4] == 1


def test_two_writes_at_once_land_in_the_order_their_totals_were_taken(tmp_path: Path) -> None:
    """The loop thread's write is held between its snapshot and its commit while the chat
    thread writes a newer total: the newer one lands last, so the db never falls behind
    what the end line said."""
    db = tmp_path / "memory.db"
    inside, release, later = threading.Event(), threading.Event(), threading.Event()

    class _Held(OperatingStore):
        def write(self, run_id: str, run: Any, rows: Any) -> bool:
            if run is None and not inside.is_set():
                inside.set()
                release.wait(5)
                return super().write(run_id, run, rows)
            wrote = super().write(run_id, run, rows)
            if run is None:
                later.set()
            return wrote

    tally = OperatingTally(_harness(), store=_Held(db))
    tally.at("run1")
    tally.iteration(1)
    usage = _reply(10, 1).usage
    first = threading.Thread(target=lambda: tally.record(CODER, MODEL, usage, 1.0))
    first.start()
    assert inside.wait(5)
    second = threading.Thread(target=lambda: tally.record(CODER, MODEL, usage, 1.0))
    second.start()
    later.wait(0.5)
    release.set()
    first.join(5)
    second.join(5)

    assert tally.totals().calls == 2
    assert _usage_rows(db)[0][4] == 2


def test_a_flush_from_another_thread_writes_on_a_connection_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    made: list[int] = []
    connect = sqlite3.connect

    def counted(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        made.append(threading.get_ident())
        return connect(*args, **kwargs)

    monkeypatch.setattr(operating.sqlite3, "connect", counted)
    tally = OperatingTally(_harness(), store=OperatingStore(db, timeout=0.05))
    tally.at("run1")
    RoleClient(_Client(_reply(10, 1)), SUPERVISOR, tally).chat(_messages())
    holder = connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    RoleClient(_Client(_reply(20, 2)), SUPERVISOR, tally).chat(_messages())
    holder.execute("ROLLBACK")
    holder.close()

    flushed: list[bool] = []
    stop = threading.Thread(target=lambda: flushed.append(tally.flush()), name="iterate-chat")
    stop.start()
    stop.join()

    assert flushed == [True]
    assert len(made) == 2
    assert made[0] == threading.get_ident()
    assert made[1] != made[0]
    assert _usage_rows(db)[0][4] == 2


def test_the_operating_tables_break_no_older_iterate(tmp_path: Path) -> None:
    """Every column is nullable or has a default, and today's reader of experiments
    still reads the db."""
    db = tmp_path / "memory.db"
    memory = SqliteMemory(db)
    run_id = memory.start_run("churn", _result(0.5))
    memory.record(run_id, _experiment(1, 0.6, run_id=run_id))
    tally = OperatingTally(_harness(), memory_path=db)
    tally.at(run_id)
    RoleClient(_Client(_reply(10, 1)), CODER, tally).chat(_messages())

    assert [e.iteration for e in memory.history("churn")] == [1]
    memory.close()
    conn = sqlite3.connect(db)
    for table in ("operating_runs", "operating_usage"):
        for _, name, _, notnull, default, _ in conn.execute(f"PRAGMA table_info({table})"):
            assert not notnull or default is not None, (table, name)
    keys = [row[1] for row in conn.execute("PRAGMA table_info(operating_usage)") if row[5]]
    conn.close()
    assert keys == ["run_id", "iteration", "role", "model"]


def test_tuning_facts_set_after_the_run_starts_reach_its_row(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(), memory_path=db)
    tally.at("run1")
    tally.set_tuning("token1", tmp_path / "prompt-answers.db")

    conn = sqlite3.connect(db)
    found = conn.execute("SELECT tuning_run, answer_cache FROM operating_runs").fetchone()
    conn.close()
    assert found == ("token1", str(tmp_path / "prompt-answers.db"))


def test_a_tally_with_no_db_counts_in_memory_only() -> None:
    tally = OperatingTally(_harness())
    tally.at("run1")
    RoleClient(_Client(_reply(10, 1)), CODER, tally).chat(_messages())

    assert tally.flush()
    assert tally.run_id == "run1"
    assert tally.totals().calls == 1


# ─── The price read at run start ─────────────────────────────────────────────


def _never(provider: str, model: str) -> Host:
    raise AssertionError(f"read {provider} {model}")


def _page(provider: str, model: str) -> Host:
    return Host(
        cloud=provider,
        name=model,
        kind="api",
        usd_per_1m_in=0.40,
        usd_per_1m_out=1.60,
        source="https://developers.openai.com/api/docs/pricing.md",
        read_on="2026-12-19",
    )


@pytest.mark.parametrize(
    ("backend", "address"),
    [
        ("ollama", "http://localhost:11434"),
        ("ollama", "https://ollama.example.com"),
        ("openai-compatible", "http://192.168.1.20:8000/v1"),
        ("vllm", "http://localhost:8000/v1"),
    ],
)
def test_a_free_harness_reads_nothing_and_prints_nothing(backend: str, address: str) -> None:
    price, line = harness_price(backend, "gemma4:12b", address, read=_never)

    assert price == HarnessPrice.free()
    assert price.reason == "no API fees"
    assert line is None


def test_a_paid_harness_is_priced_from_its_page() -> None:
    asked: list[tuple[str, str]] = []

    def read(provider: str, model: str) -> Host:
        asked.append((provider, model))
        return _page(provider, model)

    price, line = harness_price("openai-compatible", MODEL, "https://api.openai.com/v1", read=read)

    assert asked == [("openai", MODEL)]
    assert price == HarnessPrice.priced(
        0.40, 1.60, source="https://developers.openai.com/api/docs/pricing.md", read_on="2026-12-19"
    )
    assert line == (
        "harness price: gpt-4.1-mini on openai, $0.4 in and $1.6 out per million tokens, read "
        "live from https://developers.openai.com/api/docs/pricing.md"
    )


def test_a_regional_host_has_no_price_and_reads_no_page() -> None:
    price, line = harness_price("openai", MODEL, "https://eu.api.openai.com/v1", read=_never)

    assert price.state == "unpriced"
    assert "eu.api.openai.com" in (price.reason or "")
    assert line is not None
    assert line.startswith(f"harness price: no live price for {MODEL} on openai (its page prices")


def test_the_harness_and_the_model_under_test_refuse_a_regional_host_in_the_same_words() -> None:
    """One rule prices both: the harness's start line and the model under test's give a
    regional host the same reason, and the public host or no address has none."""
    from iterate import cli as cli_module
    from iterate.llm import factory

    eu = "https://eu.api.openai.com/v1"
    price, _ = harness_price("openai", MODEL, eu, read=_never)
    row, why = cli_module._live_price(
        factory.Provider("openai", base_url=eu, api_key="k"), MODEL, task="t"
    )

    assert row is None
    assert price.reason == str(why) == api_prices.unpriced_address("openai", eu)
    assert api_prices.unpriced_address("openai", "https://api.openai.com/v1") is None
    assert api_prices.unpriced_address("openai", None) is None


def test_a_page_that_does_not_list_the_model_leaves_it_unpriced() -> None:
    def read(provider: str, model: str) -> Host:
        raise api_prices.NotListed(f"{model} is not listed on the page")

    price, line = harness_price("groq", "made-up", None, read=read)

    assert price == HarnessPrice.unpriced("made-up is not listed on the page")
    assert line == (
        "harness price: no live price for made-up on groq (made-up is not listed on the page); "
        "its calls and tokens are counted, with no dollars"
    )


def test_any_failure_reading_the_price_never_stops_the_run() -> None:
    def read(provider: str, model: str) -> Host:
        raise OSError("no route to host")

    price, line = harness_price("openai", MODEL, "https://api.openai.com/v1", read=read)

    assert price.state == "unpriced"
    assert "no route to host" in (price.reason or "")
    assert line is not None


@pytest.mark.parametrize(
    "error",
    [
        ValueError("could not convert string to float: 'n/a'"),
        KeyError("usd_per_1m_in"),
        IndexError("list index out of range"),
    ],
)
def test_a_price_page_that_breaks_the_reader_leaves_the_harness_unpriced(
    error: Exception,
) -> None:
    """A page whose layout changed can break the reader with any error, not only a
    NoLivePrice or a network one; the run goes on unpriced, with one line saying why."""

    def read(provider: str, model: str) -> Host:
        raise error

    price, line = harness_price("openai", MODEL, "https://api.openai.com/v1", read=read)

    reason = f"the price could not be read ({type(error).__name__}: {error})"
    assert price == HarnessPrice.unpriced(reason)
    assert line == (
        f"harness price: no live price for {MODEL} on openai ({reason}); its calls and tokens "
        "are counted, with no dollars"
    )


def test_a_server_with_no_price_page_is_unpriced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the product's own reader, which fetches nothing for a provider with no
    page."""
    monkeypatch.setattr(api_prices, "_fetch", _never)

    price, _ = harness_price("vllm", "llama", "https://gpu.example.com/v1", read=read_live)

    assert price == HarnessPrice.unpriced("vllm has no price page iterate reads")


def test_the_harness_is_named_by_the_provider_its_address_adds_up_to() -> None:
    found = Harness.of("openai-compatible", MODEL, "https://api.openai.com/v1", think=True)

    assert (found.backend, found.provider, found.think) == ("openai-compatible", "openai", True)
    assert found.price.state == "unpriced"


# ─── Reading a run back ──────────────────────────────────────────────────────


def _result(score: float, *, cost: float | None = None, eid: str = "base") -> ExperimentResult:
    return ExperimentResult(
        experiment_id=eid,
        metrics=Metrics(values={"f1": score}, primary="f1", direction="maximize"),
        cost_usd=cost,
    )


def _experiment(
    iteration: int, score: float, *, run_id: str, cost: float | None = None, model: str = "lightgbm"
) -> Experiment:
    eid = f"{run_id[:4]}-{iteration}-{uuid.uuid4().hex[:6]}"
    return Experiment(
        id=eid,
        candidate=Candidate(description=f"try {model}", changes={"model": model}, rationale="r"),
        target="churn",
        hypothesis="h",
        status="completed",
        iteration=iteration,
        result=_result(score, cost=cost, eid=eid),
    )


def _session_experiment() -> Experiment:
    cells = [
        {
            "code": "model.fit(X, y)",
            "stdout": "Validation f1: 0.61",
            "error": None,
            "source": "agent",
            "outputs": [],
        }
    ]
    return Experiment(
        candidate=Candidate(description="a session", changes={"cells": cells}, rationale="r"),
        target="churn",
        hypothesis="h",
        status="completed",
        iteration=1,
        result=_result(0.61, eid="e1"),
    )


def _add_run(
    db: Path,
    run_id: str,
    started_at: str,
    *,
    finished: str | None = "2026-12-19T10:30:00+00:00",
    stopped: str | None = "patience",
) -> None:
    SqliteMemory(db).close()
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO runs (id, target_name, baseline_json, started_at, finished_at, "
        "stopped_because) VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, "churn", _result(0.5).model_dump_json(), started_at, finished, stopped),
    )
    conn.commit()
    conn.close()


def _recorded_run(db: Path, run_id: str, started_at: str, **run: Any) -> None:
    """A run of two experiments, a pass whose Supervisor failed, and the harness's
    calls: three before the loop, then each pass's."""
    _add_run(db, run_id, started_at, **run)
    memory = SqliteMemory(db)
    memory.record(run_id, _experiment(1, 0.7542, run_id=run_id, cost=0.15))
    memory.record_proposer_failure(run_id, 2, "supervisor", "no plan")
    memory.record(run_id, _experiment(3, 0.7601, run_id=run_id, cost=0.11))
    memory.close()
    tally = OperatingTally(_harness(), memory_path=db)
    RoleClient(_Client(_reply(500, 100, cached=250)), SETUP, tally).chat(_messages())
    tally.at(run_id)
    for iteration, role, tokens_in in (
        (1, RESEARCHER, 1_000),
        (1, SUPERVISOR, 2_000),
        (1, CODER, 30_000),
        (1, CODER, 40_000),
        (1, SUMMARIZER, 3_000),
        (2, SUPERVISOR, 2_500),
        (3, SUPERVISOR, 2_200),
        (3, CODER, 50_000),
        (3, CRITIC, 4_000),
    ):
        tally.iteration(iteration)
        RoleClient(_Client(_reply(tokens_in, 100, cached=tokens_in // 2)), role, tally).chat(
            _messages()
        )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_latest_run_is_read_with_its_harness_its_rows_and_its_experiments(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    _recorded_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")
    _recorded_run(db, "b" * 32, "2026-12-19T10:00:00+00:00")
    _add_run(db, "c" * 32, "2026-12-17T10:00:00+00:00")

    found = read_run(db)

    assert isinstance(found, RunCost)
    assert (found.run_id, found.short_id, found.target) == ("b" * 32, "b" * 8, "churn")
    assert (found.metric, found.baseline_score) == ("f1", 0.5)
    assert (found.stopped_because, found.in_progress, found.other_runs) == ("patience", False, 2)
    assert found.recorded
    assert found.operating is not None
    assert (found.operating.provider, found.operating.model) == ("openai", MODEL)
    assert (found.operating.usd_per_1m_in, found.operating.price_read_on) == (0.40, "2026-12-19")
    total = found.total()
    assert (total.calls, total.tokens_in, total.tokens_out) == (10, 135_200, 1_000)
    assert total.tokens_cached == 67_600
    assert total.usd == pytest.approx(per_call_usd(135_200, 1_000, 0.40, 1.60))
    assert [(e.iteration, e.score, e.cost_usd, e.model) for e in found.experiments] == [
        (1, 0.7542, 0.15, "lightgbm"),
        (3, 0.7601, 0.11, "lightgbm"),
    ]


def _counted_from(db: Path, run_id: str, created_at: str) -> None:
    """The operating row of a run whose command began counting at ``created_at``."""
    store = OperatingStore(db)
    assert store.write(run_id, (_harness(), created_at), [])
    store.close()


def test_the_other_runs_are_listed_newest_first_each_with_when_it_started(
    tmp_path: Path,
) -> None:
    """A run that recorded the harness's calls started when its command began counting
    them, before its loop; a run made before that started when its loop did."""
    db = tmp_path / "memory.db"
    _add_run(db, "b" * 32, "2026-12-18T10:00:00+00:00")
    _add_run(db, "a" * 32, "2026-12-17T10:00:00+00:00")
    _add_run(db, "c" * 32, "2026-12-19T10:00:00+00:00")
    _counted_from(db, "b" * 32, "2026-12-18T09:46:00+00:00")
    _counted_from(db, "c" * 32, "2026-12-19T09:51:00+00:00")

    latest = read_run(db)
    oldest = read_run(db, "a")

    assert isinstance(latest, RunCost)
    assert (latest.run_id, latest.began_at) == ("c" * 32, "2026-12-19T09:51:00+00:00")
    assert latest.started_at == "2026-12-19T10:00:00+00:00"
    assert [(other.run_id, other.target, other.started_at) for other in latest.others] == [
        ("b" * 32, "churn", "2026-12-18T09:46:00+00:00"),
        ("a" * 32, "churn", "2026-12-17T10:00:00+00:00"),
    ]
    assert latest.other_runs == 2
    assert isinstance(oldest, RunCost)
    assert oldest.began_at == oldest.started_at == "2026-12-17T10:00:00+00:00"
    assert [other.run_id for other in oldest.others] == ["c" * 32, "b" * 32]


def test_the_latest_run_is_the_one_whose_loop_started_last(tmp_path: Path) -> None:
    """Which run is the latest, and the order of the others, go by when each loop started,
    whenever its command began counting."""
    db = tmp_path / "memory.db"
    _add_run(db, "a" * 32, "2026-12-19T10:00:00+00:00")
    _add_run(db, "b" * 32, "2026-12-19T10:20:00+00:00")
    _add_run(db, "c" * 32, "2026-12-19T10:10:00+00:00")
    _counted_from(db, "b" * 32, "2026-12-19T09:50:00+00:00")

    found = read_run(db)

    assert isinstance(found, RunCost)
    assert found.run_id == "b" * 32
    assert [other.run_id for other in found.others] == ["c" * 32, "a" * 32]


def test_a_db_with_one_run_has_no_other_runs(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _add_run(db, "a" * 32, "2026-12-19T10:00:00+00:00")

    found = read_run(db)

    assert isinstance(found, RunCost)
    assert (found.others, found.other_runs) == ((), 0)


def test_the_split_by_role_and_by_experiment(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _recorded_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")

    found = read_run(db)

    assert isinstance(found, RunCost)
    roles = [(role, counts.calls) for role, counts in found.by_role()]
    assert roles == [
        (CODER, 3),
        (SUPERVISOR, 3),
        (CRITIC, 1),
        (SUMMARIZER, 1),
        (RESEARCHER, 1),
        (SETUP, 1),
    ]
    passes = found.by_iteration()
    assert [p.iteration for p in passes] == [0, 1, 2, 3]
    assert passes[0].roles == ((SETUP, 1),)
    assert passes[1].roles == ((RESEARCHER, 1), (SUPERVISOR, 1), (CODER, 2), (SUMMARIZER, 1))
    assert passes[1].counts.calls == 5
    assert [e.score for e in passes[1].experiments] == [0.7542]
    assert passes[2].experiments == ()
    assert [(f.who, f.error) for f in passes[2].failures] == [("supervisor", "no plan")]
    assert passes[3].roles == ((SUPERVISOR, 1), (CODER, 1), (CRITIC, 1))
    assert passes[1].counts.usd == pytest.approx(per_call_usd(76_000, 500, 0.40, 1.60))


def test_a_run_made_before_day_11_is_not_recorded_never_zero(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _add_run(db, "d" * 32, "2026-09-21T10:00:00+00:00")
    memory = SqliteMemory(db)
    memory.record("d" * 32, _experiment(1, 0.6, run_id="d" * 32))
    memory.close()

    found = read_run(db)

    assert isinstance(found, RunCost)
    assert found.operating is None
    assert found.usage == ()
    assert not found.recorded
    assert found.total().usd is None
    assert [e.cost_usd for e in found.experiments] == [None]


def test_an_id_start_reads_the_one_run_it_fits(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _add_run(db, "abcd1111" + "0" * 24, "2026-12-18T10:00:00+00:00")
    _add_run(db, "abcd2222" + "0" * 24, "2026-12-19T10:00:00+00:00")

    found = read_run(db, "ABCD1")
    exact = read_run(db, "abcd2222" + "0" * 24)

    assert isinstance(found, RunCost)
    assert found.run_id.startswith("abcd1111")
    assert isinstance(exact, RunCost)
    assert exact.run_id.startswith("abcd2222")


def test_an_id_start_two_runs_share_lists_them(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _add_run(db, "abcd1111" + "0" * 24, "2026-12-18T10:00:00+00:00")
    _add_run(db, "abcd2222" + "0" * 24, "2026-12-19T10:00:00+00:00")

    _counted_from(db, "abcd2222" + "0" * 24, "2026-12-19T09:48:00+00:00")

    found = read_run(db, "abcd")

    assert isinstance(found, CostError)
    assert found.kind == "ambiguous"
    assert [c.run_id[:8] for c in found.candidates] == ["abcd1111", "abcd2222"]
    assert [c.target for c in found.candidates] == ["churn", "churn"]
    assert [c.started_at for c in found.candidates] == [
        "2026-12-18T10:00:00+00:00",
        "2026-12-19T09:48:00+00:00",
    ]


def test_an_unknown_id(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _add_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")

    found = read_run(db, "ffff")

    assert isinstance(found, CostError)
    assert found.kind == "unknown"
    assert "ffff" in found.message


def test_a_missing_file_is_said_and_no_file_is_made(tmp_path: Path) -> None:
    db = tmp_path / ".iterate" / "memory.db"

    found = read_run(db)

    assert isinstance(found, CostError)
    assert found.kind == "missing"
    assert str(db) in found.message
    assert not db.exists()
    assert not db.parent.exists()
    assert list(tmp_path.iterdir()) == []


def test_a_db_with_no_runs(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    SqliteMemory(db).close()

    found = read_run(db)

    assert isinstance(found, CostError)
    assert found.kind == "no_runs"


@pytest.mark.parametrize("content", [b"", b"not a database at all, just text" * 40])
def test_a_file_that_is_not_a_memory_db(tmp_path: Path, content: bytes) -> None:
    db = tmp_path / "memory.db"
    db.write_bytes(content)

    found = read_run(db)

    assert isinstance(found, CostError)
    assert found.kind == "unreadable"


def test_a_run_in_progress_shows_what_has_landed(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _recorded_run(db, "e" * 32, "2026-12-19T10:00:00+00:00", finished=None, stopped=None)

    found = read_run(db)

    assert isinstance(found, RunCost)
    assert found.in_progress
    assert found.stopped_because is None
    assert found.total().calls == 10


def test_an_archived_db_reads_the_same(tmp_path: Path) -> None:
    db = tmp_path / "memory.20261219-101500.bak.db"
    _recorded_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")

    found = read_run(db)

    assert isinstance(found, RunCost)
    assert found.total().calls == 10


def test_reading_leaves_the_db_byte_for_byte_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _recorded_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")
    before = (_sha(db), db.stat().st_mtime_ns, sorted(p.name for p in tmp_path.iterdir()))

    for asked in (None, "a", "zzz"):
        read_run(db, asked)
    read_tuning(db, "token")

    after = (_sha(db), db.stat().st_mtime_ns, sorted(p.name for p in tmp_path.iterdir()))
    assert after == before


def test_a_db_a_run_is_writing_to_says_so(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _add_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        found = read_run(db, timeout=0.05)
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    assert isinstance(found, CostError)
    assert found.kind == "busy"


# ─── Reading a run's tuning spend ────────────────────────────────────────────

# Each era's two ledger tables, as the evidence dbs of that day hold them.
_DAY7_RUNS = (
    "CREATE TABLE tuning_runs (run TEXT PRIMARY KEY, provider TEXT, model TEXT, "
    "usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, budget_usd REAL, "
    "cap_usd REAL, reserve_usd REAL NOT NULL DEFAULT 0, call_usd REAL, host_pid INTEGER, "
    "opened_at REAL, closed_at REAL, stopped_code TEXT, stopped_why TEXT{more})"
)
_DAY7_SPEND = (
    "CREATE TABLE tuning_spend (run TEXT NOT NULL, scope TEXT NOT NULL, model TEXT NOT NULL, "
    "requests INTEGER NOT NULL, prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER "
    "NOT NULL, usd REAL{more}, PRIMARY KEY (run, scope, model)) WITHOUT ROWID"
)
_DAY9_PRICES = (
    "CREATE TABLE tuning_prices (run TEXT NOT NULL, scope TEXT NOT NULL, model TEXT NOT NULL, "
    "provider TEXT, usd_per_1m_in REAL, usd_per_1m_out REAL, prices_read_on TEXT, free INTEGER "
    "NOT NULL DEFAULT 0, max_tokens INTEGER, in_factor REAL{more}, PRIMARY KEY (run, scope, "
    "model)) WITHOUT ROWID"
)
_ERAS = {
    "day7": (_DAY7_RUNS.format(more=""), _DAY7_SPEND.format(more=""), None),
    "day8": (
        _DAY7_RUNS.format(more=", max_tokens INTEGER, in_factor REAL"),
        _DAY7_SPEND.format(more=""),
        None,
    ),
    "day9": (
        _DAY7_RUNS.format(more=", max_tokens INTEGER, in_factor REAL, scope TEXT"),
        _DAY7_SPEND.format(more=""),
        _DAY9_PRICES.format(more=""),
    ),
    "day10c": (
        _DAY7_RUNS.format(
            more=", max_tokens INTEGER, in_factor REAL, fast_rate REAL, "
            "usd_per_1m_cache_write REAL, mark_requests INTEGER, mark_usd REAL, scope TEXT"
        ),
        _DAY7_SPEND.format(more=", thinking_tokens INTEGER NOT NULL DEFAULT 0"),
        _DAY9_PRICES.format(more=", fast_rate REAL, usd_per_1m_cache_write REAL"),
    ),
}


def _cache(
    path: Path,
    era: str,
    runs: list[dict[str, Any]],
    spend: list[dict[str, Any]],
    prices: list[dict[str, Any]] | None = None,
) -> Path:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, answer TEXT NOT NULL)")
    for table in _ERAS[era]:
        if table is not None:
            conn.execute(table)
    for name, rows in (
        ("tuning_runs", runs),
        ("tuning_spend", spend),
        ("tuning_prices", prices or []),
    ):
        for row in rows:
            conn.execute(
                f"INSERT INTO {name} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                tuple(row.values()),
            )
    conn.commit()
    conn.close()
    return path


def test_a_gone_answer_cache(tmp_path: Path) -> None:
    found = read_tuning(tmp_path / "prompt-answers.db", "token")

    assert isinstance(found, TuningUnread)
    assert found.kind == "gone"
    assert not (tmp_path / "prompt-answers.db").exists()


def test_an_answer_cache_from_before_day_7_has_no_ledger(tmp_path: Path) -> None:
    path = tmp_path / "prompt-answers.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, answer TEXT NOT NULL)")
    conn.close()

    found = read_tuning(path, "token")

    assert isinstance(found, TuningUnread)
    assert found.kind == "no_ledger"


def test_an_answer_cache_that_is_no_database_cannot_be_read(tmp_path: Path) -> None:
    path = tmp_path / "prompt-answers.db"
    path.write_bytes(b"not a database at all, just text " * 40)

    found = read_tuning(path, "token")

    assert isinstance(found, TuningUnread)
    assert found.kind == "unreadable"
    assert found.message.startswith(f"the answer cache at {path} cannot be read (")
    assert path.read_bytes() == b"not a database at all, just text " * 40


def test_day_7_an_ollama_run_has_no_api_fees(tmp_path: Path) -> None:
    run = "7f29656e52e6446ea611f9617e0ab303"
    path = _cache(
        tmp_path / "a.db",
        "day7",
        [{"run": run, "provider": "ollama", "model": "gemma4:12b", "closed_at": 1796634642.7}],
        [
            {
                "run": run,
                "scope": "ollama|localhost:11434",
                "model": "gemma4:12b",
                "requests": 769,
                "prompt_tokens": 123323,
                "completion_tokens": 11288,
                "usd": None,
            }
        ],
    )

    found = read_tuning(path, run)

    assert isinstance(found, TuningSpendRead)
    assert (found.provider, found.model, found.free, found.priced) == (
        "ollama",
        "gemma4:12b",
        True,
        False,
    )
    assert (found.calls, found.tokens_in, found.tokens_out) == (769, 123323, 11288)
    assert found.usd is None
    assert found.others == ()
    assert found.closed


def test_day_8_a_priced_run_with_a_budget(tmp_path: Path) -> None:
    run = "edd4da802e094b62aa0abb1301d134a3"
    path = _cache(
        tmp_path / "a.db",
        "day8",
        [
            {
                "run": run,
                "provider": "openai",
                "model": MODEL,
                "usd_per_1m_in": 0.4,
                "usd_per_1m_out": 1.6,
                "budget_usd": 3.0,
                "max_tokens": 64,
            }
        ],
        [
            {
                "run": run,
                "scope": "openai|api.openai.com/v1",
                "model": MODEL,
                "requests": 7900,
                "prompt_tokens": 1226806,
                "completion_tokens": 110600,
                "usd": 0.6676824,
            }
        ],
    )

    found = read_tuning(path, run)

    assert isinstance(found, TuningSpendRead)
    assert (found.free, found.priced, found.budget_usd) == (False, True, 3.0)
    assert found.usd == pytest.approx(0.6676824)
    assert found.total_usd == pytest.approx(0.6676824)
    assert found.calls == 7900
    assert not found.closed


def test_day_9_a_run_that_chose_its_model_splits_the_others_out(tmp_path: Path) -> None:
    run = "1ae6dae04196486da95723ceab0af64f"
    scope = "openai|api.openai.com/v1"
    path = _cache(
        tmp_path / "a.db",
        "day9",
        [
            {
                "run": run,
                "provider": "openai",
                "model": MODEL,
                "scope": scope,
                "usd_per_1m_in": 0.4,
                "usd_per_1m_out": 1.6,
                "budget_usd": 1.0,
            }
        ],
        [
            {
                "run": run,
                "scope": scope,
                "model": "gpt-4.1",
                "requests": 200,
                "prompt_tokens": 20244,
                "completion_tokens": 2800,
                "usd": 0.062888,
            },
            {
                "run": run,
                "scope": scope,
                "model": MODEL,
                "requests": 1380,
                "prompt_tokens": 184732,
                "completion_tokens": 19320,
                "usd": 0.1048048,
            },
            {
                "run": run,
                "scope": scope,
                "model": "gpt-4o-mini",
                "requests": 100,
                "prompt_tokens": 10088,
                "completion_tokens": 1400,
                "usd": 0.0023532,
            },
        ],
        [
            {
                "run": run,
                "scope": scope,
                "model": name,
                "provider": "openai",
                "usd_per_1m_in": usd_in,
                "usd_per_1m_out": usd_out,
                "free": 0,
            }
            for name, usd_in, usd_out in (
                ("gpt-4.1", 2.0, 8.0),
                (MODEL, 0.4, 1.6),
                ("gpt-4o-mini", 0.15, 0.6),
            )
        ],
    )

    found = read_tuning(path, run)

    assert isinstance(found, TuningSpendRead)
    assert [row.model for row in found.mine] == [MODEL]
    assert (found.calls, found.tokens_in, found.tokens_out) == (1380, 184732, 19320)
    assert found.usd == pytest.approx(0.1048048)
    assert (found.other_calls, len(found.others)) == (300, 2)
    assert found.other_usd == pytest.approx(0.0652412)
    assert found.total_usd == pytest.approx(0.1700460)


def test_day_10c_a_pinned_claude_run_with_thinking(tmp_path: Path) -> None:
    run = "2c4e1d85d29a4bf7b8babb6e4dd0dbee"
    path = _cache(
        tmp_path / "a.db",
        "day10c",
        [
            {
                "run": run,
                "provider": "anthropic",
                "model": "claude-haiku-5-5",
                "usd_per_1m_in": 0.1,
                "usd_per_1m_out": 0.5,
                "budget_usd": 2.0,
                "mark_requests": 1142,
                "mark_usd": 0.185,
            }
        ],
        [
            {
                "run": run,
                "scope": "anthropic|api.anthropic.com",
                "model": "claude-haiku-5-5",
                "requests": 2624,
                "prompt_tokens": 1578788,
                "completion_tokens": 514275,
                "usd": 0.4150163,
                "thinking_tokens": 389282,
            }
        ],
    )

    found = read_tuning(path, run)

    assert isinstance(found, TuningSpendRead)
    assert (found.calls, found.budget_usd) == (2624, 2.0)
    assert found.usd == pytest.approx(0.4150163)
    assert found.mine[0].tokens_thinking == 389282


def test_a_run_token_the_answer_cache_never_saw(tmp_path: Path) -> None:
    path = _cache(tmp_path / "a.db", "day10c", [], [])

    found = read_tuning(path, "token")

    assert isinstance(found, TuningUnread)
    assert found.kind == "not_found"


def test_the_tuning_read_matches_what_todays_ledger_counted(tmp_path: Path) -> None:
    path = tmp_path / "prompt-answers.db"
    run = uuid.uuid4().hex
    ledger = SpendLedger.open(
        AnswerCache(path),
        run,
        provider="openai",
        model=MODEL,
        usd_per_1m_in=0.4,
        usd_per_1m_out=1.6,
        prices_read_on="2026-12-19",
        budget_usd=2.0,
        cap_usd=2.0,
        reserve_usd=0.0,
        call_usd=None,
    )
    scope = "openai|api.openai.com/v1"
    for tokens_in, tokens_out in ((1_000, 20), (1_500, 30), (900, 12)):
        ledger.record(scope, MODEL, tokens_in, tokens_out, thinking_tokens=5)
    ledger.close()
    totals = ledger.totals()

    found = read_tuning(path, run)

    assert isinstance(found, TuningSpendRead)
    assert (found.calls, found.tokens_in, found.tokens_out) == (
        totals["requests"],
        totals["prompt_tokens"],
        totals["completion_tokens"],
    )
    assert found.usd == pytest.approx(totals["usd"])
    assert found.budget_usd == ledger.budget()
    assert found.closed


def test_the_readers_open_every_db_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    _recorded_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")
    cache = _cache(tmp_path / "a.db", "day10c", [{"run": "t", "provider": "ollama"}], [])
    opened: list[tuple[str, bool]] = []
    connect = sqlite3.connect

    def watched(where: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        opened.append((str(where), bool(kwargs.get("uri"))))
        return connect(where, *args, **kwargs)

    monkeypatch.setattr(operating.sqlite3, "connect", watched)

    assert isinstance(read_run(db), RunCost)
    assert isinstance(read_tuning(cache, "t"), TuningSpendRead)

    assert len(opened) == 2
    assert all(
        uri and where.startswith("file:") and where.endswith("?mode=ro") for where, uri in opened
    )


def test_a_db_in_a_folder_named_with_a_hash_is_read_and_no_file_is_made(tmp_path: Path) -> None:
    """In an address written by hand sqlite takes a # as the start of a fragment, and
    drops the rest of the path and the read-only mode with it."""
    folder = tmp_path / "runs #2"
    folder.mkdir()
    db = folder / "memory.db"
    _recorded_run(db, "a" * 32, "2026-12-18T10:00:00+00:00")
    cache = _cache(folder / "a.db", "day10c", [{"run": "t", "provider": "ollama"}], [])

    assert isinstance(read_run(db), RunCost)
    assert isinstance(read_tuning(cache, "t"), TuningSpendRead)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["runs #2"]
    assert sorted(path.name for path in folder.iterdir()) == ["a.db", "memory.db"]


def _scored_run(db: Path, price: HarnessPrice) -> RunCost:
    _add_run(db, "f" * 32, "2026-12-19T10:00:00+00:00")
    memory = SqliteMemory(db)
    switch = _experiment(2, 0.7, run_id="f" * 32)
    switch.candidate.changes.update(switch={"outcome": "stayed"}, critic_rejected=True)
    memory.record("f" * 32, switch)
    memory.record_proposer_failure("f" * 32, 3, "coder", "the kernel died")
    memory.close()
    tally = OperatingTally(_harness(price), memory_path=db)
    tally.at("f" * 32)
    tally.iteration(1)
    RoleClient(_Client(_reply(1_000, 10)), CODER, tally).chat(_messages())
    found = read_run(db)
    assert isinstance(found, RunCost)
    return found


def test_a_free_run_reads_no_api_fees_in_every_row(tmp_path: Path) -> None:
    found = _scored_run(tmp_path / "memory.db", HarnessPrice.free())

    assert found.price_state == "free"
    assert found.total().usd == pytest.approx(0.0)
    assert [(p.iteration, p.counts.calls, p.counts.usd) for p in found.by_iteration()] == [
        (0, 0, 0.0),
        (1, 1, 0.0),
        (2, 0, 0.0),
        (3, 0, 0.0),
    ]
    (switch,) = found.by_iteration()[2].experiments
    assert (switch.switch, switch.rejected) == (True, True)
    assert [(f.who, f.error) for f in found.by_iteration()[3].failures] == [
        ("coder", "the kernel died")
    ]


def test_a_try_that_broke_a_bar_reads_as_thrown_out(tmp_path: Path) -> None:
    from iterate.cli import _cost_pass

    db, run_id = tmp_path / "memory.db", "a-run-with-a-bar"
    _add_run(db, run_id, "2026-12-26T10:00:00+00:00")
    broke = _experiment(2, 0.7601, run_id=run_id)
    broke.candidate.changes["failed_eval"] = "finds clearly fewer with y = yes than the base"
    with contextlib.closing(SqliteMemory(db)) as memory:
        memory.record(run_id, _experiment(1, 0.7542, run_id=run_id))
        memory.record(run_id, broke)

    found = read_run(db)

    assert isinstance(found, RunCost)
    assert [(fact.score, fact.thrown_out, fact.rejected) for fact in found.experiments] == [
        (0.7542, False, False),
        (0.7601, True, False),
    ]
    _, *passes = found.by_iteration()
    assert [_cost_pass(each, width=1, live=False) for each in passes] == [
        ("  1  0.7542", []),
        ("  2  0.7601", ["thrown out"]),
    ]


def test_an_unpriced_run_reads_no_dollars_anywhere(tmp_path: Path) -> None:
    found = _scored_run(tmp_path / "memory.db", HarnessPrice.unpriced("regional host"))

    assert found.operating is not None
    assert (found.price_state, found.operating.price_reason) == ("unpriced", "regional host")
    assert found.total().usd is None
    assert [p.counts.usd for p in found.by_iteration()] == [None, None, None, None]
    assert found.by_role()[0][1].usd is None


def test_a_priced_iteration_with_no_calls_cost_nothing(tmp_path: Path) -> None:
    found = _scored_run(tmp_path / "memory.db", PRICED)

    assert [p.counts.usd for p in found.by_iteration()] == [
        0.0,
        pytest.approx(per_call_usd(1_000, 10, 0.4, 1.6)),
        0.0,
        0.0,
    ]


def test_a_chosen_model_that_made_no_call_is_counted_at_nothing(tmp_path: Path) -> None:
    run, scope = "run9", "openai|api.openai.com/v1"
    path = _cache(
        tmp_path / "a.db",
        "day9",
        [
            {
                "run": run,
                "provider": "openai",
                "model": MODEL,
                "scope": scope,
                "usd_per_1m_in": 0.4,
                "usd_per_1m_out": 1.6,
            }
        ],
        [
            {
                "run": run,
                "scope": scope,
                "model": "gpt-4.1",
                "requests": 2,
                "prompt_tokens": 20,
                "completion_tokens": 2,
                "usd": 0.001,
            }
        ],
        [
            {
                "run": run,
                "scope": scope,
                "model": MODEL,
                "provider": "openai",
                "usd_per_1m_in": 0.4,
                "usd_per_1m_out": 1.6,
                "free": 0,
            }
        ],
    )

    found = read_tuning(path, run)

    assert isinstance(found, TuningSpendRead)
    assert (found.mine, found.calls, found.usd) == ((), 0, 0.0)
    assert found.other_calls == 2


def test_a_priced_run_that_made_no_call_spent_nothing(tmp_path: Path) -> None:
    path = _cache(
        tmp_path / "a.db",
        "day8",
        [
            {
                "run": "r",
                "provider": "openai",
                "model": MODEL,
                "usd_per_1m_in": 0.4,
                "usd_per_1m_out": 1.6,
            }
        ],
        [],
    )

    found = read_tuning(path, "r")

    assert isinstance(found, TuningSpendRead)
    assert (found.calls_in_all, found.total_usd) == (0, 0.0)


@pytest.mark.parametrize(
    ("scope", "free"),
    [("vllm|localhost:8000/v1", True), ("vllm|gpu.example.com/v1", False)],
)
def test_a_server_you_run_has_no_api_fees_on_your_own_network_only(
    tmp_path: Path, scope: str, free: bool
) -> None:
    path = _cache(
        tmp_path / "a.db",
        "day8",
        [{"run": "r", "provider": "vllm", "model": "llama"}],
        [
            {
                "run": "r",
                "scope": scope,
                "model": "llama",
                "requests": 3,
                "prompt_tokens": 30,
                "completion_tokens": 3,
                "usd": None,
            }
        ],
    )

    found = read_tuning(path, "r")

    assert isinstance(found, TuningSpendRead)
    assert (found.free, found.priced, found.usd) == (free, False, None)


def test_a_price_set_after_the_run_starts_reprices_its_rows(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    tally = OperatingTally(_harness(HarnessPrice.unpriced(operating.NOT_READ)), memory_path=db)
    tally.at("run1")
    RoleClient(_Client(_reply(2_000, 300)), SETUP, tally).chat(_messages())
    assert _usage_rows(db)[0][-1] is None

    tally.set_price(PRICED)

    assert _usage_rows(db)[0][-1] == pytest.approx(per_call_usd(2_000, 300, 0.4, 1.6))
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT price_state FROM operating_runs").fetchone() == ("priced",)
    conn.close()


def test_the_chosen_model_is_the_one_at_the_chosen_scope(tmp_path: Path) -> None:
    run, groq, together = "run9", "groq|api.groq.com/openai/v1", "together|api.together.xyz/v1"
    path = _cache(
        tmp_path / "a.db",
        "day9",
        [
            {
                "run": run,
                "provider": "groq",
                "model": "llama",
                "scope": groq,
                "usd_per_1m_in": 0.1,
                "usd_per_1m_out": 0.2,
            }
        ],
        [
            {
                "run": run,
                "scope": groq,
                "model": "llama",
                "requests": 5,
                "prompt_tokens": 50,
                "completion_tokens": 5,
                "usd": 0.002,
            },
            {
                "run": run,
                "scope": together,
                "model": "llama",
                "requests": 3,
                "prompt_tokens": 30,
                "completion_tokens": 3,
                "usd": 0.001,
            },
        ],
    )

    found = read_tuning(path, run)

    assert isinstance(found, TuningSpendRead)
    assert [row.scope for row in found.mine] == [groq]
    assert (found.calls, found.other_calls) == (5, 3)
