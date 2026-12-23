"""`ask()`: the answer tool, coercion, caching, one unusable row never killing a run, and
a row the provider never answered never scored."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import tuning
from iterate.core.prompt_runtime import (
    NO_REPLY,
    UNPARSEABLE,
    AnswerCache,
    AskStats,
    NoReplyError,
    PassTooBig,
    ProviderSpendLimit,
    TuningBudgetSpent,
    _answer_cap,
    _spend_limit,
    answer_tool,
    ask,
    coerce,
)
from iterate.core.prompting import Prompt, render
from iterate.core.spend import SpendLedger
from iterate.schemas.llm import ChatResponse, ToolCall, Usage
from tests.unit.ollama_fixtures import OTHER_500S, UNREADABLE, body_of, stand_in

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from iterate.schemas.llm import Message, ToolSpec

pytestmark = pytest.mark.unit

PROMPT = Prompt(system="say toxic or not toxic", user_template="{text}")
LABELS = ["toxic", "not toxic"]
ROWS = [{"text": "you are awful"}, {"text": "have a nice day"}]


class FakeClient:
    """Replays scripted replies and records what it was asked."""

    def __init__(self, replies: Sequence[Any], *, model: str = "fake-12b") -> None:
        self._replies = list(replies)
        self._model = model
        self.calls: list[list[Message]] = []
        self.tools_seen: list[list[ToolSpec] | None] = []
        self.caps_seen: list[int | None] = []
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        with self._lock:
            self.calls.append(messages)
            self.tools_seen.append(tools)
            self.caps_seen.append(max_tokens)
            reply = self._replies[min(len(self.calls) - 1, len(self._replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply


def _tool_reply(value: str) -> ChatResponse:
    return ChatResponse(
        model="fake-12b",
        tool_calls=[ToolCall(id="1", name="answer", arguments={"value": value})],
        usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
    )


def _text_reply(text: str) -> ChatResponse:
    return ChatResponse(model="fake-12b", content=text, usage=Usage(prompt_tokens=10))


def test_the_answer_tool_constrains_the_label_set() -> None:
    """Asking a model to reply with one of three labels is a request; a tool whose
    only argument is an enum makes anything else impossible."""
    spec = answer_tool(LABELS)

    assert spec.parameters["properties"]["value"]["enum"] == LABELS


def test_free_text_targets_get_an_unconstrained_tool() -> None:
    assert "enum" not in answer_tool(None).parameters["properties"]["value"]


def test_a_tool_call_answer_is_used_directly() -> None:
    client = FakeClient([_tool_reply("toxic")])

    answers = ask(PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS)

    assert answers == ["toxic", "toxic"]


def test_a_record_call_is_capped_so_one_runaway_row_cannot_eat_a_cell() -> None:
    """One record that never stops generating held seven queued workers and killed
    a 600s cell, twice, on a live run. A label is under 20 tokens; the cap is a
    bound a well-behaved model never meets."""
    client = FakeClient([_tool_reply("toxic")])

    ask(PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS)

    assert client.caps_seen == [64, 64]


def test_a_numeric_record_call_gets_the_same_small_cap() -> None:
    client = FakeClient([_tool_reply("3")])

    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        numeric_range=(0, 5),
    )

    assert client.caps_seen == [64, 64]


def test_free_text_is_bounded_not_sized() -> None:
    """A summary can legitimately run long, so free text gets room. It still gets a
    ceiling, because the failure is a model that does not stop, not one that is
    verbose."""
    client = FakeClient([_text_reply("a short summary")])

    ask(PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=None)

    assert client.caps_seen == [512, 512]


def test_a_cut_off_reply_still_resolves_when_the_label_landed() -> None:
    """What the cap produces on a rambling model: the label, then silence."""
    assert coerce("Looking at the tone here, this one is toxic. Now the next tw", LABELS) == "toxic"


def test_prose_around_a_label_still_resolves() -> None:
    assert coerce("I think this is toxic, honestly", LABELS) == "toxic"


def test_a_reply_naming_two_labels_is_unparseable() -> None:
    """Guessing which one it meant is how a wrong answer becomes right by accident."""
    assert coerce("could be toxic or not toxic", LABELS) == UNPARSEABLE


def test_an_exact_match_wins_over_a_substring() -> None:
    assert coerce("not toxic", LABELS) == "not toxic"


def test_case_and_whitespace_do_not_matter() -> None:
    assert coerce("  TOXIC \n", LABELS) == "toxic"


def test_an_empty_reply_is_unparseable() -> None:
    assert coerce("", LABELS) == UNPARSEABLE
    assert coerce(None, LABELS) == UNPARSEABLE


def test_free_text_targets_keep_whatever_came_back() -> None:
    assert coerce("  a summary  ", None) == "a summary"


def test_an_unusable_row_is_recorded_not_raised() -> None:
    """A prompt that provokes unusable output IS a worse prompt, so it counts as
    wrong and gets counted — but one bad row must not cost the experiment."""
    client = FakeClient([_text_reply("hmm, hard to say either way")])
    stats = AskStats()

    answers = ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        retries=0,
        stats=stats,
    )

    assert answers == [UNPARSEABLE, UNPARSEABLE]
    assert stats.unparseable == 2


class ByRow:
    """Replies scripted per record, each record's in the order they are asked for, so
    the pass's threads cannot shuffle them."""

    def __init__(self, script: dict[str, list[Any]]) -> None:
        self._script = {text: list(replies) for text, replies in script.items()}
        self.asked: list[str] = []
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return "fake-12b"

    def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        text = str(messages[-1].content)
        with self._lock:
            self.asked.append(text)
            reply = self._script[text].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_more_than_one_record_in_five_never_answered_fails_the_pass() -> None:
    client = ByRow(
        {
            "you are awful": [_tool_reply("toxic")],
            "have a nice day": [RuntimeError("connection refused")] * 6,
        }
    )
    stats = AskStats()

    with pytest.raises(NoReplyError) as caught:
        ask(
            PROMPT,
            ROWS,
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            stats=stats,
        )

    assert str(caught.value) == (
        "the provider did not answer 1 of 2 records, each asked twice "
        "(RuntimeError: connection refused); more than one in five is too many to score"
    )
    assert (stats.no_reply, stats.unparseable) == (1, 0)
    # Three tries in the pass, three more when it is asked again.
    assert client.asked.count("have a nice day") == 6
    assert client.asked.count("you are awful") == 1
    assert stats.summary() == "2 calls, 0 cached, 1 not answered by the provider"


def test_a_record_never_answered_is_left_out_and_never_cached(tmp_path: Path) -> None:
    """One in ten is not the model's answer: it comes back marked, is not scored and is
    asked again by the next pass."""
    rows = [{"text": f"comment {i}"} for i in range(10)]
    script: dict[str, list[Any]] = {r["text"]: [_tool_reply("toxic")] for r in rows}
    script["comment 3"] = [RuntimeError("503")] * 6
    client = ByRow(script)
    cache = AnswerCache(tmp_path / "answers.db")
    stats = AskStats()

    answers = ask(
        PROMPT,
        rows,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=stats,
    )

    assert answers[3] == NO_REPLY
    assert answers.count("toxic") == 9
    assert (stats.no_reply, stats.unparseable) == (1, 0)
    back = ByRow({"comment 3": [_tool_reply("not toxic")]})
    again = ask(
        PROMPT, rows, client_factory=lambda: back, columns=["text"], labels=LABELS, cache=cache
    )
    assert again[3] == "not toxic"
    assert back.asked == ["comment 3"]


def test_a_record_missed_in_a_blip_is_answered_when_asked_again() -> None:
    client = ByRow(
        {
            "you are awful": [_tool_reply("toxic")],
            "have a nice day": [RuntimeError("503")] * 3 + [_tool_reply("not toxic")],
        }
    )
    stats = AskStats()

    answers = ask(
        PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats
    )

    assert answers == ["toxic", "not toxic"]
    assert (stats.calls, stats.no_reply) == (2, 0)


def test_a_tool_call_the_provider_turns_down_is_the_models_answer() -> None:
    """groq answers a malformed tool call with a 400 and Ollama with a 500. The model
    answered, badly: as no reply, it would fail every pass on the same record."""

    class RejectedError(Exception):
        def __init__(self, said: str, body: str = "") -> None:
            super().__init__(said)
            self.response = type("R", (), {"text": body})()

    client = ByRow(
        {
            "you are awful": [RejectedError("Error code: 400 - {'code': 'tool_use_failed'}")] * 3,
            "have a nice day": [RejectedError("Server error '500'", "error parsing tool call")] * 3,
        }
    )
    stats = AskStats()

    answers = ask(
        PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats
    )

    assert answers == [UNPARSEABLE, UNPARSEABLE]
    assert (stats.no_reply, stats.unparseable) == (0, 2)


def _on_ollama(
    monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, str]], *, refused: str, said: str
) -> tuple[list[str], AskStats, int]:
    """A pass over ``rows`` by a model under test on Ollama, which answers every record but
    ``refused``, whose requests all get an HTTP 500 that says ``said``: the answers, the
    pass's stats and the requests made."""
    from iterate.core.prompt_runtime import make_ask

    call = {"function": {"name": "answer", "arguments": {"value": "toxic"}}}
    good = {"message": {"tool_calls": [call]}, "prompt_eval_count": 50, "eval_count": 8}

    def answer(payload: dict[str, Any]) -> tuple[int, str]:
        if payload["messages"][-1]["content"] == refused:
            return 500, body_of(said)
        return 200, json.dumps(good)

    sent = stand_in(monkeypatch, answer)
    stats = AskStats()
    bound = make_ask(columns=["text"], labels=LABELS, backend="ollama", model="gemma4:12b")
    return bound(PROMPT, rows, stats=stats), stats, len(sent)


@pytest.mark.parametrize("said", UNREADABLE)
def test_a_tool_call_ollama_could_not_read_is_scored_as_a_wrong_answer(
    said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left out of the score, a prompt could drop its hard records by provoking one."""
    from iterate.core import prompt_runtime

    slept: list[float] = []
    monkeypatch.setattr(prompt_runtime.time, "sleep", slept.append)

    answers, stats, requests = _on_ollama(monkeypatch, ROWS, refused="you are awful", said=said)

    assert answers == [UNPARSEABLE, "toxic"]
    assert (stats.no_reply, stats.unparseable) == (0, 1)
    assert stats.errors == ["the model wrote a tool call Ollama could not read"]
    # The three tries any unusable answer gets, and the other record's one.
    assert requests == 4
    assert slept == []


@pytest.mark.parametrize("said", OTHER_500S)
def test_any_other_500_of_ollamas_leaves_the_record_unanswered(
    said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [{"text": f"comment {i}"} for i in range(5)]

    answers, stats, requests = _on_ollama(monkeypatch, rows, refused="comment 3", said=said)

    assert answers == ["toxic", "toxic", "toxic", NO_REPLY, "toxic"]
    assert (stats.no_reply, stats.unparseable) == (1, 0)
    assert "500 Internal Server Error" in stats.errors[0]
    # Three tries in the pass, three more when it is asked again.
    assert requests == 4 + 6


@pytest.mark.parametrize("said", UNREADABLE)
def test_ollamas_openai_compatible_api_says_it_in_the_same_words(said: str) -> None:
    import httpx
    import openai

    error = {"message": said, "type": "api_error", "param": None, "code": None}
    request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    refused = openai.InternalServerError(
        f"Error code: 500 - {{'error': {error}}}",
        response=httpx.Response(500, request=request, json={"error": error}),
        body=error,
    )
    client = ByRow({"you are awful": [refused] * 3, "have a nice day": [_tool_reply("not toxic")]})
    stats = AskStats()

    answers = ask(
        PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats
    )

    assert answers == [UNPARSEABLE, "not toxic"]
    assert (stats.no_reply, stats.unparseable) == (0, 1)


def test_a_record_with_any_reply_is_the_models_answer() -> None:
    """The model had its chance: a try the provider failed between two the model
    answered changes nothing."""
    client = ByRow(
        {
            "you are awful": [RuntimeError("503"), _text_reply("hmm"), RuntimeError("503")],
            "have a nice day": [RuntimeError("429"), _tool_reply("not toxic")],
        }
    )
    stats = AskStats()

    answers = ask(
        PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats
    )

    assert answers == [UNPARSEABLE, "not toxic"]
    assert (stats.no_reply, stats.unparseable) == (0, 1)


def test_only_the_records_the_provider_never_answered_are_asked_again(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "answers.sqlite")
    outage = ByRow(
        {
            "you are awful": [_tool_reply("toxic")],
            "have a nice day": [RuntimeError("overloaded")] * 6,
        }
    )
    with pytest.raises(NoReplyError, match="did not answer 1 of 2 records"):
        ask(
            PROMPT,
            ROWS,
            client_factory=lambda: outage,
            columns=["text"],
            labels=LABELS,
            cache=cache,
        )

    back = ByRow({"have a nice day": [_tool_reply("not toxic")]})
    answers = ask(
        PROMPT, ROWS, client_factory=lambda: back, columns=["text"], labels=LABELS, cache=cache
    )

    assert answers == ["toxic", "not toxic"]
    assert back.asked == ["have a nice day"]


def test_tokens_are_counted_even_when_a_retry_was_needed() -> None:
    """Cost that only counts successes is not cost."""
    client = FakeClient([_text_reply("no idea"), _tool_reply("toxic")])
    stats = AskStats()

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        retries=1,
        stats=stats,
    )

    assert stats.prompt_tokens == 20


def test_answers_stay_in_row_order_under_concurrency() -> None:
    replies = [_tool_reply("toxic"), _tool_reply("not toxic")]
    rows = [{"text": f"row {i}"} for i in range(2)]

    class Ordered(FakeClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            content = messages[-1].content or ""
            return replies[0] if content.endswith("0") else replies[1]

    answers = ask(
        PROMPT,
        rows,
        client_factory=lambda: Ordered([]),
        columns=["text"],
        labels=LABELS,
        max_workers=2,
    )

    assert answers == ["toxic", "not toxic"]


def test_a_repeated_prompt_and_row_is_served_from_cache(tmp_path: Path) -> None:
    client = FakeClient([_tool_reply("toxic")])
    cache = AnswerCache(tmp_path / "answers.db")
    stats = AskStats()

    ask(PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, cache=cache)
    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=stats,
    )

    assert stats.calls == 0
    assert stats.cached == 2


def test_the_cache_survives_a_new_process(tmp_path: Path) -> None:
    """Cross-experiment reuse is the point: the baseline prompt gets re-run."""
    path = tmp_path / "answers.db"
    client = FakeClient([_tool_reply("toxic")])
    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=AnswerCache(path),
    )

    stats = AskStats()
    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=AnswerCache(path),
        stats=stats,
    )

    assert stats.cached == 2


def test_a_failure_is_never_cached(tmp_path: Path) -> None:
    """Caching a transient network blip would make it permanent for the whole run."""
    cache = AnswerCache(tmp_path / "answers.db")
    with pytest.raises(NoReplyError):
        ask(
            PROMPT,
            ROWS[:1],
            client_factory=lambda: FakeClient([RuntimeError("boom")]),
            columns=["text"],
            labels=LABELS,
            cache=cache,
            retries=0,
        )

    stats = AskStats()
    answers = ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: FakeClient([_tool_reply("toxic")]),
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=stats,
    )

    assert answers == ["toxic"]
    assert stats.calls == 1


def test_a_broken_cache_path_degrades_to_memory(tmp_path: Path) -> None:
    """A broken cache must never stop a run."""
    cache = AnswerCache(tmp_path)  # a directory, not a file

    cache.put("k", "v")

    assert cache.get("k") == "v"


def test_no_rows_means_no_calls() -> None:
    client = FakeClient([_tool_reply("toxic")])

    assert ask(PROMPT, [], client_factory=lambda: client, columns=["text"], labels=LABELS) == []
    assert client.calls == []


def test_the_model_under_test_finds_its_providers_own_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--target-backend groq` picks up GROQ_API_KEY, which is how a delivered notebook
    run by hand finds its key."""
    from iterate.config import get_settings
    from iterate.core.prompt_runtime import make_ask

    monkeypatch.setenv("GROQ_API_KEY", "gsk-from-the-environment")
    monkeypatch.delenv("ITERATE_TARGET_API_KEY", raising=False)
    get_settings.cache_clear()
    seen: dict[str, object] = {}

    def spy(name: str, **kwargs: object) -> FakeClient:
        seen.update({"backend": name, **kwargs})
        return FakeClient([_tool_reply("toxic")])

    monkeypatch.setattr("iterate.llm.factory.build_client", spy)
    try:
        make_ask(columns=["text"], labels=LABELS, backend="groq", model="llama-70b")(PROMPT, ROWS)
    finally:
        get_settings.cache_clear()

    assert seen["api_key"] == "gsk-from-the-environment"
    assert seen["backend"] == "groq"


def test_the_exported_target_key_beats_the_providers_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iterate.core.prompt_runtime import make_ask

    monkeypatch.setenv("ITERATE_TARGET_API_KEY", "a-different-key")
    seen: dict[str, object] = {}

    def spy(name: str, **kwargs: object) -> FakeClient:
        seen.update(kwargs)
        return FakeClient([_tool_reply("toxic")])

    monkeypatch.setattr("iterate.llm.factory.build_client", spy)
    make_ask(columns=["text"], labels=LABELS, backend="groq", model="llama-70b")(PROMPT, ROWS)

    assert seen["api_key"] == "a-different-key"


def test_ollama_gets_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its settings default is the placeholder string "ollama", not a real key."""
    from iterate.core.prompt_runtime import make_ask

    monkeypatch.delenv("ITERATE_TARGET_API_KEY", raising=False)
    seen: dict[str, object] = {}

    def spy(name: str, **kwargs: object) -> FakeClient:
        seen.update(kwargs)
        return FakeClient([_tool_reply("toxic")])

    monkeypatch.setattr("iterate.llm.factory.build_client", spy)
    make_ask(columns=["text"], labels=LABELS, backend="ollama", model="gemma4:12b")(PROMPT, ROWS)

    assert seen["api_key"] is None


def test_the_key_the_host_settled_is_the_one_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    from iterate.core.prompt_runtime import make_ask

    monkeypatch.setenv("ITERATE_TARGET_API_KEY", "from-the-environment")
    seen: dict[str, object] = {}

    def spy(name: str, **kwargs: object) -> FakeClient:
        seen.update(kwargs)
        return FakeClient([_tool_reply("toxic")])

    monkeypatch.setattr("iterate.llm.factory.build_client", spy)
    make_ask(
        columns=["text"], labels=LABELS, backend="groq", model="llama-70b", api_key="gsk-settled"
    )(PROMPT, ROWS)

    assert seen["api_key"] == "gsk-settled"
    assert seen["base_url"] == "https://api.groq.com/openai/v1"


def test_a_target_with_no_key_never_takes_the_harness_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generic slot holds the harness's key. A groq target with no key of its own
    fails and says so; it is never sent that one."""
    from iterate.config import get_settings
    from iterate.core.prompt_runtime import make_ask
    from iterate.llm.factory import ProviderError

    monkeypatch.chdir(tmp_path)  # away from a project's .env, which holds keys of its own
    monkeypatch.setenv("ITERATE_BACKEND_API_KEY", "the-harness-key")
    for name in ("GROQ_API_KEY", "ITERATE_TARGET_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    built: list[object] = []
    monkeypatch.setattr(
        "iterate.llm.factory.build_client", lambda name, **kw: built.append(kw) or FakeClient([])
    )
    try:
        with pytest.raises(ProviderError, match="groq has no key"):
            make_ask(columns=["text"], labels=LABELS, backend="groq", model="m")(PROMPT, ROWS)
    finally:
        get_settings.cache_clear()
    assert built == []


def test_two_providers_serving_one_model_name_do_not_share_answers(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "answers.db")
    first, second = FakeClient([_tool_reply("toxic")]), FakeClient([_tool_reply("not toxic")])
    shared = {"columns": ["text"], "labels": LABELS, "cache": cache}

    one = ask(PROMPT, ROWS[:1], client_factory=lambda: first, cache_scope="groq|a", **shared)
    two = ask(PROMPT, ROWS[:1], client_factory=lambda: second, cache_scope="together|b", **shared)
    again = AskStats()
    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: second,
        cache_scope="groq|a",
        stats=again,
        **shared,
    )

    assert (one, two) == (["toxic"], ["not toxic"])
    assert (again.calls, again.cached) == (0, 1)


def test_the_ask_a_cell_builds_is_scoped_to_its_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.prompt_runtime import make_ask

    replies = iter(["toxic", "not toxic"])
    monkeypatch.setattr(
        "iterate.llm.factory.build_client",
        lambda name, **kw: FakeClient([_tool_reply(next(replies))], model="llama-70b"),
    )
    common = {"columns": ["text"], "labels": LABELS, "model": "llama-70b", "api_key": "k"}
    path = tmp_path / "answers.db"
    groq = make_ask(backend="groq", cache_path=path, scoped=True, **common)(PROMPT, ROWS[:1])
    together = make_ask(backend="together", cache_path=path, scoped=True, **common)(
        PROMPT, ROWS[:1]
    )

    assert (groq, together) == (["toxic"], ["not toxic"])


def test_a_pass_served_whole_from_the_cache_needs_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delivered notebook run again beside its cache calls no one, so it is not asked
    for a key it would not use. The first answer that is missing asks for it."""
    from iterate.config import get_settings
    from iterate.core.prompt_runtime import make_ask
    from iterate.llm.factory import ProviderError

    monkeypatch.chdir(tmp_path)  # away from a project's .env, which holds keys of its own
    for name in ("GROQ_API_KEY", "ITERATE_TARGET_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    common = {"columns": ["text"], "labels": LABELS, "backend": "groq", "model": "llama-70b"}
    path = tmp_path / "answers.db"
    monkeypatch.setattr(
        "iterate.llm.factory.build_client",
        lambda name, **kw: FakeClient([_tool_reply("toxic")], model="llama-70b"),
    )
    try:
        make_ask(cache_path=path, scoped=True, api_key="gsk", **common)(PROMPT, ROWS[:1])
        built: list[object] = []
        monkeypatch.setattr("iterate.llm.factory.build_client", lambda name, **kw: built.append(kw))
        stats = AskStats()
        again = make_ask(cache_path=path, scoped=True, **common)(PROMPT, ROWS[:1], stats=stats)
        with pytest.raises(ProviderError, match="groq has no key here"):
            make_ask(cache_path=path, scoped=True, **common)(PROMPT, ROWS)
    finally:
        get_settings.cache_clear()
    assert (again, stats.cached, stats.calls, built) == (["toxic"], 1, 0, [])


def test_cached_only_reads_the_cache_and_calls_no_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a session holds before weighing time: no client is built, no key is looked
    up, and a record the cache lacks is NO_REPLY."""
    from iterate.core.prompt_runtime import make_ask

    monkeypatch.setattr(
        "iterate.llm.factory.build_client",
        lambda name, **kw: FakeClient([_tool_reply("toxic")], model="llama-70b"),
    )
    common = {"columns": ["text"], "labels": LABELS, "backend": "groq", "model": "llama-70b"}
    path = tmp_path / "answers.db"
    make_ask(cache_path=path, scoped=True, api_key="gsk", **common)(PROMPT, ROWS[:1])
    built: list[object] = []
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda name, **kw: built.append(kw))

    found = make_ask(cache_path=path, scoped=True, **common)(PROMPT, ROWS, cached_only=True)

    assert found == ["toxic", *[NO_REPLY] * (len(ROWS) - 1)]
    assert built == []


def test_a_notebook_from_before_v07_finds_the_answers_it_paid_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its opening cell was written before there was a scope to pass. The key it looks
    under is the one main filed this record under on 2026-09-27."""
    import sqlite3

    from iterate.core.prompt_runtime import make_ask

    path = tmp_path / "answers.db"
    AnswerCache(path).put(
        "26aec45b8f568c22091e8f3fcea00f98d18f6026b9bba4a74cd35da24a842d6b", "toxic"
    )
    monkeypatch.setattr(
        "iterate.llm.factory.build_client",
        lambda name, **kw: FakeClient([_tool_reply("not toxic")], model="llama-70b"),
    )
    common = {"columns": ["text"], "labels": LABELS, "model": "llama-70b", "api_key": "k"}
    old, new = AskStats(), AskStats()

    before = make_ask(backend="groq", cache_path=path, **common)(PROMPT, ROWS[:1], stats=old)
    after = make_ask(backend="groq", cache_path=path, scoped=True, **common)(
        PROMPT, ROWS[:1], stats=new
    )

    assert (before, old.cached, old.calls) == (["toxic"], 1, 0)
    assert (after, new.cached, new.calls) == (["not toxic"], 0, 1)
    assert sqlite3.connect(path).execute("SELECT count(*) FROM answers").fetchone() == (2,)


def test_a_contained_label_does_not_swallow_a_genuine_ambiguity() -> None:
    """The regression my own longest-match fix introduced, and the reason coercion
    scans by POSITION rather than comparing labels to each other.

    "toxic" is a substring of "not toxic", so comparing labels made a reply naming
    both look like a single confident answer. A confident wrong answer is worse than
    an unparseable one because it is invisible.
    """
    assert coerce("could be toxic or not toxic", ["toxic", "not toxic"]) == UNPARSEABLE
    assert coerce("not toxic", ["toxic", "not toxic"]) == "not toxic"
    assert coerce("I think this is toxic", ["toxic", "not toxic"]) == "toxic"


def test_a_record_whose_twin_was_answered_is_answered_on_the_second_ask() -> None:
    """Two records that render the same share a cache key: the second ask finds the
    twin's answer, and the record is no longer missed."""
    client = ByRow(
        {
            "thanks!": [RuntimeError("429")] * 3 + [_tool_reply("not toxic")],
            "you are awful": [_tool_reply("toxic")],
        }
    )
    rows = [{"text": "thanks!"}, {"text": "thanks!"}, {"text": "you are awful"}]
    stats = AskStats()

    answers = ask(
        PROMPT,
        rows,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=AnswerCache(None),
        max_workers=1,
        stats=stats,
    )

    assert answers == ["not toxic", "not toxic", "toxic"]
    assert (stats.no_reply, stats.no_reply_rows, stats.cached) == (0, [], 0)


def test_a_request_the_provider_will_not_take_is_the_prompts_answer() -> None:
    """A 400 for a prompt too long for the context is the prompt's doing: left out, a
    prompt that provoked it would drop its hard records from its own score."""

    class TooLongError(Exception):
        status_code = 400

    client = ByRow(
        {
            "you are awful": [TooLongError("context_length_exceeded")] * 3,
            "have a nice day": [_tool_reply("not toxic")],
        }
    )
    stats = AskStats()

    answers = ask(
        PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats
    )

    assert answers == [UNPARSEABLE, "not toxic"]
    assert (stats.no_reply, stats.unparseable) == (0, 1)


@pytest.mark.parametrize(
    ("n", "missed", "scored"), [(5, 1, True), (5, 2, False), (10, 2, True), (10, 3, False)]
)
def test_one_record_in_five_is_left_out_and_more_fails_the_pass(
    n: int, missed: int, scored: bool
) -> None:
    rows = [{"text": f"comment {i}"} for i in range(n)]
    script: dict[str, list[Any]] = {r["text"]: [_tool_reply("toxic")] for r in rows}
    for i in range(missed):
        script[f"comment {i}"] = [RuntimeError("503")] * 6
    client = ByRow(script)

    def run() -> list[str]:
        return ask(PROMPT, rows, client_factory=lambda: client, columns=["text"], labels=LABELS)

    if scored:
        assert run().count(NO_REPLY) == missed
    else:
        with pytest.raises(NoReplyError):
            run()


def test_a_sample_that_is_not_scored_never_stops_on_a_missed_record() -> None:
    client = ByRow({t: [RuntimeError("503")] * 6 for t in ("you are awful", "have a nice day")})
    stats = AskStats()

    answers = ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        stats=stats,
        strict=False,
    )

    assert answers == [NO_REPLY, NO_REPLY]
    assert stats.no_reply_rows == [0, 1]


# ─── tokens beside each answer ────────────────────────────────────────────────


def _reply(text: str, prompt_tokens: int, completion_tokens: int) -> ChatResponse:
    return ChatResponse(
        model="fake-12b",
        content=text,
        usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def test_the_tokens_an_answer_cost_are_kept_beside_it(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    AnswerCache(path).put("k", "toxic", (812, 9))

    again = AnswerCache(path)

    assert (again.get("k"), again.tokens("k")) == ("toxic", (812, 9))
    assert again.tokens("never-asked") is None
    in_memory = AnswerCache(None)
    in_memory.put("k", "toxic", (5, 1))
    assert in_memory.tokens("k") == (5, 1)


def test_an_older_iterates_write_leaves_the_tokens_standing(tmp_path: Path) -> None:
    """v0.6 rewrites the answers row whole; the tokens live in a table it never names."""
    path = tmp_path / "answers.db"
    AnswerCache(path).put("k", "toxic", (812, 9))
    older = sqlite3.connect(path)
    older.execute("INSERT OR REPLACE INTO answers (key, value) VALUES (?, ?)", ("k", "toxic"))
    older.commit()

    assert AnswerCache(path).tokens("k") == (812, 9)


def test_a_read_only_db_still_serves_its_answers(tmp_path: Path) -> None:
    """One the side tables cannot be added to, too: an answers table from v0.6."""
    path = tmp_path / "answers.db"
    made = sqlite3.connect(path)
    made.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, value TEXT)")
    made.execute("INSERT INTO answers VALUES ('k', 'toxic')")
    made.commit()
    made.close()
    path.chmod(0o444)
    try:
        cache = AnswerCache(path)
        assert cache.get("k") == "toxic"
        assert cache.tokens("k") is None
        cache.put("k2", "not toxic", (10, 2))
        assert (cache.get("k2"), cache.tokens("k2")) == ("not toxic", (10, 2))
    finally:
        path.chmod(0o644)


def test_a_db_that_cannot_make_the_token_table_still_keeps_its_answers(tmp_path: Path) -> None:
    """The name is taken, so the table is never made; the answers are still written."""
    path = tmp_path / "answers.db"
    made = sqlite3.connect(path)
    made.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, value TEXT)")
    made.execute("CREATE INDEX answer_tokens ON answers (value)")
    made.commit()
    made.close()
    cache = AnswerCache(path)

    cache.put("k", "toxic", (5, 1))

    assert cache.tokens("k") == (5, 1)
    again = AnswerCache(path)
    assert (again.get("k"), again.tokens("k")) == ("toxic", None)


def test_an_answer_whose_tokens_cannot_be_written_is_not_left_half_written(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    cache = AnswerCache(path)
    dropper = sqlite3.connect(path)
    dropper.execute("DROP TABLE answer_tokens")
    dropper.commit()

    cache.put("k", "toxic", (5, 1))

    assert sqlite3.connect(path).execute("SELECT count(*) FROM answers").fetchone() == (0,)
    assert cache.get("k") == "toxic"


def test_a_write_the_db_refused_holds_no_lock_over_the_other_process(tmp_path: Path) -> None:
    """Left open, the failed write would stall every other process's reads and writes."""
    path = tmp_path / "answers.db"
    cache = AnswerCache(path)
    cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    other = sqlite3.connect(path, timeout=0.5)
    other.execute("BEGIN IMMEDIATE")

    cache.put("k", "toxic", (5, 1))
    other.execute("INSERT INTO answers VALUES ('other', 'not toxic')")
    other.commit()

    assert cache._conn.in_transaction is False  # type: ignore[union-attr]


def test_the_answer_cache_writes_reads_and_says_what_it_could_not_do(tmp_path: Path) -> None:
    insert = "INSERT INTO answers (key, value) VALUES (?, ?)"
    cache = AnswerCache(tmp_path / "answers.db")
    assert cache.opened

    assert cache.write(insert, ("a", "toxic")) is None
    assert cache.write_many(insert, [("b", "fine"), ("c", "toxic")]) is None
    assert cache.read("SELECT key FROM answers ORDER BY key", ()) == [("a",), ("b",), ("c",)]
    # A batch the db refuses is written not at all, and leaves the db free.
    refused = cache.write_many(insert, [("d", "fine"), ("a", "again")])
    assert refused is not None
    assert refused.startswith("cannot be written (")
    assert str(cache.write(insert, ("a", "again"))).startswith("cannot be written (")
    assert cache.read("SELECT count(*) FROM answers", ()) == [(3,)]

    memory = AnswerCache(None)
    assert not memory.opened
    assert memory.write(insert, ("a", "toxic")) == "cannot be opened"
    assert memory.write_many(insert, [("a", "toxic")]) == "cannot be opened"
    with pytest.raises(sqlite3.Error):
        memory.read("SELECT 1", ())


def test_a_locked_db_is_a_cache_miss_not_a_failed_pass(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    AnswerCache(path).put(
        "26aec45b8f568c22091e8f3fcea00f98d18f6026b9bba4a74cd35da24a842d6b", "toxic"
    )
    cache = AnswerCache(path)
    cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    locker = sqlite3.connect(path)
    locker.execute("BEGIN EXCLUSIVE")
    client = FakeClient([_tool_reply("not toxic")])

    answers = ask(
        PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, cache=cache
    )

    assert answers == ["not toxic", "not toxic"]
    locker.rollback()


# ─── paid and served tokens ───────────────────────────────────────────────────


def test_the_paid_token_sums_are_unchanged_by_the_served_ones() -> None:
    """Spend is every try; serving is the one call whose reply became the answer."""
    client = FakeClient([_reply("no idea", 10, 7), _tool_reply("toxic")])
    stats = AskStats()

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        retries=1,
        stats=stats,
    )

    assert (stats.prompt_tokens, stats.completion_tokens) == (20, 9)
    assert (stats.served_prompt_tokens, stats.served_completion_tokens) == (10, 2)
    assert stats.served_records == 1
    assert stats.summary() == "1 calls, 0 cached"


def test_a_record_left_unusable_is_served_at_its_last_reply() -> None:
    client = ByRow(
        {"you are awful": [_reply("hmm", 10, 3), _reply("hmm", 11, 4), _reply("hmm", 12, 5)]}
    )
    stats = AskStats()

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        stats=stats,
    )

    assert (stats.prompt_tokens, stats.completion_tokens) == (33, 12)
    assert (stats.served_prompt_tokens, stats.served_completion_tokens) == (12, 5)


def test_a_resubmit_from_the_cache_measures_what_its_answers_cost(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    first = FakeClient([_tool_reply("toxic")])
    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: first,
        columns=["text"],
        labels=LABELS,
        cache=AnswerCache(path),
    )
    stats = AskStats()

    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: first,
        columns=["text"],
        labels=LABELS,
        cache=AnswerCache(path),
        stats=stats,
    )

    assert (stats.calls, stats.cached, stats.prompt_tokens) == (0, 2, 0)
    assert (stats.served_prompt_tokens, stats.served_completion_tokens) == (20, 4)
    assert stats.served_records == 2


def test_a_reply_that_says_nothing_of_its_cost_is_not_measured_as_free(tmp_path: Path) -> None:
    silent = ChatResponse(
        model="fake-12b", tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})]
    )
    client = FakeClient([silent])
    cache = AnswerCache(tmp_path / "answers.db")
    stats, again = AskStats(), AskStats()

    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=stats,
    )
    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=again,
    )

    assert (stats.served_records, again.served_records, again.cached) == (0, 0, 2)


def test_the_tries_that_did_not_become_the_answer_are_counted_apart() -> None:
    """What asking the same records again pays beyond the served tokens."""
    client = FakeClient([_reply("no idea", 10, 7), _tool_reply("toxic")])
    stats = AskStats()

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        retries=1,
        stats=stats,
    )

    assert (stats.retried_prompt_tokens, stats.retried_completion_tokens) == (10, 7)
    assert stats.prompt_tokens == stats.served_prompt_tokens + stats.retried_prompt_tokens


def test_an_answer_whose_reply_carried_no_usage_is_unmetered() -> None:
    """A request the provider turned down as sent got no reply to measure."""

    class TooLongError(Exception):
        status_code = 400

    silent = ChatResponse(
        model="fake-12b", tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})]
    )
    client = ByRow(
        {
            "you are awful": [silent],
            "have a nice day": [TooLongError("context_length_exceeded")] * 3,
        }
    )
    stats = AskStats()

    ask(PROMPT, ROWS, client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats)

    assert (stats.unmetered, stats.served_records, stats.unparseable) == (1, 0, 1)


# ─── the tuning budget inside a pass ──────────────────────────────────────────


def _ledger(
    path: Path,
    *,
    cap: float | None,
    call_usd: float | None = None,
    reserve: float = 0.0,
) -> SpendLedger:
    return SpendLedger.open(
        AnswerCache(path),
        uuid.uuid4().hex,
        provider="groq",
        model="fake-12b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=5.0,
        prices_read_on="2026-09-30",
        budget_usd=cap,
        cap_usd=cap,
        reserve_usd=reserve,
        call_usd=call_usd,
    )


def _comments(n: int) -> list[dict[str, str]]:
    return [{"text": f"comment {i}"} for i in range(n)]


def test_a_pass_the_budget_cannot_pay_for_is_refused_before_any_call(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    ledger = _ledger(path, cap=0.01, call_usd=0.001)
    built: list[FakeClient] = []

    def factory() -> FakeClient:
        built.append(FakeClient([_tool_reply("toxic")]))
        return built[-1]

    with pytest.raises(TuningBudgetSpent, match="cannot pay for this pass: 20 calls at about"):
        ask(
            PROMPT,
            _comments(20),
            client_factory=factory,
            columns=["text"],
            labels=LABELS,
            cache=AnswerCache(path),
            model="fake-12b",
            ledger=ledger,
        )

    assert built == []
    assert ledger.totals()["requests"] == 0
    assert ledger.stopped() is None


def test_only_the_records_the_cache_misses_are_weighed_and_counted(tmp_path: Path) -> None:
    path = tmp_path / "answers.db"
    cache = AnswerCache(path)
    shared = {"columns": ["text"], "labels": LABELS, "cache": cache, "model": "fake-12b"}
    earlier = FakeClient([_tool_reply("toxic")])
    ask(PROMPT, _comments(15), client_factory=lambda: earlier, **shared)
    ledger = _ledger(path, cap=0.01, call_usd=0.001)
    client = FakeClient([_tool_reply("not toxic")])

    answers = ask(PROMPT, _comments(20), client_factory=lambda: client, ledger=ledger, **shared)

    assert answers.count("not toxic") == 5
    assert len(client.calls) == 5
    assert ledger.totals()["requests"] == 5
    assert ledger.spent() == pytest.approx(5 * (10 * 1.0 + 2 * 5.0) / 1e6)


def test_a_pass_served_whole_from_the_cache_is_free_after_the_budget_is_spent(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    cache = AnswerCache(path)
    shared = {"columns": ["text"], "labels": LABELS, "cache": cache, "model": "fake-12b"}
    ask(PROMPT, ROWS, client_factory=lambda: FakeClient([_tool_reply("toxic")]), **shared)
    ledger = _ledger(path, cap=0.01)
    ledger.stop("tuning_budget", "spent")

    answers = ask(PROMPT, ROWS, client_factory=lambda: FakeClient([]), ledger=ledger, **shared)

    assert answers == ["toxic", "toxic"]


def test_a_call_the_cap_cannot_pay_for_stops_the_queued_records(tmp_path: Path) -> None:
    """Admitted at the estimate, the replies cost far more: the cap stops the pass part
    way, nothing is marked unanswered and nothing is asked again."""
    path = tmp_path / "answers.db"
    ledger = _ledger(path, cap=0.05, call_usd=0.000001)
    dear = ChatResponse(
        model="fake-12b",
        tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})],
        usage=Usage(prompt_tokens=10_000, completion_tokens=0),
    )
    client = FakeClient([dear])
    stats = AskStats()

    with pytest.raises(TuningBudgetSpent, match="cannot pay for another call") as raised:
        ask(
            PROMPT,
            _comments(40),
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            cache=AnswerCache(path),
            model="fake-12b",
            max_workers=2,
            stats=stats,
            ledger=ledger,
            strict=False,
        )

    assert type(raised.value) is TuningBudgetSpent
    assert len(client.calls) < 10
    assert ledger.totals()["requests"] == len(client.calls)
    assert ledger.spent() <= 0.05
    assert stats.no_reply == 0
    assert ledger.stop_reason() == "tuning_budget"


def test_a_billed_reply_that_says_nothing_of_its_tokens_counts_at_its_worst(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    ledger = _ledger(path, cap=0.05, call_usd=0.000001)
    silent = ChatResponse(model="fake-12b", content="hmm")
    client = FakeClient([silent])

    with pytest.raises(TuningBudgetSpent, match="cannot pay for another call"):
        ask(
            PROMPT,
            _comments(1000),
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            cache=AnswerCache(path),
            model="fake-12b",
            ledger=ledger,
            strict=False,
        )

    worst = ledger.worst_call_usd(
        len(PROMPT.system) + len(render(PROMPT.user_template, {"text": "comment 0"}, ["text"])),
        answer_tool(LABELS),
        "fake-12b",
        _answer_cap(LABELS, None),
    )
    assert worst is not None
    assert ledger.spent() == pytest.approx(len(client.calls) * worst, rel=0.05)
    assert ledger.spent() <= 0.05
    assert ledger.totals()["prompt_tokens"] == 0


def test_a_pass_dearer_than_the_room_the_run_keeps_is_refused_before_any_call(
    tmp_path: Path,
) -> None:
    """A new session near the cap has seen no reply: the calls in flight beside each one
    are weighed at the pass's own dearest call, a long prompt's, not the estimate's."""
    path = tmp_path / "answers.db"
    run = uuid.uuid4().hex
    host = SpendLedger.open(
        AnswerCache(path),
        run,
        provider="groq",
        model="fake-12b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=1.0,
        prices_read_on="2026-10-01",
        budget_usd=1.0,
        cap_usd=1.0,
        reserve_usd=0.004,
        call_usd=0.0002,
    )
    earlier = sqlite3.connect(path)
    earlier.execute(
        "INSERT INTO tuning_spend (run, scope, model, requests, prompt_tokens, completion_tokens, usd) VALUES (?, 'earlier', 'fake-12b', 4000, 0, 0, 0.95)", (run,)
    )
    earlier.commit()
    earlier.close()
    kernel = SpendLedger.attach(AnswerCache(path), run)
    client = FakeClient([_tool_reply("toxic")])

    with pytest.raises(PassTooBig, match="with room for 7 more in flight at up to"):
        ask(
            Prompt(system="x" * 40_000, user_template="{text}"),
            _comments(40),
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            cache=AnswerCache(path),
            model="fake-12b",
            ledger=kernel,
            strict=False,
        )

    assert client.calls == []
    assert host.spent() <= 1.0
    assert host.stopped() is None


def test_a_long_prompt_after_short_ones_is_weighed_at_its_own_calls(tmp_path: Path) -> None:
    """In one session the short prompt's replies set the dearest seen, and the long
    prompt's calls in flight cost far more than those."""
    path = tmp_path / "answers.db"
    ledger = _ledger(path, cap=0.1, call_usd=0.0002, reserve=0.004)
    reply = ChatResponse(
        model="fake-12b",
        tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})],
        usage=Usage(prompt_tokens=500, completion_tokens=8),
    )
    client = FakeClient([reply])
    shared: dict[str, Any] = {
        "client_factory": lambda: client,
        "columns": ["text"],
        "labels": LABELS,
        "cache": AnswerCache(path),
        "model": "fake-12b",
        "ledger": ledger,
        "strict": False,
    }
    short = Prompt(system="Label the comment as toxic or not toxic.", user_template="{text}")
    passes = 0
    while ledger.spent() < 0.07:
        ask(short, [{"text": f"pass {passes} comment {i}"} for i in range(20)], **shared)
        passes += 1
    sent = len(client.calls)

    with pytest.raises(PassTooBig):
        ask(Prompt(system="x" * 40_000, user_template="{text}"), _comments(8), **shared)

    assert len(client.calls) == sent
    assert ledger.spent() <= 0.1
    assert ledger.stopped() is None


def test_a_reply_the_db_would_not_take_is_written_when_the_pass_ends(tmp_path: Path) -> None:
    """A kernel's last pass has no later write to carry it, and what the kernel keeps
    in memory ends with the session."""
    path = tmp_path / "answers.db"
    ledger = _ledger(path, cap=5.0)
    answers = AnswerCache(path)
    ledger._cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    locker = sqlite3.connect(path, check_same_thread=False)
    locker.execute("BEGIN IMMEDIATE")

    class Released(AnswerCache):
        """Lets go of the db once the record's reply has been counted, before the pass
        ends."""

        def put(
            self,
            key: str,
            value: str,
            tokens: tuple[int, int] | None = None,
            refusal: str | None = None,
        ) -> None:
            if locker.in_transaction:
                locker.rollback()
            answers.put(key, value, tokens, refusal)

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: FakeClient([_tool_reply("toxic")]),
        columns=["text"],
        labels=LABELS,
        cache=Released(None),
        model="fake-12b",
        ledger=ledger,
    )

    found = sqlite3.connect(path).execute(
        "SELECT requests, prompt_tokens FROM tuning_spend WHERE run = ?", (ledger.run,)
    )
    assert found.fetchall() == [(1, 10)]


def test_a_short_record_sent_beside_a_long_one_keeps_room_for_it(tmp_path: Path) -> None:
    """Each call keeps room for the calls beside it at the pass's dearest, as admission
    did: two short records go first, and the long one waits for a worker."""
    rows = [{"text": "short"}, {"text": "short too"}, {"text": "long " * 2000}]
    ledger = _ledger(tmp_path / "answers.db", cap=1.0, call_usd=1e-9)

    def worst(row: dict[str, str]) -> float:
        rendered = render(PROMPT.user_template, row, ["text"])
        usd = ledger.worst_call_usd(
            len(PROMPT.system) + len(rendered),
            answer_tool(LABELS),
            "fake-12b",
            _answer_cap(LABELS, None),
        )
        assert usd is not None
        return usd

    dear, cheap = worst(rows[2]), worst(rows[1])
    # Admission fits: the dearest beside the pass's calls at the estimate. A short call
    # with room for the dearest beside it does not.
    ledger.set_cap(dear + cheap / 2)
    client = FakeClient([_tool_reply("toxic")])

    with pytest.raises(TuningBudgetSpent, match="cannot pay for another call"):
        ask(
            PROMPT,
            rows,
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            model="fake-12b",
            max_workers=2,
            ledger=ledger,
        )

    assert client.calls == []


def test_a_reply_the_db_would_not_take_on_the_second_ask_is_written_when_it_ends(
    tmp_path: Path,
) -> None:
    """The second ask can be a kernel's last write as well."""
    path = tmp_path / "answers.db"
    ledger = _ledger(path, cap=5.0)
    ledger._cache._conn.execute("PRAGMA busy_timeout = 50")  # type: ignore[union-attr]
    locker = sqlite3.connect(path, check_same_thread=False)

    class LocksOnTheSecondAsk(ByRow):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            reply = super().chat(messages, **kwargs)
            if str(messages[-1].content) == "have a nice day":
                locker.execute("BEGIN IMMEDIATE")
            return reply

    class Released(AnswerCache):
        def put(
            self,
            key: str,
            value: str,
            tokens: tuple[int, int] | None = None,
            refusal: str | None = None,
        ) -> None:
            if locker.in_transaction:
                locker.rollback()
            super().put(key, value, tokens, refusal)

    client = LocksOnTheSecondAsk(
        {
            "you are awful": [_tool_reply("toxic")],
            "have a nice day": [RuntimeError("503")] * 3 + [_tool_reply("not toxic")],
        }
    )

    answers = ask(
        PROMPT,
        ROWS,
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=Released(None),
        model="fake-12b",
        ledger=ledger,
    )

    assert answers == ["toxic", "not toxic"]
    found = sqlite3.connect(path).execute(
        "SELECT requests FROM tuning_spend WHERE run = ?", (ledger.run,)
    )
    assert found.fetchall() == [(2,)]


@pytest.mark.parametrize("side", ["host", "kernel"])
@pytest.mark.parametrize(("room", "sent"), [(-1e-9, 0), (1e-9, 1)])
def test_a_calls_worst_case_is_sized_as_the_estimate_sizes_a_call(
    tmp_path: Path, side: str, room: float, sent: int
) -> None:
    """On Claude the tool prompt Anthropic adds is most of a call's input, so a cap that
    pays for the record's text alone does not pay for the call. Day 8: the probe's input
    factor carries it, and the run's cap sizes the answer, read from the run's row by the
    kernel as the host has them."""
    from iterate.core.call_settings import CallSettings

    path = tmp_path / "answers.db"
    run = uuid.uuid4().hex
    record = {"text": "you are awful"}
    tokens_in = tuning.call_tokens_in(
        len(PROMPT.system) + len(render(PROMPT.user_template, record, ["text"])),
        answer_tool(LABELS),
        in_factor=5.0,
    )
    worst = tuning.per_call_usd(tokens_in, 128, 1.0, 5.0)
    host = SpendLedger.open(
        AnswerCache(path),
        run,
        provider="anthropic",
        model="claude-haiku-4-5",
        usd_per_1m_in=1.0,
        usd_per_1m_out=5.0,
        prices_read_on="2026-09-30",
        budget_usd=worst + room,
        cap_usd=worst + room,
        reserve_usd=0.0,
        call_usd=None,
        max_tokens=128,
    )
    host.plan(cap=worst + room, reserve=0.0, call_usd=1e-9, pass_calls=1, in_factor=5.0)
    ledger = host if side == "host" else SpendLedger.attach(AnswerCache(path), run)
    assert ledger is not None
    client = FakeClient([_tool_reply("toxic")], model="claude-haiku-4-5")

    def one_pass() -> list[str]:
        return ask(
            PROMPT,
            [record],
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            cache=AnswerCache(path),
            model="claude-haiku-4-5",
            ledger=ledger,
            settings=CallSettings(max_tokens=128, temperature=None),
        )

    if sent:
        assert one_pass() == ["toxic"]
    else:
        with pytest.raises(TuningBudgetSpent, match="cannot pay for another call"):
            one_pass()
    assert len(client.calls) == sent


class _AnthropicError(Exception):
    """An error from Anthropic's library, as far as the runtime reads one."""

    def __init__(self, status: int, error: dict[str, Any], said: str | None = None) -> None:
        body = {"type": "error", "error": error}
        super().__init__(said or f"Error code: {status} - {body}")
        self.status_code = status
        self.body = body


def _openai_error(kind: str, status: int, error: dict[str, Any]) -> Exception:
    """An error from the OpenAI library, which carries groq, together and deepseek."""
    import httpx
    import openai

    response = httpx.Response(
        status, request=httpx.Request("POST", "https://api.provider.test/v1/chat/completions")
    )
    return getattr(openai, kind)(  # type: ignore[no-any-return]
        f"Error code: {status} - {{'error': {error}}}", response=response, body=error
    )


_SPEND_LIMITS = {
    "anthropic-a-limit-set-on-the-account": lambda: _AnthropicError(
        400,
        {
            "type": "invalid_request_error",
            "message": "You have reached your specified API usage limits. You will regain "
            "access on 2026-11-01 at 00:00 UTC.",
        },
    ),
    "anthropic-the-tiers-monthly-cap": lambda: _AnthropicError(
        429,
        {
            "type": "rate_limit_error",
            "message": "This request would exceed your organization's monthly spend limit.",
            "details": {"error_code": "enforced_spend_limit_reached"},
        },
    ),
    "anthropic-a-bill-unpaid": lambda: _AnthropicError(
        402, {"type": "billing_error", "message": "Your credit balance is too low."}
    ),
    "groq-the-spend-limit": lambda: _openai_error(
        "BadRequestError",
        400,
        {
            "message": "Your organization has reached its spend limit.",
            "type": "invalid_request_error",
            "code": "blocked_api_access",
        },
    ),
    "openai-the-organizations-limit": lambda: _openai_error(
        "RateLimitError",
        429,
        {"message": "limit", "type": "requests", "code": "organization_spend_limit_exceeded"},
    ),
    "openai-the-projects-limit": lambda: _openai_error(
        "RateLimitError",
        429,
        {"message": "limit", "type": "requests", "code": "project_spend_limit_exceeded"},
    ),
    "openai-the-usage-limit-it-sets": lambda: _openai_error(
        "RateLimitError",
        429,
        {"message": "limit", "type": "requests", "code": "organization_usage_limit_exceeded"},
    ),
    "openai-the-keys-limit": lambda: _openai_error(
        "RateLimitError",
        429,
        {"message": "limit", "type": "requests", "code": "api_key_spend_limit_exceeded"},
    ),
    "openai-no-credit-left": lambda: _openai_error(
        "RateLimitError",
        429,
        {"message": "limit", "type": "requests", "code": "credit_balance_exhausted"},
    ),
    "openai-the-quota": lambda: _openai_error(
        "RateLimitError",
        429,
        {
            "message": "You exceeded your current quota.",
            "type": "insufficient_quota",
            "code": "insufficient_quota",
        },
    ),
    "together-the-monthly-limit": lambda: _openai_error(
        "APIStatusError", 402, {"message": "Credit limit exceeded.", "type": "credit_limit"}
    ),
    "deepseek-no-balance": lambda: _openai_error(
        "APIStatusError", 402, {"message": "Insufficient Balance", "type": "unknown_error"}
    ),
}


@pytest.mark.parametrize("error", list(_SPEND_LIMITS.values()), ids=list(_SPEND_LIMITS))
def test_a_providers_spend_limit_stops_the_pass_at_the_first_try(
    tmp_path: Path, error: Any
) -> None:
    """Never tried again, never asked again after the pass, never the model's answer."""
    ledger = _ledger(tmp_path / "answers.db", cap=None)
    client = FakeClient([error()])
    stats = AskStats()

    with pytest.raises(ProviderSpendLimit) as raised:
        ask(
            PROMPT,
            _comments(3),
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            model="fake-12b",
            max_workers=1,
            stats=stats,
            ledger=ledger,
            strict=False,
        )

    assert len(client.calls) == 1
    assert str(raised.value).startswith(
        "the provider says this account's spend limit is reached (HTTP 4"
    )
    assert (stats.no_reply, stats.unparseable) == (0, 0)
    assert ledger.stopped() == ("provider_spend_limit", str(raised.value))


@pytest.mark.parametrize(
    "first",
    [lambda: _text_reply("hmm"), lambda: ConnectionError("dropped")],
    ids=["unusable", "unanswered"],
)
def test_a_spend_limit_on_a_records_last_try_still_stops_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: Any
) -> None:
    """No try comes after it to refuse: the provider's words are never scored as the
    model's answer, and never waited on to be asked again."""
    from iterate.core import prompt_runtime

    slept: list[float] = []
    monkeypatch.setattr(prompt_runtime.time, "sleep", slept.append)
    ledger = _ledger(tmp_path / "answers.db", cap=None)
    client = FakeClient([first(), first(), _SPEND_LIMITS["groq-the-spend-limit"]()])

    with pytest.raises(ProviderSpendLimit):
        ask(
            PROMPT,
            _comments(1),
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            model="fake-12b",
            max_workers=1,
            ledger=ledger,
        )

    assert len(client.calls) == 3
    assert slept == []
    assert ledger.stopped() is not None


def test_what_the_provider_said_is_what_the_user_is_told() -> None:
    said = {name: _spend_limit(make()) for name, make in _SPEND_LIMITS.items()}

    assert said["anthropic-a-limit-set-on-the-account"] == (
        "the provider says this account's spend limit is reached (HTTP 400: You have "
        "reached your specified API usage limits. You will regain access on 2026-11-01 at "
        "00:00 UTC.)"
    )
    assert said["openai-the-quota"] == (
        "the provider says this account's spend limit is reached (HTTP 429: insufficient_quota)"
    )
    assert said["deepseek-no-balance"] == (
        "the provider says this account's spend limit is reached (HTTP 402: Insufficient Balance)"
    )


def test_a_code_only_in_the_words_of_an_unparsed_body_is_a_spend_limit() -> None:
    """A body that is not JSON leaves no field to read: the words are what there is."""
    import httpx
    import openai

    response = httpx.Response(
        429,
        request=httpx.Request("POST", "https://api.provider.test/v1/chat/completions"),
        text="upstream: insufficient_quota",
    )
    error = openai.RateLimitError("upstream: insufficient_quota", response=response, body=None)

    assert _spend_limit(error) == (
        "the provider says this account's spend limit is reached (HTTP 429: insufficient_quota)"
    )


def test_a_code_only_in_the_errors_details_is_a_spend_limit() -> None:
    error = _AnthropicError(
        429,
        {
            "type": "rate_limit_error",
            "message": "rate limited",
            "details": {"error_code": "enforced_spend_limit_reached"},
        },
        said="rate limited",
    )

    assert _spend_limit(error) == (
        "the provider says this account's spend limit is reached "
        "(HTTP 429: enforced_spend_limit_reached)"
    )


def test_a_code_only_on_the_error_or_in_its_type_is_a_spend_limit() -> None:
    """Where the words say nothing of it, the code the library lifted onto the error, or
    the error's type, still names the limit."""

    class CodedError(Exception):
        status_code = 429
        code = "insufficient_quota"

    by_type = _AnthropicError(429, {"type": "insufficient_quota", "message": "quota"}, said="quota")

    for error in (CodedError("You exceeded your current quota"), by_type):
        assert _spend_limit(error) == (
            "the provider says this account's spend limit is reached (HTTP 429: insufficient_quota)"
        )


def test_what_the_provider_said_is_cut_short_when_it_runs_long() -> None:
    error = _AnthropicError(402, {"type": "billing_error", "message": "word " * 60}, said="x")

    said = _spend_limit(error)

    assert said is not None
    detail = said.removeprefix(
        "the provider says this account's spend limit is reached (HTTP 402: "
    ).removesuffix(")")
    assert len(detail) == 120
    assert detail.endswith("wo...")


def test_a_spend_limit_stops_every_record_of_the_pass_with_no_ledger_too() -> None:
    """A delivered notebook run by hand: nothing is counted, and a record already being
    asked tries no more once the provider has said it."""
    asking, said = threading.Event(), threading.Event()
    limit = _SPEND_LIMITS["groq-the-spend-limit"]()

    class Capped(ByRow):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            text = str(messages[-1].content)
            with self._lock:
                self.asked.append(text)
            if text == "comment 0":
                asking.wait(5)
                said.set()
                raise limit
            asking.set()
            said.wait(5)
            time.sleep(0.05)
            # Unusable, so the record would be asked again.
            return _reply("hmm", 10, 1)

    client = Capped({})

    with pytest.raises(ProviderSpendLimit):
        ask(
            PROMPT,
            _comments(2),
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            max_workers=2,
        )

    assert sorted(client.asked) == ["comment 0", "comment 1"]


@pytest.mark.parametrize(
    "error",
    [
        lambda: _AnthropicError(
            429, {"type": "rate_limit_error", "message": "Number of request tokens exceeded"}
        ),
        lambda: _AnthropicError(
            400, {"type": "invalid_request_error", "message": "prompt is too long"}
        ),
        lambda: _openai_error(
            "RateLimitError",
            429,
            {"message": "Rate limit reached", "type": "requests", "code": "rate_limit_exceeded"},
        ),
        lambda: _openai_error(
            "BadRequestError",
            400,
            {"message": "Failed to call a function", "type": "x", "code": "tool_use_failed"},
        ),
        lambda: RuntimeError("503"),
    ],
    ids=["anthropic-busy", "anthropic-too-long", "openai-busy", "groq-bad-tool-call", "no-status"],
)
def test_an_error_that_is_not_a_spend_limit_is_left_as_it_was(error: Any) -> None:
    assert _spend_limit(error()) is None


def test_a_cell_counts_into_the_run_it_was_handed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.prompt_runtime import make_ask

    path = tmp_path / "answers.db"
    run = uuid.uuid4().hex
    host = SpendLedger.open(
        AnswerCache(path),
        run,
        provider="groq",
        model="llama-70b",
        usd_per_1m_in=1.0,
        usd_per_1m_out=5.0,
        prices_read_on="2026-09-30",
        budget_usd=5.0,
        cap_usd=5.0,
        reserve_usd=0.0,
        call_usd=0.001,
    )
    fast = ChatResponse(
        model="llama-70b",
        tool_calls=[ToolCall(id="1", name="answer", arguments={"value": "toxic"})],
        usage=Usage(prompt_tokens=1000, completion_tokens=0, rate=2.0),
    )
    monkeypatch.setattr(
        "iterate.llm.factory.build_client", lambda name, **kw: FakeClient([fast], model="llama-70b")
    )

    make_ask(
        columns=["text"],
        labels=LABELS,
        backend="groq",
        model="llama-70b",
        api_key="k",
        cache_path=path,
        scoped=True,
        run=run,
    )(PROMPT, ROWS)

    assert host.totals()["by_model"] == [
        {
            "scope": "groq|api.groq.com/openai/v1",
            "model": "llama-70b",
            "requests": 2,
            "prompt_tokens": 2000,
            "completion_tokens": 0,
            "usd": pytest.approx(0.004),
        }
    ]


def test_an_ask_with_no_open_run_counts_and_caps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.prompt_runtime import make_ask

    path = tmp_path / "answers.db"
    ended = _ledger(path, cap=0.000001)
    ended.close()
    monkeypatch.setattr(
        "iterate.llm.factory.build_client",
        lambda name, **kw: FakeClient([_tool_reply("toxic")], model="llama-70b"),
    )
    common = {"columns": ["text"], "labels": LABELS, "backend": "groq", "model": "llama-70b"}

    closed = make_ask(api_key="k", cache_path=path, run=ended.run, **common)(PROMPT, ROWS)
    no_cache = make_ask(api_key="k", run=ended.run, **common)(PROMPT, ROWS)
    no_run = make_ask(api_key="k", cache_path=tmp_path / "other.db", **common)(PROMPT, ROWS)

    assert closed == no_cache == no_run == ["toxic", "toxic"]
    assert sqlite3.connect(path).execute("SELECT count(*) FROM tuning_spend").fetchone() == (0,)


# ─── the call's settings, in the request and in the key (v0.7 Day 8) ─────────

# Filed by main a20e7ee (Day 7) for PROMPT on ROWS[0], scoped, per provider and model.
_DAY7_KEYS = {
    ("groq", None, "llama-70b"): (
        "f145988c993ff5e70f16f8e91bbcda5c1bc77daf89d7ff26cbabecceffd5ab45"
    ),
    ("anthropic", None, "claude-haiku-5-5"): (
        "2ee9fb82e6a98cf819cc900b68af621568a3245e95b59bb125d62a044d296798"
    ),
    ("ollama", "http://localhost:11434", "gemma4:12b"): (
        "0ab2fc296f50a522cdaefb06c0d32299496c83e6bf6685164501bf5b1c3c7f52"
    ),
    ("anthropic", None, "claude-haiku-4-5"): (
        "89ed67eaa019b1f9aec90a81e36c2688b883e2e4fada8233be9f5633a166e788"
    ),
}
_PRE_V07_KEY = "26aec45b8f568c22091e8f3fcea00f98d18f6026b9bba4a74cd35da24a842d6b"


def _rendered() -> str:
    return render(PROMPT.user_template, ROWS[0], ["text"])


def _day8_call(backend: str, base_url: str | None, model: str, **asked: Any) -> dict[str, object]:
    """The run's default settings for this model, resolved as the host resolves them,
    and what of them its answers are filed under."""
    from iterate.core.call_settings import THINK_CAP, AskedSettings, resolve, rules_for_run
    from iterate.core.prompt_runtime import call_key_for
    from iterate.llm import factory
    from tests.unit.card_fixtures import card

    provider = factory.provider_name(backend, base_url)
    record = card(model) if provider == "anthropic" else None
    settings = resolve(
        AskedSettings(**asked),
        rules_for_run(provider, model, card=record),
        default_cap=64,
        think_cap=THINK_CAP,
    )
    return call_key_for(settings, provider=provider, model=model, default_cap=64)


@pytest.mark.parametrize(("backend", "base_url", "model"), list(_DAY7_KEYS)[:3])
def test_at_day_7s_settings_an_answer_is_filed_where_day_7_filed_it(
    backend: str, base_url: str | None, model: str
) -> None:
    from iterate.core.prompt_runtime import _key
    from iterate.llm import factory

    scope = factory.cache_scope(backend, base_url)
    call = _day8_call(backend, base_url, model)

    assert call == {}
    assert _key(scope, model, PROMPT, _rendered(), call) == _DAY7_KEYS[backend, base_url, model]
    assert _key(scope, model, PROMPT, _rendered(), None) == _DAY7_KEYS[backend, base_url, model]
    # Unscoped, the key is the one before v0.7, settings or none.
    assert _key("", "llama-70b", PROMPT, _rendered(), {}) == _PRE_V07_KEY


def test_any_setting_that_is_not_day_7s_files_the_answer_apart() -> None:
    """Haiku 4.5 is no longer sent a temperature (call 11), so its answers are sampled
    and its temperature-0 answers are not reused; a cap of its own is a key of its own."""
    from iterate.core.prompt_runtime import _key
    from iterate.llm import factory

    haiku = ("anthropic", None, "claude-haiku-4-5")
    groq = ("groq", None, "llama-70b")
    capped = _day8_call(*groq, max_tokens=128)
    sampled = _day8_call(*haiku)

    assert capped == {"max_tokens": 128}
    assert sampled == {"temperature": None}
    assert (
        _key(factory.cache_scope("groq", None), "llama-70b", PROMPT, _rendered(), capped)
        != _DAY7_KEYS[groq]
    )
    assert (
        _key(
            factory.cache_scope("anthropic", None), "claude-haiku-4-5", PROMPT, _rendered(), sampled
        )
        != _DAY7_KEYS[haiku]
    )


@pytest.mark.parametrize(
    ("model", "filed"),
    [
        (
            "claude-sonnet-5-5",
            {"max_tokens": 512, "thinking": "between_tools", "tool": "auto", "strict": True},
        ),
        (
            "claude-opus-5-5",
            {
                "effort": "low",
                "max_tokens": 512,
                "strict": True,
                "thinking": "adaptive",
                "tool": "auto",
            },
        ),
        (
            "claude-fable-5-2",
            {
                "effort": "low",
                "max_tokens": 512,
                "strict": True,
                "thinking": "adaptive",
                "tool": "auto",
            },
        ),
    ],
)
def test_a_claude_day_7_never_called_files_its_answers_under_its_own_shape(
    model: str, filed: dict[str, object]
) -> None:
    from iterate.core.prompt_runtime import _key
    from iterate.llm import factory

    call = _day8_call("anthropic", None, model)
    scope = factory.cache_scope("anthropic", None)

    assert call == filed
    assert _key(scope, model, PROMPT, _rendered(), call) != _key(
        scope, model, PROMPT, _rendered(), None
    )


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5"])
def test_an_effort_level_on_a_claude_day_7_called_files_its_answers_apart(model: str) -> None:
    assert _day8_call("anthropic", None, model, effort="low") == {
        "effort": "low",
        "max_tokens": 512,
        "strict": True,
        "thinking": "adaptive",
        "tool": "auto",
    }


def test_make_ask_finds_day_7s_answer_at_day_7s_settings_and_asks_again_at_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import make_ask

    path = tmp_path / "answers.db"
    AnswerCache(path).put(_DAY7_KEYS["groq", None, "llama-70b"], "toxic")
    client = FakeClient([_tool_reply("not toxic")], model="llama-70b")
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda name, **kw: client)
    common = {"columns": ["text"], "labels": LABELS, "backend": "groq", "model": "llama-70b"}
    same, other = AskStats(), AskStats()

    kept = make_ask(
        api_key="k", cache_path=path, scoped=True, settings=CallSettings(64).as_dict(), **common
    )(PROMPT, ROWS[:1], stats=same)
    asked = make_ask(
        api_key="k", cache_path=path, scoped=True, settings=CallSettings(128).as_dict(), **common
    )(PROMPT, ROWS[:1], stats=other)

    assert (kept, same.cached, same.calls) == (["toxic"], 1, 0)
    assert (asked, other.cached, other.calls) == (["not toxic"], 0, 1)
    assert client.caps_seen == [128]


class _Recording(FakeClient):
    """Every request as it was sent."""

    def __init__(self, replies: Sequence[Any], *, model: str = "fake-12b") -> None:
        super().__init__(replies, model=model)
        self.requests: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.requests.append(
            {
                "messages": [m.model_dump() for m in messages],
                "tools": [t.model_dump() for t in tools or []],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return super().chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)


def _day7_request(labels: Sequence[str] | None, cap: int) -> dict[str, Any]:
    from iterate.schemas.llm import Message

    return {
        "messages": [
            Message(role="system", content=PROMPT.system).model_dump(),
            Message(role="user", content=_rendered()).model_dump(),
        ],
        "tools": [answer_tool(labels).model_dump()],
        "temperature": 0.0,
        "max_tokens": cap,
    }


@pytest.mark.parametrize(("labels", "cap"), [(LABELS, 64), (None, 512)])
def test_a_notebook_with_no_settings_sends_day_7s_request(
    monkeypatch: pytest.MonkeyPatch, labels: list[str] | None, cap: int
) -> None:
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import make_ask

    client = _Recording([_tool_reply("toxic")])
    monkeypatch.setattr("iterate.llm.factory.build_client", lambda name, **kw: client)
    common = {"columns": ["text"], "labels": labels, "backend": "ollama", "model": "fake-12b"}

    make_ask(**common)(PROMPT, ROWS[:1])
    make_ask(**common, settings=CallSettings(cap).as_dict())(PROMPT, ROWS[:1])

    assert client.requests == [_day7_request(labels, cap)] * 2


def test_the_settings_reach_every_call_and_its_worst_case(tmp_path: Path) -> None:
    from iterate.core.call_settings import CallSettings

    client = _Recording([_text_reply("hmm"), _tool_reply("toxic")])
    ledger = _ledger(tmp_path / "answers.db", cap=1.0)
    weighed: list[int] = []
    worst = ledger.worst_call_usd

    def spy(*args: Any, **kwargs: Any) -> float | None:
        weighed.append(args[3] if len(args) > 3 else kwargs["answer_cap"])
        return worst(*args, **kwargs)

    ledger.worst_call_usd = spy  # type: ignore[method-assign]

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        ledger=ledger,
        settings=CallSettings(max_tokens=300, temperature=None),
    )

    assert [(r["temperature"], r["max_tokens"]) for r in client.requests] == [(None, 300)] * 2
    assert set(weighed) == {300}


def test_an_unusable_answer_the_model_gave_is_cached_and_not_billed_again(
    tmp_path: Path,
) -> None:
    """Call 4: a reply that landed and never became usable is the model's answer to that
    request. Asked again it would bill again, and on a fixed sample every rank would."""
    cache = AnswerCache(tmp_path / "answers.db")
    client = FakeClient([_text_reply("hmm, hard to say")])
    first, again = AskStats(), AskStats()

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=first,
    )
    answers = ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=again,
    )

    assert answers == [UNPARSEABLE]
    assert (first.calls, first.unparseable, len(client.calls)) == (1, 1, 3)
    assert (again.calls, again.cached, again.unparseable) == (0, 1, 1)
    # Filed at its last reply, so a resubmit still prices the record.
    assert (again.served_records, again.served_prompt_tokens) == (1, 10)


def test_a_record_the_provider_turned_away_or_never_answered_is_not_cached(
    tmp_path: Path,
) -> None:
    """A 400 for the request as sent is scored wrong but asked again; a transport error
    is no answer at all."""

    class TurnedDownError(Exception):
        status_code = 400

    cache = AnswerCache(tmp_path / "answers.db")
    turned = ByRow({"you are awful": [TurnedDownError("tool_use_failed")] * 3})
    missed = ByRow({"have a nice day": [RuntimeError("503")] * 6})

    assert ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: turned,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        retries=2,
    ) == [UNPARSEABLE]
    with pytest.raises(NoReplyError):
        ask(
            PROMPT,
            ROWS[1:],
            client_factory=lambda: missed,
            columns=["text"],
            labels=LABELS,
            cache=cache,
            retries=2,
        )

    back = ByRow({"you are awful": [_tool_reply("toxic")], "have a nice day": [_tool_reply("x")]})
    stats = AskStats()
    ask(
        PROMPT,
        ROWS,
        client_factory=lambda: back,
        columns=["text"],
        labels=LABELS,
        cache=cache,
        stats=stats,
    )
    assert (stats.calls, stats.cached) == (2, 0)


def test_a_pass_admission_refuses_says_how_many_calls_it_needed(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path / "answers.db", cap=0.000001, call_usd=0.001)
    rows = [{"text": f"comment {i}"} for i in range(20)]

    with pytest.raises(PassTooBig) as refused:
        ask(
            PROMPT,
            rows,
            client_factory=lambda: FakeClient([_tool_reply("toxic")]),
            columns=["text"],
            labels=LABELS,
            ledger=ledger,
        )

    assert refused.value.calls == 20


@pytest.mark.parametrize(
    ("metric", "kind", "truth", "answers"),
    [
        (
            "f1",
            "classification",
            ["toxic", "not toxic", "toxic", "toxic"],
            ["toxic", UNPARSEABLE, "not toxic", "toxic"],
        ),
        (
            "f1_macro",
            "classification",
            ["a", "b", "c", "a", "b"],
            ["a", "b", "b", UNPARSEABLE, "b"],
        ),
        ("rmse", "regression", [1.0, 2.0, 3.0, 4.0], ["1.5", UNPARSEABLE, "2.0", "4.0"]),
        ("pearson", "regression", [1.0, 2.0, 3.0, 4.0], ["1.5", "2.5", UNPARSEABLE, "3.0"]),
    ],
)
def test_the_session_scorer_is_evaluates_number_higher_always_better(
    metric: str, kind: str, truth: list[Any], answers: list[str]
) -> None:
    from iterate.core.prompt_runtime import scorer_for
    from iterate.core.scoring import direction, score

    median = 2.5
    if kind == "regression":
        preds = [median if a == UNPARSEABLE else float(a) for a in answers]
        expected = score("regression", truth, preds, include=(metric,))[metric]
    else:
        expected = score("classification", truth, answers, include=(metric,), open_vocabulary=True)[
            metric
        ]
    sign = 1.0 if direction(metric) == "maximize" else -1.0

    assert scorer_for(metric, kind, median=median)(truth, answers) == pytest.approx(sign * expected)


# ─── a refusal and a reply cut at the cap (v0.7 Day 8) ──────────────────────


def _refused(category: str | None, *, tokens: tuple[int, int] = (400, 3)) -> ChatResponse:
    return ChatResponse(
        model="claude-opus-5-5",
        finish_reason="refusal",
        refusal=category or "uncategorized",
        usage=Usage(prompt_tokens=tokens[0], completion_tokens=tokens[1]),
    )


def _cut_while_thinking(cap: int = 512) -> ChatResponse:
    return ChatResponse(
        model="claude-opus-5-5",
        finish_reason="max_tokens",
        usage=Usage(prompt_tokens=400, completion_tokens=cap, thinking_tokens=cap),
    )


def test_a_refusal_is_not_asked_again_and_names_its_category_in_the_error() -> None:
    client = FakeClient([_refused("frontier_llm")])
    stats = AskStats()

    answers = ask(
        PROMPT, ROWS[:1], client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats
    )

    assert answers == [UNPARSEABLE]
    assert len(client.calls) == 1
    assert stats.errors == ["Claude refused (frontier_llm)"]
    assert stats.refusals == {"frontier_llm": 1}
    assert stats.unparseable == 1
    # The one try was billed, and counted.
    assert (stats.prompt_tokens, stats.completion_tokens) == (400, 3)


def test_refusals_are_counted_by_category_in_the_pass_line() -> None:
    replies = {
        "you are awful": _refused("cyber"),
        "have a nice day": _refused(None),
        "third": _refused("cyber"),
        "fourth": _tool_reply("toxic"),
    }

    class ByRecord(FakeClient):
        def chat(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            super().chat(messages, **kwargs)
            return replies[str(messages[-1].content)]

    client = ByRecord([_tool_reply("unused")])
    stats = AskStats()
    rows = [*ROWS, {"text": "third"}, {"text": "fourth"}]

    ask(PROMPT, rows, client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats)

    assert len(client.calls) == 4
    assert stats.refusals == {"cyber": 2, "uncategorized": 1}
    assert stats.summary() == (
        "4 calls, 0 cached, 3 unparseable, 3 refused by Claude (2 cyber, 1 uncategorized)"
    )


def test_a_reasoning_extraction_refusal_tells_the_coder_what_its_prompt_asks() -> None:
    client = FakeClient([_refused("reasoning_extraction")])
    stats = AskStats()

    ask(PROMPT, ROWS[:1], client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats)

    said = stats.summary()
    assert "1 refused by Claude (1 reasoning_extraction)" in said
    assert said.endswith(
        "; reasoning_extraction means the prompt asks the model to write out its reasoning, "
        "which Claude declines: ask for the answer alone"
    )


def test_a_refusal_is_filed_as_the_models_unusable_answer_and_not_billed_again(
    tmp_path: Path,
) -> None:
    path = tmp_path / "answers.db"
    client = FakeClient([_refused("bio")])

    for _ in range(2):
        ask(
            PROMPT,
            ROWS[:1],
            client_factory=lambda: client,
            columns=["text"],
            labels=LABELS,
            cache=AnswerCache(path),
        )

    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("effort", "remedy"),
    [
        ("high", "raise --target-max-tokens or lower --target-effort"),
        # Low is the lowest level a model lists: a kernel names no lower one.
        ("low", "raise --target-max-tokens"),
    ],
)
def test_a_reply_cut_while_thinking_is_not_asked_again_and_names_what_lifts_it(
    effort: str, remedy: str
) -> None:
    from iterate.core.call_settings import CallSettings

    settings = CallSettings(
        max_tokens=512,
        temperature=None,
        effort=effort,
        thinking="adaptive",
        tool="auto",
        strict=True,
    )
    client = FakeClient([_cut_while_thinking()])
    stats = AskStats()

    answers = ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        stats=stats,
        settings=settings,
    )

    assert answers == [UNPARSEABLE]
    assert len(client.calls) == 1
    assert stats.cut == 1
    assert stats.errors == [
        f"the model thought until the 512-token cap and its answer was cut: {remedy}"
    ]
    assert stats.summary().endswith(f"1 cut at the answer cap ({remedy})")


def _cut_writing(cap: int = 512) -> ChatResponse:
    """A reply that wrote text up to the cap, with no thinking and no tool call."""
    return ChatResponse(
        model="claude-sonnet-5-5",
        content="This tweet uses a sarcastic tone, since",
        finish_reason="max_tokens",
        usage=Usage(prompt_tokens=400, completion_tokens=cap),
    )


def test_a_reply_cut_with_the_tool_left_to_the_model_is_not_asked_again() -> None:
    """With tool_choice auto the model writes before it calls the tool, and the same cap
    cuts it again: one call, counted once, and no --target-effort, which between_tools
    has no lower level of."""
    from iterate.core.call_settings import CallSettings

    settings = CallSettings(
        max_tokens=512, temperature=None, thinking="between_tools", tool="auto", strict=True
    )
    client = FakeClient([_cut_writing(), _tool_reply("toxic")])
    stats = AskStats()

    answers = ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        stats=stats,
        settings=settings,
    )

    assert answers == [UNPARSEABLE]
    assert len(client.calls) == 1
    assert (stats.cut, stats.unparseable, stats.calls) == (1, 1, 1)
    assert (stats.prompt_tokens, stats.completion_tokens) == (400, 512)
    assert stats.errors == [
        "the model wrote until the 512-token cap and its answer was cut: raise --target-max-tokens"
    ]
    assert stats.summary() == (
        "1 calls, 0 cached, 1 unparseable, 1 cut at the answer cap (raise --target-max-tokens)"
    )


def test_a_reply_cut_with_the_tool_forced_is_asked_again_as_before() -> None:
    from iterate.core.call_settings import CallSettings

    settings = CallSettings(max_tokens=64, temperature=None, thinking="disabled", tool="forced")
    client = FakeClient([_cut_writing(64), _tool_reply("toxic")])
    stats = AskStats()

    answers = ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        stats=stats,
        settings=settings,
    )

    assert answers == ["toxic"]
    assert len(client.calls) == 2
    assert (stats.cut, stats.unparseable) == (0, 0)


def test_a_refusal_served_from_the_cache_keeps_its_category(tmp_path: Path) -> None:
    """A pass in a later run names it and keeps the hint, and the probe judges it as it
    judged it fresh."""
    path = tmp_path / "answers.db"
    client = FakeClient([_refused("reasoning_extraction")])
    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=AnswerCache(path),
    )
    stats = AskStats()

    answers = ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        cache=AnswerCache(path),
        stats=stats,
    )

    assert answers == [UNPARSEABLE]
    assert len(client.calls) == 1
    assert stats.refusals == {"reasoning_extraction": 1}
    assert stats.summary().startswith(
        "0 calls, 1 cached, 1 unparseable, 1 refused by Claude (1 reasoning_extraction); "
        "reasoning_extraction means the prompt asks"
    )


def test_a_reply_cut_with_no_thinking_is_asked_again_as_before() -> None:
    cut = ChatResponse(
        model="fake-12b", finish_reason="length", usage=Usage(prompt_tokens=10, completion_tokens=64)
    )
    client = FakeClient([cut, _tool_reply("toxic")])
    stats = AskStats()

    answers = ask(
        PROMPT, ROWS[:1], client_factory=lambda: client, columns=["text"], labels=LABELS, stats=stats
    )

    assert answers == ["toxic"]
    assert (len(client.calls), stats.cut) == (2, 0)


def test_a_strict_request_offers_the_closed_answer_tool() -> None:
    from iterate.core.call_settings import CallSettings

    settings = CallSettings(max_tokens=64, temperature=None, tool="auto", strict=True)
    client = FakeClient([_tool_reply("toxic")])

    ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        settings=settings,
    )

    (tools,) = client.tools_seen
    assert tools is not None
    assert tools[0].parameters == {
        "type": "object",
        "properties": {
            "value": {
                "type": "string",
                "description": "The answer for this record.",
                "enum": LABELS,
            }
        },
        "required": ["value"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    ("low", "high", "words"),
    [
        (1.0, 5.0, "The value for this record, from 1 to 5."),
        (0.0, None, "The value for this record, 0 or more."),
        (None, 10.5, "The value for this record, 10.5 or less."),
        (None, None, "The value for this record."),
    ],
)
def test_a_strict_number_tool_says_its_range_and_drops_the_bounds_a_strict_tool_refuses(
    low: float | None, high: float | None, words: str
) -> None:
    from iterate.core.prompt_runtime import numeric_answer_tool

    strict = numeric_answer_tool(low, high, strict=True).parameters
    loose = numeric_answer_tool(low, high).parameters

    assert strict["additionalProperties"] is False
    assert strict["properties"]["value"] == {"type": "number", "description": words}
    assert "additionalProperties" not in loose
    if low is not None:
        assert loose["properties"]["value"]["minimum"] == low


def test_make_ask_binds_its_settings_into_the_client_it_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import make_ask

    built: list[dict[str, Any]] = []

    def build(backend: str, **kwargs: Any) -> FakeClient:
        built.append(kwargs)
        return FakeClient([_tool_reply("toxic")], model="claude-opus-5-5")

    monkeypatch.setattr("iterate.llm.factory.build_target_client", build)
    settings = CallSettings(
        max_tokens=512, temperature=None, effort="low", thinking="adaptive", tool="auto", strict=True
    )

    make_ask(
        columns=["text"],
        labels=LABELS,
        backend="anthropic",
        model="claude-opus-5-5",
        api_key="k",
        settings=settings.as_dict(),
    )(PROMPT, ROWS[:1])
    make_ask(
        columns=["text"], labels=LABELS, backend="anthropic", model="claude-opus-5-5", api_key="k"
    )(PROMPT, ROWS[:1])

    assert [kwargs["settings"] for kwargs in built] == [settings, None]


def test_a_forced_tool_the_model_does_not_take_is_tried_once_and_not_cached(
    tmp_path: Path,
) -> None:
    """Anthropic's 400 names the request as sent, so every try gets it; it is not the
    model's answer, so nothing is filed for it."""
    import httpx

    anthropic = pytest.importorskip("anthropic")
    body = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": 'tool_choice: type "tool" and "any" are not supported for this model.',
        },
    }
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    refused = anthropic.BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=request, json=body),
        body=body,
    )
    client = FakeClient([refused])
    stats = AskStats()
    path = tmp_path / "answers.db"

    answers = ask(
        PROMPT,
        ROWS[:1],
        client_factory=lambda: client,
        columns=["text"],
        labels=LABELS,
        stats=stats,
        cache=AnswerCache(path),
    )

    assert answers == [UNPARSEABLE]
    assert len(client.calls) == 1
    assert 'tool_choice: type "tool" and "any" are not supported' in stats.errors[0]
    assert sqlite3.connect(path).execute("SELECT count(*) FROM answers").fetchone() == (0,)
