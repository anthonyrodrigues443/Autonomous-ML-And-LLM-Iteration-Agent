"""Tests for the LLM backend factory."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import OpenAI

from iterate.core.call_settings import CallSettings
from iterate.llm import factory, openai_compatible
from iterate.llm.factory import (
    UnknownBackendError,
    build_client,
    harness_refusal,
    resolve_base_url,
)
from iterate.llm.ollama_client import OllamaClient
from iterate.llm.openai_compatible import OpenAICompatibleClient
from iterate.llm.openai_harness import OpenAIHarnessClient
from iterate.schemas.llm import Message, ToolCall, ToolSpec
from iterate.userconfig import SavedProvider
from tests.unit.ollama_fixtures import GARBLED_ANSWER, stand_in

pytestmark = pytest.mark.unit


def test_default_backend_is_ollama() -> None:
    assert isinstance(build_client(), OllamaClient)


def test_explicit_ollama_backend() -> None:
    assert isinstance(build_client("ollama"), OllamaClient)


def test_openai_compatible_backend() -> None:
    client = build_client("openai-compatible", api_key="sk-fake")
    assert isinstance(client, OpenAICompatibleClient)


def test_cloud_aliases_route_to_openai_compatible() -> None:
    for alias in ("groq", "together", "deepseek", "vllm"):
        assert isinstance(build_client(alias, api_key="sk-fake"), OpenAICompatibleClient)


def test_cloud_alias_supplies_its_base_url() -> None:
    # A known cloud alias resolves its own URL (so the user needs only backend+key+model).
    assert resolve_base_url("groq", None) == "https://api.groq.com/openai/v1"
    assert resolve_base_url("openai", None) == "https://api.openai.com/v1"
    assert resolve_base_url("deepseek", None) == "https://api.deepseek.com/v1"


def test_explicit_base_url_overrides_alias() -> None:
    assert resolve_base_url("groq", "http://localhost:8000/v1") == "http://localhost:8000/v1"


def test_generic_aliases_have_no_default_url() -> None:
    # openai-compatible / vllm have no canonical URL; the user must supply one.
    assert resolve_base_url("openai-compatible", None) is None
    assert resolve_base_url("vllm", None) is None


def test_unknown_backend_raises() -> None:
    with pytest.raises(UnknownBackendError, match="unknown backend"):
        build_client("not-a-real-backend")


def test_model_override_threads_through_to_ollama() -> None:
    client = build_client("ollama", model="qwen3:8b")
    assert client.model == "qwen3:8b"


def test_think_defaults_off_and_threads_through_to_ollama() -> None:
    assert build_client("ollama")._think is False
    assert build_client("ollama", think=True)._think is True


def test_think_warns_and_is_ignored_for_openai_compatible(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="iterate.llm.factory"):
        client = build_client("groq", api_key="sk-fake", think=True)
    assert isinstance(client, OpenAICompatibleClient)
    assert "only applies to the ollama backend" in caplog.text


# ─── the harness on OpenAI, and what every other backend is sent ─────────────


@pytest.mark.parametrize(
    "model",
    [
        *["gpt-4", "gpt-4-turbo", "gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini-2024-07-18"],
        *["gpt-3.5-turbo", "chatgpt-4o-latest"],
        *["ft:gpt-4o-mini-2024-07-18:acme::a1", "ft:gpt-3.5-turbo-0125:acme::a1"],
    ],
)
def test_openais_older_chat_models_run_the_loop_over_chat_completions(model: str) -> None:
    client = build_client("openai", model=model, api_key="k")
    assert isinstance(client, OpenAICompatibleClient)
    assert client.model == model


@pytest.mark.parametrize(
    "model",
    [
        *["gpt-6-luna", "gpt-6.2-sol", "gpt-5.5", "gpt-5-mini", "o3", "o4-mini", "chat-latest"],
        *["ft:o4-mini-2025-04-16:acme::a1", "a-name-iterate-has-not-seen"],
    ],
)
def test_every_other_model_of_openais_runs_the_loop_over_the_responses_api(model: str) -> None:
    client = build_client("openai", model=model, api_key="k")
    assert isinstance(client, OpenAIHarnessClient)
    assert client.model == model


@pytest.mark.parametrize(
    ("name", "address"),
    [
        ("openai", None),
        ("openai", "https://eu.api.openai.com/v1"),
        ("openai-compatible", "https://api.openai.com/v1"),
        ("vllm", "https://API.openai.com./v1"),
        ("groq", "https://api.openai.com/v1"),
    ],
)
def test_openais_own_host_is_openais_whatever_the_backend_is_called(
    name: str, address: str | None
) -> None:
    thinks = build_client(name, model="gpt-6-luna", base_url=address, api_key="k")
    older = build_client(name, model="gpt-4.1", base_url=address, api_key="k")
    assert isinstance(thinks, OpenAIHarnessClient)
    assert isinstance(older, OpenAICompatibleClient)
    assert thinks._client.base_url == older._client.base_url
    assert thinks._client.base_url == f"{address or 'https://api.openai.com/v1'}/".lower()


def test_the_model_the_address_and_the_key_left_out_are_the_settings_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iterate.config import get_settings

    # Not the library's own default, where it would go with no address given to it.
    monkeypatch.setenv("ITERATE_BACKEND_URL", "https://eu.api.openai.com/v1")
    monkeypatch.setenv("ITERATE_BACKEND_API_KEY", "the-harness-key")
    monkeypatch.setenv("ITERATE_MODEL", "gpt-6-luna")
    get_settings.cache_clear()
    try:
        client = build_client("openai-compatible")
    finally:
        get_settings.cache_clear()
    assert isinstance(client, OpenAIHarnessClient)
    assert (client.model, client._client.api_key) == ("gpt-6-luna", "the-harness-key")
    assert client._client.base_url == "https://eu.api.openai.com/v1/"


@pytest.mark.parametrize("settings", [None, CallSettings(max_tokens=64)])
def test_the_model_under_test_is_never_called_as_the_harness_is(
    settings: CallSettings | None,
) -> None:
    client = factory.build_target_client(
        "openai", model="gpt-6-luna", base_url=None, api_key="k", settings=settings
    )
    assert not isinstance(client, OpenAIHarnessClient)


_TURN = [
    Message(role="system", content="You are the coder."),
    Message(role="user", content="The brief."),
    Message(role="assistant", tool_calls=[ToolCall(id="c1", name="run", arguments={"n": 1})]),
    Message(role="tool", name="run", tool_call_id="c1", content="ok"),
]
_RUN = ToolSpec(name="run", description="Run a cell.", parameters={"type": "object"})
_RUN_SENT = {
    "type": "function",
    "function": {"name": "run", "description": "Run a cell.", "parameters": {"type": "object"}},
}
# What v0.7.0 sent for this turn, field by field in the order it sent them, but for the
# model, whose place is the library's.
_CHAT_BODY = {
    "messages": [
        {"role": "system", "content": "You are the coder."},
        {"role": "user", "content": "The brief."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run", "arguments": '{"n": 1}'},
                }
            ],
        },
        {"role": "tool", "content": "ok", "name": "run", "tool_call_id": "c1"},
    ],
    "max_tokens": 4096,
    "temperature": 0.2,
    "tools": [_RUN_SENT],
}
_OLLAMA_BODY = {
    "think": False,
    "stream": False,
    "messages": [
        {"role": "system", "content": "You are the coder."},
        {"role": "user", "content": "The brief."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "run", "arguments": {"n": 1}}}],
        },
        {"role": "tool", "content": "ok", "tool_name": "run"},
    ],
    "tools": [_RUN_SENT],
    "options": {"num_ctx": 16384, "temperature": 0.2, "num_predict": 4096},
}


def _as_sent(content: bytes, model: str) -> str:
    body = json.loads(content)
    assert body.pop("model") == model
    return json.dumps(body)


@pytest.mark.parametrize(
    ("name", "address", "url"),
    [
        ("groq", None, "https://api.groq.com/openai/v1/chat/completions"),
        ("together", None, "https://api.together.xyz/v1/chat/completions"),
        ("deepseek", None, "https://api.deepseek.com/v1/chat/completions"),
        (
            "openai-compatible",
            "https://api.anthropic.com/v1/",
            "https://api.anthropic.com/v1/chat/completions",
        ),
        ("openai-compatible", "https://gw.test/v1", "https://gw.test/v1/chat/completions"),
        ("vllm", "http://gpu:8000/v1", "http://gpu:8000/v1/chat/completions"),
        ("vllm", None, "http://localhost:11434/v1/chat/completions"),
        ("openai", "http://localhost:8000/v1", "http://localhost:8000/v1/chat/completions"),
    ],
)
@pytest.mark.parametrize("model", ["the-model", "gpt-6-luna"])
def test_a_harness_anywhere_else_is_sent_what_it_was_before(
    name: str, address: str | None, url: str, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant"}}
        reply = {"id": "c", "object": "chat.completion", "created": 0, "model": model}
        return httpx.Response(200, json={**reply, "choices": [choice]})

    def library(**given: Any) -> OpenAI:
        return OpenAI(**given, http_client=httpx.Client(transport=httpx.MockTransport(answer)))

    monkeypatch.setattr(openai_compatible, "OpenAI", library)
    client = build_client(name, model=model, base_url=address, api_key="k")
    client.chat(_TURN, tools=[_RUN], temperature=0.2, max_tokens=4096)

    (request,) = sent
    assert (request.method, str(request.url)) == ("POST", url)
    assert request.headers["authorization"] == "Bearer k"
    assert _as_sent(request.content, model) == json.dumps(_CHAT_BODY)


def test_ollama_is_sent_what_it_was_before(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = stand_in(monkeypatch, lambda payload: (200, '{"message": {"content": "ok"}}'))
    client = build_client("ollama", model="gpt-6-luna")
    client.chat(_TURN, tools=[_RUN], temperature=0.2, max_tokens=4096)

    (content,) = sent
    assert _as_sent(content, "gpt-6-luna") == json.dumps(_OLLAMA_BODY)


# ─── the harness's key and model, asked about before a run ───────────────────


class _Lists:
    """A provider's free list of models: the names it serves, or the status it answers
    with, and who was asked."""

    def __init__(self, *serves: str | factory.Listed, status: int | None = None) -> None:
        self._serves = list(serves)
        self._status = status
        self.asked: list[tuple[str, str | None, str | None, float]] = []

    def __call__(self, provider: factory.Provider, timeout: float, model: str | None) -> Any:
        self.asked.append((provider.name, provider.base_url, provider.api_key, timeout))
        if self._status is not None:
            error = RuntimeError("no list")
            error.status_code = self._status  # type: ignore[attr-defined]
            raise error
        return self._serves or None


def _refusal(lists: _Lists, backend: str = "openai", **given: Any) -> str | None:
    asked: dict[str, Any] = {"model": "gpt-6-luna", "base_url": None, "api_key": "sk"}
    return harness_refusal(backend, **{**asked, **given}, lister=lists)


def _refusal_under_test(lists: _Lists, company: str = "openai", *, model: str) -> str | None:
    """The same question, asked of the model under test."""
    provider = factory.Provider(company, resolve_base_url(company, None), "sk")
    return factory.refused_key(provider, model=model, lister=lists)


_BOTH_CHECKS = pytest.mark.parametrize("refusal", [_refusal, _refusal_under_test])


@pytest.mark.parametrize(
    ("key_from", "which"),
    [
        ("OPENAI_API_KEY", "the openai key from OPENAI_API_KEY"),
        ("--api-key", "the openai key from --api-key"),
        ("the saved config", "the openai key from the saved config"),
        ("", "the openai key"),
    ],
)
def test_a_refused_harness_key_says_where_it_came_from_and_how_to_pass_another(
    key_from: str, which: str
) -> None:
    """Never ITERATE_TARGET_API_KEY, which holds the key of the model under test."""
    assert _refusal(_Lists(status=401), key_from=key_from) == (
        f"api.openai.com refused {which}. Check the key, or pass another with --api-key"
    )


def test_a_harness_model_not_served_is_refused_with_the_ones_that_are() -> None:
    lists = _Lists("gpt-6.2-sol", "gpt-6-luna")
    assert _refusal(lists) is None
    assert _refusal(lists, model="gpt-6-lunar") == (
        "openai's model list has no gpt-6-lunar for this key. It has: gpt-6-luna, gpt-6.2-sol"
    )
    assert _refusal(lists, model=None) is None
    assert lists.asked == [("openai", "https://api.openai.com/v1", "sk", 5.0)] * 3

    long = _Lists(*(f"model-{n}" for n in range(13)))
    assert _refusal(long, timeout=2.0) == (
        "openai's model list has no gpt-6-luna for this key. Check the name there"
    )
    assert long.asked == [("openai", "https://api.openai.com/v1", "sk", 2.0)]


_LONG_LIST = (
    *("gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "gpt-5.4", "gpt-5.4-mini", "gpt-5.5", "o3"),
    *("gpt-5.6-luna", "gpt-5.6-sol", "gpt-6-luna", "gpt-6-sol", "gpt-6.2-sol", "gpt-6.3-astra"),
)


@_BOTH_CHECKS
@pytest.mark.parametrize(
    ("typed", "closest"),
    [
        ("gpt-6-lunar", "gpt-6-luna, gpt-5.6-luna, gpt-6-sol"),
        ("GPT6-Luna", "gpt-6-luna, gpt-5.6-luna, gpt-6-sol"),
        ("gpt-6.3", "gpt-6.3-astra, gpt-5.5, gpt-5.4"),
        ("gpt-5", "gpt-5.4, gpt-5.5, gpt-5.6-sol"),
        ("gpt-6-luna-2026-09-01", "gpt-6-luna, gpt-5.6-luna"),
    ],
)
def test_a_long_list_gives_the_names_closest_to_the_one_typed(
    refusal: Any, typed: str, closest: str
) -> None:
    assert refusal(_Lists(*_LONG_LIST), model=typed) == (
        f"openai's model list has no {typed} for this key. The closest it has: {closest}"
    )


@_BOTH_CHECKS
def test_a_name_openai_answers_to_and_does_not_list_goes_as_the_model_it_stands_for(
    refusal: Any,
) -> None:
    lists = _Lists("gpt-5.6-sol", "another-model")
    assert refusal(lists, "openai", model="gpt-5.6") is None
    # Once OpenAI lists it, it goes by its own row.
    assert refusal(_Lists("gpt-5.6"), "openai", model="gpt-5.6") is None
    assert refusal(lists, "groq", model="gpt-5.6") == (
        "groq's model list has no gpt-5.6 for this key. It has: another-model, gpt-5.6-sol"
    )
    assert refusal(_Lists("another-model"), "openai", model="gpt-5.6") == (
        "gpt-5.6 stands for gpt-5.6-sol, and openai's model list has no gpt-5.6-sol for this "
        "key. It has: another-model"
    )
    gone = factory.Listed("gpt-5.6-sol", shutdown=date(2026, 12, 11))
    assert refusal(_Lists(gone, "another-model"), "openai", model="gpt-5.6") == (
        "gpt-5.6 stands for gpt-5.6-sol, and openai shut gpt-5.6-sol down on 2026-12-11, as "
        "its model list says. It has: another-model"
    )


class _OnDec12(datetime):
    """Dec 12 in UTC, and already the 13th where the Mac is."""

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        return datetime(2026, 12, 12 if tz is UTC else 13, tzinfo=tz)


@_BOTH_CHECKS
@pytest.mark.parametrize(("day", "gone"), [(11, True), (12, False), (13, False)])
def test_a_model_is_refused_from_the_day_after_the_one_its_list_says_it_shuts_down_on(
    monkeypatch: pytest.MonkeyPatch, refusal: Any, day: int, gone: bool
) -> None:
    monkeypatch.setattr(factory, "datetime", _OnDec12)
    ends = factory.Listed("gpt-5-mini", shutdown=date(2026, 12, day))
    said = f"openai shut gpt-5-mini down on 2026-12-{day}, as its model list says. "
    for names, instead in (
        ((), "Name another model"),
        (("gpt-6-luna",), "It has: gpt-6-luna"),
        (_LONG_LIST, "The closest it has: gpt-5.4-mini, gpt-4o-mini, gpt-4.1-mini"),
    ):
        lists = _Lists(ends, *names)
        assert refusal(lists, model="gpt-5-mini") == (said + instead if gone else None)
        # A name that is gone is never one to copy, and one that is going says when.
        instead = str(refusal(lists, model="gpt-5-min"))
        assert ("gpt-5-mini" in instead) is not gone
        assert (f"gpt-5-mini (shuts down 2026-12-{day})" in instead) is not gone


@pytest.mark.parametrize(
    ("backend", "address", "company", "asked_at"),
    [
        ("groq", None, "groq", "https://api.groq.com/openai/v1"),
        ("together", None, "together", "https://api.together.xyz/v1"),
        ("deepseek", None, "deepseek", "https://api.deepseek.com/v1"),
        ("vllm", "https://api.groq.com/openai/v1", "groq", "https://api.groq.com/openai/v1"),
        ("openai", "https://eu.api.openai.com/v1", "openai", "https://eu.api.openai.com/v1"),
    ],
)
def test_the_company_at_the_address_is_the_one_asked(
    backend: str, address: str | None, company: str, asked_at: str
) -> None:
    lists = _Lists("another-model")
    why = str(_refusal(lists, backend, base_url=address))
    assert why.startswith(f"{company}'s model list has no gpt-6-luna for this key.")
    assert lists.asked == [(company, asked_at, "sk", 5.0)]


@pytest.mark.parametrize(
    "lists",
    [_Lists(status=403), _Lists(status=429), _Lists(status=500), _Lists()],
    ids=["may not list", "busy", "broken", "no list"],
)
def test_a_list_that_cannot_be_read_lets_the_run_go_on(lists: _Lists) -> None:
    assert _refusal(lists) is None
    assert len(lists.asked) == 1


@pytest.mark.parametrize(
    ("backend", "address"),
    [
        ("ollama", None),
        ("ollama", "https://api.openai.com/v1"),
        ("vllm", "http://gpu:8000/v1"),
        ("vllm", None),
        ("openai-compatible", "https://gw.test/v1"),
        ("openai", "http://localhost:8000/v1"),
        ("groq", "https://gw.test/groq"),
        ("openai-compatible", "https://api.anthropic.com/v1/"),
        ("openai", "https://api.anthropic.com/v1"),
        ("anthropic", None),
    ],
)
def test_ollama_a_server_you_run_a_gateway_and_claudes_address_are_not_asked(
    backend: str, address: str | None
) -> None:
    lists = _Lists(status=401)
    assert _refusal(lists, backend, base_url=address) is None
    assert lists.asked == []


@pytest.mark.parametrize("key", [None, ""])
def test_with_no_harness_key_nobody_is_asked(key: str | None) -> None:
    lists = _Lists(status=401)
    assert _refusal(lists, api_key=key) is None
    assert lists.asked == []


def test_with_no_lister_given_the_providers_own_list_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lists = _Lists("gpt-6.2-sol")
    monkeypatch.setattr(factory, "_list_models", lists)
    why = harness_refusal("openai", model="gpt-6-luna", base_url=None, api_key="sk")
    assert why == "openai's model list has no gpt-6-luna for this key. It has: gpt-6.2-sol"


# ─── the providers a prompt run may call (v0.7 Day 5) ──────────────────────


def _settings(**keys: str | None) -> Any:
    """Settings with the harness's generic slot full, so a test sees it leak."""
    base = {
        "iterate_backend_api_key": "harness-generic",
        "openai_api_key": None,
        "groq_api_key": None,
        "together_api_key": None,
        "deepseek_api_key": None,
        "ollama_host": "http://localhost:11434",
    }
    return SimpleNamespace(**{**base, **keys})


def _provider(backend: str, **kwargs: Any) -> factory.Provider:
    kwargs.setdefault("settings", _settings())
    kwargs.setdefault("environ", {})
    return factory.prompt_provider(backend, **kwargs)


@pytest.mark.parametrize("name", ["openai", "groq", "together", "deepseek"])
def test_a_provider_with_no_key_of_its_own_never_takes_the_generic_slot(name: str) -> None:
    found = _provider(name)
    assert found.api_key is None
    assert f"set {name.upper()}_API_KEY" in str(factory.not_callable(found))


def test_a_provider_takes_its_own_key_from_the_environment() -> None:
    found = _provider("groq", settings=_settings(groq_api_key="gsk-env"))
    assert (found.api_key, found.key_from) == ("gsk-env", "GROQ_API_KEY")
    assert found.base_url == "https://api.groq.com/openai/v1"
    assert factory.not_callable(found) is None


def test_another_providers_key_is_never_taken() -> None:
    found = _provider("groq", settings=_settings(openai_api_key="sk-openai"))
    assert found.api_key is None


def test_the_saved_key_beats_the_environment_and_the_target_key_beats_both() -> None:
    saved = {"groq": SavedProvider("groq", api_key="gsk-saved")}
    settings = _settings(groq_api_key="gsk-env")
    found = _provider("groq", saved=saved, settings=settings)
    assert (found.api_key, found.key_from) == ("gsk-saved", "the saved config")
    found = _provider(
        "groq", saved=saved, settings=settings, environ={"ITERATE_TARGET_API_KEY": "gsk-run"}
    )
    assert (found.api_key, found.key_from) == ("gsk-run", "ITERATE_TARGET_API_KEY")


def test_an_exported_key_of_spaces_is_no_key() -> None:
    found = _provider(
        "groq",
        settings=_settings(groq_api_key="gsk-env"),
        environ={"ITERATE_TARGET_API_KEY": "   "},
    )
    assert (found.api_key, found.key_from) == ("gsk-env", "GROQ_API_KEY")


@pytest.mark.parametrize("name", ["openai-compatible", "vllm"])
def test_a_server_you_run_never_takes_openais_key(name: str) -> None:
    found = _provider(
        name, base_url="http://gpu:8000/v1", settings=_settings(openai_api_key="sk-openai")
    )
    assert found.name == name
    assert found.api_key is None
    assert factory.not_callable(found) is None


def test_a_server_you_run_needs_its_address() -> None:
    assert "has no address of its own" in str(factory.not_callable(_provider("vllm")))
    saved = {"vllm": SavedProvider("vllm", api_key="k", base_url="http://gpu:8000/v1")}
    found = _provider("vllm", saved=saved)
    assert (found.base_url, found.api_key) == ("http://gpu:8000/v1", "k")


def test_openai_compatible_aimed_at_openai_is_openai() -> None:
    found = _provider(
        "openai-compatible",
        base_url="https://API.openai.com/v1",
        settings=_settings(openai_api_key="sk-openai"),
    )
    assert (found.name, found.api_key) == ("openai", "sk-openai")


def test_the_address_given_beats_the_saved_one_and_the_saved_one_beats_the_public_one() -> None:
    saved = {"groq": SavedProvider("groq", api_key="k", base_url="https://gateway.corp/groq")}
    assert _provider("groq", saved=saved).base_url == "https://gateway.corp/groq"
    assert _provider("groq", saved=saved, base_url="http://x/v1").base_url == "http://x/v1"


def test_ollama_takes_no_key_and_its_host_is_settled() -> None:
    found = _provider("ollama", environ={"ITERATE_TARGET_API_KEY": "stray"})
    assert found.api_key is None
    assert found.base_url == "http://localhost:11434"
    assert factory.not_callable(found) is None
    assert _provider("ollama", base_url="http://box:11434").base_url == "http://box:11434"


def test_a_name_iterate_does_not_know_is_refused_with_the_names_it_does() -> None:
    with pytest.raises(factory.ProviderError, match=r"mistral: not a provider.*Choose from"):
        _provider("mistral")
    assert factory.unknown("grok", flag="--target-backend").startswith("--target-backend grok:")
    with pytest.raises(factory.ProviderError, match="grok, openia: not a provider"):
        factory.allowed_names(["groq", "grok", "openia"])
    assert factory.allowed_names([" Groq ", "openai", "groq", ""]) == ("groq", "openai")


def test_a_refused_key_is_a_reason_and_a_provider_out_of_reach_is_not() -> None:
    import httpx
    from openai import APIConnectionError, AuthenticationError

    found = _provider("groq", settings=_settings(groq_api_key="gsk-wrong"))
    request = httpx.Request("GET", "https://api.groq.com/openai/v1/models")
    response = httpx.Response(401, request=request)

    def refuses(provider: factory.Provider, timeout: float, model: str | None) -> None:
        raise AuthenticationError("bad key", response=response, body=None)

    def unreachable(provider: factory.Provider, timeout: float, model: str | None) -> None:
        raise APIConnectionError(request=request)

    why = factory.refused_key(found, lister=refuses)
    assert why == (
        "api.groq.com refused the groq key from GROQ_API_KEY. Check the key, or export "
        "ITERATE_TARGET_API_KEY for this run"
    )
    exported = _provider(
        "groq", environ={"ITERATE_TARGET_API_KEY": "gsk-wrong"}, settings=_settings()
    )
    assert factory.refused_key(exported, lister=refuses) == (
        "api.groq.com refused the groq key from ITERATE_TARGET_API_KEY. Check the key, or "
        "unset ITERATE_TARGET_API_KEY to use the key saved for groq"
    )
    assert factory.refused_key(found, lister=unreachable) is None
    assert factory.refused_key(found, lister=lambda provider, timeout, model: None) is None


def test_a_company_that_does_not_serve_the_model_named_stops_the_run() -> None:
    """A typo in --target-model is found by the call that checks the key, which already
    holds the names the key is served, and not by every record of the baseline."""
    found = _provider("groq", settings=_settings(groq_api_key="gsk-env"))
    served = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

    def lister(provider: factory.Provider, timeout: float, model: str | None) -> list[str]:
        return served

    assert factory.refused_key(found, model="openai/gpt-oss-20b", lister=lister) is None
    assert factory.refused_key(found, model="llama-3.3-70b-versatile", lister=lister) == (
        "groq's model list has no llama-3.3-70b-versatile for this key. It has: "
        "openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b"
    )
    assert factory.refused_key(found, lister=lister) is None


def test_claudes_key_check_hands_back_the_models_record() -> None:
    from iterate.llm.claude_models import Served
    from tests.unit.card_fixtures import card, served

    found = factory.Provider(
        name="anthropic", base_url="https://api.anthropic.com", api_key="sk-ant-k"
    )

    checked = factory.check_key(
        found, model="claude-opus-5-5", lister=lambda provider, timeout, model: served(model)
    )
    assert checked == factory.KeyCheck(card=card("claude-opus-5-5"))
    assert checked.card is not None
    assert checked.card["id"] == "claude-opus-5-5"

    missing = factory.check_key(
        found, model="claude-opus-9", lister=lambda provider, timeout, model: Served([])
    )
    assert missing.refused == (
        "anthropic's model list has no claude-opus-9 for this key. Check the name there"
    )
    assert missing.card is None


def test_a_key_check_that_reads_nothing_says_why() -> None:
    import httpx
    from openai import APIConnectionError

    request = httpx.Request("GET", "https://api.anthropic.com/v1/models/claude-opus-5-5")

    def unreachable(provider: factory.Provider, timeout: float, model: str | None) -> None:
        raise APIConnectionError(request=request)

    found = factory.Provider(
        name="anthropic", base_url="https://api.anthropic.com", api_key="sk-ant-k"
    )
    assert factory.check_key(found, model="claude-opus-5-5", lister=unreachable) == (
        factory.KeyCheck(unread="APIConnectionError")
    )
    assert factory.check_key(
        found, model="claude-opus-5-5", lister=lambda provider, timeout, model: None
    ) == factory.KeyCheck(unread="no list came back")


def test_a_gateway_hands_back_the_record_it_passes_through_under_another_name() -> None:
    from tests.unit.card_fixtures import served

    gateway = factory.Provider(
        name="anthropic", base_url="https://llm.gateway.test", api_key="sk-ant-k"
    )
    record = served("claude-haiku-5-5")
    assert record is not None

    checked = factory.check_key(
        gateway, model="haiku", lister=lambda provider, timeout, model: record
    )

    assert (checked.refused, checked.card) == (None, record.card)


def test_a_provider_that_is_sent_no_key_is_not_asked() -> None:
    def never(provider: factory.Provider, timeout: float, model: str | None) -> None:
        raise AssertionError("asked")

    assert factory.refused_key(_provider("ollama"), lister=never) is None
    assert factory.refused_key(_provider("groq"), lister=never) is None
    assert factory.refused_key(_provider("vllm", base_url="http://gpu/v1"), lister=never) is None


def test_a_key_sent_to_a_server_you_run_is_checked_too() -> None:
    class RefusedError(Exception):
        status_code = 401

    def refuses(provider: factory.Provider, timeout: float, model: str | None) -> None:
        raise RefusedError

    saved = {"vllm": SavedProvider("vllm", api_key="key-a", base_url="http://gpu.test/v1")}
    why = str(factory.refused_key(_provider("vllm", saved=saved), lister=refuses))
    assert why.startswith("gpu.test refused the vllm key from the saved config")


def test_the_target_client_is_always_given_its_address_and_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        factory, "build_client", lambda name, **kw: seen.append({"name": name, **kw})
    )
    factory.build_target_client("groq", model="m", base_url=None, api_key="gsk")
    factory.build_target_client("vllm", model="m", base_url="http://gpu:8000/v1", api_key=None)
    factory.build_target_client("ollama", model="m", base_url="http://box:11434", api_key=None)
    assert seen == [
        {
            "name": "groq",
            "model": "m",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": "gsk",
            "settings": None,
            "provider": "groq",
        },
        {
            "name": "vllm",
            "model": "m",
            "base_url": "http://gpu:8000/v1",
            "api_key": "not-needed",
            "settings": None,
            "provider": "vllm",
        },
        {
            "name": "ollama",
            "model": "m",
            "base_url": "http://box:11434",
            "api_key": None,
            "settings": None,
            "provider": "ollama",
        },
    ]
    with pytest.raises(factory.ProviderError, match="groq has no key here: set GROQ_API_KEY"):
        factory.build_target_client("groq", model="m", base_url=None, api_key=None)


@pytest.mark.parametrize("settings", [None, CallSettings(max_tokens=64)])
def test_only_the_harness_asks_ollama_again_for_a_tool_call_it_could_not_read(
    settings: CallSettings | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Told apart whatever the settings: a notebook delivered before Day 8 gives the model
    under test none."""
    import httpx

    sent = stand_in(monkeypatch, lambda payload: (500, GARBLED_ANSWER))
    asked = [Message(role="user", content="go")]

    with pytest.raises(httpx.HTTPStatusError):
        build_client("ollama", model="m", settings=settings).chat(asked)
    assert len(sent) == 3

    sent.clear()
    under_test = factory.build_target_client(
        "ollama", model="m", base_url=None, api_key=None, settings=settings
    )
    with pytest.raises(httpx.HTTPStatusError):
        under_test.chat(asked)
    assert len(sent) == 1


def test_a_notebook_from_before_v07_finds_its_server_where_that_run_did(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its meta.json holds no address for a server the user runs: that run found it in
    the environment, and the key in the generic slot is not sent."""
    from iterate.config import get_settings

    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(factory, "build_client", lambda name, **kw: seen.append(kw))
    monkeypatch.setenv("ITERATE_BACKEND_URL", "http://gpu-box:8000/v1")
    monkeypatch.setenv("ITERATE_BACKEND_API_KEY", "the-harness-key")
    get_settings.cache_clear()
    try:
        factory.build_target_client("vllm", model="m", base_url=None, api_key=None)
    finally:
        get_settings.cache_clear()
    assert seen == [
        {
            "model": "m",
            "base_url": "http://gpu-box:8000/v1",
            "api_key": "not-needed",
            "settings": None,
            "provider": "vllm",
        }
    ]


@pytest.mark.parametrize(
    ("backend", "base_url", "scope"),
    [
        ("groq", None, "groq|api.groq.com/openai/v1"),
        ("openai-compatible", "https://API.openai.com/v1/", "openai|api.openai.com/v1"),
        ("vllm", "http://gpu:8000/v1", "vllm|gpu:8000/v1"),
        ("ollama", "http://box:11434/", "ollama|box:11434"),
        ("ollama", None, "ollama|"),
    ],
)
def test_the_cache_scope_names_the_provider_and_where_it_was_called(
    backend: str, base_url: str | None, scope: str
) -> None:
    assert factory.cache_scope(backend, base_url) == scope


def test_a_key_never_shows_in_a_provider_repr() -> None:
    assert "gsk-env" not in repr(_provider("groq", settings=_settings(groq_api_key="gsk-env")))


@pytest.mark.parametrize(
    ("address", "said"),
    [
        ("http://me:secret@gpu:8000/v1", "carries a user name, a password or a token."),
        ("https://gpu.test/v1?api_key=secret", "carries a user name, a password or a token."),
        ("https://gpu.test/v1#secret", "carries a user name, a password or a token."),
        ("https://gpu.test:abc/v1", "cannot be read: check its port"),
        ("ftp://gpu.test/v1", "has to start with http:// or https://"),
        ("gpu.test/v1", "has to start with http:// or https://"),
        ("https://gpu test/v1", "holds a space"),
    ],
)
def test_an_address_that_cannot_be_used_is_refused_without_showing_it(
    address: str, said: str
) -> None:
    found = _provider("vllm", base_url=address)
    why = str(factory.not_callable(found))
    assert said in why
    assert why.startswith("the base URL saved for vllm")
    assert "secret" not in why
    assert str(factory.not_callable(found, given_as="--target-base-url")).startswith(
        "--target-base-url "
    )


def test_an_address_is_shown_without_what_rides_on_it() -> None:
    assert factory.shown("https://me:pw@gw.test:8443/v1/?token=t#f") == "https://gw.test:8443/v1"
    assert factory.shown("https://api.groq.com/openai/v1") == "https://api.groq.com/openai/v1"
    assert factory.shown("https://gw.test:abc/v1") == "an address that cannot be read"


@pytest.mark.parametrize(
    "address",
    [
        *[
            "https://api.openai.com:443/v1",
            "https://API.OPENAI.COM/v1",
            "https://api.openai.com./v1",
        ],
        "http://api.openai.com/v1",
    ],
)
def test_a_companys_host_is_that_company_however_it_is_written(address: str) -> None:
    assert factory.alias_for_base_url(address) == "openai"
    assert factory.provider_name("groq", address) == "openai"


@pytest.mark.parametrize(
    "address",
    [
        *["https://api.openai.com.evil.test/v1", "https://evil.test/api.openai.com"],
        *["https://api.openai.com@evil.test/v1", "https://evil.test/v1?x=@api.openai.com"],
        "https://gw.test:abc/v1",
    ],
)
def test_a_host_that_only_looks_like_a_company_is_not_one(address: str) -> None:
    assert factory.alias_for_base_url(address) is None


def test_a_company_reached_in_the_clear_is_not_sent_its_key() -> None:
    found = _provider(
        "openai", base_url="http://api.openai.com/v1", settings=_settings(openai_api_key="sk")
    )
    why = str(factory.not_callable(found))
    assert "takes its key over https only" in why
    assert why.endswith("Pass the https:// address")
    own_server = _provider(
        "vllm", base_url="http://gpu:8000/v1", environ={"ITERATE_TARGET_API_KEY": "k"}
    )
    assert factory.not_callable(own_server) is None


def test_a_key_saved_for_a_server_you_run_goes_with_its_address() -> None:
    saved = {"vllm": SavedProvider("vllm", api_key="key-a", base_url="http://a.test:8000/v1")}
    assert _provider("vllm", saved=saved).api_key == "key-a"
    assert _provider("vllm", saved=saved, base_url="http://a.test:8000/other").api_key == "key-a"
    assert _provider("vllm", saved=saved, base_url="http://a.test:9000/v1").api_key is None
    assert _provider("vllm", saved=saved, base_url="http://b.test:8000/v1").api_key is None
    company = {"groq": SavedProvider("groq", api_key="gsk")}
    assert _provider("groq", saved=company, base_url="https://gateway.test/v1").api_key == "gsk"


@pytest.mark.parametrize(
    "address",
    [
        *["https://api.openai.com/v1", "https://api.groq.com/openai/v1"],
        "https://eu.api.openai.com/v1",
    ],
)
def test_aimed_at_a_company_the_key_of_a_server_you_run_stays_with_that_server(
    address: str,
) -> None:
    """The address makes the provider the company. The key was saved under the server's
    name, beside the server's address, and is still the server's."""
    saved = {"vllm": SavedProvider("vllm", api_key="key-a", base_url="http://a.test:8000/v1")}
    found = _provider(
        "vllm", saved=saved, base_url=address, settings=_settings(openai_api_key="sk-env")
    )
    assert found.name in ("openai", "groq")
    assert found.api_key in (None, "sk-env")
    assert found.api_key != "key-a"


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        ("https://gpu.test/v1", "https://gpu.test/other", True),
        ("https://gpu.test/v1", "https://GPU.test.:443/v1", True),
        ("http://gpu.test/v1", "http://gpu.test:80/v1", True),
        ("https://gpu.test/v1", "http://gpu.test/v1", False),
        ("http://gpu.test:8000/v1", "http://gpu.test:9000/v1", False),
        ("http://a.test/v1", "http://b.test/v1", False),
        ("http://a.test/v1", None, False),
        (None, None, False),
        ("https://gpu.test:abc/v1", "https://gpu.test:abc/v1", False),
    ],
)
def test_one_place_is_one_host_and_one_port(one: str | None, other: str | None, same: bool) -> None:
    assert factory.same_place(one, other) is same


def test_a_key_saved_under_the_name_given_is_found_when_the_address_is_a_companys() -> None:
    saved = {
        "openai-compatible": SavedProvider(
            "openai-compatible", api_key="sk-saved", base_url="https://api.openai.com/v1"
        )
    }
    found = _provider("openai-compatible", saved=saved)
    assert (found.name, found.api_key) == ("openai", "sk-saved")


def test_the_words_for_a_missing_key_fit_where_they_are_read() -> None:
    found = _provider("groq")
    assert "save one with `iterate setup`" in str(factory.not_callable(found))
    in_a_cell = str(factory.not_callable(found, in_a_cell=True))
    assert in_a_cell == "groq has no key here: set GROQ_API_KEY or ITERATE_TARGET_API_KEY"
    assert factory.not_ready(found) == "no key, set GROQ_API_KEY"
    assert factory.not_ready(_provider("vllm")) == "no base URL saved"
    assert factory.not_ready(_provider("ollama")) is None


def test_every_table_is_read_off_the_one_row_a_provider_has(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider added later is one row: its key, its address and the harness question
    are read off it, and a wire with no lister is never checked with another wire's."""
    row = factory._Known("mistral", "https://api.mistral.ai/v1", "anthropic_api_key")
    monkeypatch.setitem(factory._PROVIDERS, "mistral", row)
    assert "mistral" in factory.known_providers()
    assert "mistral" not in factory.harness_backends()
    assert factory.own_key_env("mistral") == "ANTHROPIC_API_KEY"
    found = _provider("mistral", settings=_settings(anthropic_api_key="key"))
    assert (found.api_key, found.needs_key) == ("key", True)

    # Recorded, not raised: the check swallows what a lister raises.
    asked: list[Any] = []
    monkeypatch.setattr(factory, "_list_models", lambda *args: asked.append(args))
    monkeypatch.setattr(factory, "_claude_serves", lambda *args: asked.append(args))
    assert factory.refused_key(found) is None
    assert asked == []


def test_the_claude_library_is_asked_for_only_where_its_client_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "anthropic", None)
    at_claude = factory.Provider(
        name="anthropic", base_url="https://api.anthropic.com/v1", api_key="k"
    )
    assert "pip install 'iterate-ai[anthropic]'" in str(factory.not_ready(at_claude))
    assert factory.not_ready(at_claude, wire="openai") is None
    # A notebook from a run that called Claude through the OpenAI-compatible layer.
    client = factory.build_target_client(
        "openai-compatible",
        model="claude-haiku-4-5",
        base_url="https://api.anthropic.com/v1",
        api_key="k",
    )
    assert type(client).__name__ == "OpenAICompatibleClient"


def test_ollama_is_asked_for_its_models_before_anything_is_written() -> None:
    """Free and local: a server that is down, one that is not Ollama, or a model not
    pulled is found before the run, not on every record of its baseline."""
    found = factory.Provider(name="ollama", base_url="http://localhost:11434")

    def has(*names: str) -> Any:
        return lambda host, timeout: list(names)

    def down(host: str, timeout: float) -> list[str]:
        raise ConnectionError("refused")

    assert factory.ollama_refusal(found, "gemma4:12b", lister=has("gemma4:12b")) is None
    assert factory.ollama_refusal(found, "qwen3", lister=has("qwen3:latest")) is None
    assert "has no model gpt-4o-mini: `ollama pull gpt-4o-mini`" in str(
        factory.ollama_refusal(found, "gpt-4o-mini", lister=has("gemma4:12b"))
    )
    assert "no Ollama server answers at http://localhost:11434 (ConnectionError)" in str(
        factory.ollama_refusal(found, "gemma4:12b", lister=down)
    )


def test_an_ollama_address_ending_in_v1_is_another_servers() -> None:
    found = factory.Provider(name="ollama", base_url="http://gpu-box:8000/v1")
    assert "ends in /v1, the OpenAI-compatible door of a server" in str(
        factory.not_callable(found, given_as="--target-base-url x")
    )


def test_claude_is_a_provider_for_the_model_under_test_and_not_a_harness() -> None:
    assert "anthropic" in factory.known_providers()
    assert "anthropic" not in factory.harness_backends()
    assert factory.own_key_env("anthropic") == "ANTHROPIC_API_KEY"
    found = _provider("anthropic", settings=_settings(anthropic_api_key="sk-ant-key"))
    assert (found.name, found.base_url, found.api_key) == (
        "anthropic",
        "https://api.anthropic.com",
        "sk-ant-key",
    )
    assert factory.cache_scope("anthropic", None) == "anthropic|api.anthropic.com"
    with pytest.raises(factory.UnknownBackendError, match=r"comes in v1\.0") as refused:
        factory.build_client("anthropic", model="claude-haiku-4-5", api_key="k")
    # The way in that works today, as the person would type it.
    way = (
        "--backend openai-compatible --base-url https://api.anthropic.com/v1/ "
        "--model claude-sonnet-5-6"
    )
    assert way in str(refused.value)
    assert factory.alias_for_base_url(way.split()[3]) == "anthropic"


def test_the_harnesss_key_fields_are_read_off_the_same_rows() -> None:
    assert factory._KEY_FIELDS["groq"] == ("groq_api_key", "iterate_backend_api_key")
    assert factory._KEY_FIELDS["openai-compatible"] == ("iterate_backend_api_key",)
    assert "ollama" not in factory._KEY_FIELDS
    assert set(factory.known_providers()) - set(factory.harness_backends()) == {"anthropic"}


def test_a_refusal_is_read_off_the_status_whatever_the_library() -> None:
    class RefusedError(Exception):
        status_code = 401

    class MissingError(Exception):
        status_code = 403

    found = _provider("groq", settings=_settings(groq_api_key="gsk-wrong"))

    def raises(error: Exception) -> Any:
        def lister(provider: factory.Provider, timeout: float, model: str | None) -> None:
            raise error

        return lister

    assert "refused the groq key" in str(factory.refused_key(found, lister=raises(RefusedError())))
    # A key that may chat and may not list models, a list that cannot be read, a server
    # out of reach: none is a no to the key.
    for not_a_refusal in (MissingError(), ValueError("bad url"), AttributeError("no .data")):
        assert factory.refused_key(found, lister=raises(not_a_refusal)) is None


_the_real_key_check = factory._list_models


@pytest.fixture
def sent_to(monkeypatch: pytest.MonkeyPatch) -> Any:
    """What a client built for an address sends there: the headers of one request, by
    name in lower case. The transport is handed to the client as it is built, since a
    copy of a client reads the environment again."""
    import httpx
    import openai

    from iterate.llm import openai_compatible

    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.clear()
        seen.update({k.lower(): v for k, v in request.headers.items()})
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"object": "list", "data": []})

    real = openai.OpenAI

    def built(**kwargs: Any) -> Any:
        return real(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)

    monkeypatch.setattr(openai, "OpenAI", built)
    monkeypatch.setattr(openai_compatible, "OpenAI", built)

    def send(base_url: str) -> dict[str, str]:
        OpenAICompatibleClient(base_url=base_url, model="m", api_key="k")._client.models.list()
        return dict(seen)

    send.seen = seen  # type: ignore[attr-defined]
    return send


_OPENAIS = ("openai-organization", "openai-project", "x-gateway-auth", "x-team")


def _openais_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_ORG_ID", "org-mine")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-mine")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Gateway-Auth: secret-token\nX-Team: a")


def test_the_key_check_sends_another_company_nothing_of_openais(
    monkeypatch: pytest.MonkeyPatch, sent_to: Any
) -> None:
    _openais_environment(monkeypatch)
    found = _provider("groq", settings=_settings(groq_api_key="gsk-env"))

    _the_real_key_check(found, 5.0, None)

    seen = sent_to.seen
    assert seen["url"] == "https://api.groq.com/openai/v1/models"
    assert seen["authorization"] == "Bearer gsk-env"
    assert not set(_OPENAIS) & set(seen)


@pytest.mark.parametrize(
    ("body", "said"),
    [
        (
            {"object": "list", "data": [{"id": "openai/gpt-oss-20b", "object": "model"}]},
            "groq's model list has no llama-3.3-70b-versatile for this key. It has: "
            "openai/gpt-oss-20b",
        ),
        # Together's shape: a bare list, which the OpenAI library cannot read.
        ([{"id": "openai/gpt-oss-20b"}], None),
    ],
)
def test_the_names_a_company_serves_are_read_off_its_own_list(
    monkeypatch: pytest.MonkeyPatch, body: Any, said: str | None
) -> None:
    import httpx
    import openai

    real = openai.OpenAI

    def built(**kwargs: Any) -> Any:
        answer = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
        return real(http_client=httpx.Client(transport=answer), **kwargs)

    monkeypatch.setattr(openai, "OpenAI", built)
    found = _provider("groq", settings=_settings(groq_api_key="gsk-env"))
    check = _the_real_key_check

    assert factory.refused_key(found, model="llama-3.3-70b-versatile", lister=check) == said
    assert factory.refused_key(found, model="openai/gpt-oss-20b", lister=check) is None


def test_what_the_environment_holds_for_openai_is_sent_to_openai_only(
    monkeypatch: pytest.MonkeyPatch, sent_to: Any
) -> None:
    """The OpenAI library reads these for every client it builds, wherever it points."""
    _openais_environment(monkeypatch)
    # Every company in the table but OpenAI, so one added later is covered.
    others = {k: v for k, v in factory._ALIAS_BASE_URLS.items() if k != "openai"}
    assert set(others) >= {"groq", "together", "deepseek"}
    for address in others.values():
        sent = sent_to(address)
        assert sent["authorization"] == "Bearer k"
        assert not set(_OPENAIS) & set(sent)
    for openai_itself in ("https://api.openai.com/v1", "https://API.openai.com:443/v1"):
        sent = sent_to(openai_itself)
        assert [sent[name] for name in _OPENAIS] == ["org-mine", "proj-mine", "secret-token", "a"]


def test_a_gateway_the_user_named_keeps_the_headers_it_was_given(
    monkeypatch: pytest.MonkeyPatch, sent_to: Any
) -> None:
    """An address the user typed or saved is theirs: the headers they set for it go
    with it. OpenAI's own two ids still go to OpenAI alone."""
    _openais_environment(monkeypatch)
    for theirs in ("https://my-gateway.test/groq/v1", "http://localhost:11434/v1"):
        sent = sent_to(theirs)
        assert (sent["x-gateway-auth"], sent["x-team"]) == ("secret-token", "a")
        assert not {"openai-organization", "openai-project"} & set(sent)


@pytest.mark.parametrize("spelling", ["Authorization", "authorization", "AUTHORIZATION"])
def test_a_key_in_the_custom_headers_never_replaces_the_key_given(
    monkeypatch: pytest.MonkeyPatch, sent_to: Any, spelling: str
) -> None:
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"{spelling}: Bearer from-the-environment")
    assert sent_to("https://api.groq.com/openai/v1")["authorization"] == "Bearer k"


@pytest.mark.parametrize("spelling", ["OpenAI-Organization", "openai-organization"])
def test_a_line_the_user_wrote_for_a_gateway_goes_through(
    monkeypatch: pytest.MonkeyPatch, sent_to: Any, spelling: str
) -> None:
    """The id from OPENAI_ORG_ID stays home. The same header written by hand for the
    address the user typed is theirs to send."""
    monkeypatch.setenv("OPENAI_ORG_ID", "org-from-the-variable")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-from-the-variable")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"{spelling}: org-for-the-gateway")
    sent = sent_to("https://my-gateway.test/v1")
    assert sent["openai-organization"] == "org-for-the-gateway"
    assert "openai-project" not in sent


def test_a_host_under_a_companys_is_that_company(
    monkeypatch: pytest.MonkeyPatch, sent_to: Any
) -> None:
    monkeypatch.setenv("OPENAI_ORG_ID", "org-mine")
    assert factory.alias_for_base_url("https://eu.api.openai.com/v1") == "openai"
    assert sent_to("https://eu.api.openai.com/v1")["openai-organization"] == "org-mine"
    assert factory.alias_for_base_url("https://notapi.openai.com.test/v1") is None


def test_a_client_that_was_cleaned_holds_nothing_of_the_environments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read off the client, with no request made: what the library read in its
    constructor is gone from it, whatever the library's version merges or drops."""
    _openais_environment(monkeypatch)
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "X-Gateway-Auth: secret-token\nauthorization: Bearer env"
    )
    groq = OpenAICompatibleClient(
        base_url="https://api.groq.com/openai/v1", model="m", api_key="k"
    )._client
    assert (groq.organization, groq.project, dict(groq._custom_headers)) == (None, None, {})
    assert groq.api_key == "k"
    gateway = OpenAICompatibleClient(
        base_url="https://my-gateway.test/v1", model="m", api_key="k"
    )._client
    assert (gateway.organization, gateway.project) == (None, None)
    assert {k.lower() for k in gateway._custom_headers} == {"x-gateway-auth", "authorization"}
    openai_itself = OpenAICompatibleClient(
        base_url="https://api.openai.com/v1", model="m", api_key="k"
    )._client
    assert (openai_itself.organization, openai_itself.project) == ("org-mine", "proj-mine")


def _merged_as_openai_3_does(client: Any) -> dict[str, str]:
    """The headers a client's defaults become under the OpenAI library 3.x, which CI
    installs: names merged without regard to case, a later mark of left out removing
    an earlier value. Replayed here so a machine on 2.x sees what CI sees."""
    from openai import Omit

    merged: dict[str, tuple[str, str]] = {}
    for name, value in client.default_headers.items():
        if isinstance(value, Omit):
            merged.pop(name.lower(), None)
        else:
            merged[name.lower()] = (name, str(value))
    return {name.lower(): value for name, value in merged.values()}


@pytest.mark.parametrize(
    "spelling", ["OpenAI-Organization", "openai-organization", "OPENAI-ORGANIZATION"]
)
def test_a_gateways_own_id_line_survives_the_merge_of_either_library(
    monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    monkeypatch.setenv("OPENAI_ORG_ID", "org-from-the-variable")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-from-the-variable")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"{spelling}: org-for-the-gateway\nX-Team: a")
    client = OpenAICompatibleClient(
        base_url="https://my-gateway.test/v1", model="m", api_key="k"
    )._client
    assert (client.organization, client.project) == ("org-for-the-gateway", None)
    sent = _merged_as_openai_3_does(client)
    assert sent["openai-organization"] == "org-for-the-gateway"
    assert "openai-project" not in sent
    assert sent["x-team"] == "a"
    groq = OpenAICompatibleClient(
        base_url="https://api.groq.com/openai/v1", model="m", api_key="k"
    )._client
    assert not {"openai-organization", "openai-project", "x-team"} & set(
        _merged_as_openai_3_does(groq)
    )


# ─── which provider has no API fees ──────────────────────────────────────


@pytest.mark.parametrize(
    ("url", "here"),
    [
        ("http://localhost:8000/v1", True),
        ("http://LOCALHOST./v1", True),
        ("http://gpu.localhost:8000/v1", True),
        ("http://127.0.0.1:8000/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://10.0.0.5:8000/v1", True),
        ("http://172.16.4.2/v1", True),
        ("http://192.168.1.20:8000/v1", True),
        ("http://169.254.10.1/v1", True),
        ("http://[fd00::5]:8000/v1", True),
        ("https://openrouter.ai/api/v1", False),
        ("http://8.8.8.8/v1", False),
        ("http://gpu-box.lan:8000/v1", False),
        ("http://localhost.evil.com/v1", False),
        ("not an address", False),
        (None, False),
    ],
)
def test_an_address_on_this_machine_or_a_private_network(url: str | None, here: bool) -> None:
    assert factory.on_own_network(url) is here


@pytest.mark.parametrize(
    ("name", "url", "key", "free"),
    [
        ("ollama", "http://localhost:11434", None, True),
        ("ollama", "https://ollama.example.com", None, True),
        ("vllm", "http://localhost:8000/v1", None, True),
        ("vllm", "http://192.168.1.20:8000/v1", "local-secret", True),
        ("openai-compatible", "http://127.0.0.1:4000/v1", "sk-local", True),
        ("openai-compatible", "https://openrouter.ai/api/v1", "sk-or", False),
        ("openai-compatible", "https://my-box.example.com/v1", None, False),
        ("vllm", "http://gpu-box.lan:8000/v1", None, False),
        ("groq", "https://api.groq.com/openai/v1", "gsk", False),
        ("openai", "http://localhost:8000/v1", "sk", False),
        ("anthropic", "https://api.anthropic.com", "sk-ant", False),
    ],
)
def test_ollama_and_a_server_you_run_nearby_have_no_api_fees(
    name: str, url: str, key: str | None, free: bool
) -> None:
    """A server named as one you run, at an address off this machine and its network, may
    be a gateway that bills."""
    provider = factory.Provider(name, base_url=url, api_key=key)
    assert factory.has_no_api_fees(provider) is free
