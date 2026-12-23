"""Each provider's free model list read as the run reads it, through the installed
library on whichever line it is (CI installs newer majors than the dev venv): OpenAI's
wire with its shutdown date and what the start check makes of every answer, Anthropic's
Models API paged with every card, Ollama's tags with what each model can do, and
Anthropic's free token count of the probe's request. Offline: the 2026-12-09 listings in
tests/fixtures/screen, served by a mock transport."""

from __future__ import annotations

import json
import threading
from datetime import UTC, date, datetime
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer
from typing import Any

import httpx
import pytest

from iterate.core.call_settings import AskedSettings, resolve, rules_for_run
from iterate.llm import factory
from iterate.schemas.llm import Message, ToolSpec
from tests.unit import screen_fixtures as fx

pytestmark = pytest.mark.unit

# As the module built them, before the suite's guard stops every list.
_LIST_MODELS = factory._list_models
_CLAUDE_LISTED = factory._claude_listed
_OLLAMA_TAGS = factory._ollama_tags
_COUNT_TOKENS = factory.count_tokens


def _openai_answering(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, Any], status: int = 200
) -> list[str]:
    """The OpenAI library, as installed, answered by a transport; keeps each URL asked."""
    import openai

    asked: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(f"{request.url} {request.headers.get('authorization')}")
        return httpx.Response(status, json=body, request=request)

    real = openai.OpenAI

    def built(**kwargs: Any) -> Any:
        return real(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(openai, "OpenAI", built)
    monkeypatch.setattr(factory, "_list_models", _LIST_MODELS)
    return asked


def _provider(name: str, key: str = "k") -> factory.Provider:
    return factory.Provider(name, factory.resolve_base_url(name, None), key, "the saved config")


def test_openais_list_carries_each_models_shutdown_date(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.loads((fx.SCREEN / "openai-models.json").read_text())
    asked = _openai_answering(monkeypatch, body)
    found = factory.list_served(_provider("openai", "sk-o"))
    assert asked == ["https://api.openai.com/v1/models Bearer sk-o"]
    by_id = {entry.id: entry for entry in found}
    assert by_id["gpt-4.1-mini"].shutdown == date(2027, 1, 14)
    assert by_id["gpt-6-luna"].shutdown is None
    assert by_id["gpt-4o"].created == datetime.fromtimestamp(1715558400, UTC)


def test_groqs_list_reads_through_the_same_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.loads((fx.SCREEN / "groq-models.json").read_text())
    asked = _openai_answering(monkeypatch, body)
    found = factory.list_served(_provider("groq", "gsk"))
    assert asked == ["https://api.groq.com/openai/v1/models Bearer gsk"]
    assert [e.id for e in found][:3] == [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]


@pytest.mark.parametrize("openais_key", [None, "sk-users-own-openai-key"])
def test_a_server_you_run_with_no_key_is_listed_without_openais_key(
    monkeypatch: pytest.MonkeyPatch, openais_key: str | None
) -> None:
    if openais_key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", openais_key)
    body = {"object": "list", "data": [{"id": "my-llama", "object": "model"}]}
    asked = _openai_answering(monkeypatch, body)
    found = factory.list_served(factory.Provider("openai-compatible", "http://127.0.0.1:8000/v1"))
    assert asked == ["http://127.0.0.1:8000/v1/models Bearer not-needed"]
    assert [e.id for e in found] == ["my-llama"]


# ─── the start check, on every answer OpenAI's list has been seen to give ────


def _of_the_harness(model: str) -> str | None:
    return factory.harness_refusal(
        "openai", model=model, base_url=None, api_key="sk-o", key_from="the saved config"
    )


def _of_the_model_under_test(model: str) -> str | None:
    return factory.refused_key(_provider("openai", "sk-o"), model=model)


_BOTH_CHECKS = pytest.mark.parametrize("refusal", [_of_the_harness, _of_the_model_under_test])


@_BOTH_CHECKS
def test_the_check_reads_the_names_and_the_shutdown_dates_of_a_full_listing(
    monkeypatch: pytest.MonkeyPatch, refusal: Any
) -> None:
    body = json.loads((fx.SCREEN / "openai-models.json").read_text())
    _openai_answering(monkeypatch, body)
    assert refusal("gpt-6-luna") is None
    assert refusal("gpt-9").startswith("openai's model list has no gpt-9 for this key. It has: ")
    gone = refusal("gpt-5-mini")
    said = "openai shut gpt-5-mini down on 2026-12-11, as its model list says. It has: "
    assert gone.startswith(said)
    assert "gpt-6-luna" in gone.removeprefix(said)
    assert "gpt-5-mini" not in gone.removeprefix(said)


_SCOPES = (
    "You have insufficient permissions for this operation. Missing scopes: api.model.read. "
    "Check that you have the correct role in your organization (Reader, Writer, Owner)"
)


@_BOTH_CHECKS
@pytest.mark.parametrize(
    "error",
    [
        {"message": "Missing scopes: api.model.read", "param": None, "code": "missing_scope"},
        {"message": _SCOPES, "type": "invalid_request_error", "param": None, "code": None},
        _SCOPES,
    ],
    ids=["its code", "its words", "its words as plain text"],
)
def test_a_key_that_may_chat_and_may_not_list_is_no_refused_key(
    monkeypatch: pytest.MonkeyPatch, refusal: Any, error: Any
) -> None:
    asked = _openai_answering(monkeypatch, {"error": error}, status=401)
    assert refusal("gpt-6-luna") is None
    assert len(asked) == 1


@pytest.mark.parametrize(
    ("refusal", "flag"),
    [(_of_the_harness, "--base-url"), (_of_the_model_under_test, "--target-base-url")],
)
def test_a_key_of_another_region_is_refused_with_openais_words_and_the_flag(
    monkeypatch: pytest.MonkeyPatch, refusal: Any, flag: str
) -> None:
    said = (
        "Attempted to access resource with incorrect regional hostname. Please make your "
        "request to eu.api.openai.com"
    )
    error = {"message": said, "type": "invalid_request_error", "param": None}
    _openai_answering(monkeypatch, {"error": error | {"code": "incorrect_hostname"}}, status=401)
    assert refusal("gpt-6-luna") == (
        "api.openai.com is not the address for the openai key from the saved config. It says: "
        f"{said}. Pass that address with {flag}, https:// before it and /v1 after it"
    )


@_BOTH_CHECKS
def test_a_key_of_another_region_refused_without_a_word_is_a_refused_key(
    monkeypatch: pytest.MonkeyPatch, refusal: Any
) -> None:
    _openai_answering(monkeypatch, {"error": {"code": "incorrect_hostname"}}, status=401)
    said = "api.openai.com refused the openai key from the saved config. Check the key, or "
    assert refusal("gpt-6-luna").startswith(said)


@_BOTH_CHECKS
def test_openais_words_for_a_wrong_key_are_not_shown(
    monkeypatch: pytest.MonkeyPatch, refusal: Any
) -> None:
    """They repeat the start and the end of the key."""
    said = "Incorrect API key provided: sk-abc***wxyz. You can find your API key at"
    error = {"message": said, "type": "invalid_request_error", "code": "invalid_api_key"}
    _openai_answering(monkeypatch, {"error": error}, status=401)
    refused = refusal("gpt-6-luna")
    assert refused.startswith("api.openai.com refused the openai key from the saved config. Check")
    assert "wxyz" not in refused


@_BOTH_CHECKS
@pytest.mark.parametrize(
    "body",
    [
        {"object": "list"},
        {"object": "list", "data": None},
        {"error": {"message": "The server had an error", "type": "server_error"}},
    ],
    ids=["no data", "null", "an error"],
)
def test_a_200_with_no_list_in_it_is_a_list_that_could_not_be_read(
    monkeypatch: pytest.MonkeyPatch, refusal: Any, body: dict[str, Any]
) -> None:
    _openai_answering(monkeypatch, body)
    assert refusal("gpt-6-luna") is None
    checked = factory.check_key(_provider("openai"), model="gpt-6-luna")
    assert checked == factory.KeyCheck(unread="no list came back")


@_BOTH_CHECKS
def test_an_empty_list_is_a_key_that_is_served_no_model(
    monkeypatch: pytest.MonkeyPatch, refusal: Any
) -> None:
    _openai_answering(monkeypatch, {"object": "list", "data": []})
    assert refusal("gpt-6-luna") == (
        "openai's model list has no gpt-6-luna for this key. Check the name there"
    )


@pytest.mark.parametrize(
    ("status", "timeout", "unread"),
    [
        (429, 5.0, "RateLimitError"),
        (500, 5.0, "InternalServerError"),
        (None, 0.5, "APITimeoutError"),
    ],
    ids=["busy", "broken", "silent"],
)
def test_a_list_that_does_not_come_is_asked_for_once_and_for_no_longer_than_given(
    monkeypatch: pytest.MonkeyPatch, status: int | None, timeout: float, unread: str
) -> None:
    """On a real server: the library's own retries, and the ten minutes it waits for an
    answer, would hold up the start of a run."""
    asked: list[str] = []
    given_up = threading.Event()

    class Server(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            if status is None:
                given_up.wait(5)
                return
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    monkeypatch.setattr(factory, "_list_models", _LIST_MODELS)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with TCPServer(("127.0.0.1", 0), Server) as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        found = factory.Provider("openai", f"http://127.0.0.1:{server.server_address[1]}/v1", "k")
        checked = factory.check_key(found, model="gpt-6-luna", timeout=timeout)
        given_up.set()
        server.shutdown()
    assert checked == factory.KeyCheck(unread=unread)
    assert asked == ["/v1/models"]


def test_a_refused_key_is_raised_with_its_status(monkeypatch: pytest.MonkeyPatch) -> None:
    from openai import AuthenticationError

    def refuses(provider: factory.Provider, timeout: float, model: str | None) -> Any:
        request = httpx.Request("GET", "https://api.openai.com/v1/models")
        raise AuthenticationError(
            "bad key", response=httpx.Response(401, request=request), body=None
        )

    monkeypatch.setattr(factory, "_list_models", refuses)
    with pytest.raises(AuthenticationError) as raised:
        factory.list_served(_provider("openai"))
    assert raised.value.status_code == 401


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2027-01-14", date(2027, 1, 14)),
        (date(2027, 1, 14), date(2027, 1, 14)),
        (datetime(2027, 1, 14, 3, tzinfo=UTC), date(2027, 1, 14)),
        (None, None),
        ("soon", None),
    ],
)
def test_a_shutdown_date_is_read_as_either_library_types_it(value: Any, expected: Any) -> None:
    from types import SimpleNamespace

    newer = SimpleNamespace(id="m", created=1, shutdown_date=value, model_extra={})
    older = SimpleNamespace(id="m", created=1, model_extra={"shutdown_date": value})
    assert factory._openai_listed(newer).shutdown == expected
    assert factory._openai_listed(older).shutdown == expected


def _wire() -> Any:
    try:
        import httpx2 as wire  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        import httpx as wire
    return wire


def _claude_answering(monkeypatch: pytest.MonkeyPatch, handle: Any) -> None:
    """The Anthropic library, as installed, answered by a transport of its own library."""
    anthropic = pytest.importorskip("anthropic")
    from iterate.llm import anthropic_client

    wire = _wire()
    real = anthropic.Anthropic

    def built(**kwargs: Any) -> Any:
        return real(**kwargs, http_client=wire.Client(transport=wire.MockTransport(handle)))

    monkeypatch.setattr(anthropic_client.anthropic, "Anthropic", built)
    monkeypatch.setattr(factory, "_claude_listed", _CLAUDE_LISTED)


def test_claudes_list_is_read_page_after_page_with_every_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _wire()
    cards = fx.claude_cards()
    asked: list[str] = []

    def handle(request: Any) -> Any:
        asked.append(str(request.url))
        after = request.url.params.get("after_id")
        start = 0 if after is None else [c["id"] for c in cards].index(after) + 1
        page = cards[start : start + 10]
        return wire.Response(
            200,
            json={
                "data": page,
                "has_more": start + 10 < len(cards),
                "first_id": page[0]["id"],
                "last_id": page[-1]["id"],
            },
        )

    _claude_answering(monkeypatch, handle)
    found = factory.list_served(_provider("anthropic"))
    assert len(asked) == 2
    assert "limit=1000" in asked[0]
    assert [e.id for e in found] == [c["id"] for c in cards]
    opus_45 = next(e for e in found if e.id == "claude-opus-4-5-20251101")
    assert opus_45.card is not None
    # Fields the older library does not type are kept, as the record is read.
    assert (opus_45.card["line"], opus_45.card["lifecycle"]) == ("opus", "deprecated")
    assert opus_45.card["retires_at"].startswith("2027-01-22")
    assert opus_45.created == datetime(2025, 11, 24, tzinfo=UTC)


def test_a_claude_card_with_an_epoch_release_date_is_read_as_no_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _wire()
    cards = [
        {**card, "created_at": "1970-01-01T00:00:00Z"} if card["id"] == "claude-opus-4-8" else card
        for card in fx.claude_cards()
    ]

    def handle(request: Any) -> Any:
        return wire.Response(
            200,
            json={
                "data": cards,
                "has_more": False,
                "first_id": cards[0]["id"],
                "last_id": cards[-1]["id"],
            },
        )

    _claude_answering(monkeypatch, handle)
    found = {e.id: e.created for e in factory.list_served(_provider("anthropic"))}
    assert found["claude-opus-4-8"] is None
    assert found["claude-opus-5"] is not None


def _count_once(monkeypatch: pytest.MonkeyPatch, answers: list[int]) -> list[int]:
    """Claude's free count answered by ``answers`` in turn, each a status: 200 counts 612.
    Keeps every status sent back."""
    wire = _wire()
    sent: list[int] = []

    def handle(request: Any) -> Any:
        status = answers[len(sent)]
        sent.append(status)
        if status == 200:
            return wire.Response(200, json={"input_tokens": 612})
        body = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
        return wire.Response(status, json=body, headers={"retry-after": "0"})

    _claude_answering(monkeypatch, handle)
    monkeypatch.setattr(factory, "count_tokens", _COUNT_TOKENS)
    return sent


def _count() -> int:
    card = next(c for c in fx.claude_cards() if c["id"] == "claude-haiku-5-5")
    settings = resolve(
        AskedSettings(),
        rules_for_run("anthropic", "claude-haiku-5-5", card=card),
        default_cap=64,
        think_cap=512,
    )
    return factory.count_tokens(
        _provider("anthropic"),
        "claude-haiku-5-5",
        [Message(role="system", content="Say if ironic."), Message(role="user", content="a")],
        tools=[],
        settings=settings,
    )


def test_claudes_free_count_is_asked_again_when_anthropic_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _count_once(monkeypatch, [529, 429, 200])
    assert _count() == 612
    assert sent == [529, 429, 200]


def test_claudes_free_count_closes_the_client_it_built(monkeypatch: pytest.MonkeyPatch) -> None:
    from iterate.llm import anthropic_client

    closed: list[bool] = []
    real = anthropic_client.AnthropicClient.close

    def close(self: Any) -> None:
        closed.append(True)
        real(self)

    monkeypatch.setattr(anthropic_client.AnthropicClient, "close", close)
    _count_once(monkeypatch, [500, 500, 500])
    with pytest.raises(Exception, match="busy"):
        _count()
    assert closed == [True]


def test_claudes_free_count_is_asked_with_the_probes_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _wire()
    bodies: list[dict[str, Any]] = []

    def handle(request: Any) -> Any:
        assert request.url.path == "/v1/messages/count_tokens"
        bodies.append(json.loads(request.content))
        return wire.Response(200, json={"input_tokens": 612})

    _claude_answering(monkeypatch, handle)
    monkeypatch.setattr(factory, "count_tokens", _COUNT_TOKENS)
    card = next(c for c in fx.claude_cards() if c["id"] == "claude-opus-5-5")
    settings = resolve(
        AskedSettings(),
        rules_for_run("anthropic", "claude-opus-5-5", card=card),
        default_cap=64,
        think_cap=512,
    )
    tool = ToolSpec(
        name="answer",
        description="the answer",
        parameters={"type": "object", "properties": {"value": {"type": "string"}}},
    )
    counted = factory.count_tokens(
        _provider("anthropic"),
        "claude-opus-5-5",
        [Message(role="system", content="Say if ironic."), Message(role="user", content="a")],
        tools=[tool],
        settings=settings,
    )
    assert counted == 612
    (body,) = bodies
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == "Say if ironic."
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "low"}
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert body["tools"][0]["strict"] is True
    assert "max_tokens" not in body


def test_ollamas_tags_name_each_model_once_with_what_it_can_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tags = json.loads((fx.SCREEN / "ollama-tags.json").read_text())
    tags["models"].append({"name": "llama3", "model": "llama3"})

    def get(url: str, timeout: float) -> httpx.Response:
        assert url == "http://localhost:11434/api/tags"
        return httpx.Response(200, json=tags, request=httpx.Request("GET", url))

    monkeypatch.setattr(factory, "_ollama_tags", _OLLAMA_TAGS)
    monkeypatch.setattr(httpx, "get", get)
    found = factory.list_served(factory.Provider("ollama", "http://localhost:11434"))
    assert [(e.id, e.capabilities) for e in found] == [
        ("gemma4:12b", ("completion", "vision", "audio", "tools", "thinking")),
        ("qwen3:14b", ("completion", "tools", "thinking")),
        ("nomic-embed-text:latest", ("embedding",)),
        ("llama3:latest", None),
    ]


def test_a_server_iterate_has_no_lister_for_lists_nothing() -> None:
    assert factory.list_served(factory.Provider("nobody")) == []


@pytest.mark.parametrize(
    ("provider", "model", "card", "spelled"),
    [
        (
            "anthropic",
            "claude-haiku-4-5",
            {"id": "claude-haiku-4-5-20251001"},
            "claude-haiku-4-5-20251001",
        ),
        ("anthropic", "claude-haiku-5-5", {"id": "claude-haiku-5-5"}, "claude-haiku-5-5"),
        ("ollama", "gemma4", None, "gemma4:latest"),
        ("ollama", "gemma4:12b", None, "gemma4:12b"),
        ("openai", "gpt-4.1-mini", None, "gpt-4.1-mini"),
        ("openai", "gpt-5.6", None, "gpt-5.6-sol"),
    ],
)
def test_a_model_has_one_spelling(provider: str, model: str, card: Any, spelled: str) -> None:
    assert factory.model_id(provider, model, card) == spelled
    assert factory.model_id(provider, spelled, card) == spelled
