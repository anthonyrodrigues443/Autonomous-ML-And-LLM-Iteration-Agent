"""The paper search when a source refuses, stays silent or takes a key.

No network: a stand-in transport answers as OpenAlex and arXiv do.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from iterate.adapters.research import ArxivClient, OpenAlexClient, Paper, papers, search_all

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

# What OpenAlex answered from a network whose free searches were used up, at this moment.
_AT = datetime(2026, 12, 28, 4, 31, 56, tzinfo=UTC)
_USED_UP = httpx.Response(
    429,
    headers={"retry-after": "14584", "x-ratelimit-reset": "14584", "x-ratelimit-remaining": "0"},
    json={
        "error": "Rate limit exceeded",
        "message": "Insufficient budget. This request has no API key, so it counts against the "
        "free daily budget shared by everyone on your network's IP address, and that budget is "
        "used up ($0 remaining; resets at 08:35 UTC).",
        "reason": "daily_budget",
        "retryAfter": 14584,
    },
)
_USED_UP_LINE = (
    "paper search: OpenAlex refused, its free searches for today are used up, again from 14:05"
)
_KEY = "oa-FAKEKEY-9c1f77"
_WORK = {
    "title": "CatBoost",
    "doi": "https://doi.org/10.5555/catboost",
    "publication_year": 2018,
    "cited_by_count": 900,
    "abstract_inverted_index": {"ordered": [0], "statistics": [1]},
}
_FEED = (
    '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1106.1813v1</id>'
    "<title>SMOTE</title><published>2011-06-09T00:00:00Z</published><summary>s</summary></entry>"
    "</feed>"
)


@pytest.fixture(autouse=True)
def zone(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """The user's clock stands at that moment, in India until a test names another zone."""
    before = os.environ.get("TZ")

    def named(place: str) -> None:
        os.environ["TZ"] = place
        time.tzset()

    monkeypatch.setattr(papers, "_now", lambda: _AT.astimezone())
    named("Asia/Kolkata")
    yield named
    if before is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = before
    time.tzset()


@pytest.fixture
def said(caplog: pytest.LogCaptureFixture) -> Callable[[], list[str]]:
    """The lines the user sees: a run prints what is logged from INFO up."""
    caplog.set_level(logging.DEBUG)
    return lambda: [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("iterate") and r.levelno >= logging.INFO
    ]


def _answers(
    how: httpx.Response | Exception, asked: list[httpx.Request] | None = None
) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        if asked is not None:
            asked.append(request)
        if isinstance(how, Exception):
            raise how
        return httpx.Response(how.status_code, headers=how.headers, content=how.content)

    return httpx.Client(transport=httpx.MockTransport(answer))


def _openalex(how: httpx.Response | Exception, **kwargs: Any) -> OpenAlexClient:
    return OpenAlexClient(client=_answers(how, kwargs.pop("asked", None)), **kwargs)


def _arxiv(how: httpx.Response | Exception, **kwargs: Any) -> ArxivClient:
    return ArxivClient(client=_answers(how, kwargs.pop("asked", None)), **kwargs)


# ─── a source that refuses, or does not answer ───────────────────────────────


@pytest.mark.parametrize(
    ("place", "clock"),
    [("Asia/Kolkata", "14:05"), ("UTC", "08:35"), ("America/New_York", "tomorrow 03:35")],
)
def test_openalex_out_of_free_searches_is_said_with_the_time_on_the_users_clock(
    place: str,
    clock: str,
    zone: Callable[[str], None],
    said: Callable[[], list[str]],
) -> None:
    zone(place)

    assert _openalex(_USED_UP).search("gradient boosting small tables") == []

    assert said() == [_USED_UP_LINE.replace("14:05", clock)]


@pytest.mark.parametrize(
    ("source", "how", "line"),
    [
        (_arxiv, httpx.Response(503), "arXiv refused a search (HTTP 503)"),
        (
            _arxiv,
            httpx.Response(503, headers={"retry-after": "30"}),
            "arXiv refused a search (HTTP 503), again from 10:03",
        ),
        (
            _arxiv,
            httpx.ReadTimeout("The read operation timed out"),
            "arXiv did not answer a search within 20 seconds",
        ),
        (
            _arxiv,
            httpx.Response(200, text="Rate exceeded."),
            "arXiv did not answer a search (ParseError)",
        ),
        (
            _openalex,
            httpx.Response(429, headers={"retry-after": "1"}, json={"reason": "rate_limit"}),
            "OpenAlex refused a search (HTTP 429), again from 10:02",
        ),
        (
            _openalex,
            httpx.Response(503, headers={"retry-after": "60"}),
            "OpenAlex refused a search (HTTP 503), again from 10:03",
        ),
        (_openalex, httpx.Response(403, text="<html>"), "OpenAlex refused a search (HTTP 403)"),
        (_openalex, httpx.Response(500), "OpenAlex did not answer a search (HTTP 500)"),
        (
            _openalex,
            httpx.ConnectError("[Errno 8] nodename nor servname provided"),
            "OpenAlex did not answer a search (ConnectError)",
        ),
        (
            _openalex,
            httpx.Response(200, text="not json"),
            "OpenAlex did not answer a search (JSONDecodeError)",
        ),
    ],
)
def test_a_search_that_failed_brings_no_paper_and_the_user_reads_which_source_and_how(
    source: Callable[..., Any],
    how: httpx.Response | Exception,
    line: str,
    said: Callable[[], list[str]],
) -> None:
    assert source(how).search("q") == []

    assert said() == [f"paper search: {line}"]


@pytest.mark.parametrize(
    ("told", "again"),
    [
        ("Mon, 28 Dec 2026 08:35:00 GMT", ", again from 14:05"),
        ("Wed, 30 Dec 2026 08:35:00 GMT", ", again from Dec 30, 14:05"),
        ("172800", ", again from Dec 30, 10:02"),
        ("86400", ", again from tomorrow 10:02"),
        ("59400", ", again from tomorrow 02:32"),
        ("50220", ", again from 23:59"),
        ("50280", ", again from tomorrow 00:00"),
        ("Mon, 28 Dec 2026 04:00:00 GMT", ""),
        *((told, "") for told in ("0", "-5", "soon", "", "9" * 30)),
    ],
)
def test_the_time_a_source_gives_is_said_only_where_it_is_one_to_come(
    told: str, again: str, said: Callable[[], list[str]]
) -> None:
    assert _arxiv(httpx.Response(503, headers={"retry-after": told})).search("q") == []

    assert said() == [f"paper search: arXiv refused a search (HTTP 503){again}"]


def test_a_source_that_refuses_every_search_is_named_once(
    said: Callable[[], list[str]],
) -> None:
    asked: list[httpx.Request] = []
    for query in ("one", "two", "three"):
        # Clients of their own, as the Researcher of the metric and the one of the loop have.
        both = [_openalex(_USED_UP, asked=asked), _arxiv(httpx.Response(503), asked=asked)]
        assert search_all(both, query) == []

    # OpenAlex said from when on it takes searches, arXiv did not.
    hosts = [request.url.host for request in asked]
    assert hosts == ["api.openalex.org", *["export.arxiv.org"] * 3]
    assert said() == [_USED_UP_LINE, "paper search: arXiv refused a search (HTTP 503)"]


def test_a_source_that_raises_is_named_once_and_costs_the_others_nothing(
    said: Callable[[], list[str]],
) -> None:
    class Broken:
        name = "a new source"

        def search(self, query: str, *, limit: int = 5) -> list[Paper]:
            raise RuntimeError(f"https://new.example/?key={_KEY}")

    for query in ("one", "two"):
        found = search_all([Broken(), _arxiv(httpx.Response(200, text=_FEED))], query)
        assert [paper.identifier for paper in found] == ["arXiv:1106.1813v1"]

    assert said() == ["paper search: a new source failed (RuntimeError)"]


def test_papers_that_all_come_from_the_cache_ask_nobody_and_say_nothing(
    tmp_path: Path, said: Callable[[], list[str]]
) -> None:
    ok = httpx.Response(200, json={"results": [_WORK]}), httpx.Response(200, text=_FEED)
    first = search_all(
        [_openalex(ok[0], cache_dir=tmp_path), _arxiv(ok[1], cache_dir=tmp_path)], "boosting"
    )
    asked: list[httpx.Request] = []
    refusing = [
        _openalex(_USED_UP, cache_dir=tmp_path, asked=asked),
        _arxiv(httpx.Response(503), cache_dir=tmp_path, asked=asked),
    ]

    assert search_all(refusing, "boosting") == first

    assert [paper.identifier for paper in first] == ["doi:10.5555/catboost", "arXiv:1106.1813v1"]
    assert asked == []
    assert said() == []


@pytest.mark.parametrize(
    ("source", "refusal", "answer"),
    [
        (_openalex, _USED_UP, httpx.Response(200, json={"results": [_WORK]})),
        (_arxiv, httpx.Response(503), httpx.Response(200, text=_FEED)),
    ],
)
def test_a_refused_search_is_not_kept_so_it_is_asked_again(
    source: Callable[..., Any],
    refusal: httpx.Response,
    answer: httpx.Response,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert source(refusal, cache_dir=tmp_path).search("boosting") == []
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(papers, "_now", lambda: (_AT + timedelta(hours=5)).astimezone())
    assert len(source(answer, cache_dir=tmp_path).search("boosting")) == 1


@pytest.mark.parametrize("make", [_openalex, _arxiv], ids=["OpenAlex", "arXiv"])
@pytest.mark.parametrize(
    ("wait", "asked_at"),
    [("14584", [0, 14585]), ("2", [0, 1, 600, 14585]), (None, [0, 1, 600, 14585])],
    ids=["for hours", "for seconds", "it does not say"],
)
def test_a_source_that_said_from_when_it_takes_searches_is_not_asked_before(
    make: Callable[..., Any],
    wait: str | None,
    asked_at: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[httpx.Request] = []
    refused = httpx.Response(429, headers={"retry-after": wait} if wait else {})
    sent = []
    for seconds in (0, 1, 600, 14585):
        now = (_AT + timedelta(seconds=seconds)).astimezone()
        monkeypatch.setattr(papers, "_now", lambda now=now: now)
        before = len(asked)
        # A client of its own each time, as every Researcher of a run has one.
        assert make(refused, asked=asked).search(f"query {seconds}") == []
        if len(asked) > before:
            sent.append(seconds)
    assert sent == asked_at


# ─── the user's own key: in a header, and nowhere else ───────────────────────


def test_a_search_without_a_key_sends_none(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[httpx.Request] = []
    ok = httpx.Response(200, json={"results": [_WORK]})

    assert _openalex(ok, asked=asked).search("boosting")
    monkeypatch.setenv("OPENALEX_API_KEY", "  ")
    assert _openalex(ok, asked=asked).search("boosting")

    assert len(asked) == 2
    assert not any("authorization" in request.headers for request in asked)


@pytest.mark.parametrize(
    ("how", "line"),
    [
        (httpx.Response(200, json={"results": [_WORK]}), None),
        (
            _USED_UP,
            "OpenAlex refused, your key's searches for today are used up, again from 14:05",
        ),
        (
            httpx.Response(401, json={"error": f"no such key: {_KEY}"}),
            "OpenAlex cannot be asked with the key in OPENALEX_API_KEY (HTTP 401)",
        ),
        (
            # The words of the library under httpx for a header it does not send.
            httpx.LocalProtocolError(f"Illegal header value b'Bearer {_KEY}'"),
            "OpenAlex cannot be asked with the key in OPENALEX_API_KEY (LocalProtocolError)",
        ),
        (
            httpx.ReadTimeout(f"Bearer {_KEY}"),
            "OpenAlex did not answer a search within 20 seconds",
        ),
    ],
)
def test_the_key_goes_to_openalex_in_a_header_and_shows_nowhere(
    how: httpx.Response | Exception,
    line: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    said: Callable[[], list[str]],
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", f" {_KEY}\n")
    asked: list[httpx.Request] = []

    source = _openalex(how, cache_dir=tmp_path, asked=asked)
    source.search("boosting")
    search_all([source, _arxiv(httpx.Response(200, text=_FEED), asked=asked)], "class weights")

    *to_openalex, to_arxiv = asked
    assert len(to_openalex) == (1 if how is _USED_UP else 2)
    assert {request.headers["authorization"] for request in to_openalex} == {f"Bearer {_KEY}"}
    assert "authorization" not in to_arxiv.headers
    assert said() == ([] if line is None else [f"paper search: {line}"])
    assert "api.openalex.org" in caplog.text or isinstance(how, Exception)  # httpx logs addresses
    kept = [path.read_text() for path in tmp_path.iterdir()]
    shown = [*(str(request.url) for request in asked), *kept, repr(source), *capsys.readouterr()]
    for text in (caplog.text, *shown):
        assert _KEY not in text


def test_a_key_no_header_can_hold_is_named_and_never_shown(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    said: Callable[[], list[str]],
) -> None:
    """Copied with the curly quotes a text editor puts around it."""
    monkeypatch.setenv("OPENALEX_API_KEY", f"“{_KEY}”")
    asked: list[httpx.Request] = []

    assert _openalex(httpx.Response(200, json={"results": [_WORK]}), asked=asked).search("q") == []

    assert asked == []
    assert said() == [
        "paper search: OpenAlex cannot be asked with the key in OPENALEX_API_KEY "
        "(UnicodeEncodeError)"
    ]
    assert _KEY not in caplog.text


def test_a_redirect_to_another_host_does_not_take_the_key_along(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", _KEY)
    asked: list[httpx.Request] = []

    def moved(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if request.url.host == "api.openalex.org":
            return httpx.Response(302, headers={"location": "https://elsewhere.example/works"})
        return httpx.Response(200, json={"results": [_WORK]})

    client = httpx.Client(transport=httpx.MockTransport(moved), follow_redirects=True)

    assert OpenAlexClient(client=client).search("boosting")

    assert [request.url.host for request in asked] == ["api.openalex.org", "elsewhere.example"]
    assert "authorization" not in asked[1].headers
