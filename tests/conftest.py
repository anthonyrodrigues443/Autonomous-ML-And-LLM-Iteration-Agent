"""Shared pytest fixtures.

Populated as the framework lands. v1 conftest stays intentionally light.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


def pytest_sessionstart() -> None:
    """What the shell says of its own terminal reaches no test: rich reads COLUMNS once, when
    iterate.cli is imported, and typer the colors. In a pipe pytest's own lines are then 80 wide."""
    for name in ("COLUMNS", "TERM", "FORCE_COLOR", "PY_COLORS", "TTY_COMPATIBLE", "GITHUB_ACTIONS"):
        os.environ.pop(name, None)


@pytest.fixture(autouse=True)
def _signals_as_they_were() -> Iterator[None]:
    """A run changes what Ctrl-C does until its program ends. A test runs it in this process, so
    the next test gets every signal back as it was."""
    names = ("SIGINT", "SIGTERM", "SIGHUP", "SIGTTIN")
    before = {one: signal.getsignal(one) for name in names if (one := getattr(signal, name, None))}
    yield
    for one, handler in before.items():
        if handler is not None and signal.getsignal(one) is not handler:
            signal.signal(one, handler)


@pytest.fixture(autouse=True)
def _isolate_user_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point user config and the user cache at throwaway dirs so tests never read the
    developer's real ~/.config/iterate/config.toml (which would leak a saved backend/key
    into the run) or a refreshed price list under ~/.cache/iterate (which would change
    what a priced winner prints). Tests that need their own still override the variables."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))


@pytest.fixture(autouse=True)
def _no_key_is_checked_over_the_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt run asks its provider for the model list to check the key, and Claude's
    Models API for the model's record. No test may reach a provider: Claude answers with
    the records kept in tests/fixtures; one that tests the check passes its own lister."""
    from tests.unit.card_fixtures import served

    monkeypatch.setattr("iterate.llm.factory._list_models", lambda provider, timeout, model: None)
    monkeypatch.setattr(
        "iterate.llm.factory._claude_serves", lambda provider, timeout, model: served(model)
    )
    monkeypatch.setattr("iterate.llm.factory._ollama_models", lambda host, timeout: _EveryModel())
    monkeypatch.setattr("iterate.llm.factory._ollama_tags", lambda host, timeout: [])

    def no_show(host: str, model: str, timeout: float) -> dict[str, object]:
        raise OSError(f"no test reads {host}/api/show")

    monkeypatch.setattr("iterate.llm.factory._ollama_show", no_show)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    import httpx
    from openai import OpenAI

    def refused(request: httpx.Request) -> httpx.Response:
        return httpx.Response(418, json={"error": {"message": f"no test reaches {request.url}"}})

    def offline(**kwargs: Any) -> OpenAI:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(refused)))
        return OpenAI(**kwargs)

    # The Responses client is built apart from build_client, which most tests replace.
    monkeypatch.setattr("iterate.llm.openai_responses.OpenAI", offline)
    monkeypatch.setattr("iterate.llm.openai_harness.OpenAI", offline)
    monkeypatch.setattr("iterate.llm.factory._claude_listed", lambda provider, timeout: [])

    def counted_nowhere(*args: object, **kwargs: object) -> int:
        raise RuntimeError("no test counts tokens at Anthropic")

    monkeypatch.setattr("iterate.llm.factory.count_tokens", counted_nowhere)


@pytest.fixture(autouse=True)
def _no_eval_builder(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run asks a model how its tries are judged, before the first of them. Few tests script a
    reply to that: one that does is marked ``eval_builder``, and every other gets the evals code
    writes."""
    if request.node.get_closest_marker("eval_builder") is None:
        monkeypatch.setattr("iterate.cli._eval_builder", lambda *args, **kwargs: None)


class _EveryModel(list[str]):
    """An Ollama that has pulled whatever a test names."""

    def __contains__(self, name: object) -> bool:
        return True


@pytest.fixture(autouse=True)
def _no_price_page_is_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt run reads its model's price from the provider's page. No test may reach
    one; the parsers are tested on pages passed to them."""
    from iterate.core.api_prices import PageUnreadable
    from tests.unit.price_fixtures import live_price_row

    monkeypatch.setattr("iterate.core.api_prices.read", live_price_row)
    monkeypatch.setattr(
        "iterate.core.api_prices._read_page",
        lambda url, client: PageUnreadable(f"no test reads {url}"),
    )


@pytest.fixture(autouse=True)
def _no_gcp_key_and_no_google(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test finds the developer's GCP key, exported or in a project's .env, and none
    reaches Google's catalog. One that needs a key sets GCP_PRICING_API_KEY or saves
    one; one that walks the catalog passes its own client."""
    import httpx

    from iterate.config import Settings

    monkeypatch.delenv("GCP_PRICING_API_KEY", raising=False)
    monkeypatch.setattr("iterate.core.prices.get_settings", lambda: Settings(_env_file=None))

    def refused(request: httpx.Request) -> httpx.Response:
        return httpx.Response(418, json={"error": {"message": f"no test reaches {request.url}"}})

    monkeypatch.setattr(
        "iterate.core.prices._gcp_client",
        lambda timeout: httpx.Client(transport=httpx.MockTransport(refused)),
    )


@pytest.fixture(autouse=True)
def _no_paper_source_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAlex counts the free searches of a whole network, so no test asks it or arXiv, none
    waits between two searches, and none finds the developer's key. A test of a search passes its
    own client, and is told of a refusal as if its run were the first of this process."""
    import httpx

    from iterate.config import Settings

    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.setattr(
        "iterate.adapters.research.papers.get_settings", lambda: Settings(_env_file=None)
    )
    monkeypatch.setattr("iterate.adapters.research.papers._told", set())
    monkeypatch.setattr("iterate.adapters.research.papers._opens", {})
    monkeypatch.setattr(
        "iterate.adapters.research.papers.ArxivClient._be_polite", lambda self: None
    )

    def refused(request: httpx.Request) -> httpx.Response:
        return httpx.Response(418, json={"error": f"no test reaches {request.url.host}"})

    monkeypatch.setattr(
        "iterate.adapters.research.papers._client",
        lambda timeout: httpx.Client(transport=httpx.MockTransport(refused)),
    )


@pytest.fixture(autouse=True)
def _no_price_list_is_fetched_in_the_background(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run starts a child process that fetches GCP's and AWS's lists when their caches
    are a day old. No test starts one; a test of the start passes its own."""
    monkeypatch.setattr("iterate.core.prices._start_refresh", lambda jobs: None)


@pytest.fixture(autouse=True)
def _no_wait_before_a_record_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("iterate.core.prompt_runtime._SECOND_ASK_WAIT", 0.0)


@pytest.fixture(autouse=True)
def _no_anthropic_variable_reaches_a_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Anthropic SDK reads these by itself, and a Claude Code shell sets
    ANTHROPIC_BASE_URL. A test that needs one sets it."""
    for name in list(os.environ):
        if name.upper().startswith("ANTHROPIC_"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def repo_root() -> Path:
    """Path to the repository root (where pyproject.toml lives)."""
    return Path(__file__).parent.parent


@pytest.fixture
def env_has_anthropic_key() -> bool:
    """True if ANTHROPIC_API_KEY is set (skip live-API tests otherwise)."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


@pytest.fixture(autouse=True, scope="session")
def _torch_stays_out_of_the_test_process() -> Iterator[None]:
    """torch and lightgbm cannot share a process on macOS, so every torch test runs in a
    child. Checked when the session ends, so a file collected late cannot load it here
    unnoticed."""
    yield
    assert "torch" not in sys.modules, "a test loaded torch into the pytest process"
