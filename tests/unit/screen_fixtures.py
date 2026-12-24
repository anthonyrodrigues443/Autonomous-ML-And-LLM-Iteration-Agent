"""The providers a run that picks its model reads, as a test reads them: the pages and the
listings saved on 2026-12-09 in tests/fixtures/screen, trimmed, served without the
network. The Claude cards are the Models API's own records from that day, the five a
truncated save lost the tail of completed from the docs, and Mythos is Fable's record
under its own ID and line, since no card of it was read. Claude's token counts are the
ones Anthropic answered that day, Mythos's again Fable's."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from iterate.core import api_prices
from iterate.llm import factory
from iterate.schemas.experiment import Metrics

if TYPE_CHECKING:
    import pytest

SCREEN = Path(__file__).resolve().parent.parent / "fixtures" / "screen"
SAVED_ON = date(2026, 12, 10)

_DOCS = "https://platform.claude.com/docs/en/models/"


def page(url: str) -> str | api_prices.NoLivePrice:
    """A provider page by its address, as the run would fetch it; one the fixtures do
    not hold answers 404."""
    for prefix, folder in (
        (_DOCS, "anthropic-pages"),
        ("https://developers.openai.com/api/docs/models/", "openai-pages"),
        ("https://console.groq.com/docs/model/", "groq-pages"),
    ):
        if url.startswith(prefix):
            name = url.removeprefix(prefix).removesuffix(".md")
            name = name.removesuffix("/overview").replace("/", "_")
            path = SCREEN / folder / f"{name}.md"
            break
    else:
        path = SCREEN / {
            api_prices.PAGES["openai"]: "openai-pricing.md",
            api_prices.PAGES["groq"]: "groq-models.md",
            api_prices.PAGES["together"]: "together-models.md",
            api_prices.PAGES["deepseek"]: "deepseek-pricing.md",
        }.get(url, "missing")
    if not path.exists():
        return api_prices.NoLivePrice(f"{url} is not there (HTTP 404)")
    return path.read_text(encoding="utf-8")


def serve_pages(
    monkeypatch: pytest.MonkeyPatch, *, down: tuple[str, ...] = (), fetched: list[str] | None = None
) -> None:
    """Every page served from the fixtures; a page whose address holds one of ``down``
    does not answer. ``fetched`` keeps each address asked for."""

    def read(url: str, client: object) -> str | api_prices.NoLivePrice:
        if fetched is not None:
            fetched.append(url)
        if any(part in url for part in down):
            return api_prices.PageUnreadable(f"{url} did not answer (ConnectTimeout)")
        return page(url)

    monkeypatch.setattr("iterate.core.api_prices._read_page", read)


def claude_cards() -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = json.loads((SCREEN / "anthropic-models.json").read_text())
    return loaded


def _rows(name: str) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = json.loads((SCREEN / name).read_text())["data"]
    return loaded


def listed(provider: str, *, without: tuple[str, ...] = ()) -> list[factory.Listed]:
    """What each provider's own list serves the key, read as the run reads it."""
    if provider == "anthropic":
        return [
            factory.Listed(card["id"], created=factory._when(card["created_at"]), card=card)
            for card in claude_cards()
            if not any(card["id"].startswith(w) for w in without)
        ]
    if provider == "ollama":
        return factory._ollama_listed("http://localhost:11434", 5)
    rows = _rows(f"{provider}-models.json")
    return [
        factory._openai_listed(SimpleNamespace(model_extra={}, **row))
        for row in rows
        if row["id"] not in without
    ]


def serve_lists(
    monkeypatch: pytest.MonkeyPatch,
    *,
    refused: tuple[str, ...] = (),
    broken: tuple[str, ...] = (),
    without: tuple[str, ...] = (),
    asked: list[str] | None = None,
    where: list[str] | None = None,
    served: dict[str, tuple[str, ...]] | None = None,
) -> None:
    """Every provider's list served from the fixtures. A provider in ``refused`` answers
    401, one in ``broken`` cannot be reached; ``asked`` keeps the providers and the keys
    each was listed with, ``where`` the provider and the address of each list read, the
    Ollama host included. ``served`` lists the named models for a server you run."""
    import httpx
    from openai import AuthenticationError

    def answer(provider: factory.Provider) -> list[factory.Listed]:
        if asked is not None:
            asked.append(f"{provider.name}:{provider.api_key}")
        if where is not None:
            where.append(f"{provider.name} {provider.base_url}")
        if provider.name in refused:
            request = httpx.Request("GET", f"{provider.base_url}/models")
            raise AuthenticationError(
                "bad key", response=httpx.Response(401, request=request), body=None
            )
        if provider.name in broken:
            raise httpx.ConnectError("no route", request=httpx.Request("GET", "http://x"))
        if served is not None and provider.name in served:
            return [factory.Listed(model) for model in served[provider.name]]
        return listed(provider.name, without=without)

    monkeypatch.setattr(
        "iterate.llm.factory._list_models", lambda provider, timeout, model: answer(provider)
    )
    monkeypatch.setattr(
        "iterate.llm.factory._claude_listed", lambda provider, timeout: answer(provider)
    )

    def tags(host: str, timeout: float) -> list[dict[str, Any]]:
        if where is not None:
            where.append(f"ollama {host}")
        loaded: list[dict[str, Any]] = json.loads((SCREEN / "ollama-tags.json").read_text())[
            "models"
        ]
        return loaded

    monkeypatch.setattr("iterate.llm.factory._ollama_tags", tags)

    # The lists and pages were saved on 2026-12-09 and 10, with the shutdown dates they
    # held then: a run reading them is read on that day, whatever the clock says.
    from iterate.core import candidates

    listed_on = candidates.list_candidates

    def on_the_day_saved(*args: Any, **kwargs: Any) -> Any:
        kwargs["today"] = kwargs.get("today") or SAVED_ON
        return listed_on(*args, **kwargs)

    monkeypatch.setattr(candidates, "list_candidates", on_the_day_saved)


def claude_counts() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((SCREEN / "claude-counts.json").read_text())
    return loaded


def counter(shape: str, *, failing: tuple[str, ...] = ()) -> Any:
    """Anthropic's free count for the probe's request on the ``shape`` records, as it
    answered on 2026-12-09: the starting prompt, or the system text grown with its own
    words. Only the two system texts the counts were recorded on are counted."""
    recorded = claude_counts()
    sizes = recorded["shapes"][shape]

    def count(candidate: Any, messages: list[Any], tools: list[Any]) -> int:
        if candidate.model in failing:
            raise RuntimeError("count_tokens did not answer")
        start, wider = recorded["counts"][candidate.model][shape]
        chars = (len(messages[0].content), len(messages[1].content))
        if chars == (sizes["system_chars"], sizes["record_chars"]):
            return int(start)
        assert chars == (sizes["wider_system_chars"], sizes["record_chars"]), chars
        return int(wider)

    return count


def any_shape_counter() -> Any:
    """Anthropic's free count for any request, derived: the call's text at 4 characters a
    token, 1.363x that on the newer tokenizer, the model's tool prompt and the template."""
    models = claude_counts()["models"]

    def count(candidate: Any, messages: list[Any], tools: list[Any]) -> int:
        model = models[candidate.model]
        chars = sum(len(m.content or "") for m in messages)
        density = 0.25 * (1.363 if model["new_tokenizer"] else 1.0)
        return int(model["tool_prompt"] + 10 + round(chars * density))

    return count


def name_the_baseline(loop: dict[str, Any], result: Any) -> None:
    """An ``on_loop`` that keeps the stubbed baseline's score as a run keeps its own,
    under the full name of the run's metric: the stub calls every score "f1"."""
    scored, name = result.baseline.metrics, loop["run_record"].metric
    result.baseline.metrics = Metrics(
        values={name: scored.primary_value},
        primary=name,
        direction=scored.direction,
        n_samples=scored.n_samples,
    )


__all__ = [
    "SCREEN",
    "any_shape_counter",
    "claude_cards",
    "claude_counts",
    "counter",
    "listed",
    "name_the_baseline",
    "page",
    "serve_lists",
    "serve_pages",
]
