"""The price of the model under test, read live at the start of a run from the page
its provider publishes its per-token prices on. No provider serves these behind a
keyless API, and a stored copy goes stale without saying so, so a model whose page
cannot be read or does not list it has no price: its calls and tokens are counted
and no dollars, and `--tuning-budget` is refused.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

from iterate.core.prices import today
from iterate.schemas.serving import Host

if TYPE_CHECKING:
    from collections.abc import Callable

TIMEOUT = httpx.Timeout(20.0, connect=10.0)
USER_AGENT = "iterate (model price check)"

# Each provider's own page, in the markdown form its docs serve.
PAGES: dict[str, str] = {
    "anthropic": "https://platform.claude.com/docs/en/models/{slug}/overview.md",
    "openai": "https://developers.openai.com/api/docs/pricing.md",
    "groq": "https://console.groq.com/docs/models.md",
    "together": "https://docs.together.ai/docs/serverless/models.md",
    "deepseek": "https://api-docs.deepseek.com/quick_start/pricing.md",
}

_DOLLARS = re.compile(r"\\?\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")
_DATED = re.compile(r"-\d{8}$")
_FOOTNOTE = re.compile(r"\s*\(\d+\)\s*$")


class NoLivePrice(ValueError):  # noqa: N818
    """Why the model's price could not be read live, in words for the user."""


class PageUnreadable(NoLivePrice):
    """The page did not answer, or answered with an error: every model of the provider
    has no price until it answers."""


def read(provider: str, model: str, *, client: httpx.Client | None = None) -> Host:
    """The model's per-token price as its provider's page lists it today. Raises
    NoLivePrice with the reason when the page cannot be read or does not list it."""
    parse = _PARSERS.get(provider)
    if parse is None:
        raise NoLivePrice(f"{provider} has no price page iterate reads")
    url = page_for(provider, model)
    usd_in, usd_out = parse(_fetch(url, client), model, url)
    return Host(
        cloud=provider,
        name=model,
        kind="api",
        usd_per_1m_in=usd_in,
        usd_per_1m_out=usd_out,
        source=url,
        read_on=today(),
    )


def page_for(provider: str, model: str) -> str:
    """The page a provider's price is read from; Anthropic has one page per model."""
    if provider == "anthropic":
        slug = _DATED.sub("", model.removeprefix("claude-"))
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", slug):
            raise NoLivePrice(f"{model} is not a Claude model name a page could be found by")
        return PAGES[provider].format(slug=slug)
    return PAGES[provider]


def _fetch(url: str, client: httpx.Client | None) -> str:
    try:
        own = client or httpx.Client(
            timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        )
        try:
            response = own.get(url)
            text = response.text
        finally:
            if client is None:
                own.close()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError) as exc:
        raise PageUnreadable(
            f"{urlsplit(url).netloc} did not answer ({type(exc).__name__})"
        ) from exc
    if response.status_code == 404:
        raise NoLivePrice(f"{url} is not there (HTTP 404)")
    if response.status_code != 200:
        raise PageUnreadable(f"{url} answered HTTP {response.status_code}")
    return text


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _tables(text: str) -> list[list[list[str]]]:
    """The markdown tables in ``text``, each a list of rows of cells, the header first
    and the dashed rule left out."""
    tables: list[list[list[str]]] = []
    rows: list[list[str]] = []
    for line in [*text.splitlines(), ""]:
        if line.lstrip().startswith("|"):
            cells = _cells(line)
            if not all(set(cell) <= set("-: ") for cell in cells):
                rows.append(cells)
        elif rows:
            tables.append(rows)
            rows = []
    return tables


def _section(text: str, heading: str) -> str:
    """From the heading line to the next heading of its level or above, or ''."""
    lines = text.splitlines()
    level = len(heading) - len(heading.lstrip("#"))
    for start, line in enumerate(lines):
        if line.strip() == heading:
            body: list[str] = []
            for rest in lines[start + 1 :]:
                marks = len(rest) - len(rest.lstrip("#"))
                if 0 < marks <= level and rest[marks : marks + 1] == " ":
                    break
                body.append(rest)
            return "\n".join(body)
    return ""


def _dollars(cell: str) -> float | None:
    found = _DOLLARS.search(cell)
    return float(found.group(1).replace(",", "")) if found else None


def _column(header: list[str], *names: str) -> int | None:
    wanted = [n.lower() for n in names]
    for i, cell in enumerate(header):
        if cell.lower() in wanted:
            return i
    return None


def _priced(usd_in: float | None, usd_out: float | None, model: str, url: str) -> tuple[float, float]:
    if usd_in is None or usd_out is None:
        raise NoLivePrice(f"{url} lists {model} with no price per million tokens in and out")
    return usd_in, usd_out


def _anthropic(text: str, model: str, url: str) -> tuple[float, float]:
    ids = set(re.findall(r"^Model ID: `([^`]+)`", text, re.MULTILINE))
    for table in _tables(_section(text, "### Model IDs")):
        ids.update(row[1].strip("`") for row in table if row[0] in ("Claude API", "Claude API alias"))
    if model not in ids:
        raise NoLivePrice(f"{url} does not name {model} as a Claude API model")
    usd_in = usd_out = None
    for table in _tables(_section(text, "### Pricing")):
        for row in table:
            # A tiered price lists the tier for prompts up to its threshold first.
            if row[0] == "Input" and len(row) > 1:
                usd_in = _dollars(row[1])
            elif row[0] == "Output" and len(row) > 1:
                usd_out = _dollars(row[1])
    return _priced(usd_in, usd_out, model, url)


def _openai(text: str, model: str, url: str) -> tuple[float, float]:
    # The standard tier only: Batch, Flex and the rest list the same names at other rates.
    for table in _tables(_section(text, "### Standard pricing data")):
        header = table[0]
        name = _column(header, "Model")
        given = _column(header, "Input", "Short context input")
        answered = _column(header, "Output", "Short context output")
        if name is None or given is None or answered is None:
            continue
        for row in table[1:]:
            if len(row) <= max(name, given, answered):
                continue
            if re.sub(r"\s*\(.*\)\s*$", "", row[name]).lower() == model.lower():
                return _priced(_dollars(row[given]), _dollars(row[answered]), model, url)
    raise NoLivePrice(f"{url} does not list {model} at the standard tier")


def _groq(text: str, model: str, url: str) -> tuple[float, float]:
    for table in _tables(text):
        header = [cell.upper() for cell in table[0]]
        if "MODEL ID" not in header or "PRICE PER 1M TOKENS" not in header:
            continue
        name, price = header.index("MODEL ID"), header.index("PRICE PER 1M TOKENS")
        for row in table[1:]:
            if len(row) <= max(name, price):
                continue
            # The cell links to the model's page by its ID; a badge can follow the ID.
            found = re.search(r"\(/docs/model/([^)\s]+)\)", row[name]) or re.search(
                r"\)([^()\s]+)\s*$", row[name]
            )
            if (found.group(1) if found else row[name]).lower() != model.lower():
                continue
            priced = re.search(r"\$\s*([0-9.,]+)\s*input\s*\$\s*([0-9.,]+)\s*output", row[price])
            if priced is None:
                raise NoLivePrice(f"{url} lists {model} with no per-token price ({row[price]})")
            return float(priced.group(1).replace(",", "")), float(priced.group(2).replace(",", ""))
    raise NoLivePrice(f"{url} does not list {model}")


def _together(text: str, model: str, url: str) -> tuple[float, float]:
    for table in _tables(text):
        header = table[0]
        name = _column(header, "API model string")
        given = _column(header, "Input pricing (per 1M tokens)")
        answered = _column(header, "Output pricing (per 1M tokens)")
        if name is None or given is None or answered is None:
            continue
        for row in table[1:]:
            if len(row) <= max(name, given, answered) or row[name] != model:
                continue

            def price(cell: str) -> float | None:
                return 0.0 if cell.lower() == "free" else _dollars(cell)

            return _priced(price(row[given]), price(row[answered]), model, url)
    raise NoLivePrice(f"{url} does not list {model} as a serverless model")


def _deepseek(text: str, model: str, url: str) -> tuple[float, float]:
    # Prices change with the hour, peak and off-peak; the peak is what a run may be billed.
    for table in _tables(text):
        header = [_FOOTNOTE.sub("", cell) for cell in table[0]]
        if not header or header[0].upper() != "MODEL" or model not in header:
            continue
        at = header.index(model)
        usd_in = usd_out = None
        for row in table[1:]:
            if len(row) <= at or not row[0].upper().startswith("PRICING") or len(row) < 3:
                continue
            what, when = row[1].upper(), row[2].upper()
            if when != "PEAK":
                continue
            if "INPUT TOKENS" in what and "CACHE MISS" in what:
                usd_in = _dollars(row[at])
            elif "OUTPUT TOKENS" in what:
                usd_out = _dollars(row[at])
        return _priced(usd_in, usd_out, model, url)
    raise NoLivePrice(f"{url} does not list {model}")


_PARSERS: dict[str, Callable[[str, str, str], tuple[float, float]]] = {
    "anthropic": _anthropic,
    "openai": _openai,
    "groq": _groq,
    "together": _together,
    "deepseek": _deepseek,
}

__all__ = ["PAGES", "NoLivePrice", "PageUnreadable", "page_for", "read"]
