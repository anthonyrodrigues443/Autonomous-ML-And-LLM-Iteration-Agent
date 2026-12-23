"""The price of the model under test, read live at the start of a run from the page
its provider publishes its per-token prices on. No provider serves these behind a
keyless API, and a stored copy goes stale without saying so, so a model whose page
cannot be read or does not list it has no price: its calls and tokens are counted
and no dollars, and `--tuning-budget` is refused.

A run that picks its model prices every model a provider lists from the same pages,
each page fetched once and all of them at the same time, and reads what each model's
own docs page says of it: whether it is a reasoning model, moderates, calls tools,
or is open to verified organizations only.
"""

from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

from iterate.core.call_settings import EFFORTS, Thinks
from iterate.core.prices import today
from iterate.schemas.serving import Host

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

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

# Each model's own docs page, where a provider keeps one: what the model does, not its
# price.
MODEL_PAGES: dict[str, str] = {
    "openai": "https://developers.openai.com/api/docs/models/{model}.md",
    "groq": "https://console.groq.com/docs/model/{model}.md",
}
# The pages a provider says which of its models think on, and at which levels.
REASONING_PAGES: dict[str, str] = {
    "groq": "https://console.groq.com/docs/reasoning.md",
    "together": "https://docs.together.ai/docs/inference/chat/reasoning.md",
}
# Pages fetched at once when a run prices every model it lists.
_FETCHERS = 8

_DOLLARS = re.compile(r"\\?\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")
_DATED = re.compile(r"-\d{8}$")
_FOOTNOTE = re.compile(r"\s*\(\d+\)\s*$")


class NoLivePrice(ValueError):  # noqa: N818
    """Why the model's price could not be read live, in words for the user."""


class PageUnreadable(NoLivePrice):
    """The page did not answer, or answered with an error: every model of the provider
    has no price until it answers."""


class NotListed(NoLivePrice):
    """The page answered and does not list the model: on a page that lists every model
    a provider prices per token, not one of them."""


def read(provider: str, model: str, *, client: httpx.Client | None = None) -> Host:
    """The model's per-token price as its provider's page lists it today. Raises
    NoLivePrice with the reason when the page cannot be read or does not list it."""
    parse = _PARSERS.get(provider)
    if parse is None:
        raise NoLivePrice(f"{provider} has no price page iterate reads")
    url = page_for(provider, model)
    return _host(provider, model, url, parse(_fetch(url, client), model, url))


def unpriced_address(provider: str, base_url: str | None) -> str | None:
    """Why the provider's page cannot price a model called at ``base_url``: it prices the
    provider's public host, and a regional or custom one can bill more. None at the public
    host, or with no address."""
    from iterate.llm import factory

    public = factory.resolve_base_url(provider, None)
    if public and base_url and not factory.same_place(base_url, public):
        return (
            f"its page prices {factory.shown(public)}, not {factory.shown(base_url)}, "
            "which can bill more"
        )
    return None


def _host(provider: str, model: str, url: str, prices: tuple[float, float]) -> Host:
    return Host(
        cloud=provider,
        name=model,
        kind="api",
        usd_per_1m_in=prices[0],
        usd_per_1m_out=prices[1],
        source=url,
        read_on=today(),
    )


class Pages:
    """The pages one run reads, each fetched once however many models it prices, and
    fetched at the same time where several are wanted. A page that failed stays failed
    for the run, with its reason."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client
        self._read: dict[str, str | NoLivePrice] = {}
        self._lock = threading.Lock()

    def get(self, url: str) -> str:
        """The page's text, or NoLivePrice with why it could not be read."""
        with self._lock:
            known = self._read.get(url)
        if known is None:
            known = _read_page(url, self._client)
            with self._lock:
                known = self._read.setdefault(url, known)
        if isinstance(known, NoLivePrice):
            raise known
        return known

    def fetch_all(self, urls: Iterable[str]) -> None:
        """Every page not read yet, at the same time."""
        with self._lock:
            wanted = [url for url in dict.fromkeys(urls) if url not in self._read]
        if not wanted:
            return
        own = self._client is None
        client = self._client or httpx.Client(
            timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        )
        try:
            with ThreadPoolExecutor(max_workers=min(_FETCHERS, len(wanted))) as pool:
                found = list(pool.map(lambda url: _read_page(url, client), wanted))
        finally:
            if own:
                client.close()
        with self._lock:
            for url, text in zip(wanted, found, strict=True):
                self._read.setdefault(url, text)


def _read_page(url: str, client: httpx.Client | None) -> str | NoLivePrice:
    """One page's text, or why it could not be read."""
    try:
        return _fetch(url, client)
    except NoLivePrice as exc:
        return exc


def read_all(
    provider: str, models: Iterable[str], *, pages: Pages | None = None
) -> dict[str, Host | NoLivePrice]:
    """Every model's price as its provider's page lists it today, or why it has none:
    one page for the provider, Anthropic one page per model, all of them read at once."""
    named = list(dict.fromkeys(models))
    parse = _PARSERS.get(provider)
    if parse is None:
        missing = NoLivePrice(f"{provider} has no price page iterate reads")
        return dict.fromkeys(named, missing)
    found = pages or Pages()
    urls: dict[str, str | NoLivePrice] = {}
    for model in named:
        try:
            urls[model] = page_for(provider, model)
        except NoLivePrice as exc:
            urls[model] = exc
    found.fetch_all(url for url in urls.values() if isinstance(url, str))
    priced: dict[str, Host | NoLivePrice] = {}
    for model, url in urls.items():
        if isinstance(url, NoLivePrice):
            priced[model] = url
            continue
        try:
            priced[model] = _host(provider, model, url, parse(found.get(url), model, url))
        except NoLivePrice as exc:
            priced[model] = exc
    return priced


@dataclass(frozen=True)
class ModelPage:
    """What a model's own docs page says of it. None where the page does not say, or
    could not be read (``unread`` says why). ``efforts`` are the levels its effort
    sentence lists, lowest first and none left out; ``takes_none`` whether it lists none
    or says the API rejects it; ``pro`` a model the page says may take several minutes
    a request."""

    reasons_first: bool | None = None
    moderation: bool | None = None
    tool_use: bool | None = None
    chat_completions: bool | None = None
    limited: bool = False
    unread: str | None = None
    responses: bool | None = None
    efforts: tuple[str, ...] = ()
    takes_none: bool | None = None
    default_effort: str | None = None
    max_output: int | None = None
    pro: bool = False
    url: str = ""

    def thinks(self) -> Thinks | None:
        """How the model thinks, as the page says; None where the page says nothing of
        it or could not be read."""
        if self.unread is not None or self.reasons_first is None:
            return None
        return Thinks(
            reasons=self.reasons_first,
            efforts=self.efforts,
            takes_none=self.takes_none,
            default=self.default_effort,
            max_output=self.max_output,
            listed=bool(self.efforts),
            source=self.url or "the model's page",
        )


@dataclass(frozen=True)
class Tiers:
    """What a model's replies cost off its standard row: its Fast row over its
    standard one, and the price a million tokens written to its prompt cache are
    billed at. None where the price page has no such row."""

    fast_rate: float | None = None
    usd_per_1m_cache_write: float | None = None


def model_page_for(provider: str, model: str) -> str | None:
    """A model's own docs page, where its provider keeps one apart from the price page;
    Anthropic's per-model page is its price page."""
    from iterate.llm import factory

    if provider == "anthropic":
        try:
            return page_for(provider, model)
        except NoLivePrice:
            return None
    pattern = MODEL_PAGES.get(provider)
    if pattern is None or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", model):
        return None
    return pattern.format(model=factory.listed_as(provider, model))


def read_model_pages(
    provider: str, models: Iterable[str], *, pages: Pages | None = None
) -> dict[str, ModelPage]:
    """What each model's own page says of it, every page read at once."""
    found = pages or Pages()
    urls = {model: model_page_for(provider, model) for model in dict.fromkeys(models)}
    found.fetch_all(url for url in urls.values() if url is not None)
    read: dict[str, ModelPage] = {}
    for model, url in urls.items():
        if url is None:
            read[model] = ModelPage()
            continue
        try:
            text = found.get(url)
        except NoLivePrice as exc:
            read[model] = ModelPage(unread=str(exc), url=url)
            continue
        page = _MODEL_PAGE_READERS.get(provider, _no_facts)(text)
        read[model] = replace(page, url=url)
    return read


def _no_facts(text: str) -> ModelPage:
    return ModelPage()


def _openai_page(text: str) -> ModelPage:
    endpoints: dict[str, bool] = {}
    for table in _tables(_section(text, "## Endpoints")):
        for row in table[1:]:
            if len(row) > 2:
                endpoints[row[0].lower()] = row[2].lower() == "supported"
    features = _section(text, "## Supported features")
    efforts, takes_none, default = effort_sentence(text)
    most = re.search(r"([0-9][0-9,]*) max output tokens", text)
    return ModelPage(
        reasons_first="reasoning token support" in text.lower(),
        tool_use="function_calling" in features if features else None,
        chat_completions=endpoints.get("chat completions"),
        responses=endpoints.get("responses"),
        efforts=efforts,
        takes_none=takes_none,
        default_effort=default,
        max_output=int(most.group(1).replace(",", "")) if most else None,
        pro="may take several minutes" in " ".join(text.lower().split()),
    )


_LEVEL = re.compile(r"\b(none|minimal|low|medium|high|xhigh|max)\b`?(\s*\(default\))?")


def effort_sentence(text: str) -> tuple[tuple[str, ...], bool | None, str | None]:
    """The levels an OpenAI model page's effort sentence lists, lowest first and none
    left out, whether it takes none, and its default: the page words it many ways, a
    sentence broken across lines among them. A page that says only that the API rejects
    none lists no level and takes no none."""
    sentences = [
        sentence
        for paragraph in re.split(r"\n\s*\n", text)
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(paragraph.split()))
    ]
    for sentence in sentences:
        lowered = sentence.lower()
        if "reasoning.effort" not in lowered or "support" not in lowered:
            continue
        after = sentence[lowered.index("support") :]
        found = [(m.group(1), bool(m.group(2))) for m in _LEVEL.finditer(after)]
        named = [level for level, _ in found]
        if not named:
            continue
        default = next((level for level, marked in found if marked), None)
        if default is None and len(named) == 1:
            default = named[0]
        levels = tuple(level for level in EFFORTS if level != "none" and level in named)
        return levels, "none" in named, default if default in EFFORTS else None
    if any(
        "reject" in s.lower() and "none" in s.lower() and "effort" in s.lower() for s in sentences
    ):
        return (), False, None
    return (), None, None


def _groq_page(text: str) -> ModelPage:
    lines = text.splitlines()
    most: int | None = None
    for at, line in enumerate(lines):
        if line.strip().upper() == "MAX OUTPUT TOKENS":
            said = next((rest.strip() for rest in lines[at + 1 :] if rest.strip()), "")
            if re.fullmatch(r"[0-9][0-9,]*", said):
                most = int(said.replace(",", ""))
    for at, line in enumerate(lines):
        if line.strip().upper() != "CAPABILITIES":
            continue
        said = next((rest for rest in lines[at + 1 :] if rest.strip()), "")
        named = {name.strip().lower() for name in re.findall(r"\[([^\]]+)\]", said)}
        return ModelPage(
            reasons_first="reasoning" in named,
            moderation="content moderation" in named,
            tool_use="tool use" in named,
            max_output=most,
        )
    return ModelPage(max_output=most)


def groq_thinking(text: str) -> dict[str, Thinks]:
    """The models Groq's reasoning page lists, each with the reasoning_effort values its
    table takes: none among them is thinking that can be turned off."""
    source = REASONING_PAGES["groq"]
    found: dict[str, Thinks] = {}
    for table in _tables(_section(text, "## [Supported Models](#supported-models)")):
        name = _column(table[0], "Model ID")
        if name is None:
            continue
        for row in table[1:]:
            if len(row) > name and row[name]:
                found[row[name]] = Thinks(reasons=True, source=source)
    lines = text.splitlines()
    for at, line in enumerate(lines):
        if not line.startswith("### [Options for Reasoning Effort"):
            continue
        body = _section("\n".join(lines[at:]), line.strip())
        intro = body.split("|", 1)[0]
        models = re.findall(r"console\.groq\.com/docs/model/([A-Za-z0-9._/-]+?)\)", intro)
        options: list[str] = []
        default: str | None = None
        for table in _tables(body):
            for row in table[1:]:
                option = row[0].replace("\\", "").strip("` ").lower() if row else ""
                options.append(option)
                if len(row) > 1 and "this is the default" in row[1].lower():
                    default = option
        for model in models:
            found[model] = Thinks(
                reasons=True,
                efforts=tuple(level for level in EFFORTS if level != "none" and level in options),
                takes_none="none" in options,
                default=default,
                listed=True,
                source=source,
            )
    return found


def together_thinking(text: str) -> dict[str, Thinks]:
    """The serverless models Together's reasoning page names: a hybrid turns its
    thinking on or off, a reasoning-only one cannot turn it off, and a model the
    reasoning-effort section names takes the levels it lists."""
    source = REASONING_PAGES["together"]
    found: dict[str, Thinks] = {}
    for table in _tables(_section(text, "## Supported models")):
        name, kind = _column(table[0], "API string"), _column(table[0], "Type")
        if name is None or kind is None:
            continue
        for row in table[1:]:
            if len(row) <= max(name, kind):
                continue
            model = row[name].strip("`")
            hybrid = row[kind].lower().startswith("hybrid")
            found[model] = Thinks(reasons=True, takes_none=hybrid, listed=True, source=source)
    effort = _section(text, "## Reasoning effort")
    named = re.findall(r'model[=:]\s*"([^"]+)"', effort)
    for display, levels in re.findall(r"([A-Za-z0-9._-]+) accepts ([^.]*?)\.(?:\s|$)", effort):
        matched = next((m for m in named if m.lower().endswith(f"/{display.lower()}")), None)
        if matched is None:
            continue
        listed = re.findall(r'"(\w+)"', levels)
        found[matched] = Thinks(
            reasons=True,
            efforts=tuple(level for level in EFFORTS if level != "none" and level in listed),
            # Together's pages do not say; its other hybrids turn off with the same switch.
            takes_none=True,
            listed=True,
            source=source,
        )
    return found


def _anthropic_page(text: str) -> ModelPage:
    return ModelPage(limited="verification required" in text.lower())


_MODEL_PAGE_READERS: dict[str, Callable[[str], ModelPage]] = {
    "openai": _openai_page,
    "groq": _groq_page,
    "anthropic": _anthropic_page,
}


def groq_preview(text: str) -> set[str]:
    """The models Groq's page lists under Preview, which may go at short notice."""
    section = _section(text, "## [Preview Models](#preview-models)")
    return {name.lower() for name, _ in _groq_rows(section)}


def _groq_rows(text: str) -> list[tuple[str, str]]:
    """Each row of the model tables: its ID and its price cell."""
    rows: list[tuple[str, str]] = []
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
            rows.append((found.group(1) if found else row[name], row[price]))
    return rows


@dataclass(frozen=True)
class TogetherRow:
    """One row of Together's serverless chat table."""

    model: str
    function_calling: bool
    passthrough: bool
    free: bool


def together_chat(text: str) -> list[TogetherRow]:
    """The chat models Together serves on its serverless page, and which of them are
    passthrough: run by a third party, streaming only, and refused under zero data
    retention."""
    passthrough: set[str] = set()
    for table in _tables(_section(text, "### Passthrough model list")):
        header = table[0]
        kind, name = _column(header, "Type"), _column(header, "API model string")
        if kind is None or name is None:
            continue
        passthrough.update(
            row[name] for row in table[1:] if len(row) > max(kind, name) and row[kind] == "Chat"
        )
    rows: list[TogetherRow] = []
    for table in _tables(_section(text, "## Chat models")):
        header = table[0]
        name = _column(header, "API model string")
        tools = _column(header, "Function calling")
        given = _column(header, "Input pricing (per 1M tokens)")
        if name is None or tools is None or given is None:
            continue
        for row in table[1:]:
            if len(row) <= max(name, tools, given):
                continue
            rows.append(
                TogetherRow(
                    model=row[name],
                    function_calling=row[tools].lower() == "yes",
                    passthrough=row[name] in passthrough,
                    free=row[given].lower() == "free",
                )
            )
    return rows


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
        raise NotListed(f"{url} does not name {model} as a Claude API model")
    usd_in = usd_out = None
    for table in _tables(_section(text, "### Pricing")):
        for row in table:
            # A tiered price lists the tier for prompts up to its threshold first.
            if row[0] == "Input" and len(row) > 1:
                usd_in = _dollars(row[1])
            elif row[0] == "Output" and len(row) > 1:
                usd_out = _dollars(row[1])
    return _priced(usd_in, usd_out, model, url)


def _openai_row(text: str, heading: str, model: str) -> dict[str, str] | None:
    """The model's row of one of the price page's tier tables, by column name."""
    from iterate.llm import factory

    listed = factory.listed_as("openai", model).lower()
    for table in _tables(_section(text, heading)):
        header = [cell.lower() for cell in table[0]]
        name = _column(table[0], "Model")
        if name is None:
            continue
        for row in table[1:]:
            if len(row) <= name:
                continue
            if re.sub(r"\s*\(.*\)\s*$", "", row[name]).lower() == listed:
                cells = [*row, *[""] * (len(header) - len(row))][: len(header)]
                return dict(zip(header, cells, strict=True))
    return None


def _cell(row: dict[str, str], *names: str) -> float | None:
    for name in names:
        if name in row:
            return _dollars(row[name])
    return None


def _openai(text: str, model: str, url: str) -> tuple[float, float]:
    # The standard tier only: Batch, Flex and the rest list the same names at other rates.
    row = _openai_row(text, "### Standard pricing data", model)
    if row is None:
        raise NotListed(f"{url} does not list {model} at the standard tier")
    return _priced(
        _cell(row, "input", "short context input"),
        _cell(row, "output", "short context output"),
        model,
        url,
    )


def openai_tiers(text: str, model: str) -> Tiers:
    """The model's Fast row over its standard row, the dearer of in and out so a reply
    served Fast is never counted under, and its 30-minute cache-write price, from
    OpenAI's price page."""
    standard = _openai_row(text, "### Standard pricing data", model)
    if standard is None:
        return Tiers()
    fast = _openai_row(text, "### Fast pricing data", model)
    rate: float | None = None
    if fast is not None:
        ratios = [
            mine / theirs
            for names in (("input", "short context input"), ("output", "short context output"))
            if (mine := _cell(fast, *names)) is not None
            and (theirs := _cell(standard, *names)) is not None
            and theirs > 0
        ]
        rate = round(max(ratios), 4) if ratios else None
    return Tiers(fast_rate=rate, usd_per_1m_cache_write=_cell(standard, "short context 30m write"))


def read_tiers(
    provider: str, models: Iterable[str], *, pages: Pages | None = None
) -> dict[str, Tiers]:
    """Every model's Fast rate and cache-write price, read from the price page it is
    priced from; empty rows where the provider has none or the page cannot be read."""
    named = list(dict.fromkeys(models))
    if provider != "openai":
        return dict.fromkeys(named, Tiers())
    try:
        text = (pages or Pages()).get(PAGES[provider])
    except NoLivePrice:
        return dict.fromkeys(named, Tiers())
    return {model: openai_tiers(text, model) for model in named}


def read_thinking(provider: str, *, pages: Pages | None = None) -> dict[str, Thinks]:
    """The models a provider's reasoning page names, each as it thinks; empty where the
    provider has no such page or it cannot be read."""
    reader = {"groq": groq_thinking, "together": together_thinking}.get(provider)
    url = REASONING_PAGES.get(provider)
    if reader is None or url is None:
        return {}
    try:
        return reader((pages or Pages()).get(url))
    except NoLivePrice:
        return {}


def _groq(text: str, model: str, url: str) -> tuple[float, float]:
    for name, price in _groq_rows(text):
        if name.lower() != model.lower():
            continue
        priced = re.search(r"\$\s*([0-9.,]+)\s*input\s*\$\s*([0-9.,]+)\s*output", price)
        if priced is None:
            raise NoLivePrice(f"{url} lists {model} with no per-token price ({price})")
        return float(priced.group(1).replace(",", "")), float(priced.group(2).replace(",", ""))
    raise NotListed(f"{url} does not list {model}")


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
    raise NotListed(f"{url} does not list {model} as a serverless model")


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
    raise NotListed(f"{url} does not list {model}")


_PARSERS: dict[str, Callable[[str, str, str], tuple[float, float]]] = {
    "anthropic": _anthropic,
    "openai": _openai,
    "groq": _groq,
    "together": _together,
    "deepseek": _deepseek,
}

__all__ = [
    "MODEL_PAGES",
    "PAGES",
    "REASONING_PAGES",
    "ModelPage",
    "NoLivePrice",
    "NotListed",
    "PageUnreadable",
    "Pages",
    "Tiers",
    "TogetherRow",
    "effort_sentence",
    "groq_preview",
    "groq_thinking",
    "model_page_for",
    "openai_tiers",
    "page_for",
    "read",
    "read_all",
    "read_model_pages",
    "read_thinking",
    "read_tiers",
    "together_chat",
    "together_thinking",
    "unpriced_address",
]
