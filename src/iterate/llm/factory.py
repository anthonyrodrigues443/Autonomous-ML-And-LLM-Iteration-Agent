"""LLM client factory — pick the right adapter for a named backend.

The CLI's ``--backend`` flag dispatches through here. `OllamaClient`,
`OpenAICompatibleClient` and `OpenAIHarnessClient` implement the `LLMClient` protocol,
so nothing downstream notices which one came back.

Two kinds of caller. The harness, the model that runs the loop, comes through
`build_client` and `api_key_for`. The model under test of a prompt run comes through
`prompt_provider` and `build_target_client`: its address and its key are its
provider's own, looked up by the provider's name, and never the harness's.
"""

from __future__ import annotations

import contextlib
import difflib
import importlib.util
import ipaddress
import logging
import os
import re
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from iterate.core.call_settings import EFFORTS, Thinks
from iterate.llm.claude_models import Served
from iterate.llm.ollama_client import OllamaClient
from iterate.llm.openai_compatible import (
    OpenAICompatibleClient,
    field,
    keep_openais_own_at_home,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from iterate.core.call_settings import CallSettings
    from iterate.llm.base import LLMClient
    from iterate.userconfig import SavedProvider

logger = logging.getLogger(__name__)

# The generic slot: whatever key the harness backend needs. Never a prompt provider's.
_HARNESS_SLOT = "iterate_backend_api_key"


@dataclass(frozen=True)
class _Known:
    """What iterate knows of a provider before anyone sets anything."""

    # Which client speaks to it. A name is a company or a server, never a wire format.
    wire: str
    # Its public address. None for a server the user runs, who gives the address.
    address: str | None = None
    # The Settings field that holds its own key. None when no company's key is its own.
    key_field: str | None = None


# One row per provider. Every other table here, and the hosts the OpenAI client keeps
# OpenAI's headers from, are read off it.
_PROVIDERS: dict[str, _Known] = {
    "ollama": _Known("ollama"),
    "openai": _Known("openai", "https://api.openai.com/v1", "openai_api_key"),
    "groq": _Known("openai", "https://api.groq.com/openai/v1", "groq_api_key"),
    "together": _Known("openai", "https://api.together.xyz/v1", "together_api_key"),
    "deepseek": _Known("openai", "https://api.deepseek.com/v1", "deepseek_api_key"),
    "openai-compatible": _Known("openai"),
    "vllm": _Known("openai"),
    "anthropic": _Known("anthropic", "https://api.anthropic.com", "anthropic_api_key"),
}

# Cloud aliases → their OpenAI-compatible base URL, so `--backend groq` (or a saved
# config) needs only a model + key, never a hand-typed --base-url. An explicit
# --base-url still overrides. "openai-compatible"/"vllm" have no canonical URL (the
# user supplies one), so they're not mapped.
_ALIAS_BASE_URLS = {name: known.address for name, known in _PROVIDERS.items() if known.address}

# Names that route to the OpenAI-compatible client.
_OPENAI_COMPATIBLE_ALIASES = frozenset(
    name for name, known in _PROVIDERS.items() if known.wire == "openai"
)

_KNOWN = ("ollama", "openai-compatible")

# One key for the one model under test a run's flags name. Read from the exported
# environment only, never from a project's .env.
TARGET_KEY_ENV = "ITERATE_TARGET_API_KEY"
# What a server that asks for no key is sent, so the client never reaches for the
# harness's.
NO_KEY = "not-needed"


class UnknownBackendError(ValueError):
    """Raised when ``--backend`` names a backend we don't recognize."""


class ProviderError(ValueError):
    """A prompt provider that cannot be called as it stands. The message says why and
    what to do."""


@dataclass(frozen=True)
class Provider:
    """One provider a prompt run may call, resolved: where it is and the key it takes."""

    name: str
    base_url: str | None = None
    api_key: str | None = dataclass_field(default=None, repr=False)
    # Where the key was found, in words a person can act on. Never the key.
    key_from: str = ""

    @property
    def needs_key(self) -> bool:
        return takes_a_key(self.name) and not is_self_hosted(self.name)


@dataclass(frozen=True)
class UnderTest:
    """What a prompt run settled before it wrote anything: the model its prompt is
    tuned for, and every provider it may call, each with its key in hand."""

    provider: Provider
    model: str
    # The name the run's flags gave, which picks the client: `openai-compatible` aimed
    # at OpenAI is the provider openai, called through the client of the name given.
    backend: str
    allowed: tuple[Provider, ...] = ()
    # None when no list was saved or given: the run named its one provider itself.
    listed: tuple[str, ...] | None = None
    # The provider's own record of the model, read by the key check: Anthropic's Models
    # API card, from which a Claude model's request is built.
    card: Mapping[str, Any] | None = dataclass_field(default=None, compare=False, repr=False)
    # How the model thinks, where the key check's list says (DeepSeek's).
    thinks: Thinks | None = dataclass_field(default=None, compare=False, repr=False)


def resolve_base_url(name: str, base_url: str | None) -> str | None:
    """Explicit ``base_url`` wins; otherwise a known cloud alias supplies its own."""
    return base_url if base_url is not None else _ALIAS_BASE_URLS.get(name)


def _host(url: str | None) -> str:
    """The machine an address names, in one spelling: lower case, no closing dot, and
    no port, so OpenAI's host with `:443` on it is still OpenAI's."""
    try:
        return (urlparse(url or "").hostname or "").rstrip(".").lower()
    except ValueError:
        return ""


def alias_for_base_url(base_url: str | None) -> str | None:
    """The cloud alias whose endpoint an explicit base URL points at, or None."""
    host = _host(base_url)
    if not host:
        return None
    for alias, url in _ALIAS_BASE_URLS.items():
        # The company's host, or one under it: eu.api.openai.com is OpenAI's.
        if host == _host(url) or host.endswith(f".{_host(url)}"):
            return alias
    return None


def _harness_url(name: str, base_url: str | None) -> str:
    """Where the harness's client calls: the address given, else the company's own, else
    the one the settings hold for a server the user runs."""
    from iterate.config import get_settings

    address = resolve_base_url(name, base_url)
    return address if address is not None else get_settings().iterate_backend_url


def build_client(
    name: str = "ollama",
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    think: bool = False,
    settings: CallSettings | None = None,
    provider: str | None = None,
) -> LLMClient:
    """Build an `LLMClient` for a named backend.

    - ``"ollama"`` (default) → `OllamaClient` (native ``/api/chat``; ``think`` is
      forwarded, default ``False``).
    - ``"openai-compatible"`` (or any of the cloud aliases) → `OpenAICompatibleClient`
      (``think`` does not apply: the `/v1` layer can't control it). The harness on one
      of OpenAI's models that think first → `OpenAIHarnessClient`.

    Any of `model`/`base_url`/`api_key` left ``None`` falls through to the client's
    own defaults (which read the central `Settings` / `.env`). API-key validation
    is the CLI layer's job — this factory just dispatches.

    ``settings`` and ``provider`` are the model under test's, which its client builds
    each request from. The harness's client is given neither.
    """
    if name == "ollama":
        return OllamaClient(
            host=base_url,
            model=model,
            think=think,
            settings=settings,
            under_test=provider is not None,
        )
    if name in _OPENAI_COMPATIBLE_ALIASES:
        if think:
            logger.warning(
                "think=True only applies to the ollama backend (native /api/chat); ignored for %r",
                name,
            )
        if settings is None and provider is None:
            from iterate.config import get_settings

            defaults = get_settings()
            address = _harness_url(name, base_url)
            asked = model if model is not None else defaults.iterate_model
            if alias_for_base_url(address) == "openai" and not _older_chat_model(asked):
                from iterate.llm.openai_harness import OpenAIHarnessClient

                return OpenAIHarnessClient(
                    model=asked,
                    api_key=api_key if api_key is not None else defaults.iterate_backend_api_key,
                    base_url=address,
                )
        return OpenAICompatibleClient(
            base_url=resolve_base_url(name, base_url),
            model=model,
            api_key=api_key,
            provider=provider,
            settings=settings,
        )
    if name in _PROVIDERS:
        raise UnknownBackendError(not_a_harness(name))
    raise UnknownBackendError(f"unknown backend {name!r}; choose one of {_KNOWN}")


def _older_chat_model(model: str) -> bool:
    """One of OpenAI's chat models that take their tools and a temperature over Chat
    Completions: gpt-4 and what came before it, a fine-tune of one too."""
    return model.removeprefix("ft:").startswith(("gpt-4", "gpt-3.5", "chatgpt"))


def not_a_harness(name: str) -> str:
    """Why a provider cannot run the loop."""
    return (
        f"{name} runs as the model under test of a prompt run (--target-backend {name}); "
        f"as the harness that runs the loop it comes in v1.0. Until then Claude runs the loop "
        f"with --backend openai-compatible --base-url https://api.anthropic.com/v1/ "
        f"--model claude-sonnet-5-6. "
        f"Harness backends: "
        f"{', '.join(harness_backends())}"
    )


def _sdk_missing(wire: str | None) -> str | None:
    """Why a client of this wire cannot be built here, or None. Claude's SDK is an
    optional extra."""
    if wire == "anthropic" and not importlib.util.find_spec("anthropic"):
        return "the anthropic package is not installed: pip install 'iterate-ai[anthropic]'"
    return None


# Which settings field holds the harness's key for each cloud backend.
_KEY_FIELDS: dict[str, tuple[str, ...]] = {
    name: tuple(f for f in (known.key_field, _HARNESS_SLOT) if f)
    for name, known in _PROVIDERS.items()
    if known.wire != "ollama"
}


def api_key_for(backend: str, settings: object | None = None) -> str | None:
    """The harness's api key for a backend, or None.

    Reads the vendor-specific env var (`GROQ_API_KEY`, `OPENAI_API_KEY`, …) and
    falls back to the generic `ITERATE_BACKEND_API_KEY`. Ollama has no key, and its
    placeholder default is treated as absent. A server the user runs has the generic
    slot alone: aimed at a company's address it is that company, so pass
    ``provider_name(backend, base_url)``.
    """
    if settings is None:
        from iterate.config import get_settings

        settings = get_settings()
    for attr in _KEY_FIELDS.get(backend, ()):
        value = getattr(settings, attr, None)
        if value and value != "ollama":  # the placeholder default, not a real key
            return str(value)
    return None


def known_providers() -> tuple[str, ...]:
    """Every name a prompt provider can have, the local one first."""
    return ("ollama", *sorted(n for n in _PROVIDERS if n != "ollama"))


def harness_backends() -> tuple[str, ...]:
    """Every name `--backend` takes: the providers a client of the harness's speaks to."""
    return tuple(n for n in known_providers() if _PROVIDERS[n].wire in ("ollama", "openai"))


def wire_of(name: str) -> str | None:
    """Which client speaks to this provider, or None for a name iterate does not know."""
    known = _PROVIDERS.get(name)
    return known.wire if known is not None else None


def is_self_hosted(name: str) -> bool:
    """A server the user runs. It has no public address, so the user gives one, and its
    name says nothing of who is called: a key saved for it goes with its address."""
    known = _PROVIDERS.get(name)
    return known is not None and known.wire != "ollama" and known.address is None


def takes_a_key(name: str) -> bool:
    known = _PROVIDERS.get(name)
    return known is not None and known.wire != "ollama"


def on_own_network(url: str | None) -> bool:
    """Whether an address is on this machine or a private network: localhost, a
    `.localhost` name, or a loopback, private or link-local IP. A name that needs DNS to
    place is not."""
    host = _host(url)
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def has_no_api_fees(provider: Provider) -> bool:
    """Ollama, or a server you run at an address on this machine or a private network,
    key or no key. A server named as one you run at any other address may be a gateway
    that bills, and is a paid provider with no price row."""
    if wire_of(provider.name) == "ollama":
        return True
    return is_self_hosted(provider.name) and on_own_network(provider.base_url)


def provider_name(backend: str, base_url: str | None) -> str:
    """The provider a backend and a base URL add up to: `openai-compatible` aimed at
    api.openai.com is openai, with openai's key and openai's prices."""
    return alias_for_base_url(base_url) or backend


def own_key_env(name: str) -> str | None:
    """The environment variable that holds this provider's own key, or None."""
    known = _PROVIDERS.get(name)
    return known.key_field.upper() if known is not None and known.key_field else None


def own_key_for(name: str, settings: object | None = None) -> str | None:
    """This provider's own key from the environment or the project's .env, or None.
    Never the generic slot and never another provider's."""
    variable = own_key_env(name)
    if variable is None:
        return None
    if settings is None:
        from iterate.config import get_settings

        settings = get_settings()
    value = getattr(settings, variable.lower(), None)
    return str(value) if value else None


_DEFAULT_PORTS = {"http": 80, "https": 443}


def same_place(one: str | None, other: str | None) -> bool:
    """Whether two addresses name one server: the same host and the same port, where a
    port left out is the scheme's own, so https and http to one host are two places."""

    def place(url: str | None) -> tuple[str, int | None]:
        parsed = urlparse(url or "")
        return _host(url), parsed.port or _DEFAULT_PORTS.get(parsed.scheme)

    try:
        return bool(_host(one)) and place(one) == place(other)
    except ValueError:
        return False


def shown(url: str | None) -> str:
    """An address as it may be printed or delivered: no user name, no password, and
    nothing after a `?` or a `#`, where a token can ride."""
    try:
        parsed = urlparse(url or "")
        port = f":{parsed.port}" if parsed.port else ""
    except ValueError:
        return "an address that cannot be read"
    if not parsed.hostname:
        return url or ""
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"{parsed.scheme}://{host}{port}{parsed.path.rstrip('/')}"


def prompt_provider(
    backend: str,
    *,
    base_url: str | None = None,
    saved: Mapping[str, SavedProvider] | None = None,
    settings: object | None = None,
    environ: Mapping[str, str] | None = None,
) -> Provider:
    """The provider a prompt run calls, with its endpoint and its key.

    The endpoint is the one given, else the one saved for this provider, else the
    provider's own public address: never the harness's. Ollama alone has no public
    address and is found at `OLLAMA_HOST`. The key is the exported target key, else the
    one saved for this provider, else the provider's own variable, and never the
    harness's. A key saved for a server the user runs goes only to the address saved
    beside it.
    """
    if backend not in _PROVIDERS:
        raise ProviderError(unknown(backend))
    env = os.environ if environ is None else environ
    entries = saved or {}
    named = entries.get(backend)
    url = base_url or (named.base_url if named is not None else None)
    name = provider_name(backend, url)
    # An Ollama host is settled here, so the cell calls the host the baseline called.
    url = (url or _ollama_host(settings)) if backend == "ollama" else resolve_base_url(name, url)
    entry = entries.get(name) or named
    saved_key = entry.api_key if entry is not None else None
    # By the name it was saved under: aimed at a company, the key of a server the user
    # runs is still that server's.
    if entry is not None and is_self_hosted(entry.name) and not same_place(url, entry.base_url):
        saved_key = None
    for key, source in (
        ((env.get(TARGET_KEY_ENV) or "").strip(), TARGET_KEY_ENV),
        (saved_key, "the saved config"),
        (own_key_for(name, settings), own_key_env(name) or ""),
    ):
        if key and takes_a_key(name):
            return Provider(name=name, base_url=url, api_key=key, key_from=source)
    return Provider(name=name, base_url=url)


def unknown(*names: str, flag: str = "") -> str:
    """The one wording for a name that is no provider's, led by the flag it came from."""
    return (
        f"{flag + ' ' if flag else ''}{', '.join(names)}: not a provider iterate knows. "
        f"Choose from {', '.join(known_providers())}"
    )


def _ollama_host(settings: object | None) -> str | None:
    if settings is None:
        from iterate.config import get_settings

        settings = get_settings()
    host = getattr(settings, "ollama_host", None)
    return str(host) if host else None


def _bad_address(provider: Provider, given_as: str, wire: str | None = None) -> str | None:
    """Why an address cannot be used, or None. It is written into meta.json, which is
    delivered with the run, and a key is sent to it. ``given_as`` names where it came
    from, the flag or the saved file, so the refusal says what to change."""
    url = provider.base_url or ""
    what = given_as or f"the base URL saved for {provider.name}"
    try:
        parsed = urlparse(url)
        parsed.port  # noqa: B018  a port that is not a number raises here
    except ValueError:
        return f"{what} cannot be read: check its port"
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return f"{what} has to start with http:// or https:// and name a host"
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        return f"{what} holds a space or a character that cannot be sent"
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return (
            f"{what} carries a user name, a password or a token. Give the address "
            f"without it, and the key in {TARGET_KEY_ENV} or `iterate setup`"
        )
    if (wire or wire_of(provider.name)) == "anthropic" and parsed.path.rstrip("/").endswith("/v1"):
        return f"{what} ends in /v1, which Anthropic's library adds itself. Drop the /v1"
    if (wire or wire_of(provider.name)) == "ollama" and parsed.path.rstrip("/").endswith("/v1"):
        return (
            f"{what} ends in /v1, the OpenAI-compatible door of a server, and Ollama is "
            "called at its own address. Drop the /v1, or pass --target-backend "
            "openai-compatible for a server that speaks OpenAI's API"
        )
    if provider.api_key and parsed.scheme == "http" and alias_for_base_url(url) is not None:
        return (
            f"{provider.name} takes its key over https only: {shown(url)} would send it "
            f"in the clear. Pass the https:// address"
        )
    return None


def not_callable(
    provider: Provider,
    *,
    in_a_cell: bool = False,
    given_as: str = "",
    wire: str | None = None,
    library: bool = True,
) -> str | None:
    """Why the model under test cannot be called, or None when it can. ``in_a_cell``
    words the remedy for a kernel or a notebook run by hand, which reads the
    environment alone. ``given_as`` is the flag its address came from, if one did.
    ``wire`` is the client it is called with, when that is not its provider's own.
    ``library`` False leaves out whether the client's library is installed, so every
    other reason is known before one is installed."""
    if library and (missing := _sdk_missing(wire or wire_of(provider.name))) is not None:
        return missing
    if is_self_hosted(provider.name) and not provider.base_url:
        return (
            f"{provider.name} is a server you run, so it has no address of its own: "
            f"save its base URL with `iterate setup` or pass --target-base-url"
        )
    if provider.base_url and (why := _bad_address(provider, given_as, wire)) is not None:
        return why
    if provider.needs_key and not provider.api_key:
        variable = own_key_env(provider.name)
        if in_a_cell:
            return f"{provider.name} has no key here: set {variable} or {TARGET_KEY_ENV}"
        return f"{provider.name} has no key: save one with `iterate setup` or set {variable}"
    return None


def not_ready(provider: Provider, *, wire: str | None = None, library: bool = True) -> str | None:
    """Why a provider the list allows could not be called, in a few words, or None. No
    flag of a run mends it: the run calls another provider. ``wire`` is the client it
    is saved to be called with, when that is not its provider's own. ``library`` as in
    `not_callable`."""
    if library and (missing := _sdk_missing(wire or wire_of(provider.name))) is not None:
        return missing
    if is_self_hosted(provider.name) and not provider.base_url:
        return "no base URL saved"
    if provider.base_url and _bad_address(provider, "", wire) is not None:
        return "its saved address cannot be used"
    if provider.needs_key and not provider.api_key:
        return f"no key, set {own_key_env(provider.name)}"
    return None


@dataclass(frozen=True)
class KeyCheck:
    """What the free key check found: why the run cannot go on, or None; the provider's
    record of the model, where it keeps one and it was read; and why no list could be
    read, where none was."""

    refused: str | None = None
    card: Mapping[str, Any] | None = dataclass_field(default=None, repr=False)
    unread: str | None = None
    # How the model thinks, where the list says (DeepSeek's).
    thinks: Thinks | None = dataclass_field(default=None, repr=False)


@dataclass(frozen=True)
class Listed:
    """One model a provider's free list serves this key, with what the list says of it:
    when it was made, when it shuts down, what it can do (Ollama), and its full record
    (Anthropic's Models API)."""

    id: str
    created: datetime | None = None
    shutdown: date | None = None
    capabilities: tuple[str, ...] | None = None
    card: Mapping[str, Any] | None = dataclass_field(default=None, compare=False, repr=False)
    # How the model thinks, where the list says: DeepSeek's levels, Ollama's /api/show.
    thinks: Thinks | None = dataclass_field(default=None, compare=False, repr=False)


# What a lister hands back: the names a model is served under, with the provider's record
# of it where one was read, or None when no model was asked for.
Listing = list[str] | list[Listed] | Served | None


# Names a company answers to and leaves off its model list, with the listed model each is.
# An alias OpenAI keeps: developers.openai.com/api/docs/models/gpt-5.6-sol.
_UNLISTED = {("openai", "gpt-5.6"): "gpt-5.6-sol"}


def listed_as(provider: str, model: str) -> str:
    """The name a provider's list and docs have for a model: the one given, unless that is
    a name the provider answers to and does not list."""
    return _UNLISTED.get((provider, model), model)


def check_key(
    provider: Provider,
    *,
    model: str | None = None,
    timeout: float = 5.0,
    lister: Callable[[Provider, float, str | None], Listing] | None = None,
    harness: bool = False,
) -> KeyCheck:
    """Ask the provider which models it serves this key, which costs nothing. Three
    answers refuse the run: a plain no to the key, or to a key of another region at this
    address; a company's list with no such model; and one that says the model is already
    shut down. A name the company answers to and does not list goes by the model it stands
    for. A provider that cannot be reached, a key that may chat and may not list models, an
    answer with no list in it: the run goes on, and the first real call says so; ``unread``
    says why. Anthropic's answer carries the model's record, which a Claude run cannot go
    on without. ``harness`` is for the model that runs the loop, whose key and address have
    flags of their own."""
    if not provider.api_key or provider.name not in _PROVIDERS:
        return KeyCheck()
    ask = lister or _LISTERS.get(_PROVIDERS[provider.name].wire)
    if ask is None:
        return KeyCheck()
    try:
        listing = ask(provider, timeout, model)
    except Exception as exc:
        # Read off the status, not the class: each wire's library has its own classes.
        if getattr(exc, "status_code", None) == 401 and not _may_not_list(exc):
            return KeyCheck(_refusal_text(provider, exc, harness=harness))
        logger.info("could not check the %s key (%s)", provider.name, type(exc).__name__)
        return KeyCheck(unread=type(exc).__name__)
    card: Mapping[str, Any] | None = None
    if isinstance(listing, Served):
        card = listing.card
        rows = [Listed(name) for name in listing.names]
    elif listing is None:
        return KeyCheck(unread="no list came back")
    else:
        rows = [row if isinstance(row, Listed) else Listed(row) for row in listing]
    if model is None:
        return KeyCheck(card=card)
    by_name = {row.id: row for row in rows}
    listed = model if model in by_name else listed_as(provider.name, model)
    found = by_name.get(listed)
    # A server the user runs, or a gateway, may list its models by other names.
    if alias_for_base_url(provider.base_url) == provider.name:
        alias = "" if listed == model else f"{model} stands for {listed}, and "
        if found is None:
            return KeyCheck(
                f"{alias}{provider.name}'s model list has no {listed} for this key. "
                + (_names_instead(model, rows) or "Check the name there")
            )
        if _shut_down(found):
            return KeyCheck(
                f"{alias}{provider.name} shut {listed} down on {found.shutdown}, as its model "
                f"list says. {_names_instead(model, rows) or 'Name another model'}"
            )
    return KeyCheck(card=card, thinks=found.thinks if found is not None else None)


def _may_not_list(exc: Exception) -> bool:
    """OpenAI's 401 for a key without the scope its model list needs, which is a good key
    and may still chat."""
    # The body too: from an error sent as plain text, the newer library's message has none.
    words = f"{exc} {getattr(exc, 'body', None)}".lower()
    return getattr(exc, "code", None) == "missing_scope" or "insufficient permissions" in words


def _refusal_text(provider: Provider, exc: Exception, *, harness: bool) -> str:
    """Why a 401 ends the run, and what to pass. The provider's own sentence is shown for a
    key of another region alone, where it names the right address: OpenAI's others repeat
    part of the key."""
    asked = _host(provider.base_url) or provider.name
    key = f"the {provider.name} key" + (f" from {provider.key_from}" if provider.key_from else "")
    said = str(field(getattr(exc, "body", None), "message") or "").rstrip(". ")
    if getattr(exc, "code", None) == "incorrect_hostname" and said:
        flag = "--base-url" if harness else "--target-base-url"
        return (
            f"{asked} is not the address for {key}. It says: {said}. Pass that address with "
            f"{flag}, https:// before it and /v1 after it"
        )
    another = "pass another with --api-key" if harness else other_key(provider)
    return f"{asked} refused {key}. Check the key, or {another}"


def _shut_down(row: Listed) -> bool:
    """Whether the day a model shuts down on is past: on the day itself it may still answer."""
    return row.shutdown is not None and row.shutdown < datetime.now(UTC).date()


def _names_instead(model: str, rows: list[Listed]) -> str:
    """The names to put in the place of one that cannot be called, each with the day it shuts
    down where the list gives one: a short list whole, of a long one the three closest, and
    nothing where none is close."""
    names = {
        row.id.lower(): f"{row.id} (shuts down {row.shutdown})" if row.shutdown else row.id
        for row in rows
        if not _shut_down(row)
    }
    if 0 < len(names) <= 12:
        return f"It has: {', '.join(sorted(names.values()))}"
    typed = model.lower()
    # First a name that holds the one typed, or is held by it: letter by letter, gpt-6.3 is
    # closer to gpt-5.5 than to gpt-6.3-astra.
    held = [name for name in sorted(names) if typed in name or name in typed]
    held.sort(key=lambda name: abs(len(name) - len(typed)))
    alike = difflib.get_close_matches(typed, names)
    closest = [names[name] for name in dict.fromkeys([*held, *alike])][:3]
    return f"The closest it has: {', '.join(closest)}" if closest else ""


def other_key(provider: Provider) -> str:
    """How to give the one provider a run's flags name another key for one run."""
    if provider.key_from == TARGET_KEY_ENV:
        return f"unset {TARGET_KEY_ENV} to use the key saved for {provider.name}"
    return f"export {TARGET_KEY_ENV} for this run"


def refused_key(
    provider: Provider,
    *,
    model: str | None = None,
    timeout: float = 5.0,
    lister: Callable[[Provider, float, str | None], Listing] | None = None,
) -> str | None:
    """Why the run cannot go on, by `check_key`, or None."""
    return check_key(provider, model=model, timeout=timeout, lister=lister).refused


def harness_refusal(
    backend: str,
    *,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    key_from: str = "",
    named_by: str = "",
    timeout: float = 5.0,
    lister: Callable[[Provider, float, str | None], Listing] | None = None,
) -> str | None:
    """Why the harness cannot run the loop with this key and this model, by `check_key`,
    or None. A company is asked at its own address and Ollama at the user's. Nobody else is:
    a server the user runs or a gateway may list its models by other names, and Claude's list
    needs the Anthropic library, which its OpenAI-compatible address does not. ``named_by``
    says where the model's name came from."""
    if wire_of(backend) == "ollama":
        url = base_url or _ollama_host(None) or ""
        if (company := alias_for_base_url(url)) is not None:
            return (
                f"{shown(url)} is {company}'s address, not an Ollama server. Pass --backend "
                f"{company} to run the loop there, and to tune a prompt for it --target-backend "
                f"{company} --target-model {model}"
            )
        if url.rstrip("/").endswith("/v1"):
            return (
                f"{shown(url)} is the OpenAI-compatible door of a server, and Ollama is called at "
                "its own address. Drop the /v1, or pass --backend openai-compatible for a server "
                "that speaks OpenAI's API"
            )
        return ollama_refusal(
            Provider(name="ollama", base_url=url),
            str(model),
            timeout=timeout,
            harness=named_by or "--model",
        )
    address = _harness_url(backend, base_url)
    company = alias_for_base_url(address)
    if wire_of(backend) != "openai" or company is None or wire_of(company) != "openai":
        return None
    return check_key(
        Provider(name=company, base_url=address, api_key=api_key, key_from=key_from),
        model=model,
        timeout=timeout,
        lister=lister,
        harness=True,
    ).refused


class NoSuchModel(str):
    """A refusal because the server lacks the model: another one there may do."""

    __slots__ = ()


def ollama_refusal(
    provider: Provider,
    model: str,
    *,
    timeout: float = 5.0,
    lister: Callable[[str, float], list[str]] | None = None,
    harness: str = "",
) -> str | None:
    """Why Ollama at this address cannot answer for ``model``, or None. Both questions are
    free and local: a server that does not answer, one that is not Ollama, or a model it does
    not have is found before anything is written. The name is asked about first, for a cloud
    model needs no pull and is on no list, and Ollama reads upper and lower case as one.
    ``harness``: the model runs the loop, so it has to call tools, and this is where its
    name came from."""
    host = provider.base_url or ""
    at = shown(host)
    can: Any = None
    status, said = None, ""
    try:
        can = _ollama_show(host, model, timeout).get("capabilities") or ()
    except Exception as exc:
        logger.info("Ollama's /api/show did not answer for %s (%s)", model, type(exc).__name__)
        if _busy(exc):
            return None
        if _unreachable(exc):
            return _no_ollama(at, exc, harness)
        status, said = _http_error(exc)
    if can is not None and not (harness and can and "tools" not in can):
        return None
    try:
        names = (lister or _ollama_models)(host, timeout)
    except Exception as exc:
        return None if _busy(exc) else _no_ollama(at, exc, harness)
    if can is None and (model in names or f"{model}:latest" in names):
        return None
    if status in (401, 403):
        return (
            f"Ollama at {at} does not let you use {model}. Sign in with `ollama signin`, or "
            "name a model you have pulled"
        )
    if said and status not in (400, 404):
        return f"Ollama at {at} cannot answer for {model}: {said}"
    pull = f"`ollama pull {model}`"
    by_name = {name.lower(): name for name in names}
    close = [by_name[n] for n in difflib.get_close_matches(model.lower(), by_name, n=1)]
    if not harness:
        meant = f"did you mean {close[0]}? Pass --target-model {close[0]}, or " if close else ""
        return NoSuchModel(
            f"Ollama at {at} has no model {model}: {meant}{pull}, or pass "
            "--target-backend and --target-model for the provider your prompt is for"
        )
    able = _that_call_tools(host, names, timeout)
    one = f"--model {TESTED_ON}" if TESTED_ON in able else "one with --model"
    has = f"It has {', '.join(able[:12])}: pass {one}" if able else ""
    tested = f"Run `ollama pull {TESTED_ON}` and pass --model {TESTED_ON}"
    if can is not None:
        return (
            f"{model} ({harness}) cannot call tools, as Ollama says, and the model that runs the "
            f"loop has to. {has or tested}"
        )
    ends = "" if harness == NOBODY_NAMED else ". A company's model needs --backend as well"
    if close and close[0] in able:
        has, ends = f"Did you mean {close[0]}? Pass --model {close[0]}", ""
    next_step = f"{has}, or run {pull}" if has else f"Run {pull}, then start again"
    return NoSuchModel(f"Ollama at {at} has no model {model} ({harness}). {next_step}{ends}")


# The local model every release is tested on.
TESTED_ON = "gemma4:12b"
# Where the name of the harness's model came from when it is iterate's own default.
NOBODY_NAMED = "the default, as no model was named"


def _busy(exc: Exception) -> bool:
    """Whether a server is there and slow: the first real call waits longer."""
    return type(exc).__name__ == "ReadTimeout"


def _unreachable(exc: Exception) -> bool:
    return type(exc).__name__ in ("ConnectError", "ConnectTimeout")


def _http_error(exc: Exception) -> tuple[int | None, str]:
    """The status a server refused with and its own words, None and "" where there are none."""
    response: Any = getattr(exc, "response", None)
    try:
        error = response.json().get("error")
    except Exception:
        error = None
    return getattr(response, "status_code", None), error if isinstance(error, str) else ""


def _no_ollama(at: str, exc: Exception, harness: str) -> str:
    """The refusal where the address does not answer as Ollama does."""
    status, _ = _http_error(exc)
    if harness and status in (401, 403):
        return (
            f"{at} turned iterate away (HTTP {status}). A proxy in front of Ollama has to let "
            "this machine in and send Ollama the host name localhost"
        )
    if harness and status is not None:
        return (
            f"{at} answers, but not as Ollama does (HTTP {status}). Set OLLAMA_HOST or "
            "--base-url to where Ollama is, or pass --backend openai-compatible for a server "
            "that speaks OpenAI's API"
        )
    down = f"no Ollama server answers at {at} ({type(exc).__name__})"
    if harness:
        return (
            f"{down}, and it runs the loop. Open the Ollama app (https://ollama.com/download) "
            "or run `ollama serve`, then start again. For a company's model: `iterate setup`"
        )
    return (
        f"{down}: start it with `ollama serve`, or pass --target-backend and "
        "--target-model for the provider your prompt is for"
    )


def _that_call_tools(host: str, names: Iterable[str], timeout: float) -> list[str]:
    """The names pulled but those Ollama says cannot call a tool, the tested one first. A list
    that does not say is asked about name by name."""
    can: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        for one in _ollama_tags(host, timeout):
            for name in (one.get("name"), one.get("model")):
                if isinstance(name, str):
                    can[name] = one.get("capabilities")
    able = []
    for name in dict.fromkeys(names):
        capabilities = can.get(name)
        if capabilities is None:
            with contextlib.suppress(Exception):
                capabilities = _ollama_show(host, name, timeout).get("capabilities")
        if not capabilities or "tools" in capabilities:
            able.append(name)
    return sorted(able, key=lambda name: (name != TESTED_ON, name))


def _ollama_models(host: str, timeout: float) -> list[str]:
    return [
        name
        for entry in _ollama_tags(host, timeout)
        for name in (entry.get("name"), entry.get("model"))
        if isinstance(name, str) and name
    ]


# Seconds for a server to take the call: longer than one lost packet costs.
_CONNECT = 3.0


def _ollama_tags(host: str, timeout: float) -> list[dict[str, Any]]:
    import httpx

    waits = httpx.Timeout(timeout, connect=min(timeout, _CONNECT))
    response = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=waits)
    response.raise_for_status()
    models = response.json().get("models", [])
    return [entry for entry in models if isinstance(entry, dict)]


def _ollama_listed(host: str, timeout: float) -> list[Listed]:
    """Every model pulled, once each, with what it can do where the server says: an
    older server sends no capabilities."""
    found: dict[str, Listed] = {}
    for entry in _ollama_tags(host, timeout):
        name = entry.get("name") or entry.get("model")
        if not isinstance(name, str) or not name:
            continue
        said = entry.get("capabilities")
        capabilities = tuple(str(c) for c in said) if isinstance(said, list) else None
        named = name if ":" in name else f"{name}:latest"
        if named in found:
            continue
        found[named] = Listed(
            named,
            created=_when(entry.get("modified_at")),
            capabilities=capabilities,
            thinks=ollama_thinks(host, named, timeout),
        )
    return list(found.values())


def _ollama_show(host: str, model: str, timeout: float) -> dict[str, Any]:
    import httpx

    waits = httpx.Timeout(timeout, connect=min(timeout, _CONNECT))
    response = httpx.post(f"{host.rstrip('/')}/api/show", json={"model": model}, timeout=waits)
    response.raise_for_status()
    shown = response.json()
    return shown if isinstance(shown, dict) else {}


OLLAMA_SHOW = "Ollama's /api/show"


def ollama_thinks(host: str, model: str, timeout: float = 5.0) -> Thinks | None:
    """How a pulled model thinks, as Ollama's free, local /api/show says: on or off, at
    named levels, or not at all, and the temperature it is served at when none is sent.
    None where the server does not answer or says nothing of either."""
    try:
        shown = _ollama_show(host, model, timeout)
    except Exception as exc:
        logger.info("Ollama's /api/show did not answer for %s (%s)", model, type(exc).__name__)
        return None
    return thinks_of_show(shown)


def thinks_of_show(shown: Mapping[str, Any]) -> Thinks | None:
    """/api/show's reply read as how the model thinks."""
    temperature: float | None = None
    for line in str(shown.get("parameters") or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "temperature":
            try:
                temperature = float(parts[1])
            except ValueError:
                temperature = None
    thinking = shown.get("thinking")
    if not isinstance(thinking, dict):
        if temperature is None:
            return None
        return Thinks(own_temperature=temperature, source=OLLAMA_SHOW)
    values = thinking.get("values")
    said = list(values) if isinstance(values, list) else []
    levels = [str(v).lower() for v in said if isinstance(v, str)]
    default = thinking.get("default")
    return Thinks(
        reasons=True in said or bool(levels),
        efforts=tuple(level for level in EFFORTS if level != "none" and level in levels),
        takes_none=False in said and not levels,
        default=str(default).lower() if isinstance(default, str) else None,
        listed=True,
        source=OLLAMA_SHOW,
        own_temperature=temperature,
    )


def _list_models(provider: Provider, timeout: float, model: str | None) -> list[Listed] | None:
    from openai import OpenAI

    client = OpenAI(
        base_url=provider.base_url,
        api_key=provider.api_key or NO_KEY,
        timeout=timeout,
        max_retries=0,
    )
    listing = keep_openais_own_at_home(client, provider.base_url or "").models.list()
    # A gateway can answer 200 with no list in it. An empty list is one, of no models.
    if getattr(listing, "data", None) is None:
        return None
    return [_openai_listed(entry) for entry in listing]


def _openai_listed(entry: Any) -> Listed:
    """An OpenAI-wire list row: the shutdown date a newer library types and an older one
    keeps as an extra field, and the effort levels a list that names them gives
    (DeepSeek's)."""
    extra = getattr(entry, "model_extra", None) or {}
    shutdown = getattr(entry, "shutdown_date", None) or extra.get("shutdown_date")
    created = getattr(entry, "created", None)
    return Listed(
        str(entry.id),
        created=_when(created),
        shutdown=_day(shutdown),
        thinks=_listed_thinks(entry),
    )


def _listed_thinks(entry: Any) -> Thinks | None:
    """How a listed model thinks, where its list row names its effort levels."""
    effort = field(entry, "effort")
    levels = field(effort, "supported_levels")
    if not isinstance(levels, list):
        return None
    named = [str(level).lower() for level in levels]
    default = field(effort, "default_level")
    most = field(entry, "max_output_tokens")
    return Thinks(
        reasons=True,
        efforts=tuple(level for level in EFFORTS if level != "none" and level in named),
        takes_none=True if "none" in named else None,
        default=str(default).lower() if isinstance(default, str) else None,
        max_output=most if isinstance(most, int) and not isinstance(most, bool) else None,
        listed=True,
        source="the provider's model list",
    )


def _when(value: object) -> datetime | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        try:
            return datetime.fromtimestamp(float(value), UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value.strip():
        try:
            read = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return read if read.tzinfo else read.replace(tzinfo=UTC)
    return None


def _day(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.astimezone(UTC).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    when = _when(value) if isinstance(value, str) else None
    return when.astimezone(UTC).date() if when is not None else None


def _claude_serves(provider: Provider, timeout: float, model: str | None) -> Served | None:
    from iterate.llm import anthropic_client

    return anthropic_client.served(
        model, base_url=provider.base_url or "", api_key=provider.api_key or "", timeout=timeout
    )


def _claude_listed(provider: Provider, timeout: float) -> list[Listed]:
    from iterate.llm import anthropic_client

    cards = anthropic_client.listed(
        base_url=provider.base_url or "", api_key=provider.api_key or "", timeout=timeout
    )
    return [
        Listed(str(card["id"]), created=_released(card.get("created_at")), card=card)
        for card in cards
        if isinstance(card.get("id"), str)
    ]


# The Models API may set an epoch value when a release date is unknown.
_FIRST_RELEASE_YEAR = 2000


def _released(value: object) -> datetime | None:
    """A Claude card's release date, None where the card gives none it knows."""
    when = _when(value)
    return when if when is not None and when.year >= _FIRST_RELEASE_YEAR else None


# How each wire says which models it serves. The call is looked up when it is made.
_LISTERS: dict[str, Callable[[Provider, float, str | None], Listing]] = {
    "openai": lambda provider, timeout, model: _list_models(provider, timeout, model),
    "anthropic": lambda provider, timeout, model: _claude_serves(provider, timeout, model),
}
# Every model a wire serves a key, with what its list says of each.
_SERVED: dict[str, Callable[[Provider, float], list[Listed] | None]] = {
    "openai": lambda provider, timeout: _list_models(provider, timeout, None),
    "anthropic": lambda provider, timeout: _claude_listed(provider, timeout),
    "ollama": lambda provider, timeout: _ollama_listed(provider.base_url or "", timeout),
}


def list_served(provider: Provider, *, timeout: float = 10.0) -> list[Listed]:
    """Every model the provider serves this key, read free from its own list. A key the
    provider refuses raises with status 401, as `check_key` reads it."""
    wire = wire_of(provider.name)
    lister = _SERVED.get(wire or "")
    if lister is None:
        return []
    return list(lister(provider, timeout) or [])


def count_tokens(
    provider: Provider,
    model: str,
    messages: list[Any],
    *,
    tools: list[Any],
    settings: CallSettings,
    timeout: float = 10.0,
) -> int:
    """The input tokens Anthropic would bill one call at ``settings``, counted free."""
    from iterate.llm import anthropic_client

    return anthropic_client.count_tokens(
        model,
        messages,
        tools=tools,
        settings=settings,
        base_url=provider.base_url or "",
        api_key=provider.api_key or "",
        timeout=timeout,
    )


def build_target_client(
    backend: str,
    *,
    model: str,
    base_url: str | None,
    api_key: str | None,
    settings: CallSettings | None = None,
    cache_writes: bool | None = None,
) -> LLMClient:
    """The client for the model under test. Its endpoint and its key are always given
    to it, so it never falls through to the harness's settings. Every client builds its
    request from ``settings``: the thinking in its provider's words, the cap, the
    temperature. An OpenAI model that thinks is called through the Responses API, one
    that does not through Chat Completions; ``cache_writes`` names a model whose
    prompt-cache writes are billed, read off its price row, and with no row known, off
    its name (GPT-5.6 and later)."""
    if backend == "ollama":
        return build_client(
            backend,
            model=model,
            base_url=base_url,
            api_key=None,
            settings=settings,
            provider=backend,
        )
    if _PROVIDERS.get(backend, _Known("")).wire == "anthropic":
        found = Provider(
            name=backend,
            base_url=resolve_base_url(backend, base_url),
            api_key=None if api_key == NO_KEY else api_key,
        )
        if (why := not_callable(found, in_a_cell=True)) is not None:
            raise ProviderError(why)
        from iterate.llm.anthropic_client import AnthropicClient

        return AnthropicClient(
            model=model,
            api_key=found.api_key or "",
            base_url=found.base_url or "",
            settings=settings,
        )
    if base_url is None and is_self_hosted(backend):
        # A run folder from before v0.7 wrote no address for a server the user runs:
        # its notebook finds the server where that run did, in the environment.
        from iterate.config import get_settings

        base_url = get_settings().iterate_backend_url
    provider = Provider(
        name=provider_name(backend, base_url),
        base_url=resolve_base_url(backend, base_url),
        api_key=None if api_key == NO_KEY else api_key,
    )
    if (why := not_callable(provider, in_a_cell=True, wire=wire_of(backend))) is not None:
        raise ProviderError(why)
    if settings is not None and responses_wire(provider.name, settings):
        from iterate.llm.openai_responses import OpenAIResponsesClient

        return OpenAIResponsesClient(
            model=model,
            api_key=provider.api_key or NO_KEY,
            base_url=provider.base_url or "",
            settings=settings,
            cache_writes=writes_cache(model) if cache_writes is None else cache_writes,
        )
    return build_client(
        backend,
        model=model,
        base_url=provider.base_url,
        api_key=provider.api_key or NO_KEY,
        settings=settings,
        provider=provider.name,
    )


def responses_wire(provider: str, settings: CallSettings | None) -> bool:
    """Whether a model is called through OpenAI's Responses API: an OpenAI model whose
    settings switch its thinking, which every model that reasons has. gpt-4.x, whose
    settings say nothing of thinking, stays on Chat Completions."""
    return provider == "openai" and settings is not None and settings.thinking is not None


_GPT_VERSION = re.compile(r"^gpt-(\d+)(?:\.(\d+))?(?=-|$)")
# The first OpenAI models whose prompt-cache writes are billed.
_FIRST_BILLED_WRITES = (5, 6)


def writes_cache(model: str) -> bool:
    """Whether OpenAI bills this model's prompt-cache writes, read off its name where no
    price row says: GPT-5.6 and later, as OpenAI's caching guide says."""
    found = _GPT_VERSION.match(model)
    return found is not None and (int(found[1]), int(found[2] or 0)) >= _FIRST_BILLED_WRITES


def cache_scope(backend: str, base_url: str | None) -> str:
    """Who answered: the provider and the host it was called at. Two providers that
    serve a model under one name give different answers."""
    url = base_url if backend == "ollama" else resolve_base_url(backend, base_url)
    try:
        parsed = urlparse(url or "")
        port = f":{parsed.port}" if parsed.port else ""
    except ValueError:
        return f"{backend}|"
    where = f"{_host(url)}{port}{parsed.path.rstrip('/')}" if parsed.hostname else ""
    return f"{provider_name(backend, base_url)}|{where}"


def model_id(provider: str, model: str, card: Mapping[str, Any] | None = None) -> str:
    """One spelling per model, so an alias and the ID it stands for share one history:
    Claude's full ID from its Models API record, an Ollama name with its tag, and any
    other provider's name as its list gives it. The same for a name already spelled so."""
    found = card.get("id") if card is not None else None
    if isinstance(found, str) and found:
        return found
    if wire_of(provider) == "ollama" and ":" not in model:
        return f"{model}:latest"
    return listed_as(provider, model)


def allowed_names(names: Iterable[str]) -> tuple[str, ...]:
    """A list of provider names checked against the ones iterate knows."""
    cleaned = tuple(dict.fromkeys(n.strip().lower() for n in names if n and n.strip()))
    if strangers := [n for n in cleaned if n not in _PROVIDERS]:
        raise ProviderError(unknown(*strangers))
    return cleaned


__all__ = [
    "NOBODY_NAMED",
    "NO_KEY",
    "TARGET_KEY_ENV",
    "TESTED_ON",
    "KeyCheck",
    "Listed",
    "Listing",
    "NoSuchModel",
    "Provider",
    "ProviderError",
    "UnderTest",
    "UnknownBackendError",
    "alias_for_base_url",
    "allowed_names",
    "api_key_for",
    "build_client",
    "build_target_client",
    "cache_scope",
    "check_key",
    "count_tokens",
    "harness_backends",
    "harness_refusal",
    "has_no_api_fees",
    "is_self_hosted",
    "known_providers",
    "list_served",
    "listed_as",
    "model_id",
    "not_a_harness",
    "not_callable",
    "not_ready",
    "ollama_refusal",
    "ollama_thinks",
    "on_own_network",
    "own_key_env",
    "own_key_for",
    "prompt_provider",
    "provider_name",
    "refused_key",
    "resolve_base_url",
    "responses_wire",
    "same_place",
    "shown",
    "takes_a_key",
    "thinks_of_show",
    "unknown",
    "wire_of",
    "writes_cache",
]
