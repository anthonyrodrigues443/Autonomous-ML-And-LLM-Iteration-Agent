"""CLI entry point.

`iterate version` / `iterate config` / `iterate setup` / `iterate run`. The `run`
command wires the agent end-to-end: load data → build target → build LLM client →
reconstruct baseline from `--source` if given (`--spec` only) → loop via the
Orchestrator → render a summary. By default the agent WRITES model code (`--code`)
and runs it locally (`--compute local`); `iterate setup` saves a user's preferred
defaults so they don't repeat flags.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import difflib
import functools
import glob
import importlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, cast

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.text import Text

from iterate import __version__, userconfig
from iterate.config import as_ollama_reads_it, get_settings
from iterate.deliver import saved_model
from iterate.utils.shell import for_a_shell, harmless

# NOTE: the heavy stack (pandas, scikit-learn, joblib, the orchestrator/model
# chain) is imported lazily inside `run()` — not at module load — so `iterate
# version` / `config` / `--help` stay instant instead of paying the ~2-3s
# sklearn+pandas import cost on every invocation.

if TYPE_CHECKING:
    import io
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from rich.console import ConsoleOptions, RenderableType
    from rich.segment import Segment
    from rich.table import Table

    from iterate.adapters.compute.kernel import StatefulKernel
    from iterate.adapters.data.images import OutsideDataError
    from iterate.adapters.data.kaggle import Link
    from iterate.adapters.data.linking import Inventory, LinkedFrames, LinkError
    from iterate.adapters.data.unpacked import Picked, Several
    from iterate.adapters.data.unpacked import Table as DataTable
    from iterate.adapters.data.workspace import Sides
    from iterate.core.agent_loop import TuningTopUp
    from iterate.core.api_prices import NoLivePrice, Tiers
    from iterate.core.call_settings import AskedSettings, CallSettings, ModelRules, Thinks
    from iterate.core.candidates import Candidate as ModelCandidate
    from iterate.core.candidates import Found
    from iterate.core.columns import Choice, Column, Correction
    from iterate.core.eval_builder import EvalBuilder
    from iterate.core.eval_cells import Cells
    from iterate.core.eval_words import Reading
    from iterate.core.evals import Evals, Judge, Look, Notes, Row
    from iterate.core.interactive import RunController
    from iterate.core.linker import Linker
    from iterate.core.memory import LastRun, Memory, RunRecord
    from iterate.core.operating import (
        CallCounts,
        CostError,
        IterationCost,
        OperatingTally,
        RunCost,
        TuningSpendRead,
    )
    from iterate.core.orchestrator import RunResult
    from iterate.core.prices import InUse
    from iterate.core.prompt_runtime import FreeTextCap
    from iterate.core.prompting import Prompt
    from iterate.core.serving import Priced, ProbeTokens, Wall
    from iterate.core.spend import SpendLedger
    from iterate.core.switch import Chunks, Switcher
    from iterate.core.switch import Pair as SwitchPair
    from iterate.core.tuning import AnswerSize, TuningEstimate
    from iterate.deliver.int8 import Outcome as Int8Outcome
    from iterate.deliver.int8 import Step as Int8Step
    from iterate.deliver.leaderboard import Board as Leaderboard
    from iterate.llm.factory import KeyCheck, Provider, UnderTest
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult
    from iterate.schemas.link import LinkPlan
    from iterate.schemas.llm import ToolSpec
    from iterate.schemas.monitor import DataReport
    from iterate.schemas.serving import Host, Prices, ServingFacts, ServingProfile
    from iterate.targets.model import ModelTarget
    from iterate.targets.prompt import PromptTarget

    # The lines of a screen, under the heads they belong to.
    _Rows = Sequence[tuple[str, Sequence[str | Row]]]

app = typer.Typer(
    name="iterate",
    help=(
        "Autonomous research-aware iteration agent for ML models and LLM prompts. "
        "See https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent"
    ),
    no_args_is_help=True,
    # Before 0.23 typer shows them after a crash, and a run holds the saved keys.
    pretty_exceptions_show_locals=False,
)


class _Screen(Console):
    """The terminal. A name or a label in a stranger's file can hold signs that it obeys, and none
    of them gets there. Those of rich itself are added later."""

    def render(
        self, renderable: RenderableType, options: ConsoleOptions | None = None
    ) -> Iterator[Segment]:
        for part in super().render(renderable, options):
            yield part if part.control else part._replace(text=harmless(part.text))


# A label may be ':joy:', and a command the run prints has to work when pasted.
console = _Screen(emoji=False)


@app.callback()
def _root() -> None:
    """Root callback — its presence keeps subcommands as real subcommands."""
    # A model or a table can hold a sign this output has no bytes for.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            cast("io.TextIOWrapper", stream).reconfigure(errors="replace")


@app.command()
def version() -> None:
    """Print the iterate version."""
    typer.echo(f"iterate {__version__}")


@app.command()
def config() -> None:
    """Show what a run will use: the harness, and the providers a prompt run may call.
    Every key is masked."""
    from iterate.llm import factory

    settings = get_settings()
    try:
        cfg = userconfig.load_user_config()
        saved = userconfig.load_prompt_settings()
    except userconfig.ConfigError as exc:
        typer.echo(f"the saved config cannot be read: {exc}")
        raise typer.Exit(1) from exc
    backend = str(cfg.get("backend") or "ollama")
    url = _harness_address(backend, cfg.get("base_url"), settings)
    key, key_from = _harness_key(backend, url, cfg, settings) if backend != "ollama" else (None, "")
    typer.echo("harness (the model that runs the loop)")
    typer.echo(f"  backend:     {backend}")
    model = _harness_model(backend, url, cfg.get("model"), settings)
    if model is None:
        model = f"none ({_no_harness_model(backend, cfg, cfg, settings)})"
    elif backend == "ollama" and _named_by(None, cfg) == factory.NOBODY_NAMED:
        model += f" (the default; {factory.TESTED_ON} where Ollama has that one and not this)"
    typer.echo(f"  model:       {model}")
    if url and backend != "ollama":
        typer.echo(f"  base_url:    {factory.shown(url)}")
    if backend != "ollama":
        typer.echo(f"  api_key:     {_mask(key) + ' from ' + key_from if key else 'none'}")
    typer.echo(f"  timeout:     {settings.iterate_backend_timeout}s")
    typer.echo(f"  ollama_host: {settings.ollama_host}")
    typer.echo(f"  memory_db:   {settings.iterate_memory_db}")
    typer.echo("")
    if saved.allowed is None:
        typer.echo(
            "prompt providers: no list saved, so a prompt run calls Ollama, or the one "
            "provider --target-backend names"
        )
    else:
        typer.echo(f"prompt providers allowed: {', '.join(saved.allowed) or 'none'}")
        for name in saved.allowed:
            typer.echo(f"  {_provider_line(name, saved.providers, settings)}")
        typer.echo(
            "  a prompt run with no --target-model, --target-backend or --target-base-url "
            "picks its model among these, and sends training records to each one with a "
            "model to try; --target-backend alone picks among its one provider's models"
        )
    if saved.held_back and saved.allowed is None:
        typer.echo(f"saved, used when a run names it: {', '.join(saved.held_back)}")
    elif saved.held_back:
        typer.echo(f"saved but not allowed, never called: {', '.join(saved.held_back)}")
    if (exported := (os.environ.get(factory.TARGET_KEY_ENV) or "").strip()) and (
        saved.allowed is None
    ):
        typer.echo(
            f"{factory.TARGET_KEY_ENV} is exported ({_mask(exported)}): the next prompt run "
            "sends it as the key of the model under test, in place of the ones above"
        )
    elif exported:
        typer.echo(
            f"{factory.TARGET_KEY_ENV} is exported ({_mask(exported)}): a prompt run whose "
            "--target-backend names its provider sends it as that provider's key, in place "
            "of the ones above, whether it pins one model or picks among that provider's; a "
            "run that picks among the providers you allow does not read it"
        )
    from iterate.core import prices as prices_mod

    gcp_key, gcp_from = prices_mod.gcp_key()
    gcp_now = prices_mod.gcp_cached() or "the shipped rows"
    typer.echo("")
    typer.echo("machine prices")
    try:
        typer.echo(f"  cloud:       {_cloud_said(prices_mod.saved_cloud(cfg))}")
    except userconfig.ConfigError as exc:
        typer.echo(f"  cloud:       cannot be used: {exc}")
    typer.echo(
        f"  gcp key:     {_mask(gcp_key)} from {gcp_from}; `iterate prices refresh` reads "
        "GCP's catalog with it"
        if gcp_key
        else f"  gcp key:     none, so GCP prices are {gcp_now}; {prices_mod.GCP_LIVE_HOW}"
    )
    from iterate.adapters.data import kaggle

    where = " or ".join(key.where for key in kaggle.keys_here())
    typer.echo("")
    typer.echo(f"kaggle key: {f'from {where}' if where else 'none, a competition asks for one'}")
    path = userconfig.config_path()
    typer.echo(
        f"\nsaved in {path}" if path.exists() else "\nnothing saved yet: run `iterate setup`"
    )


def _provider_line(name: str, saved: Any, settings: Any) -> str:
    from iterate.llm import factory

    try:
        found = factory.prompt_provider(name, saved=saved, settings=settings, environ={})
    except factory.ProviderError as exc:
        return f"{name}: {exc}"
    parts = [f"{name}:"]
    if found.base_url:
        parts.append(factory.shown(found.base_url))
    if found.api_key:
        parts.append(f"key {_mask(found.api_key)} from {found.key_from}")
    if (why := factory.not_ready(found)) is not None:
        parts.append(f"NOT READY, {why}")
    return " ".join(parts)


@app.command()
def setup() -> None:
    """Save your defaults: the harness, the providers a prompt run may call, the
    compute venue, install consent, a key for live GCP machine prices, and the cloud
    and region a model you host is priced on.

    Writes ~/.config/iterate/config.toml, readable by you only. Override any of it per
    run with a flag.
    """
    from iterate.llm import factory

    broken = False
    console.print(
        "[bold]iterate setup[/bold] — your saved defaults "
        "(override any of these per run with a flag).\n"
    )
    try:
        before = userconfig.load_user_config()
        saved_providers = userconfig.load_saved_providers()
        userconfig.load_prompt_settings()
    except userconfig.ConfigError as exc:
        # Setup is how a file that cannot be read is put right. The file stays where it
        # is until the answers are in, and a copy of it stays after.
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        console.print(
            "[yellow]Starting from nothing. What you answer replaces it, and the file as "
            "it is now is kept beside it as config.toml.broken.[/yellow]\n"
        )
        before, saved_providers, broken = {}, {}, True
    known = factory.known_providers()
    harness = factory.harness_backends()
    backend = _ask_name(
        f"Harness backend, which serves the model that runs the loop ({' / '.join(harness)})",
        default=str(before.get("backend") or "ollama"),
        known=harness,
    )
    same = backend == before.get("backend")
    model = _ask_harness_model(backend, saved=str(before.get("model") or "") if same else "")
    api_key = kept = ""
    if backend != "ollama":
        kept = str(before.get("api_key") or "") if same else ""
        api_key = (
            typer.prompt(
                f"API key for {backend}" + (" (blank = keep the saved one)" if kept else ""),
                default="",
                hide_input=True,
                show_default=False,
            ).strip()
            or kept
        )
    base_url = ""
    while factory.is_self_hosted(backend):
        base_url = typer.prompt(
            f"Base URL of your {backend} server",
            default=str(before.get("base_url") or "") if same else "",
            show_default=same and bool(before.get("base_url")),
        ).strip()
        why = factory.not_ready(factory.Provider(backend, base_url or None))
        if why is None:
            break
        console.print(
            f"[yellow]{backend}: {why}. Give it as http:// or https://, a host and a path[/yellow]"
        )

    compute = typer.prompt("Run generated code on (local / e2b)", default="local").strip().lower()
    e2b_api_key = str(before.get("e2b_api_key") or "")
    install = False
    if compute == "e2b":
        e2b_api_key = (
            typer.prompt("E2B API key", default="", hide_input=True, show_default=False).strip()
            or e2b_api_key
        )
    else:
        console.print(
            "[dim]On local, generated code runs on THIS machine with your permissions.[/dim]"
        )
        install = typer.confirm(
            "May iterate install packages your generated code imports into iterate's "
            "environment, and the library a run needs to call its model under test "
            "(Anthropic's, for Claude)? It never changes torch, and an install that would "
            "change what iterate is running on waits for the next run.",
            default=False,
        )

    allowed: Any
    providers: Any
    answers_left = True
    try:
        allowed, providers = _ask_prompt_providers(known, fresh=broken)
    except typer.Abort:
        if sys.stdin.isatty():
            raise
        # Answers piped in end where the questions of before v0.7 ended: what is saved
        # for prompt runs stays as it is.
        allowed, providers = (None, {}) if broken else (userconfig.KEEP, userconfig.KEEP)
        answers_left = False
    saved_gcp = str(before.get(userconfig.GCP_PRICING_KEY) or "")
    gcp_key: str | None = None
    gcp_said = ""
    try:
        if answers_left:
            gcp_key, gcp_said = _ask_gcp_key(saved_gcp)
    except typer.Abort:
        if sys.stdin.isatty():
            raise
        # And where the questions of before 10d ended: the saved GCP key stays as it is.
        answers_left = False
    cloud_now = _setup_saved_cloud(before)
    try:
        if answers_left:
            cloud_now = _ask_cloud(cloud_now)
    except typer.Abort:
        if sys.stdin.isatty():
            raise
        # And where the questions of 10d ended: the saved cloud and region stay.

    values: dict[str, object] = {"backend": backend, "compute": compute, "install": install}
    if model:
        values["model"] = model
    if api_key:
        values["api_key"] = api_key
    if base_url:
        values["base_url"] = base_url
    if e2b_api_key:
        values["e2b_api_key"] = e2b_api_key
    if gcp_key:
        values[userconfig.GCP_PRICING_KEY] = gcp_key
    if cloud_now is not None:
        values["cloud"], values["region"] = cloud_now
    if broken:
        userconfig.keep_beside(userconfig.config_path(), "broken")
    path = userconfig.save_user_config(
        values, allowed=allowed, providers=providers, keep_gcp=not broken
    )
    console.print(f"\n[green]saved[/green] → {path} [dim](readable by you only)[/dim]")

    said: list[str] = []
    if backend != "ollama":
        said.append(
            _key_line(
                f"harness ({backend})",
                api_key,
                kept,
                f"a run reads {_harness_key_variables(backend, base_url or None)} or --api-key",
            )
        )
    if compute == "e2b":
        said.append(
            _key_line(
                "e2b",
                e2b_api_key,
                str(before.get("e2b_api_key") or ""),
                "a run on e2b reads E2B_API_KEY",
            )
        )
    for name in allowed if isinstance(allowed, tuple) else ():
        if factory.takes_a_key(name):
            variable = factory.own_key_env(name)
            old = saved_providers.get(name)
            said.append(
                _key_line(
                    f"{name} (prompt runs)",
                    providers[name].api_key,
                    old.api_key if old else None,
                    f"a prompt run reads {variable}" if variable else "it is called with no key",
                )
            )
    said.append(_gcp_line(gcp_key, gcp_said, saved_gcp))
    lines = _cloud_lines(cloud_now)
    if not model and backend != "ollama":
        lines.insert(
            0,
            f"model: none saved, and {backend} has no default, so each run needs --model or "
            "ITERATE_MODEL",
        )
    for line in lines:
        console.print(line, markup=False, highlight=False, soft_wrap=True)
    console.print("keys")
    for line in said:
        console.print(f"  {line}", markup=False, highlight=False, soft_wrap=True)


def _key_line(name: str, now: str | None, before: str | None, skipped: str) -> str:
    """One key in the closing summary of `iterate setup`, never the key itself."""
    if now and now == before:
        return f"{name}: kept the saved one"
    if now:
        return f"{name}: saved"
    return f"{name}: skipped, so {skipped}"


def _ask_gcp_key(saved: str) -> tuple[str | None, str]:
    """A key for Google's price catalog, checked with one free call. Returns the key to
    save, or None to keep what is saved, and a note: why the key went unchecked, or why
    Google refused it. A refused key is asked for once more; blank skips."""
    from iterate.core import prices as prices_mod

    _, where = prices_mod.gcp_key()
    if saved:
        blank = "keep the saved one"
    elif where == prices_mod.GCP_KEY_ENV:
        blank = f"read {prices_mod.GCP_KEY_ENV}"
    elif prices_mod.gcp_cached():
        blank = "keep the cached GCP prices"
    else:
        blank = "the shipped GCP prices"
    console.print(
        "\n[dim]A free Google API key lets `iterate prices refresh` read GCP's machine prices "
        "from Google's own catalog: in a Google Cloud project, enable the Cloud Billing API "
        "and create an API key restricted to it. The key is sent to Google only, in a "
        "header.[/dim]"
    )
    refused = ""
    for then in ("paste it again, or leave it blank to skip", "not saved"):
        typed = _ask_secret(f"GCP API key, for live GCP machine prices (blank = {blank})").strip()
        if not typed:
            return None, refused
        console.print("[dim]checking it with one free call to Google's catalog[/dim]")
        check = prices_mod.check_gcp_key(typed)
        if check.outcome == "ok":
            return typed, ""
        if check.outcome == "unreachable":
            console.print(
                f"[yellow]gcp: the key could not be checked ({escape(check.reason)}); saved "
                "anyway, and `iterate prices refresh` says so if Google refuses it[/yellow]"
            )
            return typed, check.reason
        refused = check.reason
        console.print(f"[yellow]{escape(check.reason)}; {then}[/yellow]")
    return None, refused


def _ask_secret(question: str) -> str:
    """A key, hidden as it is typed at a terminal, and read from the pipe when answers
    are piped in; the pipe running out is an Abort, as for every other question."""
    if sys.stdin.isatty():
        return str(typer.prompt(question, default="", hide_input=True, show_default=False))
    # click reads a hidden answer with getpass, which reads the terminal and not the pipe.
    typer.echo(f"{question}: ", nl=False)
    line = sys.stdin.readline()
    typer.echo("")
    if not line:
        raise typer.Abort()
    return line.rstrip("\r\n")


def _gcp_line(new: str | None, note: str, saved: str) -> str:
    """The closing summary's line for the GCP key, as it stands once saved: a key in
    GCP_PRICING_API_KEY is read before the saved one."""
    from iterate.core import prices as prices_mod

    _, where = prices_mod.gcp_key()
    env = where == prices_mod.GCP_KEY_ENV
    read_first = f"; {prices_mod.GCP_KEY_ENV} is set, and is read before it" if env else ""
    if new:
        checked = f"not checked: {note}" if note else "and Google's catalog took it"
        return f"gcp: saved, {checked}{read_first}"
    head = "not saved, since Google refused it" if note else ""
    if saved:
        kept = f"{head}; the saved one stands" if head else "kept the saved one"
        return f"gcp: {kept}{read_first}"
    if env:
        reads = f"`iterate prices refresh` reads {prices_mod.GCP_KEY_ENV}"
        return f"gcp: {head}; {reads}" if head else f"gcp: none saved, so {reads}"
    now = prices_mod.gcp_cached() or f"the shipped rows of {prices_mod.shipped().read_on('gcp')}"
    return f"gcp: {head or 'skipped'}, so GCP machine prices are {now}"


def _setup_saved_cloud(before: dict[str, Any]) -> tuple[str, str] | None:
    """The cloud and region saved before this setup, or None, also when the file holds
    one that cannot be used: setup is how it is put right."""
    from iterate.core import prices as prices_mod

    try:
        return prices_mod.saved_cloud(before)
    except userconfig.ConfigError:
        return None


def _ask_cloud(saved: tuple[str, str] | None) -> tuple[str, str] | None:
    """The cloud a model you host is priced on and its region, or None to compare AWS
    and GCP. A cloud or a region that is not one is asked again."""
    from iterate.core import prices as prices_mod

    console.print(
        "\n[dim]A model you host (a table model, an image model, an Ollama LLM) is priced "
        "on your cloud's machines, at one region. An API model is priced per token from "
        "its provider's page, whatever your cloud.[/dim]"
    )
    names = " / ".join(prices_mod.CLOUDS)
    question = f"Cloud you serve models on ({names}; blank = compare AWS and GCP)"
    if saved is not None:
        question = (
            f"Cloud you serve models on ({names}, or none to compare AWS and GCP; "
            f"blank = keep {saved[0]})"
        )
    while True:
        answer = str(typer.prompt(question, default="", show_default=False)).strip().lower()
        if answer == "none" or (not answer and saved is None):
            return None
        cloud = answer or (saved[0] if saved is not None else "")
        if cloud in prices_mod.CLOUDS:
            break
        console.print(
            f"[yellow]{escape(answer)} is not one of {', '.join(prices_mod.CLOUDS)}, or "
            "none[/yellow]"
        )
    kept = saved[1] if saved is not None and saved[0] == cloud else None
    blank = f"keep {kept}" if kept else prices_mod.DEFAULT_REGIONS[cloud]
    while True:
        answer = str(typer.prompt(f"Region (blank = {blank})", default="", show_default=False))
        region = answer.strip().lower() or kept or prices_mod.DEFAULT_REGIONS[cloud]
        if prices_mod.REGION.fullmatch(region):
            return cloud, region
        console.print(
            f"[yellow]{escape(answer.strip())} is not a region: one word of lowercase "
            f"letters, digits and dashes, such as {prices_mod.DEFAULT_REGIONS[cloud]}[/yellow]"
        )


def _cloud_said(saved: tuple[str, str] | None) -> str:
    if saved is None:
        return "none saved, so runs compare AWS and GCP"
    return f"{saved[0]} {saved[1]}, so a self-hosted model is priced only there"


def _cloud_lines(saved: tuple[str, str] | None) -> list[str]:
    """The closing summary's cloud line, and the command that reads its prices when
    none are cached for it."""
    from iterate.core import prices as prices_mod

    lines = [f"cloud: {_cloud_said(saved)}"]
    if saved is not None and prices_mod.read_cache(*saved) is None:
        cloud, region = saved
        lines.append(
            f"  no price list cached for {cloud} {region}: the shipped "
            f"{prices_mod.DEFAULT_REGIONS[cloud]} rows stand in; run `iterate prices refresh "
            f"--cloud {cloud} --region {region}` for that region's prices"
            + ("; it needs the GCP key" if cloud == "gcp" else "")
        )
    return lines


def _offer_setup_on_a_first_run() -> None:
    """The setup wizard, once, when nothing is saved and someone is there to answer:
    this process owns the terminal it reads, since a read from the background stops it
    (SIGTTIN), and what it prints reaches a terminal, not a file or a pipe. Otherwise
    not a line is added, so a run in CI or a script prints what it always printed."""
    if userconfig.exists() or not (_stdin_owns_tty() and sys.stdout.isatty()):
        return
    console.print("[dim]No saved config found — let's set your defaults once.[/dim]\n")
    setup()
    console.print()


def _ask_name(question: str, *, default: str, known: tuple[str, ...]) -> str:
    """One provider name, asked again until it is one iterate knows."""
    while True:
        answer = str(typer.prompt(question, default=default)).strip().lower()
        if answer in known:
            return answer
        console.print(f"[yellow]{escape(answer)} is not one of {', '.join(known)}[/yellow]")


def _ask_harness_model(backend: str, *, saved: str) -> str:
    """The model that runs the loop, "" for none. Only Ollama has a default, so on any other
    backend a blank at a terminal is asked again. Piped in, a blank is taken as it is: the
    next line answers the next question."""
    question = "Model name (blank = backend default)" if backend == "ollama" else "Model name"
    while True:
        answer = str(typer.prompt(question, default=saved, show_default=bool(saved))).strip()
        if answer or backend == "ollama" or not sys.stdin.isatty():
            return answer
        console.print(f"[yellow]{backend} has no default model. Name one it serves[/yellow]")


def _ask_prompt_providers(
    known: tuple[str, ...], *, fresh: bool = False
) -> tuple[tuple[str, ...] | None, dict[str, userconfig.SavedProvider]]:
    """The providers a prompt run may call, and a key for each. A provider saved before
    and left out now keeps its key in the file and is never called. ``fresh`` starts
    from nothing, for a saved file that cannot be read."""
    from iterate.llm import factory

    saved = {} if fresh else userconfig.load_saved_providers()
    before = None if fresh else userconfig.load_prompt_settings().allowed
    console.print(
        "\n[dim]A prompt run sends your records, training and holdout, to the provider of "
        "the model under test, and only a provider on this list can be one. With no "
        "--target-model, --target-backend or address for one model under test, it tries "
        "every model on the list that fits your budgets: each one's provider gets training "
        "records, and the holdout goes to the model chosen, and to another model the screen "
        "kept only when the loop tries the best prompt there. --target-backend with no "
        "--target-model tries that provider's models only, and only it gets records. One "
        "--target-model sends them to its own provider only; --target-model a,b,c tries "
        "those names on every provider here that serves one. The harness, --backend, is "
        "apart from this list. "
        "Any other provider is refused as the model under test, and its key is never "
        "read.[/dim]"
    )
    while True:
        answer = str(
            typer.prompt(
                f"Prompt providers allowed, comma separated ({' / '.join(known)}), "
                "or any to let each run name its one provider, Ollama unless "
                "--target-backend names another",
                default=", ".join(before) if before else "any",
            )
        ).strip()
        if answer.lower() == "any":
            return None, saved
        try:
            names = factory.allowed_names(answer.split(","))
        except factory.ProviderError as exc:
            console.print(f"[yellow]{escape(str(exc))}[/yellow]")
            continue
        if names:
            break
        console.print("[yellow]Name at least one provider, or answer any[/yellow]")
    providers = dict(saved)
    for name in names:
        old = saved.get(name) or userconfig.SavedProvider(name)
        base_url, key = old.base_url, old.api_key
        while factory.is_self_hosted(name):
            base_url = (
                typer.prompt(
                    f"Base URL of your {name} server",
                    default=old.base_url or "",
                    show_default=bool(old.base_url),
                ).strip()
                or None
            )
            why = factory.not_ready(factory.Provider(name, base_url))
            if why is None:
                break
            console.print(
                f"[yellow]{name}: {why}. Give it as http:// or https://, a host and a path[/yellow]"
            )
        if factory.takes_a_key(name):
            variable = factory.own_key_env(name)
            blank = "keep the saved one" if old.api_key else f"read {variable} at run time"
            if variable is None and not old.api_key:
                blank = "it asks for none"
            key = (
                typer.prompt(
                    f"API key for {name} (blank = {blank})",
                    default="",
                    hide_input=True,
                    show_default=False,
                ).strip()
                or old.api_key
            )
        providers[name] = userconfig.SavedProvider(name, api_key=key, base_url=base_url)
    return names, providers


class _NoPlanError(Exception):
    """A correction the Linker could not turn into a plan; the message says why."""


def _transfer(hint: LinkPlan, inv: Inventory) -> LinkPlan | None:
    """The other folder's choice tried on this one: the table with the same name, or
    the only table, read with the same columns. Measured like any plan; None if it
    does not hold here."""
    from iterate.adapters.data import linking

    if hint.shape == "class_folders" or not (hint.labels_file and hint.target_column):
        return None
    name = Path(hint.labels_file).name
    table = next((t for t in inv.tables if t.name == name), None)
    if table is None and len(inv.tables) == 1:
        table = inv.tables[0]
    if table is None:
        return None
    try:
        moved = linking.plan_from_choice(
            inv,
            table=table,
            key_column=str(hint.key_column),
            key_to_file=str(hint.key_to_file),
            target_column=hint.target_column,
            split_column=hint.split_column,
            source=hint.source,
        )
    except linking.LinkError:
        return None
    note = f"columns taken from the other folder's {name}"
    return moved.model_copy(update={"notes": [*moved.notes, note]})


def _refused(exc: LinkError | OutsideDataError) -> typer.BadParameter:
    """A refusal as a usage error. A copy command goes first, on a line of its own:
    the error panel wraps at the terminal width, and a wrapped command does not paste."""
    if exc.command is None:
        return typer.BadParameter(str(exc))
    console.print(exc.command, soft_wrap=True, highlight=False, markup=False)
    return typer.BadParameter(f"{exc.reason}. The copy command is printed above")


def _side(
    inv: Inventory,
    *,
    labels: Path | None,
    key: str | None,
    target: str | None,
    linker: Callable[[], Linker],
    hint: LinkPlan | None,
) -> tuple[LinkPlan, str | None, str]:
    """One folder's first plan: rules, then the other folder's choice, then the
    Linker, and only on a refusal a choice would settle. Returns the plan, the
    Linker's sentence when it spoke, and the rules' refusal when they did."""
    from iterate.adapters.data import linking

    try:
        return linking.plan(inv, labels=labels, key=key, target=target), None, ""
    except linking.LinkError as exc:
        if not exc.ambiguous or labels is not None:
            raise _refused(exc) from exc
        refusal = str(exc)
    if hint is not None:
        moved = _transfer(hint, inv)
        if moved is not None:
            # What the rules saw in one folder holds for the same columns in the other.
            sure = hint.source == "rules" and moved.coverage >= linking.ACCEPT
            return moved, None, "" if sure else refusal
    proposal = linker().propose(inv, refusal=refusal, previous=hint)
    if proposal.plan is None:
        raise typer.BadParameter(
            f"{refusal}\nthe Linker could not settle it either: {proposal.reason}"
        )
    return proposal.plan, proposal.reason, refusal


def _corrected(
    inventories: list[Inventory],
    plans: list[LinkPlan],
    refusals: list[str],
    *,
    notes: list[str],
    linker: Callable[[], Linker],
) -> tuple[list[LinkPlan], list[str | None]]:
    """The plans after a correction. Only a folder the rules refused is the model's to
    change: the first such folder gets the note; a second one takes that choice when
    it holds there, or gets its own proposal with the same note."""
    out = list(plans)
    whys: list[str | None] = [None] * len(plans)
    changed_first = False
    for i, (inv, refusal) in enumerate(zip(inventories, refusals, strict=True)):
        if not refusal:
            continue
        follows_first = i == 1 and changed_first
        if follows_first:
            moved = _transfer(out[0], inv)
            if moved is not None:
                out[i] = moved
                continue
        hint = out[0] if follows_first else plans[i]
        proposal = linker().propose(inv, refusal=refusal, notes=notes, previous=hint)
        if proposal.plan is None:
            raise _NoPlanError(proposal.reason)
        out[i], whys[i] = proposal.plan, proposal.reason
        changed_first = changed_first or i == 0
    return out, whys


def _read_as(plan_: LinkPlan, labels_as: str | None) -> LinkPlan:
    """The plan with the task --labels-as names, for the block, the split and the checks;
    link.json and a remembered plan keep the task the link read."""
    from iterate.adapters.data.tabular import LABELS_AS

    if labels_as is None:
        return plan_
    return plan_.model_copy(update={"task": LABELS_AS[labels_as]})


def _whole_numbers(frames: LinkedFrames) -> bool:
    """Whether every linked label is a whole number, the only labels --labels-as settles.
    Folder names are text here and numbers once train.csv is read back."""
    import pandas as pd

    parts = [frames.train["label"]]
    if frames.holdout is not None:
        parts.append(frames.holdout["label"])
    numbers = pd.to_numeric(pd.concat(parts), errors="coerce")
    if pd.api.types.is_bool_dtype(numbers):
        return False
    return bool(numbers.notna().all() and (numbers % 1 == 0).all())


def _labels_as_holds(frames: LinkedFrames, labels_as: str | None) -> None:
    """A LinkError, before the block, the pause and the copy, when --labels-as names a
    reading the linked labels cannot take, said as the read-back of train.csv says it."""
    import io

    import pandas as pd

    from iterate.adapters.data import linking
    from iterate.adapters.data.tabular import LabelsAsError, task_for_labels

    if labels_as is None:
        return
    for part in (frames.train, frames.holdout):
        if part is None or part.empty:
            continue
        labels = pd.read_csv(io.StringIO(part[["label"]].to_csv(index=False)))["label"]
        try:
            task_for_labels(labels, labels_as)
        except LabelsAsError as exc:
            raise linking.LinkError(str(exc)) from exc


def _unscorable(
    both: Sides,
    plan_: LinkPlan,
    *,
    labels_as: str | None,
    metric: str | None,
    average: str | None,
) -> str | None:
    """Why ``metric`` and ``average`` cannot score these labels, or None: the label checks
    the run makes after the link, made on the rows the link would write, read back as the
    run reads train.csv, so they answer before torch is installed or a file is copied.
    Rows the loader itself would refuse are left to it."""
    import io
    import logging

    import pandas as pd

    from iterate.adapters.data import tabular
    from iterate.core import setup as run_setup_mod
    from iterate.core.scoring import task_for_metric

    def read_back(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.read_csv(io.StringIO(frame[["image", "label"]].to_csv(index=False)))

    holdout = both.frames.holdout
    assert holdout is not None  # sides
    # Logging is not set up yet, so a loader warning here would print raw; the run's own
    # load says it once it is.
    quiet = logging.getLogger(tabular.__name__)
    was = quiet.disabled
    quiet.disabled = True
    try:
        dataset = tabular.dataset_from_frames(
            read_back(both.frames.train),
            read_back(holdout),
            "label",
            task=task_for_metric(metric) if metric is not None else plan_.task,
            labels_as=labels_as,
        )
    except ValueError:
        return None
    finally:
        quiet.disabled = was
    return run_setup_mod.refuse_labels(dataset, metric=metric, average=average)


def _combined(
    plans: list[LinkPlan], inventories: list[Inventory], labels_as: str | None = None
) -> tuple[LinkedFrames, LinkPlan]:
    """The frames the plans build, and the one plan shown for them: for two folders
    the first plan carrying the user's split and the lower coverage. Two folders read
    as two tasks are refused, unless --labels-as names the task and every label is a
    whole number."""
    from iterate.adapters.data import linking

    if len(plans) == 1:
        return linking.apply(plans[0], inventories[0]), plans[0]
    apart = f"--train reads as {plans[0].task} and --holdout as {plans[1].task}"
    if labels_as is None and plans[0].task != plans[1].task:
        raise linking.LinkError(apart)
    for plan_, flag in zip(plans, ("--train", "--holdout"), strict=True):
        if plan_.split == "column":
            raise linking.LinkError(
                f"the folders are your split, but the table under {flag} also names one in "
                f"column {plan_.split_column!r}; drop that column, or pass the parent folder as "
                "--data and let the column decide"
            )
    frames = linking.LinkedFrames(
        linking.apply(plans[0], inventories[0]).train,
        linking.apply(plans[1], inventories[1]).train,
    )
    if plans[0].task != plans[1].task and not _whole_numbers(frames):
        raise linking.LinkError(f"{apart}; --labels-as settles whole-number labels only")
    notes = [*plans[0].notes, *(n for n in plans[1].notes if n not in plans[0].notes)]
    shown = plans[0].model_copy(
        update={
            "split": "folders",
            "coverage": min(p.coverage for p in plans),
            "source": "agent" if any(p.source == "agent" for p in plans) else plans[0].source,
            "notes": notes,
        }
    )
    return frames, shown


def _revalidated(remembered: list[LinkPlan], inventories: list[Inventory]) -> list[LinkPlan] | None:
    """Remembered plans measured again on the folder as it is now; None if any no
    longer holds, so a stale memory can never skip the rules."""
    from iterate.adapters.data import linking

    out: list[LinkPlan] = []
    for plan_, inv in zip(remembered, inventories, strict=True):
        try:
            if plan_.source != "agent":
                fresh = linking.plan(inv)
                if fresh != plan_:
                    return None
                out.append(fresh)
                continue
            if not (plan_.labels_file and plan_.target_column):
                return None
            out.append(
                linking.plan_from_choice(
                    inv,
                    table=Path(plan_.labels_file),
                    key_column=str(plan_.key_column),
                    key_to_file=str(plan_.key_to_file),
                    target_column=plan_.target_column,
                    split_column=plan_.split_column,
                    source=plan_.source,
                )
            )
        except linking.LinkError:
            return None
    return out


def _link_folder(
    *,
    data: Path | None,
    train: Path | None,
    holdout: Path | None,
    labels: Path | None,
    key: str | None,
    target: str | None,
    yes: bool,
    make_linker: Callable[[], Linker],
    labels_as: str | None = None,
    metric: str | None = None,
    average: str | None = None,
    before_copy: Callable[[], None] | None = None,
    always_ask: bool = False,
) -> Any:
    """Link a folder of images to its labels before the run: rules first, a plan
    remembered from an earlier yes, the Linker where the rules could only say "one
    of these", then the block a person reads with the monitor's checks under it,
    on the rows the folder will be written with. The pause is a conversation: yes,
    no, drop to take byte twins out of a holdout the person gave, or what to change
    in plain English, `MAX_ROUNDS` corrections at most. Nothing the Linker says is
    shown before it was measured. With ``labels_as`` the block, the split and the
    checks read whole-number labels as it says, and labels it cannot name are refused
    before the block. Labels ``metric`` and ``average`` cannot score are checked under
    the block whenever its rows change: refused at once where nothing said at the pause
    could change them, and otherwise said there, with a yes to them refused.
    ``before_copy`` runs last before the copy. ``always_ask``: the folder was laid out by rules
    that can take two kinds of photos for two classes, so it takes a yes each time. Returns the
    workspace."""
    from iterate.adapters.data import linking, monitor, workspace
    from iterate.adapters.data.kaggle import unpacked_in
    from iterate.core.linker import MAX_ROUNDS

    _refuse_without_labels(labels, key, target)
    if labels is not None and data is None:
        raise typer.BadParameter(
            "--labels goes with --data: put both folders under one folder as train/ and "
            "test/ with the table beside them, or give each folder its own table"
        )
    sources = [data] if data is not None else [cast("Path", train), cast("Path", holdout)]
    out_root = Path(get_settings().iterate_runs_dir).parent / "data"
    built: list[Linker] = []
    checker = monitor.Monitor()

    def linker() -> Linker:
        if not built:
            built.append(make_linker())
        return built[0]

    def split(shown_: LinkPlan, frames_: LinkedFrames) -> tuple[Sides | None, str]:
        """The split the pause checks and the writer lays out, or why there is none."""
        try:
            hashes = (
                None
                if frames_.holdout is not None
                else checker.hashes(map(str, frames_.train["image"]))
            )
            return workspace.sides(shown_, frames_, hashes=hashes), ""
        except linking.LinkError as exc:
            return None, str(exc)

    try:
        inventories = [linking.inventory(s) for s in sources]
    except linking.LinkError as exc:
        raise _refused(exc) from exc
    there = dataclasses.replace(inventories[0], root=unpacked_in(inventories[0].root))
    own = there.root == inventories[0].root

    remembered = None if labels is not None else workspace.recall_plan(sources, out=out_root)
    plans = _revalidated(remembered, inventories) if remembered else None
    recalled = plans is not None
    whys: list[str | None] = []
    refusals: list[str] = []
    if plans is None:
        if remembered:
            workspace.forget_plan(sources, out=out_root)
        plans = []
        for inv in inventories:
            plan_, why, refusal = _side(
                inv,
                labels=labels,
                key=key,
                target=target,
                linker=linker,
                hint=plans[0] if plans else None,
            )
            plans.append(plan_)
            whys.append(why)
            refusals.append(refusal)
    try:
        frames, shown = _combined(plans, inventories, labels_as)
        _labels_as_holds(frames, labels_as)
    except linking.LinkError as exc:
        raise _refused(exc) from exc
    read_as = labels_as if labels_as is not None and _whole_numbers(frames) else None

    both, refused_split = split(_read_as(shown, read_as), frames)
    if recalled and both is not None and workspace.recall_drop(sources, out=out_root):
        # The earlier yes came with a drop of the twins; the same folders get the same.
        holdout = both.frames.holdout
        assert holdout is not None  # sides
        paths = map(str, (*both.frames.train["image"], *holdout["image"]))
        with contextlib.suppress(linking.LinkError):
            kept, gone, gone_labels = monitor.drop_twins(both.frames, checker.hashes(paths))
            if gone:
                both = workspace.Sides(kept, gone, gone_labels)
                console.print(
                    f"[dim]dropped {len(gone)} holdout images that are byte copies of a "
                    "training image, as before[/dim]"
                )
    report: DataReport | None = None
    checked: Sides | None = None
    unscorable: str | None = None
    rounds = 0
    notes: list[str] = []
    while True:
        seen = _read_as(shown, read_as)
        console.print(
            escape(
                linking.render(seen, there, frames, own=own)
                if both is None
                else linking.render(seen, there, both.frames, dropped=len(both.dropped), own=own)
            )
        )
        for why in whys:
            if why:
                console.print(f"[dim]the Linker: {escape(why)}[/dim]")
        if both is None:
            report = None
            console.print(f"[dim]{escape(refused_split)}[/dim]")
        else:
            report = checker.check([_read_as(p, read_as) for p in plans], inventories, both)
            console.print(escape(report.render()))
        if recalled:
            console.print(
                "[dim]remembered from an earlier yes; delete "
                f"{escape(str(workspace.plan_path(sources, out=out_root)))} to link afresh[/dim]"
            )
        if both is not checked:
            unscorable = (
                None
                if both is None
                else _unscorable(both, shown, labels_as=labels_as, metric=metric, average=average)
            )
            checked = both
        if unscorable is not None:
            if yes or recalled or not any(refusals) or not _stdin_owns_tty():
                # Nothing said at the pause could change these labels.
                raise typer.BadParameter(unscorable)
            console.print(f"[dim]{escape(unscorable)}[/dim]")
        if both is None and (recalled or not any(refusals)):
            # Nothing a person could say here would change the split; only the data can.
            raise typer.BadParameter(refused_split)
        proven = shown.source != "agent" and shown.coverage >= linking.ACCEPT and not any(refusals)
        settled = (proven or recalled) and report is not None and not report.needs_a_look
        settled = settled and not always_ask
        if yes or settled:
            if both is None:
                raise typer.BadParameter(refused_split)
            break
        if not _stdin_owns_tty():
            if both is None:
                raise typer.BadParameter(refused_split)
            if any(refusals):
                why_ask = (
                    "the rules could not settle this folder, so the plan shown was proposed for it"
                )
            elif shown.coverage < linking.ACCEPT:
                why_ask = f"coverage is {shown.coverage:.1%}, under {linking.ACCEPT:.0%}"
            elif always_ask and report is not None and not report.needs_a_look:
                why_ask = "these labels were found for photos that came by a link, so look at them"
            else:
                why_ask = "the checks found something worth a look"
            way = ", or settle it with --labels, --key and --target" * (labels is None)
            raise typer.BadParameter(f"{why_ask}; re-run with --yes to accept it{way}")
        twins = None
        if report is not None:
            twins = next(
                (f for f in report.findings if f.check == "twins" and f.severity == "warn"), None
            )
        ways = ["yes to continue"] * (unscorable is None) + ["no to stop"]
        if twins is not None:
            ways.append("drop to take the twins out of your holdout")
        if any(refusals) or not always_ask:
            ways.append("say what to change")
        ask = f"{', '.join(ways[:-1])}, or {ways[-1]}"
        answer = ""
        if always_ask:
            _forget_typed_ahead()  # while it was downloaded
        while not answer:
            answer = typer.prompt(ask, default="", show_default=False).strip()
        word = answer.lower().rstrip(" .!")
        if not word:
            continue
        if word in ("y", "yes"):
            if both is None:
                raise typer.BadParameter(refused_split)
            if unscorable is not None:
                # Refused, and said again above the next question: a correction can still
                # name labels the metric scores.
                continue
            break
        if word in ("n", "no"):
            raise typer.Exit(code=1)
        if re.fullmatch(r"(drop|remove)( (them|it|twins|the twins|copies|the copies))?", word):
            if both is None or twins is None:
                console.print(
                    "[dim]nothing to drop: no holdout image is a byte copy of a training image[/dim]"
                )
                continue
            holdout = both.frames.holdout
            assert holdout is not None  # sides
            paths = map(str, (*both.frames.train["image"], *holdout["image"]))
            try:
                kept, gone, gone_labels = monitor.drop_twins(both.frames, checker.hashes(paths))
            except linking.LinkError as exc:
                console.print(f"[dim]{escape(str(exc))}[/dim]")
                continue
            both = workspace.Sides(
                kept, [*both.dropped, *gone], [*both.dropped_labels, *gone_labels]
            )
            continue
        if not any(refusals) or recalled:
            # The rules proved every folder here; a change of mind is a job for the flags,
            # not for the model.
            way = ", or settle it with --labels, --key and --target" * (labels is None)
            console.print(f"[dim]answer yes or no{way}[/dim]")
            continue
        if rounds >= MAX_ROUNDS:
            raise typer.BadParameter(
                f"{MAX_ROUNDS} corrections and no plan you accepted; settle it with --labels, "
                "--key and --target"
            )
        rounds += 1
        notes.append(answer)
        try:
            new_plans, new_whys = _corrected(
                inventories, plans, refusals, notes=notes, linker=linker
            )
            new_frames, new_shown = _combined(new_plans, inventories, labels_as)
            _labels_as_holds(new_frames, labels_as)
        except (_NoPlanError, linking.LinkError) as exc:
            console.print(
                f"[dim]the Linker could not turn that into a plan: {escape(str(exc))}; say it "
                "another way, or stop with no[/dim]"
            )
            continue
        frames, shown, plans, whys = new_frames, new_shown, new_plans, new_whys
        read_as = labels_as if labels_as is not None and _whole_numbers(frames) else None
        both, refused_split = split(_read_as(shown, read_as), frames)

    assert both is not None  # every break above has a split
    assert report is not None
    if before_copy is not None:
        before_copy()
    try:
        ws = workspace.write(shown, frames, sources=sources, out=out_root, both=both)
    except linking.LinkError as exc:
        raise _refused(exc) from exc
    monitor.save(report, ws.root)
    if any(p.source == "agent" for p in plans) and not recalled:
        asked_to_drop = bool(both.dropped) and shown.split != "ours"
        workspace.remember_plan(plans, sources=sources, out=out_root, drop_twins=asked_to_drop)
    n_train = ws.train_csv.read_text(encoding="utf-8").count("\n") - 1
    n_holdout = ws.holdout_csv.read_text(encoding="utf-8").count("\n") - 1
    found = sum(f.severity != "pass" for f in report.findings)
    dropped = f", {len(both.dropped)} holdout images dropped" if both.dropped else ""
    console.print(
        f"\nlinked: {escape(str(ws.root))}\n"
        f"  raw_files/  a copy of {'what you gave' if own else 'these photos'}\n"
        f"  train/      {n_train} images\n  holdout/    {n_holdout} images, sealed\n"
        f"  train.csv, holdout.csv, link.json\n"
        f"  monitor.json  {found} finding(s){dropped}"
    )
    return ws


_CLOUD_NUDGE = (
    "  cloud: none saved, so AWS and GCP were compared; save yours with `iterate setup` to "
    "price only there"
)


def _clouds_in_use(
    cloud: str | None, region: str | None, *, unusable: Callable[[str], object] | None = None
) -> InUse:
    """The clouds and the region a run or a refresh prices on, from the flags over the
    cloud `iterate setup` saved; a refusal that says why when they do not go together.
    A saved cloud that cannot be used is refused too, unless --cloud all, which reads
    none, or ``unusable`` is given: it is told why, and the flags decide as if none were
    saved."""
    from iterate.core import prices as prices_mod

    saved: tuple[str, str] | None = None
    if cloud is None or cloud.strip().lower() != prices_mod.ALL:
        try:
            saved = prices_mod.saved_cloud()
        except userconfig.ConfigError as exc:
            if unusable is None:
                raise typer.BadParameter(str(exc)) from exc
            unusable(str(exc))
    try:
        return prices_mod.in_use(cloud, region, saved)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _saved_config() -> dict[str, Any]:
    """The saved file, or a refusal that names it when it cannot be read."""
    try:
        return userconfig.load_user_config()
    except userconfig.ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _install_saved_packages(*, install: bool | None, compute: str | None) -> None:
    from iterate.adapters.compute import deps

    cfg = _saved_config()
    venue = (compute or cfg.get("compute") or "local").lower()
    if venue != "local":
        return
    consent = install if install is not None else bool(cfg.get("install", False))
    installer = deps.Installer(pending=deps.pending_path())
    waiting = installer.pending()
    if not waiting:
        return
    if not consent:
        names = ", ".join(sorted(e["package"] for e in waiting))
        console.print(
            f"[dim]installs: {escape(names)} saved by an earlier run, waiting for --install[/dim]"
        )
        return
    for line in installer.install_pending():
        console.print(f"[dim]installs: {escape(line)}[/dim]")


@dataclass
class _Passes:
    """What a run that starts over with other columns keeps of its first start. Nothing in it is
    asked, installed or counted twice."""

    done: dict[str, Any] = field(default_factory=dict)
    # What the user corrected, with the evals of that question where they still hold.
    columns: _Columns | None = None
    kept: _Kept | None = None
    builder: _Builder | None = None
    # Whether the question is reached. Until then a refusal of the corrected run goes back to it.
    asking: bool = False
    # Whether the user said yes to the columns at a question.
    agreed: bool = False

    def once(self, what: str, how: Callable[[], Any]) -> Any:
        if what not in self.done:
            self.done[what] = how()
        return self.done[what]


class _Anew(Exception):  # noqa: N818
    """The user named other columns at a question: the run starts over as if they had been typed
    behind the command."""

    def __init__(self, columns: _Columns, kept: _Kept | None = None) -> None:
        super().__init__()
        self.columns, self.kept = columns, kept


def _starts_over(command: Callable[..., None]) -> Callable[..., None]:
    @functools.wraps(command)
    def runs(ctx: typer.Context, **given: Any) -> None:
        passes = ctx.obj = _Passes()
        while True:
            try:
                return command(ctx, **given)
            except _Anew as new:
                passes.columns, passes.kept = new.columns, new.kept
            except typer.BadParameter as refused:
                # It can quote a name, and typer prints it on a console of its own.
                refused.message = harmless(refused.message)
                now = passes.columns
                if passes.asking or now is None or now.before is None:
                    raise
                _say(f"That cannot run: {refused.message}")
                passes.columns, passes.kept = now.before
            choice = passes.columns.choice
            given |= {"target": choice.target, "labels_as": choice.labels_as}
            given["drop"] = [*choice.drop] or [_NO_COLUMN]
            passes.asking = False

    return runs


class _Loaded(NamedTuple):
    """The rows of a run, every refusal that costs nothing behind them."""

    dataset: Any
    # The column of photos, where the rows are a list of them.
    found: Any
    metric: str | None
    a_table: bool
    free_text: bool


def _load(
    *,
    data: Path | None,
    train: Path | None,
    holdout: Path | None,
    target: str,
    drop: Sequence[str],
    labels_as: str | None,
    split_by: str,
    metric: str | None,
    average: str | None,
    task: str | None,
    linked_task: str | None,
    folders: bool,
    code: bool,
    compute: str,
    install: bool,
    allow_free_text: bool,
    loop_holdout: int,
    prompt_file: Path | None,
) -> _Loaded:
    """Read and split the rows, and refuse here all that can be refused for free: the questions
    ask this before a run starts over, so that a column nobody can predict loses nothing."""
    from pandas.api.types import is_numeric_dtype

    from iterate.adapters.data.images import OutsideDataError, image_column
    from iterate.adapters.data.tabular import (
        ExcelFileError,
        LabelsAsError,
        OwnAnswersError,
        SplitByError,
        describe_target,
        load_csv,
        load_split,
        no_answer,
        no_numbers,
        why_not_labels,
        words_for_numbers,
    )
    from iterate.core import setup as run_setup_mod
    from iterate.core.scoring import requires_proba, task_for_metric

    if named := _named_in(prompt_file, drop):
        raise typer.BadParameter(
            f"{prompt_file} fills in {{{named}}} from the column {named!r}, so that column cannot "
            "be left out. Take it out of the prompt first"
        )
    if split_by:
        _refuse_whole_ones(task=task, own_split=None if data else train)
    way = functools.partial(_way_on, data, train)
    # An explicit metric or --labels-as names the task; only without either does the
    # loader guess.
    named_task = task_for_metric(metric) if metric is not None else None
    picked = metric is not None and " of " in metric
    try:
        if data is not None:
            dataset = load_csv(
                data,
                target=target,
                task=named_task,
                labels_as=labels_as,
                drop=drop,
                split_by=split_by,
            )
        else:
            assert train is not None  # validated above
            assert holdout is not None
            dataset = load_split(
                train,
                holdout,
                target=target,
                task=named_task or linked_task,
                labels_as=labels_as,
                drop=drop,
            )
    except (LabelsAsError, ExcelFileError, SplitByError) as exc:
        raise typer.BadParameter(str(exc)) from None
    except OwnAnswersError as exc:
        instead = "split those rows yourself and pass --train and --holdout"
        # Such a split is refused too: free text has no label to pick, and on a table --spec
        # takes one file, a probability needs each label on both sides, and an answer that
        # stands on a few rows cannot be learned.
        in_vain = picked and not exc.numbers
        if task is None:
            in_vain = in_vain or not (exc.repeats and code) or requires_proba(metric or "")
        if in_vain:
            instead = "pick a --target with fewer different answers"
        elif task is not None and not exc.numbers and not allow_free_text:
            instead += ", and --allow-free-text, as each answer has to match word for word"
        if exc.without or (exc.numbers and task is None):
            instead = f"{_for_a_number(metric, labels_as, exc.without)}; for labels {instead}"
        instead += way(str(exc), flag=not exc.without)
        raise typer.BadParameter(
            f"the data could not be split as given: {exc}; {instead}"
        ) from None
    except ValueError as exc:
        # A split that cannot be made is a message, not a scikit-learn traceback.
        how = way(str(exc), flag="no column is left" in str(exc))
        raise typer.BadParameter(f"the data could not be split as given: {exc}{how}") from None
    try:
        found = image_column(dataset)
    except OutsideDataError as exc:
        raise _refused(exc) from exc
    if split_by and found is not None:
        _refuse_whole_ones(photos=True)
    rows = dataset.n_train + dataset.n_test
    in_text = not is_numeric_dtype(dataset.train_target)
    sides = dataset.train_target, dataset.test_target
    # Of one file, the next split may give any row to learn from.
    any_row = in_text and not dataset.user_split
    words = no_numbers(sides[0], learned=in_text) + no_numbers(sides[1], learned=any_row)
    if (
        named_task == "regression"
        and in_text
        and (not words or sum(map(no_numbers, sides)) * 2 >= rows)
    ):
        raise typer.BadParameter(
            f"--metric: {metric} scores numbers, and {target!r} has "
            f"{describe_target(dataset.train_target)}"
        )
    a_table = task is None and found is None
    if a_table and (odd := words_for_numbers(dataset.train_features, dataset.test_features)):
        name, word = next(iter(odd.items()))
        held = "numbers" if dataset.train_features[name].notna().any() else "nothing"
        raise typer.BadParameter(
            f"{name!r} holds {held} in the train file and {word!r} in the holdout file. Write it "
            f"one way in both or leave it out{way('holdout')}"
        )
    as_labels = a_table and dataset.task == "classification"
    if as_labels and (why := why_not_labels(dataset.train_target, dataset.test_target)):
        said = f"{target!r} is read as labels ({describe_target(dataset.train_target)})"
        if metric is not None:
            said = f"--metric: {metric} scores labels"
        elif labels_as is not None:
            said = "--labels-as: classes repeat from row to row"
        other = _for_a_number(metric, labels_as, words)
        raise typer.BadParameter(f"{said}, and {why}; {other}{way(why, flag=True)}")
    empty = int(dataset.train_target.isna().sum() + dataset.test_target.isna().sum())
    # A prompt is scored on the holdout rows alone.
    if empty and (a_table or (found is None and dataset.test_target.hasnans)):
        why = no_answer(target, empty, rows)
        raise typer.BadParameter(f"{why}{way(why)}")
    if words and dataset.task == "regression":
        at_fault = "" if no_numbers(sides[0], learned=in_text) else "holdout"
        raise typer.BadParameter(
            f"{target!r} is not a number in {words:,} of the {rows:,} rows, and no model can learn "
            "from such a row or be scored on it; correct each or take it out, and start again"
            f"{way(at_fault)}"
        )
    free_text = run_setup_mod.is_free_text(dataset)
    try:
        run_setup_mod.check_average(average, dataset)
    except ValueError as exc:
        raise typer.BadParameter(f"--average: {exc}") from None
    try:
        if picked and free_text:
            raise ValueError(run_setup_mod.no_label_to_pick(dataset))
        if metric is not None:
            metric = run_setup_mod.with_label(metric, dataset)
        if a_table and metric is None and average is None:
            # Code picks the score, so a table is refused only where none would work.
            run_setup_mod.check_labels(dataset)
        else:
            by = metric or ("f1" if a_table else None)
            if task is not None and metric is not None and not picked:
                from iterate.core import evals as ev

                by = ev.about_the_named(metric, ev.Look(dataset, average, asked=task)) or metric
            run_setup_mod.check_label(
                by,
                dataset,
                average=average,
                rows=loop_holdout if task is not None else 0,
                table=a_table,
                prompt=task is not None,
            )
    except ValueError as exc:
        raise typer.BadParameter(f"--metric: {exc}{way(str(exc), flag=True)}") from None
    if found is not None:
        if not folders:
            _refuse_for_images(compute=compute, task=task, code=code)
        if refusal := run_setup_mod.refuse_labels(dataset, metric=metric, average=average):
            raise typer.BadParameter(refusal)
        if not folders:
            _refuse_without_torch(install)
    if task is not None:
        _refuse_prompt_answers(dataset, metric=metric, allow_free_text=allow_free_text)
    return _Loaded(dataset, found, metric, a_table, free_text)


def _way_on(data: Path | None, train: Path | None, why: str, *, flag: bool = False) -> str:
    """What to do where rows that came by a link stand in the way of a run, "" for files of the
    user's own. ``why``: what is wrong. A holdout that is at fault can be left out. ``flag``: where
    it is not, a flag is at fault and no other file helps."""
    from iterate.adapters.data.kaggle import short

    file = data or train
    if file is None or not (pick := _to_pick(file)):
        return ""
    if data is None and "holdout" in why:
        return f". To split {file.name} here instead, {pick}"
    if flag:
        return ""
    return f". The file is {short(file)}: pass a corrected copy of it in place of the link"


def _to_pick(file: Path) -> str:
    """How to take this file alone of those that a link brought, "" for one of the user's own."""
    from iterate.adapters.data.kaggle import source_of

    # Not the whole link: a box around a message breaks it in two.
    _, mark, pick = source_of(file).partition("?")
    return f"put ?{pick} behind the link, all in quotes" if mark else ""


def _refuse_whole_ones(
    *, task: str | None = None, own_split: Path | None = None, photos: bool = False
) -> None:
    """Refuse a split by a column where nothing would go by it. ``own_split``: the training file,
    where the holdout has one of its own."""
    why = ""
    if task is not None:
        why = "a prompt run compares its prompts on single rows. It works on a table alone"
    elif own_split is not None:
        why = "the rows stay on the side where your two files have them. It works with --data"
        if pick := _to_pick(own_split):
            why = f"the rows stay on the side where its two files have them. To split one, {pick}"
    elif photos:
        why = "a photo run compares its networks on single photos. It works on a table alone"
    if why:
        raise typer.BadParameter(why)


def _named_in(prompt_file: Path | None, drop: Collection[str]) -> str:
    """The first of these columns that the user's own prompt fills in, "" for none."""
    if prompt_file is None or not drop:
        return ""
    from iterate.core.prompting import ALL_INPUTS

    template = _read_starting_prompt(prompt_file, say=False).user_template
    return next((x for x in drop if x != ALL_INPUTS and f"{{{x}}}" in template), "")


def _a_path_or_link(word: str) -> Path | Link:
    """What --data names. A file or a folder that is called like a link wins."""
    from iterate.adapters.data import kaggle

    if not os.path.exists(word):
        try:
            if (link := kaggle.link_of(word.replace(" ", "%20"))) is not None:
                return link
        except kaggle.KaggleError as why:
            raise typer.BadParameter(str(why)) from None
        raise typer.BadParameter(f"path {word!r} does not exist.")
    if not os.access(word, os.R_OK):
        raise typer.BadParameter(f"path {word!r} is not readable.")
    return Path(word)


def _a_path(word: str) -> Path:
    """What --train and --holdout name."""
    named = _a_path_or_link(word)
    if not isinstance(named, Path):
        raise typer.BadParameter(
            "--train and --holdout take files of your own, no link. A link to Kaggle goes behind "
            "--data"
        )
    return named


@app.command()
@_starts_over
def run(
    ctx: typer.Context,
    words: list[str] | None = typer.Argument(
        None,
        metavar="WHAT TO PREDICT, FILE OR LINK",
        show_default=False,
        help='What you want to know, in your own words: "which customers are about to leave us". '
        "It helps to find the column to predict. Your CSV or folder, or the link to a dataset or a "
        "competition on Kaggle, can stand here too, in the place of --data. A prompt run's line is "
        "--task.",
    ),
    # A link is no path, and no type of typer's takes both.
    data: Any = typer.Option(
        None,
        "--data",
        metavar="PATH|LINK",
        help="Your CSV, or a folder of images with their labels inside laid out however "
        "they came. Split here, 80/20, stratified on a classification target, and the "
        "holdout is sealed. To bring your own split, pass --train and --holdout instead. "
        "The link to a dataset or a competition on Kaggle, with tables or photos, works too: it is "
        "downloaded once and kept in ~/.cache/iterate/kaggle. A public dataset needs no account, "
        "and for a competition the run asks for your Kaggle key.",
        parser=_a_path_or_link,
    ),
    train: Path | None = typer.Option(
        None,
        "--train",
        metavar="PATH",
        help="Your training CSV or folder, when you split the data yourself. Needs "
        "--holdout; cannot be combined with --data.",
        parser=_a_path,
    ),
    holdout: Path | None = typer.Option(
        None,
        "--holdout",
        metavar="PATH",
        help="Your holdout CSV or folder, sealed exactly as given: its labels never enter "
        "the kernel and nothing is reshuffled. Needs --train.",
        parser=_a_path,
    ),
    target: str | None = typer.Option(
        None,
        "--target",
        help="Name of the column to predict. Left out, the run works it out and asks you; with "
        "--yes or no terminal your line has to name the column. Not needed for a folder of "
        "images, where the label is found for you; with --labels it names that table's label "
        "column.",
    ),
    drop: list[str] | None = typer.Option(
        None,
        "--drop",
        help="A column of a CSV to leave out, such as an id. Give the flag once for each. No model "
        "and no agent sees such a column. Without the flag the run proposes the columns itself "
        "and asks you; with --yes or no terminal none is left out. --drop none keeps them all.",
    ),
    split_by: list[str] | None = typer.Option(
        None,
        "--split-by",
        help="The column that says whose a row is, such as patient_id, where a model will be asked "
        "about new ones. Whole ones are then held back: no training row is about a patient of the "
        "holdout, and no model and no agent sees the column. Without the flag single rows are held "
        "back, and the question tells you where such a column repeats. At a terminal the next run "
        "starts from the split of the last one and asks. --split-by rows goes back to single rows. "
        "For a table in one CSV.",
    ),
    labels: Path | None = typer.Option(
        None,
        "--labels",
        help="Folders and photos behind a Kaggle link: the table that holds the labels, when the "
        "rules should not pick one.",
        exists=True,
        dir_okay=False,
    ),
    key: str | None = typer.Option(
        None, "--key", help="The column in --labels that names each image."
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        help="Start without asking: how every try will be judged is shown and stands as it is, "
        "no column is left out that --drop does not name, and on folders labels that the rules "
        "could not fully prove, or that the Linker proposed, are accepted. Each of them was "
        "measured first. A script needs it for photos behind a Kaggle link whose labels were found "
        "for it.",
    ),
    metric: str | None = typer.Option(
        None,
        "--metric",
        help="Primary metric: f1 | accuracy | roc_auc | average_precision | rmse | r2 | … "
        "Omit it and the run works it out from your training rows, the words of --task or the "
        "names of the photo classes, and from which mistake costs you more, and shows it with the "
        "reason before the first try. What you name here wins over that. Only what you type "
        "before your yes takes its place, also when the same command runs again: another main "
        "score, which mistake is worse, or what you use the answers for. f1, precision, recall, "
        "jaccard and average_precision can name the label they score: "
        '--metric "f1 of ironic". With two labels a plain f1 scores the one that --task names, '
        "else the one that sorts last.",
    ),
    labels_as: str | None = typer.Option(
        None,
        "--labels-as",
        help="classes | numbers: how to read whole-number labels. Without it, up to 20 "
        "distinct values read as classes and more as numbers, and a folder of images keeps "
        "what its link read. It sets the task only, and the metric is still picked for you "
        "when --metric is left out. Text and true/false labels are only ever classes, and "
        "fractional numbers only numbers.",
    ),
    task: str | None = typer.Option(
        None,
        "--task",
        help='One line describing the job, e.g. "say whether the comment is toxic". '
        "Supplying it switches the run to PROMPT iteration: the agent writes and "
        "improves a prompt instead of a model, scored on the same sealed holdout.",
    ),
    prompt_file: Path | None = typer.Option(
        None,
        "--prompt-file",
        help="Your current production prompt (txt/md, or yaml with system + user_template), "
        "or an earlier run's prompts.yaml, read as the version it marks best. "
        "Becomes the baseline the agent has to beat. Omit it and a minimal prompt is "
        "built from --task.",
        exists=True,
        dir_okay=False,
    ),
    target_model: str | None = typer.Option(
        None,
        "--target-model",
        help="The model whose prompt is being tuned. Separate from the model DRIVING "
        "the run (--model). One name pins it. Several, comma separated, make the run pick "
        "among them on every allowed provider that serves each, or on --target-backend's "
        "provider alone. Left out, the run picks its model: among --target-backend's "
        "models when it is given, else among the models of every allowed provider when a "
        "list is in force and --target-base-url is not given. Otherwise it defaults to "
        "--model on an Ollama harness, and is needed on any other.",
    ),
    target_backend: str | None = typer.Option(
        None,
        "--target-backend",
        help="The provider of the model under test: ollama, openai, groq, together, "
        "deepseek, anthropic, or a server you run (openai-compatible, vllm). With no "
        "--target-model the run picks its model among this provider's models only, the "
        "ones served at --target-base-url when it is given, and only this provider gets "
        "records; one --target-model pins that model here. Left out, with no list of "
        "allowed providers in force the model under test runs on ollama, whatever runs the "
        "loop: on an Ollama harness it is called at the harness's address, and it is the "
        "harness's own model unless --target-model names another.",
    ),
    target_base_url: str | None = typer.Option(
        None,
        "--target-base-url",
        help="Where the model under test is served, for a server you run or a gateway. "
        "Named apart with --target-backend, the model under test never takes --base-url.",
    ),
    target_max_tokens: int | None = typer.Option(
        None,
        "--target-max-tokens",
        min=1,
        help="Prompt runs only: the most the model under test may write for one record, "
        "its thinking included. Default 64 for a label or a number; for free text, twice "
        "the longest training answer at a token a byte, written as a JSON string (quotes "
        "included, every character outside ASCII escaped), plus 32, between 64 and 512. "
        "Where the model is left to call the answer tool itself, as a model that thinks "
        "first is, 512 for a label or a number, and for free text 2,048 less what its sized "
        "answer saves under 512, so its room to think stays; in the settings search, each "
        "level's own room: 512 at low, 1,024 at medium, 2,048 at high and 4,096 above, and "
        "for free text four times each, less the same saving. Checked by the probe call "
        "before the run: a free-text answer it finds cut where the sizing saved room is "
        "asked again with the rooms from before the saving, and the run goes on with them. "
        "Pins it, out of the settings search: every setting it tries is sent with this room.",
    ),
    target_effort: str | None = typer.Option(
        None,
        "--target-effort",
        help="Prompt runs only: how hard the model under test thinks before it answers: "
        "none | low | medium | high | xhigh | max. none turns thinking off and forces the "
        "answer tool where the model allows; any other level lets it think first, at that "
        "effort. Each model takes the levels its provider's own record lists: Claude's "
        "Models API, OpenAI's model page, Groq's and Together's reasoning pages, DeepSeek's "
        "model list, Ollama's /api/show. Default: the level the settings search chooses "
        "where one runs (under --tuning-budget on a paid model), starting from none, or "
        "the lowest level for a model that cannot stop thinking; with no search, that "
        "starting level. Pins it, out of the settings search, which then does not run.",
    ),
    providers: str | None = typer.Option(
        None,
        "--providers",
        help="Prompt runs only: the providers this run may call as the model under test, "
        "comma separated (openai,groq). Replaces the list saved by `iterate setup` for "
        "this run. With no --target-model, --target-backend or --target-base-url the run "
        "picks its model among theirs, and each provider with a model to try gets training "
        "records; --target-backend narrows the pick to its one provider's models. A "
        "provider outside the list is never called, and its key is never looked up.",
    ),
    allow_free_text: bool = typer.Option(
        False,
        "--allow-free-text",
        help="Prompt runs only: score a free-text answer column on EXACT string "
        "matches. Off by default because a correct answer worded differently scores "
        "as wrong, which produces a confident and meaningless zero.",
    ),
    loop_holdout: int = typer.Option(
        0,
        "--loop-holdout",
        min=0,
        help="Prompt runs only: score every candidate on only this many holdout records "
        "during the search, the same records every time, and re-score the winner on the "
        "whole holdout at the end. Leave it out (or pass 0) and every candidate is judged "
        "on the whole holdout, with no re-score.",
    ),
    average: str | None = typer.Option(
        None,
        "--average",
        help="Averaging for f1, precision, recall and jaccard: binary | micro | macro | weighted. "
        "Default adapts to the target (binary on two classes, macro otherwise).",
    ),
    research: bool = typer.Option(
        True,
        "--research/--no-research",
        help="Ground briefs in retrievable literature (OpenAlex + arXiv, no API key). "
        "Cached on disk. The searches are written from the names of your columns and labels (on "
        "photos, of your classes) and the words of --task; --no-research sends none.",
    ),
    critique: bool = typer.Option(
        True,
        "--critique/--no-critique",
        help="Review each experiment for leakage and for gains that look like luck. "
        "A proven leak stops that experiment banking as the run's best.",
    ),
    baseline: float | None = typer.Option(
        None,
        "--baseline",
        help="Your reported baseline score (sanity check). Needs --spec and --source.",
    ),
    source: Path | None = typer.Option(
        None,
        "--source",
        help="md / txt / .py / .ipynb describing the user's approach (read as TEXT, never "
        "executed). Needs --spec: a normal run does not read it.",
        exists=True,
        dir_okay=False,
    ),
    backend: str | None = typer.Option(
        None, "--backend", help="ollama | openai-compatible (or aliases: groq, together, …)"
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="The model that runs the loop. Omitted, the one `iterate setup` saved for this "
        "backend, else ITERATE_MODEL, else on Ollama qwen3:14b, or gemma4:12b where Ollama has "
        "that one and not qwen3:14b; no other backend has a default.",
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Override the harness backend's base URL."
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", help="Override the harness backend's API key."
    ),
    think: bool = typer.Option(
        False,
        "--think/--no-think",
        help="Enable thinking mode for the CODING agent (ollama only; slower per call). "
        "The supervisor always runs with thinking off — its reply must be a single "
        "tool call, and a long thinking trace crowds that call out.",
    ),
    code: bool = typer.Option(
        True,
        "--code/--spec",
        help="Agent WRITES model code (default), or picks an allow-listed estimator (--spec).",
    ),
    compute: str | None = typer.Option(
        None, "--compute", help="Where generated code runs: local (default) | e2b."
    ),
    install: bool | None = typer.Option(
        None,
        "--install/--no-install",
        help="Let iterate install packages a session imports (local; e2b always installs in "
        "its sandbox), and the library a run needs to call its model under test "
        "(Anthropic's, for Claude). Cells never install, and on local runs torch and "
        "torchvision never change mid-run.",
    ),
    max_iterations: int = typer.Option(
        10, "--max-iterations", min=1, help="Hard cap on experiments."
    ),
    patience: int = typer.Option(
        3, "--patience", min=1, help="Stop after N consecutive non-improvements."
    ),
    until: str | None = typer.Option(
        None,
        "--until",
        help='Wall-clock deadline, e.g. "30m" or "2h", counted from the first try.',
    ),
    fresh: bool = typer.Option(
        False,
        "--fresh",
        help="Archive the existing memory db and start a new chapter with the factory default baseline.",
    ),
    memory_path: Path | None = typer.Option(None, "--memory", help="Override the memory db path."),
    requests_per_hour: int = typer.Option(
        1000,
        "--requests-per-hour",
        min=1,
        help="How many predictions an hour the winner will serve. Prices the winner at the "
        "end of the run: the cheapest machine or API that serves that rate, and the "
        "monthly cost, with where each number came from.",
    ),
    cloud: str | None = typer.Option(
        None,
        "--cloud",
        help="The cloud a self-hosted winner (a table, an image or an Ollama model) is "
        "priced on: aws | gcp | azure, or all to compare every cloud for this run. Omitted, "
        "the cloud `iterate setup` saved; with none saved, the run compares AWS and GCP and "
        "shows the cheapest first. An API model is priced per token, on no cloud.",
    ),
    region: str | None = typer.Option(
        None,
        "--region",
        help="The cloud region the prices are for, on --cloud or the cloud setup saved. "
        "Defaults: the region setup saved with that cloud, else us-east-1, us-central1, "
        "eastus.",
    ),
    serving_budget: float | None = typer.Option(
        None,
        "--serving-budget",
        help="Dollars a month you can spend serving the winner at --requests-per-hour. A "
        "hard wall, not a weight on the score: a model that costs more to serve is "
        "never banked or recommended, and on an image run never briefed either; among "
        "the models that fit, the best score wins. Refused before the run starts when "
        'even the baseline is over it. Type "budget $80" or "no budget" mid-run to move it.',
    ),
    tuning_budget: float | None = typer.Option(
        None,
        "--tuning-budget",
        help="Dollars this run may spend calling the model under test: the probe, the "
        "baseline, the look at what the starting prompt gets wrong, every rank, check and "
        "submit, and the winner's re-score with "
        "--loop-holdout, not the harness. When "
        "what is left cannot pay for another experiment, a run on a terminal waits for "
        '"tuning $N" to raise it, and one with no one to ask ends with its best so far. A '
        "paid API whose price page lists the model only.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help=(
            "Where to save the best model. Default: .iterate/runs/<run_id>/best_model.joblib "
            "for a table run, .iterate/runs/<run_id>/best_model.pt for an image run"
        ),
    ),
    notebooks: str = typer.Option(
        "best",
        "--notebooks",
        help=(
            "Runnable .ipynb deliverable: best (the winner, and a try that a bar kept from "
            "winning) | all (one per experiment) | none. Saved under .iterate/runs/<run_id>/ "
            "(best.ipynb, thrown-out.ipynb, and eval_builder.ipynb with what the Eval Builder ran; "
            "all → notebooks/)."
        ),
    ),
    int8_copy: bool = typer.Option(
        True,
        "--int8/--no-int8",
        help="Image runs: once the winner is saved, make an int8 copy of a fit() resnet18 or "
        "resnet50 winner on the CPU. It is kept beside best_model.pt as best_model.int8.pt "
        "when its holdout score is under fp32's on the same CPU by no more than a quarter of "
        "fp32's distance from a perfect score (a quarter of its errors, on accuracy), and "
        "never by more than one point, judged on the run's own metric when higher is better "
        "and on accuracy when the run is scored on a loss such as log_loss. It runs on the "
        "CPU only and is priced as fp32. A copy that breaks a bar of the run is not kept. "
        "--no-int8 skips it.",
    ),
    plain: bool = typer.Option(
        False,
        "--plain",
        help=(
            "Plain terminal output instead of the interactive UI (log pane + input box). "
            "Chat still works on a terminal: type a line and press Enter. Non-tty runs "
            "are always plain and non-interactive."
        ),
    ),
) -> None:
    """Run the agent on a table, an LLM prompt or a folder of images."""
    passes: _Passes = ctx.obj
    # Needs only the flags, so it comes before a saved install or the setup can run.
    said, data, link = _the_line(words, data, own_split=train is not None or holdout is not None)
    if said and task is not None:
        raise typer.BadParameter(
            f"--task is the line of a prompt run, so {said!r} is one too many. Put all you want to "
            "say into --task"
        )
    if code and (source is not None or baseline is not None):
        raise typer.BadParameter(
            "--source and --baseline work only with --spec (one table, passed with --data): a "
            "normal run writes its own code from the data and does not read a --source file. "
            "Drop them, or add --spec. --fresh starts a new run memory"
        )
    # An install saved by the last run may move numpy, pandas or scikit-learn, which
    # this process must not have loaded yet.
    passes.once("packages", lambda: _install_saved_packages(install=install, compute=compute))
    # Heavy imports live here, not at module top, so `iterate version`/`--help`
    # don't pay the pandas + scikit-learn import cost.
    from iterate.adapters.compute.kernel import E2BKernel, LocalKernel
    from iterate.adapters.compute.local import LocalExecutor
    from iterate.adapters.data.tabular import with_smaller_holdout
    from iterate.core import codegen, operating
    from iterate.core.agent_loop import run_supervised
    from iterate.core.coder import CodingAgent
    from iterate.core.critic import Critic
    from iterate.core.memory import SqliteMemory, cannot_keep
    from iterate.core.orchestrator import NO_ANSWER, Orchestrator
    from iterate.core.prompt_runtime import TUNING_RUN_ENV
    from iterate.core.prompting import with_task
    from iterate.core.proposer import Proposer, summarize_dataset
    from iterate.core.reconstructor import Reconstructor
    from iterate.core.researcher import Researcher
    from iterate.core.scoring import direction as metric_direction
    from iterate.core.scoring import task_for_metric as metric_task
    from iterate.core.summarizer import Summarizer
    from iterate.core.supervisor import Supervisor
    from iterate.core.terminator import default_terminator
    from iterate.llm.factory import (
        NO_KEY,
        NOBODY_NAMED,
        TESTED_ON,
        NoSuchModel,
        build_client,
        harness_refusal,
    )
    from iterate.targets.model import ModelTarget

    # ─── One input split here, or two inputs the user split ────────────────
    one_input = data is not None or link is not None
    if not one_input and (train is None or holdout is None):
        raise typer.BadParameter(
            "name your file, as in: iterate run churn.csv. --data churn.csv does the same, and "
            "the link to a dataset on Kaggle can stand in its place. For a split you made "
            "yourself pass both --train and --holdout"
        )
    if one_input and (train is not None or holdout is not None):
        raise typer.BadParameter(
            "--data is split here; --train and --holdout are your own split. Pass one "
            "form, not both"
        )
    if train is not None and holdout is not None and train.resolve() == holdout.resolve():
        raise typer.BadParameter("--train and --holdout are the same file")

    given = [p for p in (data, train, holdout) if p is not None]
    folders = [p for p in given if p.is_dir()]
    # A folder pair on --spec gets the image refusal below, which says what --spec is.
    if not one_input and not code and not folders:
        raise typer.BadParameter(
            "--train and --holdout are not supported on the --spec fast lane; pass --data"
        )
    if folders and len(folders) != len(given):
        raise typer.BadParameter("give folders for every input, or files for every input")
    if link is None:
        _refuse_labels_for_tables(folders, labels, key)
    if folders:
        _refuse_for_a_folder(drop=drop, split_by=split_by)
    if folders and said:
        raise typer.BadParameter(
            f"the labels of a folder are found for you, so a line is not read. Leave {said!r} out"
        )

    _clouds_in_use(cloud, region)
    if serving_budget is not None and serving_budget <= 0:
        raise typer.BadParameter(
            f"--serving-budget is dollars a month above zero, got {serving_budget:g}"
        )
    if tuning_budget is not None and not (math.isfinite(tuning_budget) and tuning_budget > 0):
        raise typer.BadParameter(f"--tuning-budget is dollars above zero, got {tuning_budget:g}")
    if tuning_budget is not None and task is None:
        raise typer.BadParameter(
            "--tuning-budget counts calls to the model under test, which only a prompt run "
            "(--task) has"
        )
    if (target_max_tokens is not None or target_effort is not None) and task is None:
        raise typer.BadParameter(
            "--target-max-tokens and --target-effort set the calls to the model under test, "
            "which only a prompt run (--task) has"
        )
    if target_effort is not None:
        from iterate.core.call_settings import EFFORTS

        target_effort = target_effort.strip().lower()
        if target_effort not in EFFORTS:
            raise typer.BadParameter(
                f"--target-effort is one of {' | '.join(EFFORTS)}, got {target_effort!r}"
            )
    deadline_seconds = _parse_duration(until) if until is not None else None

    # ─── First run with no saved config? Offer the setup wizard. ───────────
    _offer_setup_on_a_first_run()

    cfg = _saved_config()
    # Read again after the wizard, which may have saved a cloud.
    priced_on = _clouds_in_use(cloud, region)
    clouds, region = priced_on.clouds, priced_on.region

    # ─── Resolve: explicit flag > saved config > built-in default ──────────
    backend_saved = backend is None and bool(cfg.get("backend"))
    backend = backend or cfg.get("backend") or "ollama"
    saved_harness = _saved_for(backend, base_url, cfg)
    named_by = _named_by(model, saved_harness)
    model = model or saved_harness.get("model")
    base_url = base_url or saved_harness.get("base_url")
    if backend == "ollama" and base_url:
        base_url = as_ollama_reads_it(str(base_url))
    compute = (compute or cfg.get("compute") or "local").lower()
    install = install if install is not None else bool(cfg.get("install", False))
    if compute not in ("local", "e2b"):
        raise typer.BadParameter(f"--compute must be 'local' or 'e2b', got {compute!r}")
    _check_harness(backend, saved=backend_saved)
    notebooks = notebooks.lower()
    if notebooks not in ("best", "all", "none"):
        raise typer.BadParameter(f"--notebooks must be best | all | none, got {notebooks!r}")

    # ─── Cloud backend? API key required wherever a client is built. ───────
    settings = get_settings()
    # Before any call is paid for: a run that can keep no try would end at its first one.
    resolved_memory_path = memory_path or Path(settings.iterate_memory_db)
    if cannot := cannot_keep(resolved_memory_path, anew=fresh or source is not None):
        raise typer.BadParameter(
            f"this run could not keep its tries in {resolved_memory_path}: {cannot}. "
            "--memory FILE keeps them in another file"
        )
    harness_address = _harness_address(backend, base_url, settings)
    key_from = "--api-key"
    if backend != "ollama" and not api_key:
        api_key, key_from = _harness_key(backend, harness_address, saved_harness, settings)

    def _need_key() -> None:
        if backend != "ollama" and not api_key:
            raise typer.BadParameter(_no_harness_key(backend, harness_address, cfg, saved_harness))

    # ─── Everything that needs no data, before anything is written ─────────
    # A folder is known to be images from its shape alone, so its refusals come
    # before the link copies a file or an install downloads a gigabyte.
    if folders:
        _refuse_for_images(compute=compute, task=task, code=code)
    if task is not None and not code:
        raise typer.BadParameter(
            "--spec picks a table estimator from a fixed list, and a prompt run writes and "
            "scores prompts. Drop --spec"
        )
    if baseline is not None and source is None:
        raise typer.BadParameter("--baseline requires --source")
    metric, average = _checked_names(metric, average)
    labels_as = _checked_labels_as(labels_as, metric)
    _need_key()
    running = _harness_model(backend, harness_address, model, settings)
    if running is None:
        raise typer.BadParameter(_no_harness_model(backend, cfg, saved_harness, settings))
    # Above every install this run asks for, the link and the paid calls.
    runs_the_loop = functools.partial(
        harness_refusal, backend, base_url=harness_address, api_key=api_key, key_from=key_from
    )
    if "model" in passes.done:
        model = passes.done["model"]
    elif refusal := runs_the_loop(model=running, named_by=named_by):
        # The quick start has people pull the model every release is tested on, not the default.
        another_may_do = named_by == NOBODY_NAMED and isinstance(refusal, NoSuchModel)
        if not another_may_do or runs_the_loop(model=TESTED_ON):
            raise typer.BadParameter(refusal)
        _dim(
            f"no model was named and Ollama does not have {running}, so {TESTED_ON} runs the "
            "loop; --model or `iterate setup` names another"
        )
        model = running = TESTED_ON
    elif model is None and not settings.iterate_model.strip():
        model = running
    passes.done["model"] = model
    under_test: Provider | None = None
    under_test_model = ""
    settled: UnderTest | None = None
    if task is not None and target_model is not None and "," in target_model:
        target_model = _one_or_several(target_model)
    named_by_flags = any(f is not None for f in (target_model, target_backend, target_base_url))
    screen_names = _screen_names(
        task=task,
        target_model=target_model,
        target_backend=target_backend,
        target_base_url=target_base_url,
        providers=providers,
    )
    screen_from: _ScreenFrom | None = None
    if screen_names is not None:
        screen_from = passes.once(
            "providers",
            functools.partial(
                _screen_providers,
                names=screen_names,
                target_backend=target_backend,
                target_base_url=target_base_url,
                providers=providers,
                compute=compute,
                install=install,
                settings=settings,
                backend=backend,
                base_url=base_url,
            ),
        )
    elif task is not None:
        settled = passes.once(
            "under test",
            functools.partial(
                _model_under_test,
                backend=backend,
                model=model,
                base_url=base_url,
                target_backend=target_backend,
                target_model=target_model,
                target_base_url=target_base_url,
                providers=providers,
                compute=compute,
                install=install,
                settings=settings,
            ),
        )
        assert settled is not None
        under_test, under_test_model = settled.provider, settled.model
        target_backend = settled.backend
    elif providers is not None or target_base_url is not None:
        raise typer.BadParameter(
            "--providers and --target-base-url describe the model under test of a prompt "
            "run; this run has no --task"
        )
    linked_task: str | None = None
    # Every harness call is counted from here on, by the role whose object made it: the
    # Linker can call before the memory db and the harness's price are known.
    tally: OperatingTally = passes.once(
        "tally",
        lambda: operating.OperatingTally(
            operating.Harness.of(backend, str(model or ""), harness_address)
        ),
    )
    passes.once("closes", lambda: ctx.call_on_close(tally.close))

    # Interactivity needs FOREGROUND tty ownership: a backgrounded job reading its tty gets
    # SIGTTIN and the whole process is suspended.
    interactive_tty = _stdin_owns_tty()
    asks = interactive_tty and sys.stdout.isatty() and not yes

    # ─── e2b compute? API key required. ────────────────────────────────────
    e2b_api_key = cfg.get("e2b_api_key") or settings.e2b_api_key
    if compute == "e2b" and not e2b_api_key:
        raise typer.BadParameter(
            "--compute e2b needs an E2B API key: run 'iterate setup' or set E2B_API_KEY "
            "(get a free key at e2b.dev)."
        )

    # ─── A link is downloaded, and turns into a table or into a folder ─────
    brought: Picked | None = None
    table = labels
    if link is not None:

        def takes(photos: bool) -> None:
            """Refuse, before the download where that can be, what no run on photos takes, or on a
            table."""
            if not photos:
                return _refuse_labels_for_tables((), labels, key)
            _refuse_for_a_folder(drop=drop, split_by=split_by)
            _refuse_for_images(compute=compute, task=task, code=code)
            _refuse_without_labels(labels, key, target)
            _refuse_without_torch(install)

        # Once: a run that the user corrects starts over, and neither downloads nor asks again.
        brought = passes.once(
            "kaggle",
            functools.partial(
                _from_kaggle,
                ctx,
                link,
                said,
                labels=labels,
                key=key,
                target=target,
                asks=asks,
                spec=not code,
                takes=takes,
            ),
        )
        assert brought is not None
        data, train, holdout = brought.data, brought.train, brought.holdout
        table = brought.labels or labels
        given = [p for p in (data, train, holdout) if p is not None]
        folders = [p for p in given if p.is_dir()]

    # ─── A folder of images is linked first and shown before anything runs ──
    # Rules alone where they can prove it; the Linker only where they could not,
    # so linking a rules-only folder calls no model.
    if folders:
        _refuse_without_torch(install)

        from iterate.core.linker import Linker

        def _make_linker() -> Linker:
            _need_key()
            return Linker(
                operating.RoleClient(
                    build_client(backend, model=model, base_url=base_url, api_key=api_key),
                    operating.LINKER,
                    tally,
                )
            )

        try:
            ws = _link_folder(
                data=data,
                train=train,
                holdout=holdout,
                labels=table,
                key=key,
                target=target,
                yes=yes,
                make_linker=_make_linker,
                labels_as=labels_as,
                metric=metric,
                average=average,
                before_copy=lambda: _ensure_torch(install),
                always_ask=link is not None and labels is None,
            )
        except typer.BadParameter as refused:
            if link is None or data is None:
                raise
            from iterate.adapters.data.kaggle import unpacked_in
            from iterate.adapters.data.laid_out import files_in

            its = unpacked_in(data.resolve())
            _say_where_it_lies(link, its, files_in(its))
            why = refused.message.replace(str(data.resolve()), its.name)
            raise typer.BadParameter(why) from None
        # The linker's plan decided the task; re-reading numbered class folders as a
        # frame would lose it.
        linked_task = json.loads(ws.plan_file.read_text(encoding="utf-8"))["plan"]["task"]
        data, train, holdout, target = None, ws.train_csv, ws.holdout_csv, "label"

    tally.set_memory_path(resolved_memory_path)

    # The TUI installs its own log handler; a stdout handler would vanish into the
    # alternate screen.
    use_tui = code and not plain and interactive_tty and sys.stdout.isatty()
    if not use_tui:
        _configure_logging()

    def clients() -> tuple[Any, Any]:
        """The harness's client and the coder's, the price of their calls known."""
        # Two clients on purpose: thinking applies to the CODER only. The supervisor
        # (and every other tool-only role) must answer with a single structured tool
        # call, and a thinking trace eats the reply budget before the call is emitted.
        # Observed live: every supervisor turn failed with "no plan" under thinking.
        client = build_client(backend, model=model, base_url=base_url, api_key=api_key)
        coder_client = (
            build_client(backend, model=model, base_url=base_url, api_key=api_key, think=True)
            if think
            else client
        )
        price, price_line = operating.harness_price(backend, client.model, harness_address)
        if price_line is not None:
            _dim(price_line)
        # build_client hands --think to Ollama alone; on any other backend the flag changes
        # nothing.
        coder_thinks = think and backend == "ollama"
        tally.set_harness(
            operating.Harness.of(
                backend,
                client.model,
                harness_address,
                price=price,
                think=coder_thinks,
                coder_model=coder_client.model if coder_thinks else None,
            )
        )
        return client, coder_client

    def picks(seen: Sequence[Column]) -> tuple[str, str] | None:
        """The column the Eval Builder would predict, and why."""
        client, _ = passes.once("clients", clients)
        passes.builder = _eval_builder(client, tally, protected=None)
        return None if passes.builder is None else passes.builder.pick(task or said, seen)

    # ─── What it predicts and what it leaves out ───────────────────────────
    answer_cache = (Path(settings.iterate_runs_dir).parent / "prompt-answers.db").resolve()
    load = functools.partial(
        _load,
        data=data,
        train=train,
        holdout=holdout,
        metric=metric,
        average=average,
        task=task,
        linked_task=linked_task,
        folders=bool(folders),
        code=code,
        compute=compute,
        install=install,
        allow_free_text=allow_free_text,
        loop_holdout=loop_holdout,
        prompt_file=prompt_file,
    )

    @functools.cache
    def cannot_have(new: Choice, metric: str | None = metric) -> str:
        """Why no run can have these columns, "" where one can."""
        try:
            _checked_labels_as(new.labels_as, metric)
            load(target=new.target, drop=new.drop, labels_as=new.labels_as, split_by=new.split_by)
        except typer.BadParameter as refused:
            return refused.message
        return ""

    columns = passes.columns
    if columns is None and not folders:
        with _no_run_is_said(passes):
            columns = _settle_columns(
                ctx,
                given,
                target=target,
                drop=drop,
                labels_as=labels_as,
                split_by=_one_split(split_by, target, task, train) if split_by else None,
                said=said,
                task=task,
                prompt_file=prompt_file,
                asks=asks,
                data=data,
                link=link,
                brought=brought,
                memory=None if fresh or source is not None else resolved_memory_path,
                answers=answer_cache,
                photos=code and task is None and compute == "local",
                install=install,
                numbers=metric is not None and metric_task(metric) == "regression",
                cannot=cannot_have,
                picks=picks,
            )
    if columns is not None:
        target, labels_as = columns.choice.target, columns.choice.labels_as
    assert target is not None
    left_out = () if columns is None else columns.choice.drop
    held_by = "" if columns is None else columns.choice.split_by

    # ─── Load data ─────────────────────────────────────────────────────────
    from pandas.api.types import is_numeric_dtype

    from iterate.adapters.data.tabular import describe_target
    from iterate.core import noticed
    from iterate.core import setup as run_setup_mod

    named_task = metric_task(metric) if metric is not None else None
    picked = metric is not None and " of " in metric
    loaded = load(target=target, drop=left_out, labels_as=labels_as, split_by=held_by)
    if columns is not None:
        columns, loaded = _without_the_answer(
            columns, loaded, load, prompt_file=prompt_file, asks=asks
        )
        left_out = columns.choice.drop
    dataset, found, metric = loaded.dataset, loaded.found, loaded.metric
    a_table, free_text = loaded.a_table, loaded.free_text
    if a_table:
        told = noticed.of_the_split(dataset, sessions=code), noticed.fact(dataset)
        dataset = dataclasses.replace(dataset, facts=(*dataset.facts, *filter(None, told)))
    as_labels = a_table and dataset.task == "classification"
    scored_in_loop = loop_holdout if task is not None else 0
    if not folders and data is None:
        console.print(
            f"[dim]your split: {dataset.n_train} train rows, {dataset.n_test} holdout rows, "
            "sealed as given[/dim]"
        )
    if found is not None and not folders:
        # A CSV of image paths only reads as images once it is loaded.
        if columns is not None and not columns.settled and not _torch_is_in():
            # The usual question comes behind the install, and nothing is installed without a yes.
            with _no_run_is_said(passes):
                columns = _yes_to_columns(columns, dataset.task, passes.kept)
            columns, passes.agreed = dataclasses.replace(columns, settled=True), True
        _ensure_torch(install)
    if labels_as is not None:
        how = describe_target(dataset.train_target)
        line = (
            f"labels read as {labels_as} ({how}), from --labels-as"
            if found is not None
            else f"target {target!r} read as {dataset.task} ({how}), from --labels-as"
        )
        if linked_task is not None and linked_task != dataset.task:
            other = "numbers" if labels_as == "classes" else "classes"
            line += f", where the link read them as {other}"
        _dim(line)
    elif named_task is None:
        how = describe_target(dataset.train_target)
        _dim(
            f"labels read as {'classes' if dataset.task == 'classification' else 'numbers'} ({how})"
            if found is not None
            else f"target {target!r} read as {dataset.task} ({how}); pass --metric to override"
        )
    elif linked_task is not None and named_task != linked_task:
        _dim(
            f"--metric {metric} reads the labels as {named_task}, where the link read them as "
            f"{linked_task}"
        )
    if as_labels and not picked and is_numeric_dtype(dataset.test_target):
        new = int((~dataset.test_target.isin(dataset.train_target)).sum())
        if new * 2 > dataset.n_test:
            console.print(
                f"{new:,} of the {dataset.n_test:,} holdout rows have a {target!r} no training "
                f"row has, so no try can get them right; {_for_a_number(metric, labels_as)}",
                style="yellow",
                markup=False,
                highlight=False,
            )
    prepared = (
        _prepare_image_run(dataset, metric=metric, average=average) if found is not None else None
    )
    if prepared is not None:
        dataset = prepared.dataset
    sample: _Sample | None = None
    if task is not None:
        # The sample every prompt is ranked on, drawn and checked: free, so before any price is
        # read or call made.
        sample = _draw_sample(dataset, metric=metric)
    in_loop = min(loop_holdout, dataset.n_test) if loop_holdout else dataset.n_test
    free_screen: _FreeScreen | None = None
    if screen_from is not None:
        assert task is not None
        assert sample is not None
        free_screen = _screen_free(
            dataset,
            screen=screen_from,
            sample=sample,
            task=task,
            prompt_file=prompt_file,
            metric=metric,
            max_tokens=target_max_tokens,
            effort=target_effort,
            serving_budget=serving_budget,
            tuning_budget=tuning_budget,
            requests_per_hour=requests_per_hour,
            clouds=clouds,
            region=region,
            in_loop=in_loop,
            cache_path=answer_cache,
            max_iterations=max_iterations,
            patience=patience,
        )

    # ─── The serving budget as a wall: the baseline itself has to fit ──────
    # Built here because the refusal below needs it, and kept for the loop and the end
    # of the run: one table whose machine rows are read again when a refresh lands, and
    # the winner's serving line priced on the rows the wall held it against. Above the
    # archive and the folder, like every other refusal.
    from iterate.core import serving as serving_mod

    wall_family = "vision" if prepared is not None else "prompt" if task is not None else "tabular"
    wall_provider = (
        under_test.name if under_test is not None else serving_mod.provider_for(backend, base_url)
    )
    wall_model = under_test_model
    wall_prompt_chars = _prompt_chars(task, prompt_file)
    live_price, no_live_price = passes.once(
        "price", lambda: _live_price(under_test, under_test_model, task=task)
    )
    live_tiers = _live_tiers(under_test, under_test_model, priced=live_price is not None)
    if serving_budget is not None and no_live_price is not None and under_test is not None:
        raise typer.BadParameter(
            f"no live price for {under_test_model} on {under_test.name}: {no_live_price}. "
            "--serving-budget cannot price a prompt run without one. "
            + _no_price_remedy(no_live_price, "--serving-budget")
        )
    asking: _Asking | None = None
    if task is not None and free_screen is None:
        # Settled with the task above.
        assert under_test is not None
        assert settled is not None
        thinks, unread = _pinned_thinks(settled, effort=target_effort, named=named_by_flags)
        asking = _settle_asking(
            dataset,
            under_test=under_test,
            backend=target_backend or backend,
            model=under_test_model,
            task=task,
            prompt_file=prompt_file,
            metric=metric,
            max_tokens=target_max_tokens,
            effort=target_effort,
            card=settled.card,
            thinks=thinks,
        )
        asking = dataclasses.replace(asking, unread=unread)
        console.print(f"[dim]{escape(_under_test_line(settled))}[/dim]")
        if not named_by_flags and settled.listed is None:
            _dim(
                "to let iterate pick the model, allow providers with `iterate setup` or pass "
                "--providers"
            )
        _dim(_settings_line(asking))
        if (said_cap := _cap_line(asking)) is not None:
            _dim(said_cap)
    wall = _build_wall(
        family=wall_family,
        budget=serving_budget,
        requests_per_hour=requests_per_hour,
        clouds=clouds,
        region=region,
        n_features=len(dataset.features),
        provider=wall_provider,
        model=wall_model,
        prompt_chars=wall_prompt_chars,
        api_row=live_price,
    )
    # A prompt's baseline is priced once the probe has measured it; before any call, a
    # pinned one is held only to the floor a run that picks is held to.
    if wall.budget is not None and asking is not None:
        _refuse_under_floor(
            wall,
            provider=wall_provider,
            model=wall_model,
            prompt=asking.prompt,
            typical=_typical_record(_Records.of(dataset, asking, in_loop)),
        )
    if wall.budget is not None and wall_family != "prompt":
        _refuse_over_budget(
            wall,
            family=wall_family,
            image_size=min(_baseline_image_size(), prepared.image_size) if prepared else None,
            task_kind=dataset.task,
            n_features=len(dataset.features),
            provider=wall_provider,
            model=wall_model,
            prompt_chars=wall_prompt_chars,
        )

    # ─── The tuning spend: priced before a prompt run spends anything ──────
    # The answer cache's path is ABSOLUTE: the kernel reads it from meta.json in its own
    # temp working directory, where a relative path would resolve to a throwaway cache.
    tuning_plan: _TuningPlan | None = None
    if task is not None and free_screen is None:
        assert under_test is not None  # settled with the task above
        tuning_plan = _tuning_price(
            under_test,
            model=under_test_model,
            prices=wall.prices,
            budget=tuning_budget,
            no_live_price=no_live_price,
            tiers=live_tiers,
        )

    # ─── The metric, chosen above the archive ──────────────────────────────
    # A prompt run's Researcher picks it before anything is paid or written, so every
    # refusal the metric can earn comes before the archive and the folder.
    data_summary = prepared.profile.render() if prepared is not None else summarize_dataset(dataset)
    data_summary = with_task(task, data_summary)
    if sample is not None:
        # The Supervisor briefs few-shot from EXAMPLES, so it is told when there are none.
        pool = dataset.n_train - sample.check
        data_summary += (
            f"\nFew-shot pool: EXAMPLES, {pool:,} training rows that are never measured."
            if pool > 0
            else "\nFew-shot pool: none. Every training row can be measured, so EXAMPLES "
            "has no rows."
        )
    client, coder_client = passes.once("clients", clients)
    run_setup = None
    judge: Judge | None = None
    builder: _Builder | None = None
    # What no cell may open: the Eval Builder's before the first try, and a session's.
    protected = (
        Path(settings.iterate_runs_dir).parent.resolve(),
        resolved_memory_path.resolve(),
        *(p.resolve() for p in given),
        *((labels.resolve(),) if labels is not None else ()),
    )
    # Python only on a table: elsewhere no model has answered a row the agent could look at.
    with_python = a_table and code and compute == "local"
    if with_python:
        passes.once("cells", _say_what_cells_open)
    builder = _eval_builder(client, tally, protected=protected if with_python else None)
    if builder is not None and passes.builder is not None:
        builder.goes_on_from(passes.builder)
    passes.builder, passes.asking, passes.columns = builder, True, columns

    def agreed(now: _Columns) -> None:
        passes.columns, passes.agreed = now, True

    with _no_run_is_said(passes):
        judge = _settle_evals(
            # The rows the loop scores its tries on.
            with_smaller_holdout(dataset, scored_in_loop) if scored_in_loop else dataset,
            metric=metric,
            average=average,
            yes=yes,
            memory=None if fresh or source is not None else resolved_memory_path,
            builder=builder,
            task=task,
            photos=_photos_folder(given) if prepared is not None else None,
            columns=columns,
            files=given,
            # It is about the column that the competition asks for, and about no other one.
            kaggle=brought.judged
            if brought is not None and target in (brought.missing or (target,))
            else ("", ""),
            kept=passes.kept,
            agreed=agreed,
        )
    columns = passes.columns
    # What nobody was asked about is not kept as if the user had wanted every column.
    dropped, away = left_out if drop else None, None
    said_yes = False
    if columns is not None and columns.choice.columns:
        said_yes = columns.confirmed or passes.agreed
        if said_yes:
            dropped = columns.choice.drop
            # A yes in front came before anything was found to give the answer away.
            away = columns.to_remember(shown=passes.agreed)
    # A run of another kind splits by single rows whatever the user wants of a table.
    split_as = held_by if a_table and (split_by is not None or said_yes) else None
    if judge is not None:
        run_setup = run_setup_mod.resolve(dataset, explicit=judge.evals.main)
        if a_table and code:
            data_summary = summarize_dataset(dataset, _study_told(judge.look))
    if task is not None:
        if run_setup is None:
            run_setup = _resolve_setup(
                dataset=dataset,
                explicit=metric,
                data_summary=data_summary,
                client=operating.RoleClient(client, operating.SETUP, tally),
                enabled=research and metric is None,
                family="tabular",
                prompt=True,
                average=average,
            )
            if not free_text and (
                said := run_setup_mod.whose_number(
                    run_setup.metric, dataset, picked=picked, rows=scored_in_loop
                )
            ):
                console.print(said, style="dim", markup=False, highlight=False, soft_wrap=True)
        _refuse_prompt_answers(dataset, metric=run_setup.metric, allow_free_text=allow_free_text)

    # ─── The probe: the one call made before the archive ───────────────────
    # Nothing free is left to refuse. The run's spend opens first so the probe is
    # counted in it, and a run refused from here on leaves that row closed.
    run_token: str | None = None
    ledger: SpendLedger | None = None
    board: _Board | None = None
    settings_board: _SettingsBoard | None = None
    probed: ProbeTokens | None = None
    cached_first = 0
    probe_seconds: float | None = None
    measured_pass: _PassSize | None = None
    # The (model, setting) pairs the loop may switch between, the chosen one named.
    switch_pool: list[_Pair] = []
    pool_at = ""
    switch_hooks: _SwitchHooks | None = None
    switcher: Switcher | None = None
    if task is not None:
        assert sample is not None
        if free_screen is not None:
            chosen = _screen_paid(
                free_screen,
                ctx=ctx,
                sample=sample,
                cache_path=answer_cache,
                max_tokens=target_max_tokens,
                tuning_budget=tuning_budget,
                max_iterations=max_iterations,
                patience=patience,
                dataset=dataset,
                metric=run_setup.metric if run_setup is not None else str(metric),
                interactive=interactive_tty,
            )
            board, cached_first = chosen.board, chosen.cached_first
            settings_board, measured_pass = chosen.settings, chosen.measured
            settled, asking, tuning_plan = chosen.settled, chosen.asking, chosen.plan
            run_token, ledger, probe = chosen.run, chosen.ledger, chosen.probe
            switch_pool, pool_at = list(chosen.pool), chosen.pool_at
            under_test, under_test_model = settled.provider, settled.model
            target_backend = settled.backend
            wall_provider, wall_model = under_test.name, under_test_model
            wall = _build_wall(
                family=wall_family,
                budget=serving_budget,
                requests_per_hour=requests_per_hour,
                clouds=clouds,
                region=region,
                n_features=len(dataset.features),
                provider=wall_provider,
                model=wall_model,
                prompt_chars=wall_prompt_chars,
                api_row=chosen.plan.row,
                more_rows=[p.model.plan.row for p in switch_pool if p.model.plan.row is not None],
            )
            console.print(f"[dim]{escape(_under_test_line(settled))}[/dim]")
            _dim(_settings_line(asking))
            if (said_cap := _cap_line(asking)) is not None:
                _dim(said_cap)
        else:
            assert asking is not None
            assert tuning_plan is not None
            # The answer cache sits beside the run folders, in the folder kept out of git.
            _ignore_run_folder(Path(settings.iterate_runs_dir))
            run_token = uuid.uuid4().hex
            ledger = _open_tuning_ledger(
                answer_cache, run_token, tuning_plan, max_tokens=asking.settings.max_tokens
            )
            # A crash, an interrupt or an early exit unwinds through the command's
            # context; os._exit and an unhandled signal do not, and only the run's own
            # kernels hold the token that reads an open row.
            ctx.call_on_close(ledger.close)
            began = time.monotonic()
            probe = _probe_target(
                asking,
                sample,
                cache_path=answer_cache,
                run=run_token,
                plan=tuning_plan,
                ledger=ledger,
            )
            probe_seconds = time.monotonic() - began
        if probe.settings is not None:
            asking = dataclasses.replace(asking, settings=probe.settings)
        if probe.think_cap is not None:
            asking = dataclasses.replace(asking, think_cap=probe.think_cap)
        if free_screen is None and target_effort is None:
            pinned = _search_pinned(
                asking,
                probe,
                plan=tuning_plan,
                ledger=ledger,
                run=run_token,
                sample=sample,
                cache_path=answer_cache,
                dataset=dataset,
                metric=run_setup.metric if run_setup is not None else str(metric),
                wall=wall,
                in_loop=in_loop,
                max_iterations=max_iterations,
                patience=patience,
                seconds=probe_seconds if probe.tokens is not None else None,
            )
            if pinned is not None:
                asking, probe, cached_first, settings_board, measured_pass, switch_pool = pinned
                pool_at = switch_pool[0].name if switch_pool else ""
        probed = _probed(probe, asking)
        wall.facts_of = _facts_of(
            family=wall_family,
            n_features=len(dataset.features),
            provider=wall_provider,
            model=wall_model,
            prompt_chars=probed.prompt_chars if probed is not None else wall_prompt_chars,
            probe=probe.served or probed,
        )
        tuning_plan = _tuning_estimate(
            dataset,
            plan=tuning_plan,
            asking=asking,
            sample=sample,
            probe=probe,
            in_loop=in_loop,
            cache_path=answer_cache,
            max_iterations=max_iterations,
            patience=patience,
            ledger=ledger,
            cached_first=cached_first,
            measured=measured_pass,
            switches=(
                (
                    len(switch_pool),
                    _switch_calls(
                        dataset,
                        metric=run_setup.metric if run_setup is not None else str(metric),
                        in_loop=in_loop,
                    ),
                )
                if len(switch_pool) > 1
                else None
            ),
            paid_pool=any(pair.model.paid for pair in switch_pool),
        )
        _plan_tuning_ledger(
            ledger,
            tuning_plan,
            loop_calls=in_loop,
            in_factor=measured_pass.in_factor if measured_pass is not None else probe.in_factor,
            probe_cost=probe.cost,
        )
        if wall.budget is not None:
            try:
                _refuse_over_budget(
                    wall,
                    family=wall_family,
                    image_size=None,
                    task_kind=dataset.task,
                    n_features=len(dataset.features),
                    provider=wall_provider,
                    model=wall_model,
                    prompt_chars=wall_prompt_chars,
                    probe=probe.served or probed,
                )
            except typer.BadParameter as refused:
                _refuse_after_probe(ledger, f"{refused.message}. {probe.cost}")
        tally.set_tuning(run_token, answer_cache)

    # ─── New chapter? Archive the existing db. ─────────────────────────────
    # Any of --fresh, --source, --baseline+--source means "new chapter." Below every
    # refusal, so a run that cannot start leaves the memory it had.
    starting_new_chapter = fresh or source is not None
    if starting_new_chapter:
        archived = _archive_memory_db(resolved_memory_path)
        if archived is not None:
            console.print(
                f"[dim]memory: archived [/dim]{resolved_memory_path}[dim] → "
                f"[/dim]{archived.name}[dim]; starting fresh[/dim]"
            )

    # ─── The run folder, from here on ──────────────────────────────────────
    # Below every refusal, like the archive: a run that cannot start makes no folder.
    _ignore_run_folder(Path(settings.iterate_runs_dir))
    # A price list a day old is fetched while the run works, and priced from once it
    # lands: Azure's small one in a silent thread, GCP's and AWS's in a child process at
    # the lowest priority, with one line each, for a run that may serve a model on a
    # machine: an API model is priced on no cloud. Never blocks.
    from iterate.core import prices as prices_mod

    served_by = {wall_provider, *(pair.model.asking.under_test.name for pair in switch_pool)}
    if wall_family != "prompt" or "ollama" in served_by:
        if clouds is not None and "azure" in clouds:
            prices_mod.refresh_azure_in_background(region)
        prices_mod.refresh_aws_and_gcp_in_background(clouds, region, log=_dim)

    # ─── LLM clients + memory ──────────────────────────────────────────────
    # The metric is resolved BEFORE the target is built, since every role is
    # constructed around it, and then fixed for the run; a prompt run's above.
    if judge is not None and research and metric is None and not code:
        run_setup = _resolve_setup(
            dataset=dataset,
            explicit=None,
            data_summary=data_summary,
            client=operating.RoleClient(client, operating.SETUP, tally),
            enabled=True,
            settled=judge.evals.main,
        )
        _dim(f"starting model: {run_setup.starting_model}")
    if run_setup is None:
        run_setup = _resolve_setup(
            dataset=dataset,
            explicit=metric,
            data_summary=data_summary,
            client=operating.RoleClient(client, operating.SETUP, tally),
            enabled=research and metric is None,
            family="vision" if prepared is not None else "tabular",
            prompt=False,
            average=average,
        )
        if not free_text and (
            said := run_setup_mod.whose_number(run_setup.metric, dataset, picked=picked)
        ):
            console.print(said, style="dim", markup=False, highlight=False, soft_wrap=True)
    metric = run_setup.metric
    direction = metric_direction(metric)
    is_prompt_run = task is not None
    if is_prompt_run:
        # --loop-holdout opts into a slice: every candidate is judged on the same records,
        # and the winner is re-scored on the whole holdout once the loop ends.
        full_dataset = dataset
        dataset = with_smaller_holdout(dataset, loop_holdout) if loop_holdout else dataset
        if dataset.n_test < full_dataset.n_test:
            console.print(
                f"[dim]scoring candidates on {dataset.n_test} of "
                f"{full_dataset.n_test} holdout records; the winner is re-scored on "
                f"all {full_dataset.n_test} at the end[/dim]"
            )
        model_target = _build_prompt_target(
            dataset,
            metric=metric,
            average=average,
            task=str(task),
            prompt_file=prompt_file,
            backend=target_backend or backend,
            model=under_test_model,
            base_url=under_test.base_url if under_test is not None else None,
            # Always a key or the word for none, so the host's calls never reach into
            # the environment for one.
            api_key=(under_test.api_key or NO_KEY) if under_test is not None else None,
            cache_path=answer_cache,
            allow_free_text=allow_free_text,
            run=run_token,
            settings=asking.settings if asking is not None else None,
            settings_searched=(
                settings_board is not None
                and settings_board.stands is None
                and not settings_board.quiet
            ),
            name=_memory_name(
                under_test.name if under_test is not None else str(target_backend or backend),
                under_test_model,
                settled.card if settled is not None else None,
            ),
        )
    elif prepared is not None:
        model_target = _image_target(prepared, metric=metric, average=average)
    else:
        model_target = ModelTarget(dataset, metric=metric, average=average)
    # The prompt and image families hand the session their own meta.json. Read once, so
    # the copy delivered beside the notebook is the same object the kernel was started
    # with and cannot drift from it.
    family_meta = model_target.meta_json() if is_prompt_run or prepared is not None else None
    # The bytes a delivered session re-reads on Run All. Built from the dataset the loop
    # hands the coder, which for a prompt run is the smaller-holdout one it scored on.
    session_inputs: dict[str, bytes] | None = None
    if line := run_setup.render():
        _dim(line)
        # An image run's first model is fixed: the plain CNN baseline, never a proposal.
        if run_setup.starting_model and prepared is None:
            console.print(f"[dim]starting model: {run_setup.starting_model}[/dim]")
    run_record = _run_record(
        given,
        full_dataset if is_prompt_run else dataset,
        target=target,
        metric=metric,
        direction=direction,
        dropped=dropped,
        away=away,
        split_by=split_as,
    )

    # NOTE: the sqlite Memory is deliberately NOT constructed here. A sqlite
    # connection can only be used on the thread that created it, and in TUI mode
    # the supervised loop runs on a worker thread — each branch below constructs
    # its Memory on the thread that will actually use it.

    # ─── Terminator ────────────────────────────────────────────────────────
    experiment_stop = _experiment_stop(ledger, tuning_plan) if ledger is not None else None
    terminator = default_terminator(
        max_iterations=max_iterations,
        patience=patience,
        deadline_seconds=deadline_seconds,
        tuning=experiment_stop,
    )

    mode = "cell-by-cell" if code else "spec"
    _dim(
        f"\nRunning on {model_target.name}; target={target!r}, metric={metric}, "
        f"mode={mode}, compute={compute}\n"
    )
    if prepared is not None:
        from iterate.targets.dl import BASELINE, BASELINE_SIZE

        # Loaded before the loop: a typed stop reads it from sys.modules, never imports it.
        importlib.import_module("iterate.deliver.int8")
        console.print(
            f"[dim]the baseline runs first: a plain CNN trained from zero for {BASELINE.epochs} "
            f"epochs at {min(BASELINE_SIZE, prepared.image_size)} px, with no time limit[/dim]\n"
        )

    def _thrown_out_notebook(result: RunResult) -> Path | None:
        """The code of the highest try a bar kept from winning, where one did."""
        beat = _thrown_out(result, judge) if judge is not None else []
        if notebooks == "none" or not result.run_id or not beat:
            return None
        folder = Path(settings.iterate_runs_dir) / result.run_id
        inputs, best = _inputs_at(session_inputs, beat[0], switch_hooks), result.best
        if best is not None and inputs != _inputs_at(session_inputs, best, switch_hooks):
            # It asked another model than the best, whose files stand beside best.ipynb.
            folder /= "thrown-out"
        of = result.baseline.metrics
        return _save_thrown_out(
            beat[0],
            folder / THROWN_OUT,
            inputs=inputs,
            baseline_score=of.primary_value if of is not None else None,
            metric=metric,
            data_path=_absolute(data or train),
            holdout_path=_absolute(holdout) or None,
            target=str(target),
            data_task=dataset.task,
            drop=left_out,
            split=(held_by, dataset.owner),
        )

    def ran_first() -> Cells | None:
        """The Eval Builder's own Python, for the notebook of it."""
        return None if builder is None or notebooks == "none" else builder.cells

    # Set when the TUI hands back the loop's snapshot on a hard quit.
    hard_quit = False
    networks: saved_model.Networks | None = None
    # Set while a prompt run's winner is scored again, the one step after the loop that a stop
    # cuts, for the int8 step takes its own stops; and once the user asked for the end after the
    # loop was over, so that neither of the two is begun.
    rescoring, enough = threading.Event(), threading.Event()
    int8_deadline: float | None = None
    int8_on_stop: Callable[[], None] | None = None
    if code:
        session_inputs = codegen.build_inputs(dataset)
        if family_meta is not None:
            session_inputs[codegen.META_JSON] = family_meta
        # --until bounds the WHOLE run via the terminator; a session's budget is
        # kernel-execution seconds. Tool-only roles use the no-think client even
        # under --think, because thinking crowds out the call.
        if prepared is not None:
            supervisor_family = "vision"
        elif not is_prompt_run:
            supervisor_family = "tabular"
        else:
            from iterate.core.scoring import task_for_metric

            supervisor_family = (
                "prompt_scoring" if task_for_metric(metric) == "regression" else "prompt"
            )
        n_classes = int(dataset.train_target.nunique()) if not is_prompt_run else 0
        if prepared is not None and dataset.task == "regression":
            n_classes = 0
        role_family = "vision" if prepared is not None else "prompt" if is_prompt_run else "tabular"
        # Each role its own counted client, so a call is booked to the role that made it,
        # the Supervisor's answers to what the user types inside a session too.
        supervisor = Supervisor(
            operating.RoleClient(client, operating.SUPERVISOR, tally),
            metric=metric,
            family=supervisor_family,
            multiclass=n_classes > 2 and " of " not in metric,
            task=dataset.task,
            image_size=prepared.image_size if prepared is not None else None,
            image_width=prepared.profile.widths[1] if prepared is not None else None,
            outputs=n_classes or None,
            wall=wall,
        )
        summarizer = Summarizer(
            operating.RoleClient(client, operating.SUMMARIZER, tally), metric=metric
        )
        # Same no-think client as the other strict roles: the Researcher must emit
        # a single structured tool call, and a thinking trace crowds that out.
        # Cached beside the runs so a re-run on the same data pays nothing.
        critic_agent = (
            Critic(
                operating.RoleClient(client, operating.CRITIC, tally),
                metric=metric,
                direction=direction,
                family=role_family,
            )
            if critique
            else None
        )
        researcher = (
            Researcher(
                operating.RoleClient(client, operating.RESEARCHER, tally),
                metric=metric,
                direction=direction,
                family=role_family,
                cache_dir=Path(settings.iterate_runs_dir).parent / "research",
            )
            if research
            else None
        )
        # Ollama's window holds the coder's prompt and its reply: 1,500 tokens of it, or all the
        # coder may ask for where it thinks. The prompt counts as 2.9 characters a token.
        # On a table the coder may ask for no more than that: a cell is never as long, and a reply
        # that repeats itself runs on for as long as it may.
        context_budget, reply = 400_000, 4_096
        if backend == "ollama":
            reply = 4_096 if think else 1_500
            context_budget = int((settings.ollama_num_ctx - reply) * 2.9)

        # Interactive input: the TUI on a terminal, a stdin thread under --plain or
        # piped stdout, nothing when not a tty. Control words act immediately;
        # other messages wait for the next safe boundary.
        controller: RunController | None = None
        if interactive_tty:
            from iterate.core.interactive import RunController as _RunController

            controller = _RunController()
            if not use_tui:
                controller.bind_reply(_REPLIES.say)
                # If the run is later backgrounded (Ctrl-Z + bg), the listener's
                # tty read must fail with EIO (ending the thread quietly) instead
                # of SIGTTIN-stopping the whole process mid-run.
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(signal.SIGTTIN, signal.SIG_IGN)

                def _listen(ctrl: RunController = controller) -> None:
                    try:
                        for line in sys.stdin:
                            ctrl.submit_line(line)
                    except Exception:  # a dying listener must never touch the run
                        pass
                    finally:
                        ctrl.close_input()

                threading.Thread(target=_listen, daemon=True, name="iterate-chat").start()
                console.print(
                    "[dim]interactive: type anything, anytime — pause / resume work as plain "
                    "words, stop (or /stop) quits now; messages reach the agent at the next "
                    "safe point[/dim]"
                )

                def _stop_now(ctrl: RunController = controller, *, pressed: bool = False) -> None:
                    # A typed stop quits NOW but still shows the scoreboard:
                    # render whatever the loop finished, then leave. os._exit,
                    # deliberately — the main thread is blocked inside the loop
                    # and cannot be joined; notebooks + memory are already on
                    # disk, and orphaned kernels self-reap.
                    with contextlib.suppress(Exception):
                        # Read, never imported here: an image run loaded it before its
                        # loop, and no other run has an int8 step to stop or to mark as
                        # quitting.
                        int8_step = sys.modules.get("iterate.deliver.int8")
                        if (
                            prepared is not None
                            and int8_step is not None
                            and int8_step.stop_by_hand()
                        ):
                            # The int8 step ends as a stop by hand on the main thread,
                            # which then finishes the run: an os._exit here would race it.
                            return
                    if ctrl.over and not pressed and not rescoring.is_set():
                        # The run ends by itself, its table on the way.
                        enough.set()
                        return
                    if ledger is not None:
                        with contextlib.suppress(Exception):
                            ledger.stop(_STOPPED_BY_HAND, _STOPPED_BY_HAND_WHY)
                    # No typed line moves the best from here on, so the table, the files and
                    # the memory name the same winner.
                    with contextlib.suppress(Exception):
                        ctrl.close()
                    # os._exit skips the command's close, which would flush it, and the
                    # loop's own record of the run's end.
                    with contextlib.suppress(Exception):
                        tally.flush()
                    _end_stopped_run(tally)
                    snap = ctrl.snapshot
                    result = snap() if callable(snap) else None
                    if switcher is not None and result is not None:
                        # A line typed since the last try can have moved the best to another pair.
                        with contextlib.suppress(Exception):
                            switcher.follow(cast("RunResult", result).best)
                    folder = Path(settings.iterate_runs_dir) / (tally.run_id or "run")
                    if networks is not None:
                        with contextlib.suppress(Exception):
                            if result is not None:
                                _bring_back(networks, cast("RunResult", result).best, folder)
                            networks.close()
                    if result is not None:
                        with contextlib.suppress(Exception):
                            _render_summary(
                                cast("RunResult", result),
                                metric,
                                leaders=_leaderboard(
                                    cast("RunResult", result),
                                    dataset,
                                    metric,
                                    folder,
                                    prompt=is_prompt_run,
                                    judge=judge,
                                    cells=ran_first(),
                                ),
                                judge=judge,
                                thrown_out=_written(
                                    [], f"{THROWN_OUT} was", _thrown_out_notebook, result
                                ),
                                wall=wall,
                                tuning=_tuning_spend(
                                    ledger,
                                    _plan_at(tuning_plan, switcher, switch_hooks)
                                    if tuning_plan is not None
                                    else None,
                                    screened=board is not None and board.screened,
                                    switched=_switched_away(switcher),
                                ),
                                board=board,
                                switches=switcher,
                                operating=tally,
                            )
                            won = cast("RunResult", result).best is not None
                            left = "prompts.yaml" if is_prompt_run else "best.json"
                            if (won or is_prompt_run) and not (folder / left).exists():
                                kept = "best.ipynb" if notebooks != "none" else resolved_memory_path
                                where = f"; the winner is in {kept}" if won else ""
                                _dim(f"stopped before {left} was written{where}")
                    if ledger is not None:
                        with contextlib.suppress(Exception):
                            ledger.close()
                    # A Ctrl-C can come in the middle of a line, which no other may cut.
                    with contextlib.suppress(Exception):
                        console.print(
                            ">> stopped — everything already saved is under .iterate/",
                            style="cyan",
                            markup=False,
                        )
                    os._exit(0)

                controller.on_stop_now = _stop_now
                # What the stop above needs. A Ctrl-C can cut an import in two, and the next
                # one would find half of it.
                from iterate.deliver import cases, leaderboard, notebook  # noqa: F401

                _sigint_presses: list[int] = []

                def _sigint(signum: int, frame: object, ctrl: RunController = controller) -> None:
                    # First Ctrl-C: the existing graceful interrupt (floor banked,
                    # memory finalized), which a loop that is over no longer needs.
                    # Second Ctrl-C: quit immediately.
                    if ctrl.after_the_move(lambda: _sigint(signum, None)):
                        return
                    if _sigint_presses:
                        _stop_now(pressed=True)
                        return
                    _sigint_presses.append(1)
                    if ctrl.over and not rescoring.is_set():
                        enough.set()
                        return
                    raise KeyboardInterrupt

                with contextlib.suppress(ValueError, OSError):
                    signal.signal(signal.SIGINT, _sigint)

                def _int8_stopped() -> None:
                    # The step's stop counts as the run's first press, so the next
                    # Ctrl-C quits now and still shows the scoreboard.
                    _sigint_presses.append(1)

                int8_on_stop = _int8_stopped

        from iterate.adapters.compute import confine, deps

        confinement = confine.Confinement(
            reads=(prepared.cache_dir.resolve(),) if prepared is not None else (),
            weights=confine.weights_dir(),
            files=(answer_cache,) if is_prompt_run else (),
            protected=protected,
        )
        target_key = under_test.api_key if under_test is not None else None
        if compute == "local" and (is_prompt_run or prepared is not None):
            _say_what_cells_open(
                cache=is_prompt_run, images=None if prepared is None else prepared.cache_dir
            )

        installer = (
            deps.Installer(pending=deps.pending_path()) if compute == "local" and install else None
        )

        # The kernel's folder is deleted before the loop knows which try won, so a
        # session's network waits here until `on_experiment` says.
        staged_model = (
            Path(tempfile.mkdtemp(prefix="iterate-model-")) / saved_model.BEST_MODEL
            if prepared is not None
            else None
        )
        if staged_model is not None:
            for line in saved_model.sweep(Path(settings.iterate_runs_dir)):
                _dim(line)
            # Only a bar moves the best, and only a class with enough holdout photos takes one.
            typing = controller is not None and judge is not None and bool(judge.look.judged)
            networks = saved_model.Networks(staged_model, typing=typing)

        # The run's token only: a key never rides this door, and the ledger it names
        # holds the prices and the cap.
        kernel_env = {TUNING_RUN_ENV: run_token} if run_token is not None else None

        # A prompt run whose pool holds more than one (model, setting) pair may switch
        # between them in the loop. Built after the search and before the baseline: it
        # reads each model's spend now, so the baseline's calls fall to the chosen pair.
        if (
            is_prompt_run
            and len(switch_pool) > 1
            and ledger is not None
            and run_token
            and sample is not None
        ):
            from iterate.core import switch as switch_mod

            switch_hooks = _SwitchHooks(
                switch_pool,
                chosen=pool_at,
                target=model_target,
                ledger=ledger,
                wall=wall,
                dataset=full_dataset,
                metric=metric,
                sample=sample,
                cache_path=answer_cache,
                run=run_token,
                in_loop=in_loop,
                max_iterations=max_iterations,
                patience=patience,
            )
            switcher = switch_mod.make_switcher(
                switch_hooks.pairs,
                at=switch_hooks.pair(pool_at),
                hooks=switch_hooks,
                chunks=model_target.training_chunks(),
                starting_prompt=model_target.baseline_prompt,
                patience=patience,
                own=switch_hooks.own,
            )

        # Built once for every session and inspect, around the --think client where
        # there is one.
        coder_role = operating.RoleClient(coder_client, operating.CODER, tally)

        def make_coder() -> CodingAgent:
            # Each session runs at the pair the loop is at: its meta.json, an opening line
            # naming it once a switch moved the run, and only its own provider's key.
            session_target, session_key, session_meta = model_target, target_key, family_meta
            if switcher is not None and switch_hooks is not None:
                opening = switcher.opening()
                if opening is not None:
                    session_target = switch_hooks.target(switcher.at, opening=opening)
                    session_key = switch_hooks.key(switcher.at)
                    session_meta = session_target.meta_json()
            kernel: StatefulKernel = (
                E2BKernel(api_key=e2b_api_key)
                if compute == "e2b"
                else LocalKernel(confinement=confinement, target_key=session_key, env=kernel_env)
            )
            family: dict[str, Any] = {"data_summary": data_summary, "max_tokens": reply}
            if is_prompt_run:
                # The four things that differ: what the session opens with, what
                # else is in its working directory, which floor catches it, and
                # which instructions it gets. The agent's job — write cells until
                # you can submit — is unchanged.
                family = {
                    "preamble": session_target.session_preamble(),
                    "extra_inputs": {codegen.META_JSON: session_meta},
                    "floor_cell": codegen.prompt_fallback_baseline(),
                    "family": "prompt",
                    "cell_prefix": codegen.prompt_cell_prefix,
                    "cell_timeout": codegen.PROMPT_CELL_SECONDS,
                    "deadline_seconds": codegen.PROMPT_SESSION_SECONDS,
                    "wall_ceiling_seconds": 5400.0,
                }
            elif prepared is not None:
                family = {
                    "preamble": codegen.vision_session_preamble(),
                    "extra_inputs": {codegen.META_JSON: family_meta},
                    "floor_cell": codegen.vision_fallback_baseline(),
                    "family": "vision",
                    # Frees the last cell's device memory and starts this cell's fit clock.
                    "cell_prefix": codegen.VISION_CELL_PREFIX,
                    # The floor writes predictions from the labels alone; there is no
                    # recipe in it for a later cell to carry.
                    "floor_carries_code": False,
                    "data_summary": data_summary,
                    # One fit's 540 s budget, plus decode at a new size, predict, scoring
                    # and a first weights download.
                    "cell_timeout": 750.0,
                    "deadline_seconds": 2700.0,
                    "wall_ceiling_seconds": 5400.0,
                    "keep_model": staged_model,
                }
            return CodingAgent(
                coder_role,
                kernel,
                metric=metric,
                average=average,
                install=(install or compute == "e2b"),
                installer=installer,
                context_budget_chars=context_budget,
                controller=controller,
                **family,
            )

        def on_experiment(
            *, experiment: Experiment, baseline: ExperimentResult, is_best: bool, run_id: str
        ) -> None:
            # First and on its own: the loop swallows a hook's error, and the next
            # session clears the slot, so anything failing ahead of this loses the winner.
            if networks is not None:
                kept = Path(settings.iterate_runs_dir) / run_id / saved_model.BEST_MODEL
                try:
                    networks.settle(kept, is_best=is_best, score=_can_win(experiment))
                except OSError as exc:
                    logging.getLogger(__name__).warning(
                        "the saved network did not reach %s: %s", kept, exc
                    )
            if prepared is not None:
                _copy_report(dataset, Path(settings.iterate_runs_dir) / run_id)
            # Incremental deliverable: each finished iteration's notebook is saved
            # NOW (and best.ipynb tracks the best-so-far), so a crash or Ctrl-C
            # mid-run still leaves everything finished on disk.
            if notebooks == "none":
                return
            _write_experiment_notebook(
                experiment,
                baseline=baseline,
                is_best=is_best,
                run_dir=Path(settings.iterate_runs_dir) / run_id,
                mode=notebooks,
                data_path=_absolute(data or train),
                holdout_path=_absolute(holdout) or None,
                target=target,
                metric=metric,
                inputs=_inputs_at(session_inputs, experiment, switch_hooks),
                data_task=dataset.task,
                drop=left_out,
                split=(held_by, dataset.owner),
            )

        def on_best_moved(
            *, best: Experiment | None, baseline: ExperimentResult, run_id: str
        ) -> None:
            run_dir = Path(settings.iterate_runs_dir) / run_id
            _bring_back(networks, best, run_dir)
            if notebooks == "none":
                return
            if best is None:
                (run_dir / "best.ipynb").unlink(missing_ok=True)
                return
            _write_experiment_notebook(
                best,
                baseline=baseline,
                is_best=True,
                run_dir=run_dir,
                mode="best",
                data_path=_absolute(data or train),
                holdout_path=_absolute(holdout) or None,
                target=target,
                metric=metric,
                inputs=_inputs_at(session_inputs, best, switch_hooks),
                data_task=dataset.task,
                drop=left_out,
                split=(held_by, dataset.owner),
            )

        def _show_in_the_run(title: str, rows: _Rows) -> None:
            if use_tui and controller is not None:
                # What is printed there now stands behind the full screen until the run ends.
                parts = _screen_parts(rows, console.width - _AROUND_THE_LOG)
                controller.emit("screen", parts=[Text(title, "bold"), "", *parts])
            else:
                _show_screen(title, rows)
                console.print()

        def _before_the_first_try() -> str | None:
            """The reason to end the run here, where the provider takes no more calls."""
            from iterate.core.prompt_runtime import ProviderSpendLimit

            if judge is not None and ledger is not None and tuning_plan is not None:
                _ask_the_start(
                    judge,
                    model_target,
                    dataset,
                    ledger=ledger,
                    plan=tuning_plan,
                    typing=controller is not None,
                    show=_show_in_the_run,
                )
                if experiment_stop is not None:
                    experiment_stop.leave_out()
                if (stop := ledger.stopped()) is not None and stop[0] == ProviderSpendLimit.code:
                    return stop[0]
            return None

        def _run_loop() -> RunResult:
            # The Memory is born HERE so its sqlite connection lives on the
            # thread that runs the loop (the TUI's worker, or the main thread
            # in plain mode) — sqlite objects are single-thread by design.
            loop_memory: Memory = SqliteMemory(resolved_memory_path)
            return run_supervised(
                target=model_target,
                dataset=dataset,
                supervisor=supervisor,
                make_coder=make_coder,
                terminator=terminator,
                memory=loop_memory,
                data_summary=data_summary,
                summarizer=summarizer,
                researcher=researcher,
                critic=critic_agent,
                on_experiment=on_experiment,
                controller=controller,
                family=role_family,
                wall=wall,
                tuning_stop=ledger.stopped_code if ledger is not None else None,
                tuning_check=experiment_stop.start if experiment_stop is not None else None,
                tuning_top_up=_tuning_top_up(ledger),
                switcher=switcher,
                operating=tally,
                silent=functools.partial(
                    operating.silent,
                    operating.RoleClient(client, operating.SUPERVISOR, tally),
                    tally,
                ),
                run_record=run_record,
                judge=judge,
                read_words=None if builder is None else builder.reader(judge),
                look_again=None if builder is None else builder.looker(judge),
                on_best_moved=on_best_moved,
                before_the_first_try=_before_the_first_try if is_prompt_run else None,
            )

        loop_began = time.monotonic()
        try:
            if use_tui and controller is not None:
                from iterate.ui.tui import run_in_tui

                result = run_in_tui(
                    _run_loop,
                    controller,
                    title=(
                        f"iterate · {model_target.name} · target={target} · {metric} · "
                        f"{mode} · {compute} — type below; / for commands"
                    ),
                    configure_logging=_configure_logging,
                )
                _let_the_table_come(rescoring, enough)
                for last in controller.last_words:
                    console.print(f">> {last}", style="cyan", markup=False)
                if result is None:
                    # Hard stop before the loop recorded anything: nothing to show. Its
                    # thread can still be asking the baseline's prompts, so the money stops.
                    if ledger is not None:
                        ledger.stop(_STOPPED_BY_HAND, _STOPPED_BY_HAND_WHY)
                    _end_stopped_run(tally)
                    console.print("stopped — the run ended before anything finished.")
                    raise typer.Exit(0)
            else:
                result = _run_loop()
            if switcher is not None:
                switcher.follow(result.best)
            hard_quit = controller is not None and controller.quit_now
            # A stop can come between a new best's network and the loop's own word that it is.
            if result.run_id:
                _bring_back(networks, result.best, Path(settings.iterate_runs_dir) / result.run_id)
            if hard_quit:
                _end_stopped_run(tally)
            if deadline_seconds is not None:
                # --until from the call to the loop, plus the time the run sat paused. The
                # loop's own clock starts after its baseline, so the int8 step's deadline
                # comes before the loop's by the time the baseline took.
                paused = controller.paused_seconds_total if controller is not None else 0.0
                int8_deadline = loop_began + deadline_seconds + paused
        finally:
            if networks is not None:
                networks.close()
    else:
        # ─── Spec path (allow-listed estimators) + the baseline precedence ─────
        memory: Memory = SqliteMemory(resolved_memory_path)  # main thread creates + uses
        baseline_candidate: Candidate | None
        baseline_model: str
        if source is not None:
            baseline_candidate = Reconstructor(
                operating.RoleClient(client, operating.RECONSTRUCTOR, tally)
            ).reconstruct(
                data_summary=data_summary,
                source_text=_read_source(source),
                metric=metric,
                direction=direction,
            )
            baseline_model = _candidate_model(baseline_candidate)
            console.print(
                f"[bold]baseline from source[/bold] ({escape(source.name)}): "
                f"{escape(baseline_candidate.description)}"
            )
        elif (
            not fresh
            and (prior := _prior_best(memory, model_target.name, dataset.task)) is not None
        ):
            assert prior.result is not None
            assert prior.result.metrics is not None
            from iterate.core.scoring import equals

            baseline_candidate = prior.candidate
            baseline_model = _candidate_model(prior.candidate)
            console.print(
                f"[bold]baseline from memory[/bold]: {escape(prior.candidate.description)} "
                f"({escape(equals(prior.result.metrics.primary, prior.result.metrics.primary_value))} "
                "on that run's data); re-measuring on this run's data"
            )
        else:
            baseline_candidate = None
            baseline_model = run_setup.starting_model

        if judge is not None:
            judge.other_start = baseline_candidate is not None
        orchestrator = Orchestrator(
            model_target,
            Proposer(operating.RoleClient(client, operating.PROPOSER, tally)),
            LocalExecutor(),
            terminator,
            memory,
            data_summary=data_summary,
            baseline_model=baseline_model,
            baseline_candidate=baseline_candidate,
            wall=wall,
            operating=tally,
            silent=functools.partial(
                operating.silent, operating.RoleClient(client, operating.PROPOSER, tally), tally
            ),
            run_record=run_record,
            judge=judge,
        )
        result = orchestrator.run()
        if interactive_tty:
            _let_the_table_come(rescoring, enough)

    # ─── Sanity check on user-reported baseline ────────────────────────────
    if baseline is not None and result.baseline.metrics is not None:
        _check_baseline_divergence(
            reported=baseline, measured=result.baseline.metrics.primary_value
        )

    # ─── The deliverable the user actually leaves with ─────────────────────
    run_dir = Path(settings.iterate_runs_dir) / (result.run_id or "run")
    leaders = _leaderboard(
        result,
        dataset,
        metric,
        run_dir,
        prompt=is_prompt_run,
        judge=judge,
        cells=ran_first(),
    )
    lost: list[str] = []
    # A run that got an id but no finished experiment still leaves the checks behind.
    if prepared is not None and result.run_id:
        _written(lost, "monitor.json was", _copy_report, dataset, run_dir)
    # What the winner costs to serve, priced once and shown in three places: the
    # summary line, best.json, prompts.yaml.
    serving_profile = _serving_profile(
        result, wall, clouds=clouds, region=region, region_saved=priced_on.region_saved
    )
    tuning_spend: _TuningSpend | None = None
    int8_outcome: Int8Outcome | None = None
    if is_prompt_run:
        # For a prompt run the artifact is the prompt, and a notebook cannot say
        # which of its cells held the winner. Written by the harness, never by the
        # agent: `best` is the loop's own, which honours the Critic and the budget.
        from iterate.deliver import prompt_record

        assert ledger is not None
        assert tuning_plan is not None
        final_score: dict[str, Any] | None = None
        if hard_quit or enough.is_set():
            # After a hard quit the loop's thread may still be inside a cell: the money
            # stops first, for its kernel too, and no re-score is sent beside it.
            ledger.stop(_STOPPED_BY_HAND, _STOPPED_BY_HAND_WHY)
            if dataset.n_test < full_dataset.n_test:
                console.print(
                    f"[dim]final re-score skipped: {_STOPPED_BY_HAND_WHY}; keeping the loop "
                    "score[/dim]"
                )
        else:
            # The winner is re-scored at the pair it won at, priced at that model's row.
            final_score = _rescore_winner_on_full_holdout(
                result,
                full_dataset,
                _target_at(model_target, switcher, switch_hooks),
                scores=lambda final: _whole_holdout_scores(final, full_dataset, leaders, run_dir),
                console=console,
                ledger=ledger,
                tuning=_plan_at(tuning_plan, switcher, switch_hooks),
                scoring=rescoring,
            )
        tuning_spend = _tuning_spend(
            ledger,
            _plan_at(tuning_plan, switcher, switch_hooks),
            screened=board is not None and board.screened,
            search=settings_board,
            switched=_switched_away(switcher),
        )
        ended_at = switcher.at if switcher is not None else None
        record = _written(
            lost,
            "prompts.yaml was",
            prompt_record.write,
            run_dir,
            task=str(task),
            metric=metric,
            direction=direction,
            model_under_test=(
                ended_at.model if ended_at is not None else model_target.model_under_test
            ),
            baseline_prompt=model_target.baseline_prompt,
            final_score=final_score,
            leaders=leaders,
            baseline_score=(
                result.baseline.metrics.primary_value
                if result.baseline.metrics is not None
                else None
            ),
            history=result.history,
            serving=serving_profile.model_dump() if serving_profile is not None else None,
            loop_best=result.best,
            baseline_records=(
                result.baseline.metrics.n_samples if result.baseline.metrics is not None else None
            ),
            tuning=_tuning_block(tuning_spend) if tuning_spend is not None else None,
            call=(
                ended_at.settings.as_dict()
                if ended_at is not None and ended_at.settings is not None
                else asking.settings.as_dict()
                if asking is not None
                else None
            ),
            screen=_screen_block(board) if board is not None else None,
            settings=_settings_block(settings_board) if settings_board is not None else None,
            baseline_pair=pool_at if switcher is not None else None,
            switches=_switches_block(switcher) if switcher is not None else None,
            baseline_serving=(
                _v0_serving(
                    wall,
                    provider=wall_provider,
                    model=wall_model,
                    prompt_chars=wall_prompt_chars,
                    probe=probe.served or probed,
                )
                if board is not None
                else None
            ),
        )
        ledger.close()
        if record is not None:
            console.print(f"[dim]prompts written to {record}[/dim]")
    elif result.best is not None and result.best.result is not None:
        if prepared is not None:
            from iterate.deliver import int8 as int8_module

            if enough.is_set():
                int8_module.stop_by_hand()
            kept = run_dir / saved_model.BEST_MODEL
            int8_outcome = _save_best_model(
                model_target,
                result,
                metric,
                output or kept,
                leaders=leaders,
                network=kept,
                serving=serving_profile,
                int8=int8_module.Step(
                    dataset=dataset,
                    meta=json.loads(model_target.meta_json()),
                    deadline=int8_deadline,
                    compute=compute,
                    on=int8_copy and not hard_quit,
                    on_stop=int8_on_stop,
                    breaks=None if judge is None else judge.breaks,
                ),
                lost=lost,
                notebook=notebooks != "none",
                dropped=networks.dropped if networks is not None else None,
            )
        else:
            out_path = output or (run_dir / "best_model.joblib")
            _save_best_model(
                model_target,
                result,
                metric,
                out_path,
                leaders=leaders,
                serving=serving_profile,
                lost=lost,
                notebook=notebooks != "none",
                split_by=held_by,
            )
    elif prepared is not None and result.baseline.metrics is not None:
        broke = any("failed_eval" in exp.candidate.changes for exp in result.history)
        why = "no try won" if broke else "no try beat the baseline"
        console.print(f"\n[dim]no network was saved: {why}[/dim]")

    # ─── Notebook deliverable (full record is already in Memory) ───────────
    if notebooks != "none":
        _written(
            lost,
            "the notebooks were",
            _write_notebooks,
            result,
            mode=notebooks,
            run_dir=run_dir,
            data_path=_absolute(data or train),
            holdout_path=_absolute(holdout) or None,
            target=target,
            metric=metric,
            inputs=(
                _inputs_at(session_inputs, result.best, switch_hooks)
                if result.best is not None
                else session_inputs
            ),
            data_task=dataset.task,
            drop=left_out,
            split=(held_by, dataset.owner),
        )

    # ─── Summary ───────────────────────────────────────────────────────────
    _render_summary(
        result,
        metric,
        leaders=leaders,
        judge=judge,
        thrown_out=_written(lost, f"{THROWN_OUT} was", _thrown_out_notebook, result),
        serving=serving_profile,
        wall=wall,
        tuning=tuning_spend,
        board=board,
        settings_board=settings_board,
        switches=switcher,
        compared=clouds is None,
        operating=tally,
        int8=int8_outcome,
    )
    if lost or result.stopped_because == NO_ANSWER:
        raise typer.Exit(1)


def _let_the_table_come(rescoring: threading.Event, enough: threading.Event) -> None:
    """The run is over and its table comes next, so the first Ctrl-C cuts nothing. A second one
    ends what is left, and so does one while the winner is scored again."""

    def press(signum: int, frame: object) -> None:
        if enough.is_set() or rescoring.is_set():
            raise KeyboardInterrupt
        enough.set()

    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGINT, press)


def _written(
    lost: list[str], what: str, write: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """What ``write`` returns, or None where the file cannot be written: a line says so, the
    finished run goes on to its table, and ``lost`` makes it end with exit code 1."""
    try:
        return write(*args, **kwargs)
    except Exception as exc:
        logging.getLogger(__name__).debug("%s not written", what, exc_info=True)
        _dim(f"{what} not written: {exc}")
        lost.append(what)
        return None


prices_app = typer.Typer(
    name="prices",
    help="The price lists the Pricer reads: refresh them from the clouds' own lists, or "
    "show what it would read right now.",
    no_args_is_help=True,
)
app.add_typer(prices_app, name="prices")


@prices_app.command("refresh")
def prices_refresh(
    cloud: str | None = typer.Option(
        None,
        "--cloud",
        help="One cloud: aws | gcp | azure, or all. Omitted, the cloud `iterate setup` "
        "saved, else all three.",
    ),
    region: str | None = typer.Option(
        None,
        "--region",
        help="The region to price, on --cloud or the cloud setup saved. Defaults: the "
        "region setup saved with that cloud, else per cloud.",
    ),
) -> None:
    """Fetch the clouds' own price lists into the cache, then timm's network sizes.

    AWS's list is about 300 MB and is streamed and reduced here, once; Azure's API is
    walked page by page; GCP's catalog, about 45 MB, is walked with a free Google key
    (GCP_PRICING_API_KEY, or the one `iterate setup` saves), and with none its shipped
    rows stand. Every row keeps its source and today's date, and the end of a run says
    which list it used. With a cloud saved by `iterate setup` and no --cloud, only that
    cloud is fetched, at its saved region; a saved file it cannot use is named, and the
    flags decide. A first refresh on a terminal, with nothing saved yet, asks setup's
    questions first.
    """
    from iterate.core import prices as prices_mod

    _clouds_in_use(
        cloud,
        region,
        unusable=lambda why: typer.echo(
            f"your cloud: the saved one cannot be used, so this refresh goes as if none "
            f"were saved: {why}"
        ),
    )
    _offer_setup_on_a_first_run()
    # Read again after the wizard, which may have saved a cloud. A file that cannot be
    # used was named above: the wizard never runs where a file is.
    priced_on = _clouds_in_use(cloud, region, unusable=lambda why: None)
    one = priced_on.clouds[0] if priced_on.clouds and len(priced_on.clouds) == 1 else None
    if priced_on.saved and one is not None:
        at = (
            f"{one} {priced_on.region} (saved by iterate setup)"
            if priced_on.region_saved
            else f"{one} (saved by iterate setup), at {priced_on.region} from --region"
        )
        typer.echo(f"your cloud: {at}, so only it is refreshed; --cloud all refreshes every cloud")
    try:
        prices_mod.refresh(
            one,
            priced_on.region if one else None,
            log=typer.echo,
            region_saved=priced_on.region_saved,
        )
    except Exception as exc:
        typer.echo(f"refresh stopped: {type(exc).__name__}: {exc}; what was cached so far stands")
        raise typer.Exit(1) from exc


@prices_app.command("show")
def prices_show() -> None:
    """What the Pricer would read right now, per cloud: refreshed or shipped, and when,
    and the cloud `iterate setup` saved."""
    from iterate.core import prices as prices_mod

    try:
        saved = prices_mod.saved_cloud()
    except userconfig.ConfigError as exc:
        typer.echo(f"your cloud: the saved one cannot be used: {exc}")
    else:
        typer.echo(
            f"your cloud: {saved[0]} {saved[1]} (saved by iterate setup)"
            if saved
            else "your cloud: none saved; runs compare AWS and GCP"
        )
    for line in prices_mod.describe():
        typer.echo(line)


@app.command()
def cost(
    run_id: str | None = typer.Argument(
        None,
        metavar="RUN",
        show_default=False,
        help="A run id, or a start of one that no other run shares. Omitted, the latest run.",
    ),
    memory_path: Path | None = typer.Option(
        None,
        "--memory",
        help="The memory db to read. Defaults to the one `iterate run` writes: "
        ".iterate/memory.db, or ITERATE_MEMORY_DB. An archived memory.<stamp>.bak.db "
        "reads the same.",
    ),
) -> None:
    """What the harness's own calls cost a run, by role and by experiment.

    The harness is the model that runs the loop, chosen with --backend and --model or
    saved by `iterate setup`. A run counts each harness call as it lands and prices it
    at the price read when the run started: no API fees on Ollama or a server on your
    own network, no dollars when no live price was read. Reported, never a limit. The
    run's tuning spend on the model under test is read from its answer cache and shown
    on its own line, never added in. The db is only read: no key, no network, and no
    file is made or changed, so a run still going shows what has landed so far.
    """
    from iterate.core import operating

    path = memory_path or Path(get_settings().iterate_memory_db)
    found = operating.read_run(path, run_id, timeout=operating.READ_TIMEOUT)
    if isinstance(found, operating.CostError):
        _cost_refused(found, db=path, asked=run_id, named=memory_path is not None)
    for text, dim in _cost_screen(found, memory=memory_path):
        if dim:
            typer.secho(text, dim=True)
        else:
            typer.echo(text)


def _cost_refused(error: CostError, *, db: Path, asked: str | None, named: bool) -> NoReturn:
    """Why no run could be read, then the exit: 0 for a db with no runs yet, the way
    `iterate config` says nothing is saved yet; 1 for the rest. An id no run of ``db`` has
    is looked for in the archives beside it, and the command that reads it there is
    given."""
    message = error.message
    archived: list[str] = []
    if error.kind == "missing" and not named:
        message += "; run iterate cost in the folder the run ran in, or pass --memory PATH"
    elif error.kind == "unknown":
        archived = _cost_archived(db, asked or "")
        message += (
            "; it is in an archive beside it:"
            if archived
            else "; iterate cost with no id reads the latest run"
        )
    typer.echo(message)
    for command in archived:
        typer.echo(f"  {command}")
    for choice in error.candidates:
        started = _cost_moment(choice.started_at)
        typer.echo(
            f"  {choice.run_id}  {choice.target}"
            + (f"  started {started:%Y-%m-%d %H:%M}" if started is not None else "")
        )
    raise typer.Exit(0 if error.kind == "no_runs" else 1)


def _cost_archived(db: Path, asked: str) -> list[str]:
    """The command that reads the run ``asked`` names from each archive beside ``db``
    that holds exactly one run the id fits, the newest archive first. An archive is a
    file `_archive_memory_db` named after ``db``; each is only read, and one that cannot
    be read is skipped."""
    from iterate.core import operating

    pattern = f"{glob.escape(db.stem)}.*.bak{glob.escape(db.suffix)}"
    try:
        archives = sorted(db.parent.glob(pattern), key=lambda path: path.name, reverse=True)
    except OSError:
        return []
    commands: list[str] = []
    for archive in archives:
        found = operating.read_run(archive, asked, timeout=operating.READ_TIMEOUT)
        if isinstance(found, operating.RunCost):
            commands.append(f"iterate cost {found.short_id} --memory {shlex.quote(str(archive))}")
    return commands


def _cost_screen(run: RunCost, *, memory: Path | None = None) -> list[tuple[str, bool]]:
    """`iterate cost`'s lines, each with whether it prints dim, in blocks a blank line
    apart. ``memory`` is the db the command was given, None where it read the default."""
    head = [(_cost_header(run), False)]
    if run.in_progress:
        head.append(
            (
                "  no end is recorded: the run is still going, or it was killed or crashed "
                "before it could record one",
                True,
            )
        )
    blocks = [head]
    if run.recorded:
        head.append((_cost_harness(run), False))
        blocks += [_cost_total(run), _cost_by_role(run), _cost_by_experiment(run)]
    else:
        head.append(
            (
                "operating: not recorded; this run was made before iterate recorded the "
                "harness's calls",
                False,
            )
        )
    blocks.append([(line, False) for line in _cost_tuning(run)])
    blocks.append([(line, False) for line in _cost_others(run, memory)])
    lines: list[tuple[str, bool]] = []
    for block in blocks:
        if block and lines:
            lines.append(("", False))
        lines += block
    return lines


def _cost_header(run: RunCost) -> str:
    start, end = _cost_moment(run.began_at), _cost_moment(run.finished_at)
    parts = [f"run {run.short_id}", run.target or "no target recorded"]
    if start is not None and end is not None:
        until = f"{end:%H:%M}" if end.date() == start.date() else f"{end:%Y-%m-%d %H:%M}"
        took = _cost_took((end - start).total_seconds())
        parts.append(f"{start:%Y-%m-%d %H:%M} to {until} ({took})")
    elif start is not None:
        parts.append(f"started {start:%Y-%m-%d %H:%M}")
    count = len(run.experiments)
    so_far = " so far" if run.in_progress else ""
    parts.append(f"{count:,} experiment{'' if count == 1 else 's'}{so_far}")
    if run.in_progress:
        parts.append("in progress")
    else:
        parts.append(f"stopped: {run.stopped_because or 'no reason recorded'}")
    return " · ".join(parts)


def _cost_harness(run: RunCost) -> str:
    """The harness and the price its run read when it started."""
    from iterate.core.tuning import per_million

    found = run.operating
    if found is None:
        return "harness: not recorded; its calls below were counted"
    name = " ".join(part for part in (found.provider or found.backend, found.model) if part)
    if found.backend and found.provider and found.backend != found.provider:
        name += f" (--backend {found.backend})"
    if found.price_state == "free":
        line = f"harness: {name}, {found.price_reason or 'no API fees'}"
    elif (
        found.price_state == "priced"
        and found.usd_per_1m_in is not None
        and found.usd_per_1m_out is not None
    ):
        line = (
            f"harness: {name}, {per_million(found.usd_per_1m_in)} in and "
            f"{per_million(found.usd_per_1m_out)} out per million tokens, read live"
            + (f" from {found.price_source}" if found.price_source else "")
            + " when the run started"
        )
    else:
        why = f" ({found.price_reason})" if found.price_reason else ""
        line = (
            f"harness: {name}, no live price was read for {found.model or 'its model'} when "
            f"the run started{why}; calls and tokens below"
        )
    if found.think:
        other = found.coder_model if found.coder_model not in (None, found.model) else None
        line += "; the coder thinks (--think)" + (f" on {other}" if other else "")
    return line


def _cost_total(run: RunCost) -> list[tuple[str, bool]]:
    total, state = run.total(), run.price_state
    parts = [_cost_money(total.usd, state), _cost_calls(total.calls)]
    if total.failed:
        parts.append(f"{total.failed:,} failed")
    if total.no_usage:
        parts.append(f"{total.no_usage:,} with no usage")
    parts.append(f"{_count(total.tokens_in)} tokens in and {_count(total.tokens_out)} out")
    parts.append(f"{_cost_took(total.seconds)} in calls")
    lines = [
        ("operating: " + ", ".join(parts), False),
        ("  the harness's own calls; reported, never a limit", True),
    ]
    if state == "priced" and total.tokens_cached:
        provider = (run.operating.provider if run.operating else None) or "the provider"
        lines.append(
            (
                f"  {_count(total.tokens_cached)} of the {_count(total.tokens_in)} tokens in "
                f"were cache hits, which {provider} bills lower; counted here at the full price",
                True,
            )
        )
    if total.no_usage:
        floor = "tokens and dollars" if state == "priced" else "tokens"
        lines.append(
            (
                f"  {_cost_calls(total.no_usage)} came back with no token counts, so the "
                f"{floor} above are a floor",
                True,
            )
        )
    return lines


def _cost_by_role(run: RunCost) -> list[tuple[str, bool]]:
    """Each role that called, dearest first, then most calls; the cost column on a
    priced run only."""
    roles = run.by_role()
    if not roles:
        return []
    priced = run.price_state == "priced"
    rows = [["by role", "calls", "in", "out", *(["cost"] if priced else []), "time"]]
    for role, counts in roles:
        money = [_cost_money(counts.usd, run.price_state)] if priced else []
        rows.append(
            [
                f"  {role}",
                f"{counts.calls:,}",
                _count(counts.tokens_in),
                _count(counts.tokens_out),
                *money,
                _cost_took(counts.seconds),
            ]
        )
    return [(line, False) for line in _cost_columns(rows, "<>>>" + (">" if priced else "") + ">")]


def _cost_by_experiment(run: RunCost) -> list[tuple[str, bool]]:
    """Before the loop where a call was made there, then each pass: its experiment's score,
    or why it has none, its calls, cost and time, and which roles called."""
    from iterate.core.operating import BEFORE_THE_LOOP

    passes = [p for p in run.by_iteration() if p.iteration != BEFORE_THE_LOOP or p.counts.calls]
    if not passes:
        return []
    priced = run.price_state == "priced"
    head = "by experiment" + (f", {run.metric}" if run.metric else "")
    if run.baseline_score is not None:
        head += f" (baseline {run.baseline_score:.4f})"
    rows = [[head, "calls", *(["cost"] if priced else []), "time", ""]]
    last = max(found.iteration for found in passes)
    for found in passes:
        notes: list[str] = []
        if found.iteration == BEFORE_THE_LOOP:
            label = "  before the loop"
        else:
            label, notes = _cost_pass(
                found, width=len(str(last)), live=run.in_progress and found.iteration == last
            )
        roles = ", ".join(
            role if calls == 1 else f"{role} {calls:,}" for role, calls in found.roles
        )
        rows.append(
            [
                label,
                f"{found.counts.calls:,}",
                *([_cost_money(found.counts.usd, run.price_state)] if priced else []),
                _cost_took(found.counts.seconds) if found.counts.calls else "",
                "; ".join(part for part in (roles, *notes) if part),
            ]
        )
    return [(line, False) for line in _cost_columns(rows, "<>" + (">" if priced else "") + "><")]


def _cost_pass(found: IterationCost, *, width: int, live: bool) -> tuple[str, list[str]]:
    """A pass's label, its number and score, and what to say beside its roles."""
    shown: list[str] = []
    notes: list[str] = []
    for experiment in found.experiments:
        shown.append(
            f"{experiment.score:.4f}"
            if experiment.score is not None
            else experiment.status or "no score"
        )
        if experiment.error is not None:
            why = _cost_short(experiment.error)
            notes.append(f"failed: {why}" if why else "failed")
        if experiment.switch:
            notes.append("a switch")
        if experiment.rejected:
            notes.append("the critic rejected it")
        if experiment.thrown_out:
            notes.append("thrown out")
    if not found.experiments:
        shown.append("in progress" if live and not found.failures else "no experiment")
        for failure in found.failures:
            who = failure.who if failure.who in ("supervisor", "coder") else "proposer"
            why = _cost_short(failure.error)
            notes.append(f"the {who} failed ({why})" if why else f"the {who} failed")
    return f"  {found.iteration:>{width}}  {', '.join(shown)}", notes


def _cost_tuning(run: RunCost) -> list[str]:
    """The run's tuning spend as its own `tuning spend:` line printed it, read from its
    answer cache; or why there is none to read."""
    from iterate.core import operating

    found = run.operating
    if found is not None and found.tuning_run and found.answer_cache:
        read = operating.read_tuning(
            found.answer_cache, found.tuning_run, timeout=operating.READ_TIMEOUT
        )
        if isinstance(read, operating.TuningUnread):
            return [f"tuning: {read.message}"]
        return _cost_tuning_read(read)
    # `_memory_name` names a prompt run `prompt <provider>/<model>`; older ones `prompt`.
    if run.target == "prompt" or run.target.startswith("prompt "):
        return ["tuning: not recorded with this run"]
    family = "an image run" if run.target == "vision-model" else "a table run"
    return [f"tuning: none ({family} calls no model under test)"]


def _cost_tuning_read(read: TuningSpendRead) -> list[str]:
    from iterate.core.tuning import budget_text, small_money

    if not read.calls_in_all:
        return ["tuning spend: no call to the model under test was counted"]
    of = f" of {budget_text(read.budget_usd)}" if read.budget_usd is not None else ""
    others = read.others
    what = f"{read.provider} {read.model}"
    if read.usd is not None:
        head = f"{small_money(read.usd)}{'' if others else of} on {what}"
    else:
        head = f"{'no API fees' if read.free else 'no live price'} on {what}"
    lines = [
        f"tuning spend: {head}, {_cost_calls(read.calls)}, {_count(read.tokens_in)} tokens in "
        f"and {_count(read.tokens_out)} out, calls to the model under test"
        + ("" if others else " only")
    ]
    if others:
        money = f", {small_money(read.other_usd)}," if read.other_usd is not None else ""
        whole = f"; {small_money(read.total_usd)}{of} in all" if read.total_usd is not None else ""
        lines.append(
            f"  and {_cost_calls(read.other_calls)}{money} to {len(others)} other model"
            f"{'' if len(others) == 1 else 's'}{whole}"
        )
    return lines


_COST_OTHERS_SHOWN = 5


def _cost_others(run: RunCost, memory: Path | None) -> list[str]:
    """The db's other runs, newest first: the first five by id, target and start, then
    how many more there are, under the command that reads one. The command names the db
    where this one was given it."""
    if not run.others:
        return []
    rows: list[list[str]] = []
    for other in run.others[:_COST_OTHERS_SHOWN]:
        started = _cost_moment(other.started_at)
        rows.append(
            [
                f"  {other.run_id[:8]}",
                other.target or "no target recorded",
                f"{started:%Y-%m-%d %H:%M}" if started is not None else "",
            ]
        )
    flag = f" --memory {shlex.quote(str(memory))}" if memory is not None else ""
    lines = [
        f"other runs in {run.path}, newest first (iterate cost <id>{flag} reads one):",
        *_cost_columns(rows, "<<<"),
    ]
    if more := len(run.others) - len(rows):
        lines.append(f"  and {more:,} more")
    return lines


def _cost_money(usd: float | None, state: str | None) -> str:
    from iterate.core.tuning import small_money

    if state == "free":
        return "no API fees"
    if state == "priced":
        return small_money(usd or 0.0)
    return "no live price"


def _cost_calls(count: int) -> str:
    return f"{count:,} call{'' if count == 1 else 's'}"


def _cost_took(seconds: float) -> str:
    """Time at a glance: 0.4 s, 38 s, 24 min, 2 h 5 min."""
    seconds = max(seconds, 0.0)
    if seconds < 9.95:
        return f"{seconds:.1f} s"
    if seconds < 59.5:
        return f"{round(seconds)} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _cost_moment(stamp: str | None) -> datetime | None:
    """A stored time, in this machine's time zone; a time stored with no zone is UTC."""
    if not stamp:
        return None
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).astimezone()


def _cost_short(text: str, most: int = 60) -> str:
    """The first line of an error, cut to fit beside a row."""
    first = (text.strip().splitlines() or [""])[0]
    return first if len(first) <= most else first[: most - 3].rstrip() + "..."


def _cost_columns(rows: list[list[str]], aligns: str) -> list[str]:
    """Rows padded to their columns' widths: ``<`` left, ``>`` right."""
    widths = [max(len(row[at]) for row in rows) for at in range(len(aligns))]
    return [
        "   ".join(
            cell.ljust(width) if align == "<" else cell.rjust(width)
            for cell, width, align in zip(row, widths, aligns, strict=True)
        ).rstrip()
        for row in rows
    ]


# ── helpers ──────────────────────────────────────────────────────────────


def _checked_names(metric: str | None, average: str | None) -> tuple[str | None, str | None]:
    """--metric and --average are names, not data, so they are checked before a run
    hashes a folder, installs torch or archives memory."""
    from iterate.core.scoring import (
        AVERAGES,
        CLASSIFICATION_METRICS,
        ONE_LABEL,
        REGRESSION_METRICS,
    )

    label = None
    if metric is not None:
        metric, *rest = re.split(" of(?: |$)", metric, maxsplit=1, flags=re.IGNORECASE)
        metric, label = metric.strip().lower(), rest[0] if rest else None
        if metric not in CLASSIFICATION_METRICS and metric not in REGRESSION_METRICS:
            raise typer.BadParameter(
                f"unknown metric {metric!r}; expected one of "
                f"{sorted(CLASSIFICATION_METRICS | REGRESSION_METRICS)}"
            )
    if average is not None:
        average = average.lower()
        if average not in AVERAGES:
            raise typer.BadParameter(
                f"unknown average {average!r}; expected one of {list(AVERAGES)}"
            )
    if label is not None:
        if metric not in ONE_LABEL:
            raise typer.BadParameter(
                f"{metric} is not about one label, so there is none to pick; "
                f"{', '.join(ONE_LABEL[:-1])} and {ONE_LABEL[-1]} take one, as in "
                '--metric "f1 of ironic"'
            )
        if not label.strip():
            raise typer.BadParameter(
                f'no label after "of"; name the one to score, as in --metric "{metric} of ironic"'
            )
        if average not in (None, "binary"):
            raise typer.BadParameter(
                f"--average {average} scores every label and '{metric} of {label}' scores "
                "one; drop one of the two"
            )
        # Naming a label already says binary.
        metric, average = f"{metric} of {label}", None
    return metric, average


def _checked_labels_as(labels_as: str | None, metric: str | None) -> str | None:
    """--labels-as is a name too, checked as early; a --metric that scores the other task
    contradicts it."""
    from iterate.adapters.data.tabular import LABELS_AS
    from iterate.core.scoring import task_for_metric

    if labels_as is None:
        return None
    labels_as = labels_as.strip().lower()
    if labels_as not in LABELS_AS:
        raise typer.BadParameter(
            f"--labels-as is one of {' | '.join(LABELS_AS)}, got {labels_as!r}"
        )
    if metric is not None and task_for_metric(metric) != LABELS_AS[labels_as]:
        other = "numbers" if labels_as == "classes" else "classes"
        raise typer.BadParameter(
            f"--metric {metric} scores {other} and --labels-as {labels_as} reads the labels "
            f"as {labels_as}; drop --metric and the run picks a metric for {labels_as}"
        )
    return labels_as


def _for_a_number(metric: str | None, labels_as: str | None, without: int = 0) -> str:
    """What to do where a column of numbers was to be read as labels. ``without``: how many
    of its rows hold none."""
    use = "use --metric mae, rmse or r2"
    if labels_as is not None:
        use = "use --labels-as numbers" if metric is None else f"{use} and leave --labels-as out"
    if without:
        hold = "row that holds" if without == 1 else "rows that hold"
        use = f"correct the {without:,} {hold} none and {use}"
    return f"for a number {use}"


def _refuse_labels_for_tables(
    folders: Sequence[Path], labels: Path | None, key: str | None
) -> None:
    if not folders and (labels is not None or key is not None):
        raise typer.BadParameter("--labels and --key describe a folder of images")


def _refuse_without_labels(labels: Path | None, key: str | None, target: str | None) -> None:
    if labels is None and (key or target):
        raise typer.BadParameter(
            "--key and --target describe --labels; pass --labels too, or leave them out: the "
            "labels are found for you"
        )


def _refuse_for_a_folder(
    *, drop: Sequence[str] | None, split_by: Sequence[str] | None
) -> None:
    """The flags that name a column, which a folder of images has not."""
    for flag, value in (("--drop", drop), ("--split-by", split_by)):
        if value:
            raise typer.BadParameter(
                f"{flag} names a column of a CSV, and a folder of images has none. Drop {flag}"
            )


def _refuse_for_images(*, compute: str, task: str | None, code: bool) -> None:
    """The three flags an image run cannot take, each named for what it would do."""
    if compute == "e2b":
        raise typer.BadParameter(
            "an image run trains on this machine, where its images and torch are; "
            "--compute e2b would see neither. Pass --compute local"
        )
    if task is not None:
        raise typer.BadParameter(
            "--task starts a prompt run, which reads text; these are images, so the run "
            "improves a model. Drop --task"
        )
    if not code:
        raise typer.BadParameter(
            "--spec picks a table estimator from a fixed list; an image run writes its own "
            "cells. Drop --spec"
        )


def _ensure_anthropic(consent: bool) -> None:
    import importlib.util

    from iterate.adapters.compute import deps

    if importlib.util.find_spec("anthropic") is not None:
        return
    if consent:
        console.print("[dim]installs: Anthropic's library, to call Claude[/dim]")
    if reason := deps.ensure_anthropic(consent=consent):
        raise typer.BadParameter(reason[-2000:])
    importlib.invalidate_caches()
    if importlib.util.find_spec("anthropic") is None:
        raise typer.BadParameter(
            "pip reported the install done, but this Python cannot import anthropic: "
            f"{sys.executable} -m pip install 'iterate-ai[anthropic]'"
        )
    console.print("[dim]installs: Anthropic's library is in[/dim]")


def _refuse_without_torch(consent: bool) -> None:
    """Refuses at once when torch is missing and the run may not install it; with
    consent the install waits until a folder's labels are known to fit the metric."""
    from iterate.adapters.compute import deps

    if not consent and not set(deps.installed()) >= deps.FROZEN:
        _ensure_torch(consent)


def _ensure_torch(consent: bool) -> None:
    from iterate.adapters.compute import deps

    if set(deps.installed()) >= deps.FROZEN:
        return
    if consent:
        console.print(
            "[dim]installs: torch and torchvision for this image run, about a gigabyte, "
            "with no time limit[/dim]"
        )
    if reason := deps.ensure_torch(consent=consent):
        raise typer.BadParameter(reason[-2000:])
    importlib.invalidate_caches()
    console.print("[dim]installs: torch and torchvision are in[/dim]")


def _prepare_image_run(dataset: Any, *, metric: str | None, average: str | None) -> Any:
    """Byte-named copies of every image, then the label checks again: dropping a
    holdout twin can empty a class that was full when the labels were first read."""
    from iterate.adapters.data import images
    from iterate.core import setup as run_setup_mod

    assert dataset.sources is not None  # both loaders set it
    try:
        prepared = images.prepare_images(dataset, dataset.sources[0])
    except images.OutsideDataError as exc:
        raise _refused(exc) from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    if refusal := run_setup_mod.refuse_labels(prepared.dataset, metric=metric, average=average):
        raise typer.BadParameter(refusal)
    try:
        run_setup_mod.check_label(metric, prepared.dataset, average=average)
    except ValueError as exc:
        raise typer.BadParameter(f"--metric: {exc}") from None
    # Builds the target once with the metric the run would take, so a label a model
    # cannot learn from is a message here instead of a failure after the baseline.
    _image_target(
        prepared,
        metric=metric or run_setup_mod.default_setup(prepared.dataset).metric,
        average=average,
    )
    left = (
        f", {len(prepared.dropped)} holdout images left out as byte copies of training images"
        if prepared.dropped
        else ""
    )
    console.print(
        f"[dim]images: {prepared.dataset.n_train} train / {prepared.dataset.n_test} holdout, "
        f"copied under names made from their bytes to "
        f"{escape(_home_tilde(prepared.cache_dir))}{left}[/dim]"
    )
    return prepared


def _image_target(prepared: Any, *, metric: str, average: str | None) -> Any:
    from iterate.targets.dl import DLModelTarget

    try:
        return DLModelTarget(
            prepared.dataset,
            column=prepared.column.column,
            metric=metric,
            average=average,
            image_size=prepared.image_size,
            profile=prepared.profile,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


def _copy_report(dataset: Any, run_dir: Path) -> None:
    """The monitor's report beside the training CSV the run read, into the run folder.
    A report that is a link is the user's own file, which prepare_images also skips."""
    from iterate.adapters.data import monitor

    if dataset.sources is None:
        return
    source = dataset.sources[0].parent / monitor.REPORT_JSON
    copy = run_dir / monitor.REPORT_JSON
    if copy.exists() or source.is_symlink() or not source.is_file():
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, copy)


def _rescore_winner_on_full_holdout(
    result: Any,
    full_dataset: Any,
    loop_target: Any,
    *,
    scores: Callable[[ExperimentResult], dict[str, Any]] | None = None,
    console: Any,
    ledger: SpendLedger | None = None,
    tuning: _TuningPlan | None = None,
    scoring: threading.Event | None = None,
) -> dict[str, Any] | None:
    """Measure the winning prompt once on the WHOLE holdout. ``scoring`` is set while it does.

    The search scored every candidate on a cheap slice so the comparison could be
    paired and affordable. That slice carries real sampling error — at 100 records
    around ±0.03 — so it is fine for choosing between prompts and not fine as the
    number a user quotes. This pays for one full pass, on the winner only, and that
    is the figure `prompts.yaml` reports.

    With a ``ledger``, a re-score the provider's spend limit has stopped, or one what
    is left of the tuning budget cannot cover, is skipped with a note. Only a re-score
    that is sent lifts the loop's cap to the whole budget, so a run that sends none
    keeps the stop that ended its loop.

    Never raises: a re-score that fails leaves the loop's number in place with a
    note, rather than losing a finished run to a last-minute model call.
    """
    from iterate.core import codegen
    from iterate.core.prompting import Prompt

    best = result.best
    if best is None or best.result is None or full_dataset.n_test <= loop_target._dataset.n_test:
        return None
    raw = best.result.artifacts.get(codegen.PROMPT_JSON)
    if not raw:
        return None
    try:
        submitted = json.loads(raw)
        winner = Prompt.from_dict(submitted)
    except (ValueError, TypeError, AttributeError):
        return None

    full_target = loop_target.rescored_on(full_dataset, winner)
    if ledger is not None and (skipped := _rescore_skipped(ledger, tuning, submitted, full_target)):
        console.print(
            f"[dim]final re-score skipped: {escape(skipped)}; keeping the loop score[/dim]"
        )
        return None
    if ledger is not None and (budget := ledger.budget()) is not None:
        ledger.set_cap(budget)
    console.print(
        f"[dim]re-scoring the winning prompt on all {full_dataset.n_test} holdout "
        f"records for the final number[/dim]"
    )
    scoring = scoring or threading.Event()
    try:
        scoring.set()
        final = full_target.baseline()
    except KeyboardInterrupt:
        _dim("final re-score stopped by Ctrl-C; keeping the loop score")
        return None
    except Exception as exc:
        console.print(
            f"[dim]final re-score failed ({type(exc).__name__}); keeping the loop score[/dim]"
        )
        return None
    finally:
        scoring.clear()
    if final.metrics is None:
        console.print(
            f"[dim]final re-score {escape(final.error or 'gave no score')}; "
            "keeping the loop score[/dim]"
        )
        return None
    return {
        "score": final.metrics.primary_value,
        "n": final.metrics.n_samples,
        **({"scores": scores(final)} if scores is not None else {}),
    }


def _rescore_skipped(
    ledger: SpendLedger, plan: _TuningPlan | None, submitted: Any, full_target: Any
) -> str | None:
    """Why the re-score is not run, or None. Priced from the tokens the winner's own
    submit measured per record, with what its retries cost beside them, else the
    estimate's dearest call, over the records the answer cache does not already answer."""
    from iterate.core import tuning
    from iterate.core.prompt_runtime import ProviderSpendLimit

    stop = ledger.stopped()
    if stop is not None and stop[0] == ProviderSpendLimit.code:
        return f"the provider stopped the calls ({stop[1]})"
    budget = ledger.budget()
    if plan is None or budget is None or plan.estimate is None or plan.row is None:
        return None
    measured = submitted if isinstance(submitted, dict) else {}

    def number(name: str) -> float | None:
        value = measured.get(name)
        return float(value) if isinstance(value, int | float) else None

    tokens_in, tokens_out = number("tokens_in_per_record"), number("tokens_out_per_record")
    per_record = plan.estimate.call[1]
    if tokens_in is not None and tokens_out is not None:
        # The served tokens are one call per record; the re-score's records are new to
        # the cache, so an unusable answer's retries are paid there too.
        records = number("records_measured") or 0.0
        if records > 0:
            tokens_in += (number("tokens_retried_in") or 0.0) / records
            tokens_out += (number("tokens_retried_out") or 0.0) / records
        per_record = tuning.per_call_usd(
            tokens_in,
            tokens_out,
            plan.row.usd_per_1m_in or 0.0,
            plan.row.usd_per_1m_out or 0.0,
        )
    cost = full_target.uncached_records() * per_record
    # Weighed as the pass's own admission weighs it, room for the calls in flight kept.
    left = budget - ledger.spent() - ledger.reserve()
    # A re-score the cache answers whole is free, and runs over any budget.
    if cost <= 0 or cost <= left:
        return None
    return (
        f"it would cost about {tuning.small_money(cost)} and "
        f"{tuning.small_money(max(left, 0.0))} of the tuning budget is left"
    )


def _read_starting_prompt(path: Path, *, say: bool = True) -> Any:
    """The user's production prompt, from yaml (system + user_template) or plain text.

    Plain text becomes the system message with a bare `{input}` template, which is
    what someone pasting the prompt they already run actually means. An earlier run's
    `prompts.yaml` gives the prompt it marked best. Any other yaml file with no `system`
    key is treated as text too, rather than silently producing an empty prompt that
    would score like a broken run.
    """
    import yaml

    from iterate.core.prompting import Prompt

    own = "If the file is a prompt of your own, put it in a .yaml file, indented under `system: |`"
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            payload = yaml.safe_load(raw)
        except (yaml.YAMLError, ValueError) as exc:  # A date there is not, such as 2024-13-45.
            raise typer.BadParameter(f"{path} is not valid yaml: {exc}\n{own}") from exc
        if (versions := _earlier_versions(payload)) is not None:
            marked = [version for version in versions if version.get("best")]
            if len(marked) != 1:
                do = (
                    f"{len(marked)} versions best; leave `best: true` only in the one to start from"
                    if marked
                    else "no version best; write `best: true` in the one to start from, in place "
                    "of any `best: false`"
                )
                raise typer.BadParameter(f"{path} marks {do}. {own}")
            best = marked[0]
            system, template = best.get("system") or "", best.get("user_template") or ""
            if not (system or template):
                raise typer.BadParameter(
                    f"the version {path} marks best holds no prompt; pass one prompt instead. {own}"
                )
            # Up to v0.7.1 a prompts.yaml given back was read as text, all of it one prompt.
            if _record_in(f"{system}\n{template}"):
                raise typer.BadParameter(
                    f"the version {path} marks best has an earlier run's record in its own text, "
                    "and the model must not read its scores; pass the prompts.yaml that text came "
                    "from, or move `best: true` to a version without one, in place of its `best: "
                    "false`. If the text is right as it is, put it in a .yaml file of its own, "
                    "indented under `system: |`"
                )
            if say:
                name = f"{best['version']}, " if best.get("version") else ""
                _dim(f"starting from {name}the version {path.name} marks best")
            return Prompt(system=str(system), user_template=str(template or "{input}"))
        if isinstance(payload, dict) and payload.get("system"):
            return Prompt(
                system=str(payload["system"]),
                user_template=str(payload.get("user_template") or "{input}"),
            )
    if not raw.strip():
        raise typer.BadParameter(f"{path} is empty")
    if held := _record_in(raw):
        raise typer.BadParameter(
            f"{path} holds {held}, and the model must not read that run's scores; pass the run's "
            "prompts.yaml itself, under a name that ends in .yaml, or only the prompt's own text. "
            f"{own}"
        )
    return Prompt(system=raw.strip(), user_template="{input}")


# At the top of every prompts.yaml. No other file has the first of these and one of the others.
_MODEL_LINE = re.compile(r"^[ \t>]*+model_under_test:", re.MULTILINE)
_TOP_LINE = re.compile(
    r"^[ \t>]*+(?:versions:|direction: (?:maximize|minimize))[ \t]*$", re.MULTILINE
)
# What a version copied out of a prompts.yaml by hand still has, in any kind of file: a
# line with its scores, and its name right above one or the mark its text begins with. An
# ordinary prompt can show `score: 0.93`, and `version: v2` or `system:` elsewhere.
_NUMBER = r"-?\d+\.\d+(?:e[-+]\d+)?"
# Lines no one else writes, which need no mark beside them: the best try's scores, those of
# the settings and the switches, and a label's, whole or cut at the width.
_OURS = (
    rf"(?:\w*full_holdout\w*:.*|score_(?:first_chunk|both_chunks|head_to_head): {_NUMBER}"
    rf"|(?:holdout|chunk):[ \t]*\n[ \t>]*+- {_NUMBER}"
    r"|.*: \{records: \d+,(?: said: \d+,.*)?)"
)
_SCORES = (
    rf"(?:{_OURS}|score: {_NUMBER}|metrics: \{{.+|by_label:"
    # What `metrics:` and a label's row hold past their first line. A line of JSON has a quote
    # or a brace, and so can a label: `f1 of 5" pipe`.
    rf'|"?(?:[^"{{}}\n]+|(?>[^"{{}}\n]+? of ).+): {_NUMBER}(?:, too_few: true)?[,}}])[ \t]*$'
)
_SCORE_LINE = re.compile(rf"^[ \t>]*+(?:- )?{_SCORES}", re.MULTILINE)
_VERSION_LINE = re.compile(
    rf"^[ \t>]*+(?:- )?(?:(?:model_under_test|user_template):|{_OURS}[ \t]*$"
    r"|system: \|[-+\d]*[ \t]*$"
    # A text a block cannot hold is written in quotes: one with a space at a line's end.
    r"|system: \"(?:.*\\|.* \"$)"
    r"|version: v\d+[ \t]*\n(?:[ \t>]*+(?:kind|by_label_shows): .*\n)*"
    rf"[ \t>]*+{_SCORES})",
    re.MULTILINE,
)


def _record_in(text: str) -> str | None:
    """What a text holds of an earlier run's prompts.yaml, in the words of a refusal. The top
    is refused as a whole: a line named there is one somebody deletes, and leaves the scores."""
    text = text.replace("\xa0", " ")  # What a mail or a web page makes of a space.
    if _MODEL_LINE.search(text) and _TOP_LINE.search(text):
        return "the top of an earlier run's prompts.yaml"
    scored = _SCORE_LINE.search(text)
    if scored is None or _VERSION_LINE.search(text) is None:
        return None
    line = text.count("\n", 0, scored.start()) + 1
    return f"an earlier run's scores (line {line})"


def _from_a_run(version: dict[str, Any]) -> bool:
    """A version a run wrote, whole or cut down by hand. An example in a prompt of the
    user's own has a key no run writes, or no prompt in it."""
    from iterate.deliver.prompt_record import VERSION_KEYS

    if "user_template" in version:
        return True
    named = re.fullmatch(r"v\d+", str(version.get("version"))) is not None
    judged = isinstance(version.get("best"), bool) or isinstance(version.get("score"), float)
    return "system" in version and (named or judged) and version.keys() <= VERSION_KEYS


def _earlier_versions(payload: Any) -> list[dict[str, Any]] | None:
    """The versions in an earlier run's prompts.yaml, whole or cut down by hand, or None for
    any other file. As text it would put that run's holdout scores in front of the model."""
    ours, versions = False, payload
    if isinstance(payload, dict):
        if payload.get("system"):
            return None
        ours, versions = payload.keys() >= {"model_under_test", "versions"}, payload.get("versions")
    # One version left without its dash reads as a mapping.
    listed = versions if isinstance(versions, list) else [versions]
    found = [v for v in listed if isinstance(v, dict) and (ours or _from_a_run(v))]
    return found if found or ours else None


def _check_harness(backend: str, *, saved: bool = False) -> None:
    """Refuse a harness backend that cannot run the loop, before anything is written."""
    from iterate.llm import factory

    if backend in factory.harness_backends():
        return
    named = (
        f"the saved backend {backend} (change it with `iterate setup`)"
        if saved
        else f"--backend {backend}"
    )
    if backend in factory.known_providers():
        raise typer.BadParameter(f"{named}: {factory.not_a_harness(backend)}")
    raise typer.BadParameter(
        f"{named}: not a backend iterate knows. Choose from {', '.join(factory.harness_backends())}"
    )


def _saved_for(backend: str, base_url: str | None, cfg: dict[str, Any]) -> dict[str, Any]:
    """What was saved for the harness, if this run's harness is the saved one. Its model
    name, its address and its key mean nothing to another backend, and the key saved
    for a server you run is that server's: another address does not get it."""
    from iterate.llm import factory

    # A file that names no backend says nothing of whose its key is: it is this run's.
    if "backend" in cfg and backend != cfg["backend"]:
        return {}
    kept = cfg.get("base_url")
    if base_url and kept and factory.is_self_hosted(backend):
        return cfg if factory.same_place(base_url, str(kept)) else {}
    return cfg


def _harness_address(backend: str, base_url: str | None, settings: Any) -> str | None:
    """Where the harness is called: the flag or the saved address, else the company's
    own, else what the environment holds for a server you run or for Ollama."""
    from iterate.llm import factory

    address = base_url or factory.resolve_base_url(backend, None)
    if address is None and factory.is_self_hosted(backend):
        return str(settings.iterate_backend_url)
    if address is None and backend == "ollama":
        return str(settings.ollama_host)
    return address


def _harness_key_variables(backend: str, base_url: str | None) -> str:
    """The variables a harness with no saved key reads its key from."""
    from iterate.llm import factory

    own = factory.own_key_env(factory.provider_name(backend, base_url))
    return f"{own} or ITERATE_BACKEND_API_KEY" if own else "ITERATE_BACKEND_API_KEY"


def _no_harness_key(
    backend: str, base_url: str | None, cfg: dict[str, Any], saved: dict[str, Any]
) -> str:
    """The refusal for a harness with no key: the variables this backend reads, and why
    a key that is saved was not used."""
    from iterate.llm import factory

    own = factory.own_key_env(factory.provider_name(backend, base_url))
    variables = _harness_key_variables(backend, base_url)
    text = f"backend {backend!r} requires --api-key, or {variables} in the environment"
    if own is None and factory.is_self_hosted(backend):
        text += " (OPENAI_API_KEY is not read for a server you run)"
    if cfg.get("api_key") and not saved.get("api_key"):
        text += f". The key saved is for {_whose_harness(cfg)}, so it is not sent here"
    return text


def _whose_harness(cfg: dict[str, Any]) -> str:
    """The backend the saved key and model belong to, with its address when one is saved."""
    from iterate.llm import factory

    where = f" at {factory.shown(str(cfg['base_url']))}" if cfg.get("base_url") else ""
    return f"{cfg.get('backend') or 'another backend'}{where}"


def _harness_model(
    backend: str, address: str | None, named: str | None, settings: Any
) -> str | None:
    """The model the harness runs: the one given or saved, else ITERATE_MODEL's, else
    Ollama's default. No other backend has a default, so there None means no one named a
    model. No company serves Ollama's default either: ITERATE_MODEL set to it, as
    .env.example sets it, names none at a company's address."""
    from iterate.llm import factory

    name = str(named or settings.iterate_model)
    if backend == "ollama":
        return name.strip() or _ollamas_default(settings)
    if named:
        return name
    if "iterate_model" not in settings.model_fields_set or not name.strip():
        return None
    ollamas_own = name == _ollamas_default(settings)
    return None if ollamas_own and factory.alias_for_base_url(address) else name


def _named_by(typed: str | None, saved: dict[str, Any]) -> str:
    """Where the name of the harness's model came from, as `_harness_model` finds it."""
    from iterate.llm.factory import NOBODY_NAMED

    if typed:
        return "from --model"
    if saved.get("model"):
        return "saved by `iterate setup`"
    settings = get_settings()
    # .env.example sets the default itself, so a copy of it names no model.
    if settings.iterate_model.strip() in ("", _ollamas_default(settings)):
        return NOBODY_NAMED
    return "from ITERATE_MODEL"


def _ollamas_default(settings: Any) -> str:
    return str(type(settings).model_fields["iterate_model"].default)


def _no_harness_model(
    backend: str, cfg: dict[str, Any], saved: dict[str, Any], settings: Any
) -> str:
    """The refusal for a harness no one named a model for, and why a model that is saved or
    in ITERATE_MODEL was not used."""
    text = (
        f"backend {backend!r} has no default model: pass --model, or save one with `iterate setup`"
    )
    if cfg.get("model") and not saved.get("model"):
        text += f". The model saved, {cfg['model']}, is for {_whose_harness(cfg)}"
    if "iterate_model" in settings.model_fields_set and settings.iterate_model.strip():
        text += f". ITERATE_MODEL names {settings.iterate_model}, an Ollama model"
    return text


def _harness_key(
    backend: str, base_url: str | None, saved: dict[str, Any], settings: Any
) -> tuple[str | None, str]:
    """The harness's key and where it came from: the key saved for this backend, else
    the variable of the company the address belongs to, else the generic slot."""
    from iterate.llm import factory

    if saved.get("api_key"):
        return str(saved["api_key"]), "the saved config"
    company = factory.provider_name(backend, base_url)
    key = _resolved_api_key_from_env(settings, company)
    own = factory.own_key_for(company, settings)
    return key, str(
        factory.own_key_env(company)
    ) if own and key == own else "ITERATE_BACKEND_API_KEY"


# ─── A run that picks its model ───────────────────────────────────────────────

# Characters a token at the fewest a call is billed: no tokenizer Day 8 measured comes
# near it, so a model over the serving budget even at it is over at any size.
_FLOOR_CHARS_PER_TOKEN = 6.0


def _one_or_several(target_model: str) -> str:
    """--target-model with commas: one name once the empty and repeated ones are dropped
    pins that name, several are kept for the screen."""
    names = list(dict.fromkeys(n.strip() for n in target_model.split(",") if n.strip()))
    if not names:
        raise typer.BadParameter("--target-model names no model")
    return names[0] if len(names) == 1 else target_model


def _screen_names(
    *,
    task: str | None,
    target_model: str | None,
    target_backend: str | None,
    target_base_url: str | None,
    providers: str | None,
) -> tuple[str, ...] | None:
    """The names a prompt run picks its model among, () for every model the providers
    serve; None for a run that pins one, as every run did before. A run picks with no
    --target-model and either --target-backend, which narrows it to that provider's
    models, or a list of allowed providers in force, saved by `iterate setup` or given
    with --providers; and with --target-model a,b,c. --target-base-url alone pins, as
    before."""
    if task is None:
        return None
    names = tuple(dict.fromkeys(n.strip() for n in (target_model or "").split(",") if n.strip()))
    if len(names) > 1:
        return names
    if target_model is not None:
        return None
    if target_backend is not None:
        return ()
    if target_base_url is not None:
        return None
    if providers is not None:
        return ()
    try:
        saved = userconfig.load_prompt_settings().allowed
    except userconfig.ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return () if saved is not None else None


@dataclass(frozen=True)
class _ScreenFrom:
    """The providers a run picks its model among, each with its key in hand, the names
    --target-model narrows them to, () for none, and the list in force. ``alone`` when
    --target-backend narrowed the run to its one provider."""

    providers: tuple[Provider, ...]
    names: tuple[str, ...]
    listed: tuple[str, ...] | None
    source: str
    alone: bool = False


def _screen_providers(
    *,
    names: tuple[str, ...],
    target_backend: str | None,
    target_base_url: str | None,
    providers: str | None,
    compute: str,
    install: bool,
    settings: Any,
    backend: str = "ollama",
    base_url: str | None = None,
) -> _ScreenFrom:
    """Every provider a run that picks its model may call, with its key in hand. Across
    the allowed providers, each is called with its saved key or its own variable, never
    the exported key of one model under test; one with no key, or not ready otherwise,
    is left out with a line, and the run is refused only when none is ready. Narrowed by
    --target-backend to one provider, it is resolved and refused as a pinned run's
    provider is, at --target-base-url where one is given, and the exported key is its
    own. Before the data is read, and free."""
    from iterate.llm import factory

    if compute == "e2b":
        raise typer.BadParameter(
            "a prompt run cannot use --compute e2b: its cells call the model under test, "
            "and the sandbox is handed no key for it. Pass --compute local"
        )
    if target_backend is not None:
        return _screen_one_provider(
            names=names,
            asked=target_backend.strip().lower(),
            target_base_url=target_base_url,
            providers=providers,
            install=install,
            settings=settings,
            backend=backend,
            base_url=base_url,
        )
    if target_base_url is not None:
        raise typer.BadParameter(
            "--target-base-url names where one model under test is served, and this run "
            "picks among models, each called at its provider's saved or public address. "
            "Name the provider served there with --target-backend to pick among its models, "
            "pass one model to --target-model, or save the address with `iterate setup`"
        )
    try:
        listed = None
        if providers is not None:
            try:
                listed = factory.allowed_names(providers.split(","))
            except factory.ProviderError as exc:
                raise factory.ProviderError(f"--providers {exc}") from exc
        saved = userconfig.load_prompt_settings(listed)
        allowed = factory.allowed_names(saved.allowed) if saved.allowed is not None else None
        order = allowed if allowed is not None else ("ollama",)
        if not order:
            raise factory.ProviderError(
                "the list of prompt providers you allow is empty. Allow one with `iterate "
                "setup` or --providers, or pin one model with --target-model"
            )
        entries = saved.providers if allowed is not None else _saved_entries(order[0], None)
        resolved = [
            factory.prompt_provider(n, saved=entries, settings=settings, environ={}) for n in order
        ]
    except (factory.ProviderError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if (os.environ.get(factory.TARGET_KEY_ENV) or "").strip():
        _dim(
            f"{factory.TARGET_KEY_ENV} is exported and not read: it is the key of the one "
            "provider --target-backend names, and this run picks among the models of the "
            "providers you allow, each called with its saved key or its own variable"
        )
    out: dict[str, str] = {
        p.name: why for p in resolved if (why := factory.not_ready(p, library=False))
    }
    if any(factory.wire_of(p.name) == "anthropic" for p in resolved if p.name not in out):
        try:
            _ensure_anthropic(install)
        except typer.BadParameter as exc:
            out["anthropic"] = str(exc.message)
    for p in resolved:
        if p.name not in out and (why := factory.not_ready(p)) is not None:
            out[p.name] = why
    for name, why in out.items():
        _dim(f"{name} left out: {why}")
    ready = tuple(p for p in resolved if p.name not in out)
    if not ready:
        said = ", ".join(f"{name} ({why})" for name, why in out.items())
        raise typer.BadParameter(
            f"none of the providers this run may pick from is ready: {said}. Save their keys "
            "with `iterate setup`, or pin one model with --target-model"
        )
    if providers is not None:
        source = "from --providers"
    elif allowed is not None:
        source = "saved by iterate setup"
    else:
        source = "the default with no list saved"
    return _ScreenFrom(providers=ready, names=names, listed=allowed, source=source)


def _screen_one_provider(
    *,
    names: tuple[str, ...],
    asked: str,
    target_base_url: str | None,
    providers: str | None,
    install: bool,
    settings: Any,
    backend: str,
    base_url: str | None,
) -> _ScreenFrom:
    """The one provider --target-backend narrows a run that picks to, at --target-base-url
    where one is given. It is the provider the flags name, as on a pinned run: held to the
    list in force, never handed the harness's address, and called with the exported
    target key where there is one, which goes to no other provider since the run calls
    no other. Refused, not left out, when it cannot be called."""
    from iterate.llm import factory

    given_as = f"--target-base-url {factory.shown(target_base_url)}" if target_base_url else ""
    try:
        flagged = _flagged_provider(
            asked=asked,
            target_backend=asked,
            address=target_base_url,
            given_as=given_as,
            backend=backend,
            base_url=base_url,
            target_base_url=target_base_url,
            providers=providers,
            settings=settings,
            fix_model="<model>",
        )
    except (factory.ProviderError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    one = flagged.provider
    if (why := factory.not_callable(one, given_as=given_as, library=False)) is not None:
        raise typer.BadParameter(why)
    if factory.wire_of(asked) == "anthropic":
        _ensure_anthropic(install)
    if (why := factory.not_callable(one, given_as=given_as)) is not None:
        raise typer.BadParameter(why)
    return _ScreenFrom(
        providers=(one,),
        names=names,
        listed=flagged.allowed,
        source=f"from --target-backend {asked}",
        alone=True,
    )


@dataclass
class _Thinking:
    """A model's second entrant in the model screen: the lowest level it thinks at,
    asked beside the setting it starts at. ``setting`` keeps its probe, its own price,
    its seconds and what its passes spent once probed; ``left_out`` says why it was left
    out, None while it is in; ``entered`` once the screen asked it."""

    settings: CallSettings
    name: str
    setting: Any = None
    ask: Any = None
    left_out: str | None = None
    entered: bool = False
    checked: bool = False
    cached_first: int = 0
    # Left out by the model screen's fit, beside the other candidates: the settings
    # search weighs it again under its own money rule.
    fit_out: bool = False

    @property
    def label(self) -> str:
        from iterate.core.call_settings import label

        return label(self.setting.settings if self.setting is not None else self.settings)

    @property
    def screened(self) -> bool:
        """Asked by the screen and kept: a setting the model may go on with."""
        return self.entered and self.left_out is None


@dataclass
class _Seat:
    """One model a run that picks may ask, as it asks it, and what it learned of it."""

    candidate: ModelCandidate
    asking: _Asking
    scope: str
    counted_in: int | None = None
    verdict: _Verdict | None = None
    serving: Any = None
    # The base sample's answers to the starting prompt the screen left in the cache.
    cached_first: int = 0
    probe_seconds: float | None = None
    thinking: _Thinking | None = None
    # Its entrants' names in the screen: the one at its starting setting, and the one
    # that ranked best; the seat's own name where it had one entrant.
    start_entrant: str = ""
    best_entrant: str = ""
    # Why the screen left its starting setting out, where its thinking one stayed in.
    start_out: str | None = None

    @property
    def name(self) -> str:
        return self.candidate.display

    @property
    def two_entrants(self) -> bool:
        """The screen asked it at its starting setting and at its thinking one."""
        return self.thinking is not None and self.thinking.entered

    @property
    def chose_thinking(self) -> bool:
        return self.thinking is not None and self.best_entrant == self.thinking.name

    @property
    def plan(self) -> _TuningPlan:
        return _TuningPlan(
            self.candidate.provider,
            self.candidate.model,
            budget=None,
            free=self.candidate.free,
            row=self.candidate.price,
            tiers=self.candidate.tiers,
        )


@dataclass
class _FreeScreen:
    """What the free part of a run that picks its model settled: the providers, every
    candidate with why each left out was, the models still in, and the wall that prices
    them."""

    source: _ScreenFrom
    found: Found
    seats: list[_Seat]
    wall: Wall
    records: _Records
    typical: str
    # The screen's entrants by name, each with the model it asks.
    entrants: dict[str, _Seat] = field(default_factory=dict)


def _screen_free(
    dataset: Any,
    *,
    screen: _ScreenFrom,
    sample: _Sample,
    task: str,
    prompt_file: Path | None,
    metric: str | None,
    max_tokens: int | None,
    effort: str | None,
    serving_budget: float | None,
    tuning_budget: float | None,
    requests_per_hour: int,
    clouds: tuple[str, ...] | None,
    region: str | None,
    in_loop: int,
    cache_path: Path,
    max_iterations: int,
    patience: int,
) -> _FreeScreen:
    """The free part of a run that picks its model: every allowed provider's models
    listed and priced, each checked against its page, its rules and the flags, then the
    serving budget at each one's fewest tokens, older Claude models pruned on what a
    record costs, and the tuning budget at its share. Every refusal a run that picks can
    earn before a paid call is made here, and the line naming who gets records ends it."""
    from iterate.core import api_prices, candidates, serving
    from iterate.core import prices as prices_mod
    from iterate.llm import factory

    names = ", ".join(p.name for p in screen.providers)
    narrowed = f", narrowed to {', '.join(screen.names)}" if screen.names else ""
    if screen.alone:
        one = screen.providers[0]
        at = f" at {factory.shown(one.base_url)}" if one.base_url else ""
        _dim(
            f"model screen: iterate picks the model among the models {one.name} serves{at} "
            f"({screen.source}){narrowed}"
        )
    else:
        _dim(
            f"model screen: iterate picks the model among the providers you allow ({names}, "
            f"{screen.source}){narrowed}"
        )
    budgeted = serving_budget is not None or tuning_budget is not None
    try:
        found = candidates.list_candidates(
            screen.providers,
            named=screen.names or None,
            budgeted=budgeted,
            pages=api_prices.Pages(),
            alone=screen.alone,
        )
    except candidates.KeyRefusedError as exc:
        raise typer.BadParameter(str(exc)) from exc
    for name, why in found.providers_out.items():
        _dim(f"{name} left out: {why}")
    if found.unmatched:
        _refuse_unmatched(found, screen)
    by_name = {p.name: p for p in screen.providers}
    askings: dict[tuple[str, str], _Asking] = {}

    def settled(candidate: ModelCandidate) -> CallSettings:
        provider = by_name[candidate.provider]
        asking = _asking_for(
            dataset,
            under_test=provider,
            backend=provider.name,
            model=candidate.model,
            task=task,
            prompt_file=prompt_file,
            metric=metric,
            max_tokens=max_tokens,
            effort=effort,
            card=candidate.card,
            rules=candidate.rules,
        )
        askings[candidate.provider, candidate.model] = asking
        return asking.settings

    candidates.settle(found, settled)
    seats = [
        _Seat(
            c,
            askings[c.provider, c.model],
            factory.cache_scope(c.provider, by_name[c.provider].base_url),
        )
        for c in found.kept
    ]
    if not seats:
        _refuse_no_candidate(found, alone=screen.alone)
    first = seats[0].asking
    records = _Records.of(dataset, first, in_loop)
    prices = serving.load_prices(clouds, region)
    rows = [seat.candidate.price for seat in seats if seat.candidate.price is not None]
    wall = serving.Wall(
        requests_per_hour=requests_per_hour,
        prices=prices.model_copy(update={"api_models": rows}),
        budget=serving_budget,
        reread=prices_mod.reread(clouds, region),
    )
    free = _FreeScreen(screen, found, seats, wall, records, _typical_record(records))
    if serving_budget is not None:
        _screen_floor(free)

    def shares() -> dict[str, Any]:
        found: dict[str, Any] = {}
        for seat in free.seats:
            found[seat.name] = _share(
                free,
                seat,
                sample=sample,
                cache_path=cache_path,
                max_iterations=max_iterations,
                patience=patience,
            )
            if (other := seat.thinking) is not None and other.left_out is None:
                found[other.name] = _share(
                    free,
                    seat,
                    sample=sample,
                    cache_path=cache_path,
                    max_iterations=max_iterations,
                    patience=patience,
                    settings=other.settings,
                )
        return found

    if tuning_budget is None and any(seat.candidate.paid for seat in free.seats):
        # The estimate counts the thinking entrants a budget would let the screen ask.
        _screen_thinking(free)
        _refuse_unbounded(
            list(shares().values()),
            sample=sample,
            alone=screen.alone,
            twice=sum(_thinking_in(seat) for seat in free.seats),
        )
    claude = [
        seat
        for seat in free.seats
        if seat.candidate.provider == "anthropic"
        and (row := seat.candidate.price) is not None
        and row.usd_per_1m_in is not None
        and row.usd_per_1m_out is not None
    ]
    if claude:
        _count_claude(free, claude, sample=sample, named=bool(screen.names))
    _screen_thinking(free)
    if tuning_budget is not None:
        _fit_tuning(free, shares(), tuning_budget)
    for line in candidates.grouped(found.left_out):
        _dim(f"left out before any probe: {line}")
    for seat in free.seats:
        if seat.thinking is not None and seat.thinking.left_out is not None:
            _dim(f"left out before any probe: {seat.thinking.name}: {seat.thinking.left_out}")
    if len(free.seats) < 2:
        for seat in free.seats:
            seat.thinking = None
    if not free.seats:
        _refuse_no_candidate(found, alone=screen.alone)
    _dim(f"candidates ({len(free.seats)}): " + "; ".join(_seat_words(seat) for seat in free.seats))
    screened = len(free.seats) > 1
    _dim(
        _notice_line(
            free.seats,
            each=sample.size if screened else 1,
            more=sample.check - sample.size if screened else 0,
            counted=bool(claude),
            alone=screen.alone,
            searched=screened and any(_takes_settings(seat.asking) for seat in free.seats),
            settings_rows=(
                (sample.size, sample.check - sample.size)
                if not screened and _takes_settings(free.seats[0].asking)
                else None
            ),
            twice=sum(_thinking_in(seat) for seat in free.seats),
            switch_rows=(
                (sample.size if sample.check + sample.size <= dataset.n_train else 0)
                if screened
                else None
            ),
        )
    )
    return free


def _screen_thinking(free: _FreeScreen) -> None:
    """Each model the screen asks with thinking off that can think gets one entrant
    more, at the lowest level it thinks at: only where more than one model is
    screened."""
    from iterate.core import call_settings

    if len(free.seats) < 2:
        return
    for seat in free.seats:
        asking = seat.asking
        found = call_settings.screen_thinking(
            asking.settings, asking.rules, asking.asked, think_cap=asking.think_cap
        )
        if found is not None:
            seat.thinking = _Thinking(found, f"{seat.name} ({call_settings.label(found)})")


def _widen_thinking(seat: _Seat) -> None:
    """Its thinking entrant, not probed yet, given its level's room again from the seat's
    room to think, which a probe asked again after a cut widened, as the settings search
    gives every other level."""
    from iterate.core import call_settings

    thinking, asking = seat.thinking, seat.asking
    if thinking is None or thinking.setting is not None:
        return
    room = call_settings.level_cap(
        call_settings.level_of(thinking.settings),
        rules=asking.rules,
        asked=asking.asked,
        think_cap=asking.think_cap,
    )
    if room is not None:
        thinking.settings = dataclasses.replace(thinking.settings, max_tokens=room)


def _thinking_in(seat: _Seat) -> bool:
    """A model whose thinking entrant is still in."""
    return seat.thinking is not None and seat.thinking.left_out is None


def _thinking_name(seat: _Seat) -> str:
    """Its thinking entrant's name while that is in, else nothing."""
    return seat.thinking.name if seat.thinking is not None and _thinking_in(seat) else ""


def _takes_settings(asking: _Asking) -> bool:
    """Whether the settings search would ask a model at a setting but its first."""
    from iterate.core import call_settings

    low, high = call_settings.settings_list(
        asking.settings, asking.rules, asking.asked, think_cap=asking.think_cap
    )
    return len(low) > 1 or bool(high)


def _refuse_unmatched(found: Found, screen: _ScreenFrom) -> NoReturn:
    """--target-model names a model no provider read serves; a provider whose list or
    price page could not be read is said to be unchecked, not to lack it."""
    read = [p.name for p in screen.providers if p.name not in found.providers_out]
    unread = list(found.providers_out)
    its = "its" if len(unread) == 1 else "their"
    if not read:
        said = (
            f"which could not be checked: {', '.join(unread)} left out, {its} model list or "
            "price page unread. Run again, or check"
        )
    else:
        said = (
            f"which {read[0]} does not serve this key"
            if len(read) == 1
            else f"which none of {', '.join(read)} serves this key"
        )
        said += (
            f"; {', '.join(unread)} could not be checked, {its} model list or price page "
            "unread. Run again, or check"
            if unread
            else ". Check"
        )
    raise typer.BadParameter(
        f"--target-model names {', '.join(found.unmatched)}, {said} the names in each "
        "provider's model list"
    )


def _count_claude(free: _FreeScreen, claude: list[_Seat], *, sample: _Sample, named: bool) -> None:
    """Anthropic's free count of each priced Claude model's cost a record, sent the
    probe's own record so it gets nothing the probes do not, and the older models it
    prices out left out unless the run named its models."""
    from iterate.core import candidates
    from iterate.core.prompt_runtime import _tool_for
    from iterate.llm import factory

    lead = claude[0].asking
    shape = candidates.RecordShape(
        system=lead.prompt.system,
        record=lead.prompt.rendered_for(sample.first, lead.columns),
        tool=_tool_for(lead.labels, lead.numeric, strict=False),
        typical_chars=len(free.typical) or None,
    )
    by_seat = {seat.candidate.model: seat for seat in claude}

    def count(candidate: ModelCandidate, messages: list[Any], tools: list[Any]) -> int:
        seat = by_seat[candidate.model]
        return factory.count_tokens(
            seat.asking.under_test,
            candidate.model,
            messages,
            tools=[seat.asking.tool],
            settings=seat.asking.settings,
        )

    _dim(
        "Anthropic's free token count gets 1 training record, the one the probes send, "
        f"to price a record on each of {len(claude)} Claude model"
        f"{'' if len(claude) == 1 else 's'}, the label never sent"
    )
    counts = candidates.prune_claude(free.found, shape, count, named=named)
    kept = {c.model for c in free.found.kept if c.provider == "anthropic"}
    free.seats = [
        seat
        for seat in free.seats
        if seat.candidate.provider != "anthropic" or seat.candidate.model in kept
    ]
    for seat in claude:
        counted = counts.get(seat.candidate.model)
        seat.counted_in = counted.tokens_in if counted is not None else None
    uncounted = [seat.candidate.model for seat in claude if seat.counted_in is None]
    if len(uncounted) == 1 and not named:
        _dim(
            f"anthropic {uncounted[0]}: kept, as its free token count did not answer, so it "
            "was not weighed against the other models of its line"
        )
    elif uncounted and not named:
        _dim(
            f"anthropic {', '.join(uncounted)}: kept, as their free token counts did not "
            "answer, so they were not weighed against the other models of their lines"
        )


def _seat_words(seat: _Seat) -> str:
    """A candidate in a few words: its name, its price and its flags."""
    from iterate.core.tuning import per_million

    row = seat.candidate.price
    if seat.candidate.free:
        price = "no API fees"
    elif row is None:
        price = "not priced"
    else:
        price = f"{per_million(row.usd_per_1m_in)}/{per_million(row.usd_per_1m_out)} per 1M"
    flags = [f for f in seat.candidate.flags if f != "not priced"]
    return f"{seat.name} ({', '.join([price, *flags])})"


def _notice_line(
    seats: list[_Seat],
    *,
    each: int,
    more: int = 0,
    counted: bool = False,
    alone: bool = False,
    searched: bool = False,
    settings_rows: tuple[int, int] | None = None,
    twice: int = 0,
    switch_rows: int | None = None,
) -> str:
    """Who receives the run's records before it chooses, and how many each gets: ``each``
    to every model, and ``more`` to the top 2. ``counted`` when Anthropic's free token
    count was sent the probes' record; ``alone`` when --target-backend narrowed the run
    to one provider; ``searched`` when the top 2 may be asked the same records again at
    each setting of the settings search; ``settings_rows`` the base and check rows the
    settings search asks the one model of a run, at each setting it tries; ``twice`` the
    most models the screen asks once with thinking off and once thinking, since a probe
    can still settle a model's start at a level that thinks; ``switch_rows`` the fresh
    training records each switch in the loop sends both pairs, 0 where the training rows
    hold no fresh chunk and a switch reads the rows the top 2 got."""
    models: dict[str, int] = {}
    for seat in seats:
        models[seat.candidate.provider] = models.get(seat.candidate.provider, 0) + 1
    if counted:
        models.setdefault("anthropic", 0)
    records = f"{each:,} training record{'' if each == 1 else 's'}"

    def sent(provider: str, n: int) -> str:
        to = "its model" if n == 1 else f"each of its {n} models"
        if not (counted and provider == "anthropic"):
            return f"{provider}, {records} to {to}"
        if not n:
            return f"{provider}, 1 training record to its free token count"
        if each == 1:
            return f"{provider}, {records} to {to} and to its free token count"
        return f"{provider}, {records} to {to}, and 1 of them to its free token count"

    parts = [sent(provider, n) for provider, n in models.items()]
    top2 = (
        f"; the screen asks at most {twice:,} of the models twice, once with thinking off and "
        "once thinking"
        if twice
        else ""
    )
    top2 += f"; the top 2 get {more:,} more each" if more > 0 else ""
    if searched:
        top2 += "; the top 2 models get the same records again at each setting the settings "
        top2 += "search tries"
    if settings_rows is not None:
        base, check = settings_rows
        top2 += (
            f"; it gets the first {base:,} training records at each setting the settings "
            f"search tries, and its top 2 settings {check:,} more"
        )
    chunk = ""
    if switch_rows:
        chunk = (
            f"; each such try also sends {switch_rows:,} more training records to that model "
            "and to the one the run is at"
        )
    elif switch_rows == 0 and more > 0:
        chunk = (
            f"; each such try also sends that model the {more:,} more the top 2 get, where it "
            "was not one of them"
        )
    return (
        f"records go to {len(models)} provider{'' if len(models) == 1 else 's'} before the "
        f"model is chosen: {'; '.join(parts)}{top2}, the label never sent. The holdout goes to "
        "the model chosen, and to another model the screen kept only when the loop tries the "
        f"best prompt there{chunk}. Pin one with --target-model"
        + ("" if alone else ", or narrow with --providers")
    )


def _refuse_no_candidate(found: Found, spent: str = "", *, alone: bool = False) -> NoReturn:
    from iterate.core import candidates

    reasons = [*(f"{n} ({why})" for n, why in found.providers_out.items())]
    reasons += candidates.grouped(found.left_out)
    said = "; ".join(reasons) if reasons else "no provider listed a model"
    raise typer.BadParameter(
        f"no model is left to pick from: {said}.{' ' + spent if spent else ''} Pin one with "
        "--target-model, or "
        + (
            "name another provider with --target-backend"
            if alone
            else "allow another provider with --providers"
        )
    )


def _typical_record(records: _Records) -> str:
    """The median-length rendered training record, the one the free floor prices."""
    return sorted(records.train, key=len)[len(records.train) // 2] if records.train else ""


def _floor_priced(
    wall: Wall, *, provider: str, model: str, prompt: Prompt, typical: str
) -> tuple[Priced, ServingFacts]:
    """What the starting prompt serves for on a model at its fewest tokens: the prompt
    and a typical record at 6 characters a token, no tool prompt, and one token out, with
    the facts it was priced from. Free: before any call."""
    from iterate.core import serving

    prompt_chars = len(prompt.system) + len(prompt.user_template)
    chars = len(prompt.system) + len(typical)
    facts = serving.facts_from_prompt(
        None,
        provider=provider,
        model=model,
        prompt_chars=prompt_chars,
        why_estimated="no record is measured before any call",
        probe=serving.ProbeTokens(
            tokens_in=max(1.0, chars / _FLOOR_CHARS_PER_TOKEN),
            tokens_out=1.0,
            prompt_chars=prompt_chars,
        ),
    )
    return wall.price(facts), facts


def _refuse_under_floor(
    wall: Wall, *, provider: str, model: str, prompt: Prompt, typical: str
) -> None:
    """A pinned prompt run held to the free floor a run that picks is held to: refused
    before the Researcher, the ledger and the probe when even the fewest tokens serve over
    --serving-budget. A model the wall cannot price passes: the run's own check says so
    after its probe."""
    from iterate.schemas.serving import money

    assert wall.budget is not None
    priced, facts = _floor_priced(
        wall, provider=provider, model=model, prompt=prompt, typical=typical
    )
    if priced.usd_per_month is None or priced.fits:
        return
    raise typer.BadParameter(
        "even at its fewest tokens (the starting prompt and a typical record at "
        f"{_FLOOR_CHARS_PER_TOKEN:g} characters a token, one token out, no tool prompt), the "
        f"starting prompt on {model} serves for about ${priced.usd_per_month:,.2f} a month at "
        f"{wall.requests_per_hour:,} requests an hour, above your --serving-budget of "
        f"{money(wall.budget)}{_over_budget_tail(wall, facts)}. Nothing was spent."
    )


def _screen_floor(free: _FreeScreen) -> None:
    """Leaves out each model the serving budget rules out even at its fewest tokens: its
    starting prompt and a typical record at 6 characters a token, no tool prompt, and one
    token out. Free: before any call."""
    from iterate.schemas.serving import money

    wall = free.wall
    assert wall.budget is not None
    for seat in list(free.seats):
        priced, _ = _floor_priced(
            wall,
            provider=seat.candidate.provider,
            model=seat.candidate.model,
            prompt=seat.asking.prompt,
            typical=free.typical,
        )
        if priced.usd_per_month is None:
            _seat_out(
                free,
                seat,
                f"its serving cost cannot be priced ({priced.unpriced_because}), so "
                "--serving-budget cannot hold it",
            )
        elif not priced.fits:
            _seat_out(
                free,
                seat,
                f"even at its fewest tokens it serves for about ${priced.usd_per_month:,.2f} a "
                f"month at {wall.requests_per_hour:,} requests an hour, above your "
                f"--serving-budget of {money(wall.budget)}",
            )


def _seat_out(free: _FreeScreen, seat: _Seat, why: str) -> None:
    """Leaves a candidate out of the run, with the reason."""
    free.seats = [s for s in free.seats if s is not seat]
    free.found.kept = [c for c in free.found.kept if c is not seat.candidate]
    free.found.left_out.append(seat.candidate.leave_out(why))


def _share(
    free: _FreeScreen,
    seat: _Seat,
    *,
    sample: _Sample,
    cache_path: Path,
    max_iterations: int,
    patience: int,
    settings: CallSettings | None = None,
) -> Any:
    """A candidate's share of the run, before any call: its call sized from Anthropic's
    free count where one was made, else at its densest for Claude and at the characters
    for the rest, and its answer at a typical size for its request shape and provider.
    ``settings`` sizes its thinking entrant instead, its answer reckoned by its level."""
    from iterate.core import call_settings, tuning

    candidate = seat.candidate
    name = seat.name
    if settings is not None and seat.thinking is not None:
        name = seat.thinking.name
    if not candidate.paid:
        return tuning.ScreenShare(name, 0.0, 0.0, 0.0, 0.0, free=True, group=seat.name)
    asking = seat.asking
    text = len(asking.prompt.system) + len(free.typical)
    guess = tuning.call_tokens_in(text, asking.tool)
    if seat.counted_in is not None:
        counted = len(asking.prompt.system) + len(
            asking.prompt.rendered_for(sample.first, asking.columns)
        )
        in_factor = tuning.in_factor_of(seat.counted_in, counted, asking.tool)
    elif candidate.provider == "anthropic":
        words = guess - tuning.TEMPLATE_TOKENS
        in_factor = (tuning.claude_tokens_in_at_most(words) + tuning.TEMPLATE_TOKENS) / guess
    else:
        in_factor = 1.0
    level = (
        call_settings.level_answer(settings, asking.rules) if settings is not None else None
    )
    if settings is not None:
        asking = dataclasses.replace(asking, settings=settings)
    if level is not None:
        answer = tuning.AnswerSize(level, "reckoned by its level")
    elif asking.settings.tool == "auto" or asking.settings.thinking == "adaptive":
        # A model that thinks first writes its thinking before the call.
        answer = tuning.ASSUMED_ANSWER_AUTO
    elif candidate.provider == "anthropic":
        answer = tuning.ASSUMED_ANSWER_CLAUDE_FORCED
    else:
        answer = tuning.ASSUMED_ANSWER
    est = _sized(
        free.records,
        asking=asking,
        plan=seat.plan,
        sample=sample,
        loop=free.records.loop,
        rest=free.records.rest,
        answer=answer,
        in_factor=in_factor,
        cache_path=cache_path,
        max_iterations=max_iterations,
        patience=patience,
    )
    return tuning.share_of(est, name=name, group=seat.name)


def _refuse_unbounded(
    shares: list[Any], *, sample: _Sample, alone: bool = False, twice: int = 0
) -> NoReturn:
    """A run that would pick among paid models with no --tuning-budget, refused with
    what the screen is likely to spend; ``twice`` the models it would ask thinking too."""
    from iterate.core import tuning

    screen = sum(share.probe + share.screen for share in shares)
    whole = tuning.screen_whole(shares)
    paid = sorted({share.name.split(" ", 1)[0] for share in shares if not share.free})
    raise typer.BadParameter(
        f"a run that picks its model asks each of {len(shares) - twice} candidates on "
        f"{sample.size:,} training records"
        + (f", at most {twice} of them twice, once thinking" if twice else "")
        + f", among them paid models of {', '.join(paid)}: "
        f"about {tuning.small_money(screen)} for the screen and about "
        f"{tuning.small_money(whole)} with the dearest one's baseline and first experiment, "
        "and only --tuning-budget bounds it. Pass --tuning-budget"
        + (
            ", or pin one model with --target-model"
            if alone
            else ", pin one model with --target-model, or allow only free providers with "
            "--providers"
        )
    )


def _fit_tuning(
    free: _FreeScreen,
    shares: dict[str, Any],
    budget: float,
    *,
    spent: float = 0.0,
    probed: bool = False,
) -> None:
    """Leaves out the dearest candidate, each named with what it needs by itself, until
    every screen and the dearest survivor's rest fit ``budget``. ``probed`` once the
    probes are sent and paid in ``spent``. A model's thinking entrant counts as one of
    its own, and every paid thinking entrant is left out, the dearest first, before any
    model is, then comes back where the budget carries it beside the models kept."""
    from iterate.core import tuning

    thinkers = {
        seat.thinking.name: seat
        for seat in free.seats
        if _thinking_in(seat) and seat.thinking is not None and seat.thinking.name in shares
    }
    entrants = [shares[seat.name] for seat in free.seats]
    entrants += [shares[name] for name in thinkers]
    kept, out = tuning.fit_screen(entrants, budget, spent, first=thinkers)
    what = "its screen" if probed else "its probe, its screen"
    thinking_out = any(share.name in thinkers for share in out) and not any(
        share.name in thinkers and not share.free for share in kept
    )
    gone = (
        "the paid thinking settings"
        if any(share.name in thinkers and share.free for share in kept)
        else "the thinking settings"
    )
    for share in out:
        why = (
            f"needs about {tuning.small_money(share.alone)} for {what}, its "
            f"baseline and its first experiment, and beside the others your --tuning-budget "
            f"of {tuning.budget_text(budget)} cannot carry it"
        )
        thinker = thinkers.get(share.name)
        if thinker is not None and thinker.thinking is not None:
            thinker.thinking.left_out = why + "; a thinking setting is left out before any model"
            thinker.thinking.fit_out = True
            continue
        seat = next((seat for seat in free.seats if seat.name == share.name), None)
        if seat is not None:
            _seat_out(
                free,
                seat,
                why + (f", even with {gone} left out first" if thinking_out else ""),
            )


@dataclass(frozen=True)
class _Chosen:
    """The model a run that picks goes on with, what its probe left in hand, the
    screen's leaderboard, and the settings search's where one ran. ``pool`` is every
    (model, setting) the loop may switch to, in rank order, the chosen one among them."""

    settled: UnderTest
    asking: _Asking
    plan: _TuningPlan
    probe: _Probe
    run: str
    ledger: SpendLedger
    board: _Board
    cached_first: int = 0
    settings: _SettingsBoard | None = None
    measured: _PassSize | None = None
    pool: tuple[_Pair, ...] = ()
    pool_at: str = ""


def _screen_paid(
    free: _FreeScreen,
    *,
    ctx: typer.Context,
    sample: _Sample,
    cache_path: Path,
    max_tokens: int | None,
    tuning_budget: float | None,
    max_iterations: int,
    patience: int,
    dataset: Any,
    metric: str,
    interactive: bool = False,
) -> _Chosen:
    """The paid part: the run's ledger opens with every candidate's own price, each is
    probed at its own settings, a probe cut at the default cap asked again with room to
    think (a free-text one cut at its sized room, with the rooms it had before, its
    thinking entrant's among them), and the tuning budget held again at what the probes
    measured. More than one model left is screened, the serving budget held at each
    entrant's first pass, and the one chosen is the best the tuning budget can still
    carry through its baseline and first experiment."""
    from iterate.core import call_settings, candidates, tuning
    from iterate.core.prompt_runtime import TuningBudgetSpent
    from iterate.llm import factory

    _ignore_run_folder(Path(get_settings().iterate_runs_dir))
    run = uuid.uuid4().hex
    ledger = _open_screen_ledger(cache_path, run, free.seats, sample=sample, budget=tuning_budget)
    ctx.call_on_close(ledger.close)
    counted = (
        f", counted under --tuning-budget {tuning.budget_text(tuning_budget)}"
        if tuning_budget is not None
        else ""
    )
    thinkers = sum(_thinking_in(seat) for seat in free.seats)
    _dim(
        f"probes: one call to each of {len(free.seats)} model"
        f"{'' if len(free.seats) == 1 else 's'} on a training record"
        + (f", then one thinking to at most {thinkers:,} of them" if thinkers else "")
        + counted
    )
    before = len(free.found.left_out)
    probed = list(free.seats)
    for seat in probed:
        began = time.monotonic()
        verdict = _probe_seat(seat, sample, cache_path=cache_path, run=run, ledger=ledger)
        cut_at = _probed_at(seat.asking, verdict)
        if verdict.cut and max_tokens is None and (room := _room_after_cut(cut_at)) is not None:
            _dim(
                f"probe of {seat.name}: it wrote all {cut_at.settings.max_tokens:,} tokens "
                f"an answer is allowed, so it is asked again with room for {room:,}"
            )
            seat.asking = _widened(cut_at, room)
            _widen_thinking(seat)
            began = time.monotonic()
            verdict = _probe_seat(seat, sample, cache_path=cache_path, run=run, ledger=ledger)
        seat.probe_seconds = time.monotonic() - began
        seat.verdict = verdict
        if verdict.probe is None:
            _seat_out(free, seat, f"{verdict.why} {verdict.cost}")
            continue
        if verdict.probe.settings is not None:
            seat.asking = dataclasses.replace(seat.asking, settings=verdict.probe.settings)
        ledger.measure(
            seat.scope,
            seat.candidate.model,
            in_factor=verdict.probe.in_factor,
            max_tokens=seat.asking.settings.max_tokens,
        )
        if seat.thinking is not None and call_settings.thinks(seat.asking.settings):
            # A refused effort none moved the start up to the level its thinking entrant
            # would ask.
            _dim(
                f"{seat.name}: its probe settled at {_label_of(seat.asking.settings)}, which "
                "thinks, so the screen asks it at that one setting"
            )
            seat.thinking = None
    _screen_measured(free)
    _probe_thinking(
        free,
        ledger,
        sample=sample,
        cache_path=cache_path,
        run=run,
        dataset=dataset,
        metric=metric,
        max_iterations=max_iterations,
        patience=patience,
    )
    shares: dict[str, Any] = {}
    if tuning_budget is not None and len(free.seats) > 1:
        for seat in free.seats:
            shares[seat.name] = _measured_share(
                free,
                seat,
                sample=sample,
                cache_path=cache_path,
                max_iterations=max_iterations,
                patience=patience,
            )
            if _thinking_in(seat) and seat.thinking is not None:
                shares[seat.thinking.name] = _measured_share(
                    free,
                    seat,
                    sample=sample,
                    cache_path=cache_path,
                    max_iterations=max_iterations,
                    patience=patience,
                    thinking=True,
                )
        _fit_tuning(free, shares, tuning_budget, spent=ledger.spent(), probed=True)
    for line in candidates.grouped(free.found.left_out[before:]):
        _dim(f"left out by its probe: {line}")
    for seat in free.seats:
        thinking = seat.thinking
        if thinking is not None and thinking.setting is not None and thinking.left_out:
            _dim(f"left out by its probe: {thinking.name}: {thinking.left_out}")
    if len(free.seats) < 2:
        for seat in free.seats:
            seat.thinking = None
    spent = _spent_words(ledger, probed, "The probes")
    if not free.seats:
        ledger.close()
        _refuse_no_candidate(free.found, spent, alone=free.source.alone)
    probes = ledger.totals()
    outcome = None
    search: _SearchRun | None = None
    stage, what = "the screen", "The probes and the screen"
    try:
        if len(free.seats) > 1:
            before = len(free.found.left_out)
            outcome = _screen_seats(
                free,
                ledger,
                dataset=dataset,
                metric=metric,
                cache_path=cache_path,
                run=run,
                probes=probes,
                shares=[
                    shares[name]
                    for seat in free.seats
                    for name in (seat.name, _thinking_name(seat))
                    if name in shares
                ],
                interactive=interactive,
            )
            for line in candidates.grouped(free.found.left_out[before:]):
                _dim(f"left out by the screen: {line}")
            spent = _spent_words(ledger, probed, "The probes and the screen")
            if not free.seats:
                ledger.close()
                _refuse_no_candidate(free.found, spent, alone=free.source.alone)
        stage = "the settings search"
        what = (
            "The probes, the screen and the settings search"
            if outcome is not None
            else "The probes and the settings search"
        )
        search = _search_screened(
            free,
            outcome,
            ledger,
            sample=sample,
            cache_path=cache_path,
            run=run,
            dataset=dataset,
            metric=metric,
            max_iterations=max_iterations,
            patience=patience,
        )
    except KeyboardInterrupt:
        ledger.stop(_STOPPED_BY_HAND, _STOPPED_BY_HAND_WHY)
        ledger.close()
        console.print(
            f"stopped by hand during {stage}; nothing was written. "
            + _spent_words(ledger, probed, what),
            markup=False,
            highlight=False,
        )
        raise typer.Exit(130) from None
    if search is not None:
        spent = _spent_words(ledger, probed, what)
    searched_pairs = search is not None and not search.stands and not search.quiet
    before_search = search.before if search is not None else None
    passed: list[tuple[str, float]] = []
    seat = free.seats[0]
    pair: _Pair | None = None
    pairs_passed: list[tuple[_Pair, float]] = []
    if search is not None and searched_pairs:
        # Every pair left out of the search (a provider's spend limit mid-search): the
        # models it searched go on at the settings the model screen chose them at.
        searched = search.pairs or [
            _seat_pair(s, ledger, before_search) for s in free.seats if s.name in search.models
        ]
        rest = [_seat_pair(s, ledger, before_search) for s in free.seats[len(search.models) :]]
        pair, pairs_passed = _affordable_pair(
            [*searched, *rest],
            ledger,
            sample=sample,
            records=free.records,
            cache_path=cache_path,
            rows=_screen_rows(dataset, metric),
            run=run,
            max_iterations=max_iterations,
            patience=patience,
        )
        if pair is None:
            _refuse_after_probe(
                ledger,
                _none_carried([(p.name, usd) for p, usd in pairs_passed], ledger) + " " + spent,
            )
        seat = next(s for s in free.seats if s.name == pair.model.name)
    elif outcome is not None:
        picked, passed = _affordable(
            free,
            ledger,
            outcome,
            sample=sample,
            cache_path=cache_path,
            rows=_screen_rows(dataset, metric),
            run=run,
            max_iterations=max_iterations,
            patience=patience,
            totals=before_search,
            beside=search.asked_beside if search is not None else None,
        )
        if picked is None:
            _refuse_after_probe(ledger, _none_carried(passed, ledger) + " " + spent)
        seat = picked
    candidate = seat.candidate
    assert seat.verdict is not None
    assert seat.verdict.probe is not None
    if pair is not None:
        chosen_settings, chosen_probe = pair.settings, pair.probe
        call_usd, cached_first = pair.call_usd, pair.cached_first
    else:
        chosen_settings, chosen_probe, call_usd, cached_first = _seat_best(
            seat, ledger, before_search
        )
        if outcome is None and search is not None and search.stands:
            # The one model left asked its starting setting in the search; its average
            # before it holds the thinking entrant's probes, which it no longer names.
            call_usd = search.found.chosen.call_usd or call_usd
    # The model screen asked the chosen model at two settings, or a search that chose
    # nothing asked it at another (a probe or a pass): its average is the chosen one's
    # alone from here, as after a settings search.
    mark = searched_pairs or (
        pair is None
        and (seat.two_entrants or (search is not None and search.asked_beside(seat.name)))
    )
    stop = ledger.stopped()
    if stop is not None and stop[0] == TuningBudgetSpent.code:
        # The screen's stop: the model chosen is free, or what is left carries it.
        ledger.set_cap(ledger.cap())
    try:
        if pair is not None or seat.chose_thinking:
            ledger.measure(
                seat.scope,
                candidate.model,
                in_factor=chosen_probe.in_factor,
                max_tokens=chosen_settings.max_tokens,
            )
        ledger.choose(
            seat.scope,
            candidate.model,
            mark=mark,
            call_usd=call_usd if mark else None,
        )
    except Exception as exc:
        ledger.close()
        console.print(str(exc), markup=False, highlight=False)
        raise typer.Exit(1) from exc
    n = len(free.found.kept) + len(free.found.left_out)
    screen_chosen = free.seats[0].name if outcome is not None else None
    if outcome is None:
        _dim(f"chosen: {seat.name}, the one model left of {n} listed")
    else:
        lines = (
            _choice_lines(free, outcome, free.seats[0], [], ledger, suggest=False)
            if searched_pairs
            else _choice_lines(free, outcome, seat, passed, ledger)
        )
        for line in lines:
            _dim(line)
    settings_board: _SettingsBoard | None = None
    if search is not None and pair is not None:
        for line in _settings_choice_lines(
            search, pair, pairs_passed, screen_chosen=screen_chosen, wall=free.wall, ledger=ledger
        ):
            _dim(line)
        settings_board = _settings_board(
            search,
            pair,
            pairs_passed,
            screen_chosen=screen_chosen,
            requests_per_hour=free.wall.requests_per_hour,
        )
    elif search is not None and search.quiet:
        settings_board = dataclasses.replace(
            _settings_board(
                search,
                _seat_pair(seat, ledger, before_search),
                [],
                screen_chosen=None,
                requests_per_hour=free.wall.requests_per_hour,
            ),
            quiet=True,
        )
    elif search is not None:
        settings_board = _stands_board(
            search,
            _seat_pair(seat, ledger, before_search),
            requests_per_hour=free.wall.requests_per_hour,
        )
    measured = (
        _pass_size(
            seat.asking,
            chosen_settings,
            _screen_rows(dataset, metric),
            cache_path=cache_path,
            run=run,
        )
        if search is not None or outcome is not None
        else None
    )
    served = _served(measured, seat.asking)
    under_test = seat.asking.under_test
    settled = factory.UnderTest(
        provider=under_test,
        model=candidate.model,
        backend=under_test.name,
        allowed=free.source.providers,
        listed=free.source.listed,
        card=candidate.card,
    )
    budget = ledger.budget() if ledger.budget() is not None else tuning_budget
    plan = dataclasses.replace(seat.plan, budget=budget if candidate.paid else None)
    # The screen's calls spend the same daily limit the probe read: its fewest left.
    screened = (
        min(
            (
                s.requests_left
                for s in outcome.standings
                if free.entrants.get(s.name, None) is seat and s.requests_left is not None
            ),
            default=None,
        )
        if outcome is not None
        else None
    )
    left = [n for n in (seat.verdict.probe.requests_left, screened) if n is not None]
    probe = dataclasses.replace(
        chosen_probe,
        cost=spent,
        requests_left=min(left, default=None),
        served=served,
    )
    # The screen's record keeps the screen's own choice; the settings block says where
    # the search went from it.
    board = _board(
        free,
        free.seats[0] if searched_pairs else seat,
        outcome,
        ledger,
        probes=probes,
        metric=metric,
        probed=probed,
        passed=passed,
        at=before_search,
    )
    standings = {s.name: s for s in outcome.standings} if outcome is not None else {}
    pool: list[_Pair]
    if pair is not None:
        assert search is not None
        rest_pool = [
            _pool_seat(s, ledger, before_search, standings)
            for s in free.seats[len(search.models) :]
        ]
        pool = _pool_of([*searched, *rest_pool], ledger, passed=[p.name for p, _ in pairs_passed])
        pool_at = pair.name
    elif outcome is not None:
        pool = _pool_of(
            _screen_pool(free, outcome, ledger, before_search, passed={name for name, _ in passed}),
            ledger,
            passed=[],
        )
        pool_at = f"{seat.name} ({_label_of(chosen_settings)})"
    else:
        pool, pool_at = [], ""
    return _Chosen(
        settled,
        dataclasses.replace(seat.asking, settings=chosen_settings),
        plan,
        probe,
        run,
        ledger,
        board,
        cached_first,
        settings_board,
        measured,
        tuple(pool) if any(p.name == pool_at for p in pool) else (),
        pool_at,
    )


def _spent_words(ledger: SpendLedger, asked: list[_Seat], what: str) -> str:
    """What the run spent so far, as a sentence: ``what`` made N calls, and their cost."""
    from iterate.core import tuning

    totals = ledger.totals()
    usd = totals["usd"]
    if not totals["requests"]:
        said = ", so nothing was spent."
    elif usd is not None:
        said = f", {tuning.small_money(float(usd))} counted in this run's tuning spend."
    elif all(seat.candidate.free for seat in asked):
        said = ", with no API fees."
    else:
        said = ", with no live price to count it."
    calls = int(totals["requests"])
    return f"{what} made {calls:,} call{'' if calls == 1 else 's'}" + said


def _pass_money(*, free: bool, usd: float | None, calls: int) -> str:
    """What a pass spent, in the screen's words: a pass the cache answered whole made no
    call and has no spend row, which is not a missing price."""
    from iterate.core.tuning import small_money

    if free:
        return "free"
    if usd is None:
        return small_money(0.0) if calls == 0 else "no live price"
    return small_money(float(usd))


def _model_spend(
    ledger: SpendLedger | None, seat: _Seat, *, totals: dict[str, Any] | None = None
) -> tuple[int, int, int, float | None]:
    """One candidate's calls, tokens in and out, and priced dollars in ``totals``, by
    default the ledger's now."""
    if totals is None:
        totals = ledger.totals() if ledger is not None else {"by_model": []}
    row = next(
        (
            r
            for r in totals["by_model"]
            if r["scope"] == seat.scope and r["model"] == seat.candidate.model
        ),
        None,
    )
    if row is None:
        return 0, 0, 0, None
    return (
        int(row["requests"]),
        int(row["prompt_tokens"]),
        int(row["completion_tokens"]),
        row["usd"],
    )


def _screen_seats(
    free: _FreeScreen,
    ledger: SpendLedger,
    *,
    dataset: Any,
    metric: str,
    cache_path: Path,
    run: str,
    probes: dict[str, Any],
    shares: list[Any],
    interactive: bool,
) -> Any:
    """The screen of the models the probes left: each asked the starting prompt on the
    session's base sample, the top 2 again on its check rows, through the answer cache
    under the session's keys. A model with a thinking entrant is asked again at that
    setting, an entrant of its own named for its setting, and the top 2 are the top 2
    models, each by its best entrant. Every entrant is priced at the tokens its first pass
    averaged a record, a tie read at that price, and one serving over the serving budget
    there is left out before the check. A model the screen leaves out at every setting
    leaves the run, with why."""
    from iterate.core import screen, tuning
    from iterate.core.prompt_runtime import _DEFAULT_RETRIES, NO_REPLY, make_ask
    from iterate.llm.factory import NO_KEY

    asked_rows = _screen_rows(dataset, metric)
    rows, answers = asked_rows.rows, asked_rows.answers
    base, check = asked_rows.base, asked_rows.check
    seats = list(free.seats)

    def asks(seat: _Seat) -> Callable[..., list[str]]:
        asking = seat.asking
        return make_ask(
            columns=asking.columns,
            labels=asking.labels,
            numeric_range=asking.numeric,
            backend=asking.backend,
            model=asking.model,
            base_url=asking.under_test.base_url,
            api_key=asking.under_test.api_key or NO_KEY,
            cache_path=cache_path,
            scoped=True,
            run=run,
            settings=asking.settings.as_dict(),
        )

    def priced_at_pass(seat: _Seat) -> Callable[..., list[str]]:
        """A model's starting entrant, priced at the tokens its first pass averaged a
        record, as the settings search prices a setting, and left out there when that
        serves over the serving budget."""
        ask = asks(seat)
        passes = 0

        def asked(
            prompt: Any, rows: Any, *, stats: Any = None, cached_only: bool = False, **kw: Any
        ) -> list[str]:
            nonlocal passes
            got = ask(prompt, rows, stats=stats, cached_only=cached_only, **kw)
            if cached_only:
                return got
            passes += 1
            if passes == 1 and stats is not None and stats.served_records:
                seat.serving, over = _pass_serving(
                    free.wall,
                    provider=seat.candidate.provider,
                    model=seat.candidate.model,
                    prompt=seat.asking.prompt,
                    tokens_in=stats.served_prompt_tokens / stats.served_records,
                    tokens_out=stats.served_completion_tokens / stats.served_records,
                )
                if over is not None:
                    raise screen.LeftOutError(over)
            return got

        return asked

    entrants: list[Any] = []
    asked: dict[str, _Seat] = {}
    thinking_of: dict[str, _Thinking] = {}
    for seat in seats:
        other = seat.thinking if _thinking_in(seat) else None
        if other is not None and other.ask is None:
            other = None
        seat.start_entrant = (
            seat.name
            if other is None
            else f"{seat.name} ({_label_of(seat.asking.settings)})"
        )
        entrants.append(
            screen.Entrant(
                seat.start_entrant,
                seat.scope,
                priced_at_pass(seat),
                free=not seat.candidate.paid,
                group=seat.name,
            )
        )
        asked[seat.start_entrant] = seat
        if other is not None:
            entrants.append(
                screen.Entrant(
                    other.name,
                    seat.scope,
                    other.ask,
                    free=not seat.candidate.paid,
                    group=seat.name,
                )
            )
            asked[other.name] = seat
            thinking_of[other.name] = other
            other.entered = True
    more = check - base
    twice = len(thinking_of)
    what = (
        f"model screen: the starting prompt on the same {base:,} training records for each "
        f"of {len(seats)} models"
        + (f", and again thinking for {twice:,} of them" if twice else "")
        + (f", then the top 2 on {more:,} more" if more > 0 else "")
    )
    if shares and any(not share.free for share in shares):
        low, high = tuning.screen_span(
            shares, retried=1 + screen.UNANSWERED_SHARE * _DEFAULT_RETRIES
        )
        what += (
            f": about {tuning.small_money(low)}"
            + (f" to {tuning.small_money(high)}" if high > low else "")
            + " at the sizes the probes measured"
        )
    _dim(what)
    seen = {seat.name: _model_spend(None, seat, totals=probes) for seat in seats}

    def said(standing: Any, chunk: str) -> None:
        seat = asked[standing.name]
        now = _model_spend(ledger, seat)
        was, seen[seat.name] = seen[seat.name], now
        calls = now[0] - was[0]
        usd = None if now[3] is None else float(now[3]) - float(was[3] or 0.0)
        money = _pass_money(free=seat.candidate.free, usd=usd, calls=calls)
        rows_said = f"the first {base:,} records" if chunk == "first" else f"{more:,} more records"
        tail = (f", {standing.unanswered:,} unanswered" if standing.unanswered else "") + (
            f"; left out: {standing.left_out}" if standing.left_out else ""
        )
        _dim(
            f"screen of {standing.name} on {rows_said}: {calls:,} call"
            f"{'' if calls == 1 else 's'}, {money}{tail}"
        )

    def priced(name: str) -> float | None:
        return _entrant_serving(free, name, asked)

    top_up = _screen_top_up(ledger) if interactive else None
    declined: list[str] = []

    def more_money(why: str) -> bool:
        assert top_up is not None
        if top_up(why):
            return True
        declined.append(why)
        return False

    prompt = seats[0].asking.prompt
    outcome = screen.run(
        entrants,
        prompt,
        rows,
        answers,
        base=base,
        check=check,
        score=asked_rows.score,
        sign=asked_rows.sign,
        more_money=more_money if top_up is not None else None,
        on_pass=said,
        priced=priced,
        by_model=True,
    )
    out: dict[str, str] = {}
    for standing in outcome.left_out:
        other = thinking_of.get(standing.name)
        if other is not None:
            other.left_out = str(standing.left_out)
        else:
            out[standing.name] = str(standing.left_out)
    for name, why in out.items():
        seat = asked[name]
        if seat.thinking is not None and seat.thinking.screened:
            seat.start_out = why
        elif seat in free.seats:
            _seat_out(free, seat, why)
    if outcome.stopped is not None:
        _dim(
            "the tuning budget ran out during the screen, and "
            + ("you chose to stop, so" if declined else "with no one to ask for more")
            + " the run chooses among the models screened so far"
        )
    ranked = outcome.ranked
    if ranked:
        line = "; ".join(
            f"{s.name} {_score(s.first)}" for s in sorted(ranked, key=lambda s: s.order)
        )
        _dim(f"screen, {metric} on the {outcome.paired:,} records every model answered: {line}")
    if _head_to_head(outcome):
        lead, other_standing = ranked[:2]
        _dim(_top2_line(outcome, metric, lead, other_standing))
    elif outcome.dropped and ranked:
        _dim(
            f"{_left_on_check(outcome.dropped)}, so {ranked[0].name}"
            + (", the other of the top 2," if len(outcome.dropped) == 1 else "")
            + " ranks first"
        )
    by_entrant = {e.name: e for e in entrants}
    for standing in ranked:
        held = by_entrant[standing.name].ask(prompt, rows[:base], cached_only=True)
        cached = sum(a != NO_REPLY for a in held)
        if standing.name in thinking_of:
            thinking_of[standing.name].cached_first = cached
            thinking_of[standing.name].checked = standing.checked
        else:
            asked[standing.name].cached_first = cached
    free.seats = []
    for standing in ranked:
        seat = asked[standing.name]
        if seat not in free.seats:
            seat.best_entrant = standing.name
            free.seats.append(seat)
    free.entrants = dict(asked)
    return outcome


def _label_of(settings: CallSettings) -> str:
    from iterate.core.call_settings import label

    return label(settings)


def _left_on_check(names: Sequence[str]) -> str:
    """The top 2 left out on the check rows, as a clause."""
    return f"{' and '.join(names)} {'was' if len(names) == 1 else 'were'} left out on the check rows"


def _top2_line(outcome: Any, metric: str, lead: Any, other: Any) -> str:
    """How the top 2 were compared: over both chunks, or head to head on the rows both
    have when there were no check rows or the money ran out before they were asked."""
    scores = f"{lead.name} {_score(lead.both)}, {other.name} {_score(other.both)}"
    if outcome.checked:
        return (
            f"top-2 check, {metric} over both chunks on the {lead.compared_both:,} records "
            f"both answered: {scores}"
        )
    why = (
        ""
        if outcome.check_rows <= outcome.base_rows
        else "; the tuning budget ran out before both were asked the check rows"
    )
    return (
        f"top 2 head to head, {metric} on the {lead.compared_both:,} records both "
        f"answered: {scores}{why}"
    )


def _score(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "not scored"


def _screen_top_up(ledger: SpendLedger) -> Callable[[str], bool] | None:
    """How a screen on a terminal asks for more when the tuning budget runs out: the
    loop's "tuning $N", typed here, before the run has a chat. None with no budget."""
    from iterate.core.tuning import budget_text, small_money

    top_up = _tuning_top_up(ledger)
    if top_up is None or ledger.budget() is None:
        return None
    lines = top_up

    def more(why: str) -> bool:
        console.print(
            f'{why}. Type "tuning $N" to raise it and go on with the screen, or "stop" to '
            "choose among the models screened so far.",
            markup=False,
            highlight=False,
        )
        while True:
            typed = sys.stdin.readline()
            if not typed or typed.strip().lower().lstrip("/") in ("stop", "quit", "q"):
                return False
            moves = lines.moves
            reply = lines.read(typed)
            if reply is not None and lines.moves != moves:
                reply = (
                    f"tuning budget is now {budget_text(ledger.budget() or 0.0)} "
                    f"({small_money(ledger.spent())} spent so far); the screen goes on"
                )
            console.print(
                reply or 'type "tuning $N", such as "tuning $5", or "stop"',
                markup=False,
                highlight=False,
            )
            if lines.moves != moves:
                return True

    return more


def _affordable(
    free: _FreeScreen,
    ledger: SpendLedger,
    outcome: Any,
    *,
    sample: _Sample,
    cache_path: Path,
    rows: _ScreenRows,
    run: str,
    max_iterations: int,
    patience: int,
    totals: dict[str, Any] | None = None,
    beside: Callable[[str], bool] | None = None,
) -> tuple[_Seat | None, list[tuple[str, float]]]:
    """The first entrant, in the screen's order, that what is left of the tuning budget
    carries through its baseline and first experiment at its own setting, sized from
    the answers and input its screen pass averaged a record, and every better one passed
    over, by name, with the budget it would need: a model screened at two settings is
    weighed at each, and goes on at the one carried. A free model always fits.
    ``totals`` is the ledger's before a settings search spent on the models; ``beside``
    names a model a settings search that chose nothing asked at another setting."""
    budget = ledger.budget()
    passed: list[tuple[str, float]] = []
    walked = [
        (seat, standing.name)
        for standing in outcome.ranked
        if (seat := free.entrants.get(standing.name)) is not None and seat in free.seats
    ]
    for seat, entrant in walked:
        if budget is None or not seat.candidate.paid:
            seat.best_entrant = entrant
            return seat, passed
        settings, probe, call_usd, cached_first = _seat_best(seat, ledger, totals, entrant=entrant)
        sized_by: _Probe | _PassSize = (
            _pass_size(seat.asking, settings, rows, cache_path=cache_path, run=run) or probe
        )
        est = _sized(
            free.records,
            asking=dataclasses.replace(seat.asking, settings=settings),
            plan=seat.plan,
            sample=sample,
            loop=free.records.loop,
            rest=free.records.rest,
            answer=sized_by.answer,
            in_factor=sized_by.in_factor,
            cache_path=cache_path,
            max_iterations=max_iterations,
            patience=patience,
            spent=ledger.spent(),
            measured=call_usd,
            # The mark a model asked at two settings gets forgets its dearest reply.
            dearest=(
                0.0
                if seat.two_entrants or (beside is not None and beside(seat.name))
                else ledger.dearest_reply_usd(seat.scope, seat.candidate.model)
            ),
            cached_first=cached_first,
        )
        if not est.priced or est.run_fits(budget):
            seat.best_entrant = entrant
            return seat, passed
        passed.append((entrant, est.needed))
    return None, passed


def _seat_best(
    seat: _Seat,
    ledger: SpendLedger,
    totals: dict[str, Any] | None = None,
    *,
    entrant: str | None = None,
) -> tuple[CallSettings, _Probe, float | None, int]:
    """The setting a model goes on with where no settings search chose one: its best
    entrant in the model screen, or ``entrant``, with that entrant's probe, its own price
    a call and the base sample's answers it left in the cache."""
    thinking = seat.thinking
    name = _entrant_of(seat) if entrant is None else entrant
    if thinking is not None and thinking.setting is not None and name == thinking.name:
        found = thinking.setting
        return found.settings, found.probe, found.call_usd, thinking.cached_first
    assert seat.verdict is not None
    assert seat.verdict.probe is not None
    return (
        seat.asking.settings,
        seat.verdict.probe,
        _start_call_usd(seat, ledger, totals),
        seat.cached_first,
    )


def _start_call_usd(
    seat: _Seat, ledger: SpendLedger, totals: dict[str, Any] | None = None
) -> float | None:
    """A call of the model at its starting setting: its calls' average in ``totals``, by
    default the ledger's now, less what its thinking entrant's probe and passes spent."""
    thinking = seat.thinking.setting if seat.thinking is not None else None
    if totals is None and thinking is None:
        return ledger.average_call_usd(seat.scope, seat.candidate.model)
    calls, _, _, usd = _model_spend(ledger, seat, totals=totals)
    if thinking is not None:
        calls -= thinking.calls + thinking.probe_calls
        if usd is not None:
            usd = float(usd) - (thinking.usd or 0.0) - (thinking.probe_usd or 0.0)
    if usd is None or calls <= 0:
        return ledger.average_call_usd(seat.scope, seat.candidate.model)
    return float(usd) / calls


def _seat_pair(seat: _Seat, ledger: SpendLedger, totals: dict[str, Any] | None = None) -> _Pair:
    """A model at its best entrant's setting, as the money fallback weighs it."""
    settings, probe, call_usd, cached_first = _seat_best(seat, ledger, totals)
    return _Pair(
        name=f"{seat.name} ({_label_of(settings)})",
        model=_searched_seat(seat),
        settings=settings,
        probe=probe,
        call_usd=call_usd,
        cached_first=cached_first,
    )


def _pool_seat(
    seat: _Seat,
    ledger: SpendLedger,
    totals: dict[str, Any] | None,
    standings: Mapping[str, Any],
    entrant: str | None = None,
) -> _Pair:
    """A screened model at one entrant's setting, as the loop may switch to it: timed by
    that entrant's own screen pass where one ran."""
    name = entrant or _entrant_of(seat)
    settings, probe, call_usd, cached_first = _seat_best(seat, ledger, totals, entrant=name)
    return _Pair(
        name=f"{seat.name} ({_label_of(settings)})",
        model=_searched_seat(seat, standings.get(name)),
        settings=settings,
        probe=probe,
        call_usd=call_usd,
        cached_first=cached_first,
    )


def _screen_pool(
    free: _FreeScreen,
    outcome: Any,
    ledger: SpendLedger,
    totals: dict[str, Any] | None,
    *,
    passed: set[str],
) -> list[_Pair]:
    """Where no settings search chose: every model the screen ranked, at its best entrant
    the money did not pass over, in the screen's order."""
    standings = {s.name: s for s in outcome.standings}
    pool: list[_Pair] = []
    seen: set[str] = set()
    for standing in outcome.ranked:
        seat = free.entrants.get(standing.name)
        if seat is None or seat not in free.seats or seat.name in seen:
            continue
        if standing.name in passed:
            continue
        seen.add(seat.name)
        pool.append(_pool_seat(seat, ledger, totals, standings, entrant=standing.name))
    return pool


def _pool_of(pairs: Sequence[_Pair], ledger: SpendLedger, *, passed: Sequence[str]) -> list[_Pair]:
    """The pairs the loop may switch to, in rank order: none the money passed over, no
    starting setting kept only as over the serving budget, and no model of a provider
    whose spend limit stopped it."""
    pool: list[_Pair] = []
    for pair in pairs:
        if pair.name in passed or any(p.name == pair.name for p in pool):
            continue
        if pair.setting is not None and pair.setting.over is not None:
            continue
        if ledger.scope_stopped(pair.model.scope):
            continue
        pool.append(pair)
    return pool


def _none_carried(passed: Sequence[tuple[str, float]], ledger: SpendLedger) -> str:
    from iterate.core.tuning import budget_text, small_money

    budget = budget_text(ledger.budget() or 0.0)
    named = "; ".join(f"{name} needs about {small_money(usd)}" for name, usd in passed)
    return (
        f"what is left of your --tuning-budget of {budget} carries no model left through its "
        f"baseline and first experiment: {named}. Raise --tuning-budget, or pin one model "
        "with --target-model."
    )


def _choice_lines(
    free: _FreeScreen,
    outcome: Any,
    seat: _Seat,
    passed: list[tuple[str, float]],
    ledger: SpendLedger,
    *,
    suggest: bool = True,
) -> list[str]:
    """The choice: the winner and its score on both chunks, the runner-up, what each
    costs to serve, the better models the tuning budget could not carry, and a serving
    budget to pass when there is none, unless ``suggest`` is False because a settings
    search goes on to suggest one at the setting it chose."""
    from iterate.core.tuning import budget_text, small_money

    by_name = {s.name: s for s in outcome.standings}
    rate = free.wall.requests_per_hour
    paired = _head_to_head(outcome)
    chosen = _entrant_of(seat)

    def scored(name: str) -> str:
        standing = by_name[name]
        said = f"{_score(standing.first)} on the first {outcome.base_rows:,} records"
        if paired and standing.both is not None:
            said += (
                f" and {_score(standing.both)} over both chunks"
                if outcome.checked
                else f" and {_score(standing.both)} head to head on the "
                f"{standing.compared_both:,} records both answered"
            )
        return said

    def serves(name: str) -> str:
        usd = _entrant_serving(free, name)
        if usd is None:
            return f"{name} not priced"
        return f"{name} about ${usd:,.2f}"

    lines: list[str] = []
    for name, usd in passed:
        ahead = "ranked above" if _same_score(by_name[name], by_name[chosen]) else (
            "scored better"
        )
        lines.append(
            f"{name} {ahead}, but what is left of your --tuning-budget of "
            f"{budget_text(ledger.budget() or 0.0)} cannot carry it through its baseline and "
            f"first experiment: a --tuning-budget of about {small_money(usd)} would carry it"
        )
    ranked = [s.name for s in outcome.ranked]
    runner = next(
        (name for name in ranked if name != chosen and free.entrants.get(name) is not seat),
        None,
    )
    head = f"chosen: {chosen}, {scored(chosen)}"
    if runner is not None:
        above = any(name == runner for name, _ in passed)
        head += f"; {'above it' if above else 'runner-up'} {runner}, {scored(runner)}"
    if outcome.tie is not None:
        head += f"; {outcome.tie}"
    if outcome.dropped and ranked and ranked[0] == chosen:
        head += (
            f"; the other of the top 2, {outcome.dropped[0]}, was left out on the check rows"
            if len(outcome.dropped) == 1
            else f"; the top 2, {' and '.join(outcome.dropped)}, were left out on the check rows"
        )
    lines.append(head)
    shown = [chosen] + ([runner] if runner is not None else [])
    if passed:
        why = "Chosen as the best score what is left of your --tuning-budget carries" + (
            ", of the models screened before it ran out" if outcome.stopped is not None else ""
        )
    elif outcome.stopped is not None:
        why = (
            "Chosen on score among the models screened before the tuning budget ran out: cost "
            "only breaks a tie"
        )
    else:
        why = "Chosen on score alone: cost only breaks a tie"
    lines.append(
        "serving the starting prompt a month at "
        f"{rate:,} requests an hour: {', '.join(serves(name) for name in shown)}. {why}"
    )
    priced = _entrant_serving(free, chosen)
    if suggest and free.wall.budget is None and priced is not None:
        lines.append(
            f"no --serving-budget: --serving-budget {_round_up(priced)} would "
            "hold every tuned prompt to about what this one costs to serve"
        )
    return lines


def _entrant_of(seat: _Seat) -> str:
    """The name a model's best entrant had in the screen: its own where it had one."""
    return seat.best_entrant or seat.name


def _entrant_serving(
    free: _FreeScreen, name: str, entrants: Mapping[str, _Seat] | None = None
) -> float | None:
    """What an entrant of the model screen costs to serve a month at its own setting;
    ``entrants`` the screen's, while it runs."""
    seat = (entrants or free.entrants).get(name) or next(
        (s for s in free.seats if s.name == name), None
    )
    if seat is None:
        return None
    thinking = seat.thinking
    if thinking is not None and thinking.name == name and thinking.setting is not None:
        usd = thinking.setting.serving_usd
        return float(usd) if usd is not None else None
    priced = seat.serving
    return priced.usd_per_month if priced is not None else None


def _head_to_head(outcome: Any) -> bool:
    """Whether the top 2's own comparison says more than the base rows' ranking: over
    both chunks, or head to head on other records or to other scores."""
    top = outcome.ranked[:2]
    if len(top) < 2 or top[1].both is None:
        return False
    return bool(outcome.checked) or any(
        s.both != s.first or s.compared_both != outcome.paired for s in top
    )


def _same_score(one: Any, other: Any) -> bool:
    """Whether two screened models scored the same, over both chunks where both have
    that score, else on the base rows."""
    if one.both is not None and other.both is not None:
        return bool(one.both == other.both)
    return bool(one.first == other.first)


def _round_up(usd: float) -> str:
    """A budget a little above ``usd``, as a user would type it."""
    if usd >= 100:
        step = 10 ** (len(str(int(usd))) - 2)
        return f"{math.ceil(usd / step) * step:,.0f}".replace(",", "")
    if usd >= 1:
        return f"{math.ceil(usd):d}"
    return f"{math.ceil(usd * 100) / 100:.2f}"


@dataclass(frozen=True)
class _BoardRow:
    """One screened model on the leaderboard."""

    name: str
    provider: str
    model: str
    first: float | None
    both: float | None
    compared: int
    compared_both: int
    unanswered: int
    calls: int
    tokens_in: int
    tokens_out: int
    usd: float | None
    serving_usd: float | None
    serving_on: str
    usd_per_1m_in: float | None
    usd_per_1m_out: float | None
    read_on: str | None
    free: bool
    chosen: bool
    # The setting, where the screen asked the model at two.
    label: str | None = None


@dataclass(frozen=True)
class _Board:
    """The screen's leaderboard, for the end lines and prompts.yaml: every screened
    model in the screen's order, the top 2, every model left out (provider, model, why),
    the probes' spend, and the rows the screen asked. ``checked`` when the top 2 were
    both asked the check rows, ``paired`` when their head-to-head says more than the
    base rows; ``passed_over`` the better models the tuning budget could not carry,
    with what it would need."""

    rows: list[_BoardRow]
    top2: tuple[str, ...]
    left_out: list[tuple[str, str, str]]
    probes: dict[str, Any]
    metric: str
    chosen: str
    base_rows: int
    check_rows: int
    paired: int
    screened: bool
    requests_per_hour: int
    stopped: str | None = None
    tie: str | None = None
    checked: bool = False
    head_to_head: bool = False
    dropped: tuple[str, ...] = ()
    passed_over: tuple[tuple[str, float], ...] = ()
    # A model was asked at two settings, once thinking; and the entrants left out of a
    # model still in (provider, model, label, why).
    twice: bool = False
    entrants_out: tuple[tuple[str, str, str, str], ...] = ()


def _board(
    free: _FreeScreen,
    chosen: _Seat,
    outcome: Any,
    ledger: SpendLedger,
    *,
    probes: dict[str, Any],
    metric: str,
    probed: list[_Seat],
    passed: list[tuple[str, float]] | None = None,
    at: dict[str, Any] | None = None,
) -> _Board:
    """The model screen's leaderboard; ``at`` the ledger's totals the screen's spend is
    read from, before any settings search spent more on the same models. A model the
    screen asked at two settings has a row for each, named for its setting."""
    by_name = {seat.name: seat for seat in probed}
    by_name.update(free.entrants)
    chosen_name = _entrant_of(chosen)
    order = [s.name for s in outcome.ranked] if outcome is not None else [chosen.name]
    standings = {s.name: s for s in outcome.standings} if outcome is not None else {}
    rows: list[_BoardRow] = []
    for name in order:
        seat = by_name[name]
        standing = standings.get(name)
        thinking = seat.thinking
        mine = thinking is not None and thinking.name == name and thinking.setting is not None
        # The screen's own spend: what the ledger holds of the model, less its probes,
        # and of a model asked at two settings, less the other setting's passes.
        now = _model_spend(ledger, seat, totals=at)
        probe = _model_spend(None, seat, totals=probes)
        calls, tokens_in, tokens_out = (a - b for a, b in zip(now[:3], probe[:3], strict=True))
        usd = None if now[3] is None else float(now[3]) - float(probe[3] or 0.0)
        if seat.two_entrants and thinking is not None and thinking.setting is not None:
            other = thinking.setting
            if mine:
                calls, tokens_in, tokens_out = other.calls, other.tokens_in, other.tokens_out
                usd = None if usd is None else float(other.usd or 0.0)
            else:
                calls -= other.calls
                tokens_in -= other.tokens_in
                tokens_out -= other.tokens_out
                usd = None if usd is None else usd - float(other.usd or 0.0)
        row = seat.candidate.price
        priced = seat.serving
        serving_usd = priced.usd_per_month if priced is not None else None
        serving_on = priced.host if priced is not None else ""
        if mine and thinking is not None:
            serving_usd = thinking.setting.serving_usd
            serving_on = thinking.setting.serving_on or serving_on
        rows.append(
            _BoardRow(
                name=name,
                provider=seat.candidate.provider,
                model=seat.candidate.model,
                first=standing.first if standing is not None else None,
                both=standing.both if standing is not None else None,
                compared=standing.compared if standing is not None else 0,
                compared_both=standing.compared_both if standing is not None else 0,
                unanswered=standing.unanswered if standing is not None else 0,
                calls=calls,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                usd=None if seat.candidate.free else usd,
                serving_usd=serving_usd,
                serving_on=serving_on,
                usd_per_1m_in=row.usd_per_1m_in if row is not None else None,
                usd_per_1m_out=row.usd_per_1m_out if row is not None else None,
                read_on=row.read_on if row is not None else None,
                free=seat.candidate.free,
                chosen=name == chosen_name,
                label=(
                    (thinking.label if mine else _label_of(seat.asking.settings))
                    if seat.two_entrants and thinking is not None
                    else None
                ),
            )
        )
    left = [(c.provider, c.model, str(c.left_out_because)) for c in free.found.left_out]
    entrants_out: list[tuple[str, str, str, str]] = []
    for seat in probed:
        provider, model = seat.candidate.provider, seat.candidate.model
        if seat.start_out is not None:
            entrants_out.append(
                (provider, model, _label_of(seat.asking.settings), seat.start_out)
            )
        if seat.thinking is not None and seat.thinking.left_out is not None:
            entrants_out.append((provider, model, seat.thinking.label, seat.thinking.left_out))
    others = [n for n in order if n != chosen_name and by_name[n] is not chosen]
    top2 = (chosen_name, *others)[:2]
    return _Board(
        rows=rows,
        top2=top2,
        left_out=left,
        probes={
            "calls": probes["requests"],
            "tokens_in": probes["prompt_tokens"],
            "tokens_out": probes["completion_tokens"],
            "usd": probes["usd"],
        },
        metric=metric,
        chosen=chosen_name,
        base_rows=outcome.base_rows if outcome is not None else 0,
        check_rows=outcome.check_rows if outcome is not None else 0,
        paired=outcome.paired if outcome is not None else 0,
        screened=outcome is not None,
        requests_per_hour=free.wall.requests_per_hour,
        stopped=outcome.stopped if outcome is not None else None,
        tie=outcome.tie if outcome is not None else None,
        checked=bool(outcome is not None and outcome.checked),
        head_to_head=outcome is not None and _head_to_head(outcome),
        dropped=tuple(outcome.dropped) if outcome is not None else (),
        passed_over=tuple(passed or ()),
        twice=any(row.label is not None for row in rows),
        entrants_out=tuple(entrants_out),
    )


def _board_lines(board: _Board) -> list[str]:
    """The leaderboard in a few lines: each screened model's score, what it was spent
    and what its starting prompt costs to serve."""
    from iterate.core.tuning import small_money

    if not board.screened:
        return []
    both = board.head_to_head
    said = "both chunks" if board.checked else "head to head"
    passed = dict(board.passed_over)
    lines = [
        f"model screen, {board.metric} on the {board.paired:,} of the first {board.base_rows:,} "
        "training records every model answered"
        + (f", and for the top 2 {'over ' if board.checked else ''}{said}" if both else "")
        + ":"
    ]
    for row in board.rows:
        score = (
            _score(row.first)
            + (
                f", {_score(row.both)} {said} on {row.compared_both:,} records"
                if both and row.both is not None
                else ""
            )
            + (f", {row.unanswered:,} unanswered" if row.unanswered else "")
        )
        money = _pass_money(free=row.free, usd=row.usd, calls=row.calls)
        serves = (
            f"serves for about ${row.serving_usd:,.2f} a month"
            if row.serving_usd is not None
            else "serving not priced"
        )
        mark = "  (chosen)" if row.chosen else ""
        if row.name in passed:
            mark = (
                f"  (passed over: a --tuning-budget of about {small_money(passed[row.name])} "
                "would carry it)"
            )
        lines.append(
            f"  {row.name}: {score}; {row.calls:,} call{'' if row.calls == 1 else 's'}, "
            f"{money}; {serves}{mark}"
        )
    return lines


def _screen_block(board: _Board) -> dict[str, Any]:
    """The screen as prompts.yaml keeps it."""

    def dollars(usd: float | None) -> float | None:
        return round(float(usd), 6) if usd is not None else None

    if board.screened:
        more = board.check_rows - board.base_rows
        if board.dropped:
            top = (
                f"; the top 2 were asked {more} more, and {' and '.join(board.dropped)} "
                f"{'was' if len(board.dropped) == 1 else 'were'} left out on them, so "
                + ("the other ranked first" if len(board.dropped) == 1 else "the next ranked first")
            )
        elif board.checked:
            top = f"; the top 2 were asked {more} more, and the higher score over both chunks"
            top += " was chosen"
        elif more > 0:
            top = (
                f"; the top 2 were to be asked {more} more, but the tuning budget ran out "
                "first, so the higher score head to head on the records both answered was "
                "chosen"
            )
        else:
            top = (
                "; the higher score, the top 2 head to head on the records both answered, "
                "was chosen"
            )
        passed = (
            " A model ranked higher that what was left of the tuning budget could not carry "
            "through its baseline and first experiment was passed over for the next one it "
            "carries."
            if board.passed_over
            else ""
        )
        rule = (
            f"Every model was asked the starting prompt on the same first {board.base_rows} "
            "training records and compared on the records every model answered usably"
            + top
            + ". An equal score goes to the cheaper to serve, then to the one ranked first. "
            "Each model's serving price is read from its first pass, at the tokens it "
            "averaged a record; one over --serving-budget there was left out before the "
            "check. Cost is never a weight on the score. A model that left more than 1 "
            "record in 5 unanswered was left out."
            + passed
            + (
                " A model screened with thinking off that can think was asked again at the "
                "lowest level it thinks at, an entrant of its own held to the settings "
                "search's money and time rules, and the top 2 were the top 2 models, each by "
                "its best entrant."
                if board.twice or board.entrants_out
                else ""
            )
        )
    else:
        rule = (
            "One model was left after the probes, so there was no screen pass, and its "
            "serving price is read from its probe's one record."
        )
    block: dict[str, Any] = {
        "rule": rule,
        "metric": board.metric,
        "base_records": board.base_rows,
        "check_records": board.check_rows,
        "paired_records": board.paired,
        "chosen": board.chosen,
        "top_2": list(board.top2),
    }
    if board.tie is not None:
        block["tie"] = board.tie
    if board.stopped is not None:
        block["stopped"] = (
            "the tuning budget ran out during the screen, so the run chose among the models "
            f"screened so far ({board.stopped})"
        )
    block["requests_per_hour"] = board.requests_per_hour

    def chunks(row: _BoardRow) -> dict[str, Any]:
        both = board.checked and row.both is not None
        said: dict[str, Any] = {
            "score_both_chunks": round(row.both, 4) if both and row.both is not None else None,
            "records_compared_both": row.compared_both if both else None,
        }
        if not board.checked and row.both is not None:
            said["score_head_to_head"] = round(row.both, 4)
            said["records_head_to_head"] = row.compared_both
        return said

    block["ranked"] = [
        {
            "model": row.model,
            "provider": row.provider,
            **({"label": row.label} if row.label is not None else {}),
            "score_first_chunk": round(row.first, 4) if row.first is not None else None,
            "records_compared": row.compared,
            **chunks(row),
            "unanswered": row.unanswered,
            "spent": {
                "calls": row.calls,
                "tokens_in": row.tokens_in,
                "tokens_out": row.tokens_out,
                "usd": dollars(row.usd),
            },
            "serving_usd_per_month": (
                round(row.serving_usd, 2) if row.serving_usd is not None else None
            ),
            "price": {
                "usd_per_1m_in": row.usd_per_1m_in,
                "usd_per_1m_out": row.usd_per_1m_out,
                "read_on": row.read_on,
            },
            "free": row.free,
        }
        for row in board.rows
    ]
    if board.passed_over:
        by_name = {row.name: row for row in board.rows}
        block["passed_over"] = [
            {
                "provider": by_name[name].provider,
                "model": by_name[name].model,
                **({"label": by_name[name].label} if by_name[name].label is not None else {}),
                "tuning_budget_needed_usd": dollars(usd),
            }
            for name, usd in board.passed_over
        ]
    block["left_out"] = [
        {"provider": provider, "model": model, "why": why}
        for provider, model, why in board.left_out
    ] + [
        {"provider": provider, "model": model, "label": label, "why": why}
        for provider, model, label, why in board.entrants_out
    ]
    block["probes"] = {**board.probes, "usd": dollars(board.probes["usd"])}
    return block


def _v0_serving(
    wall: Wall, *, provider: str, model: str, prompt_chars: int, probe: ProbeTokens | None
) -> dict[str, Any] | None:
    """What the starting prompt costs to serve on the model under test, priced as the
    refusal before the run prices it, for v0 in prompts.yaml. None when the pricing
    fails."""
    from iterate.core import serving

    try:
        facts = serving.baseline_facts(
            "prompt", provider=provider, model=model, prompt_chars=prompt_chars, probe=probe
        )
        profile = serving.profile(
            facts, wall.requests_per_hour, wall.prices_now(), budget=wall.budget
        )
    except Exception:
        return None
    if profile.chosen is None:
        return {"not_priced": profile.unpriced_because, "basis": list(profile.basis)}
    return {
        "usd_per_month": round(profile.chosen.usd_per_month, 2),
        "on": profile.chosen.host.label,
        "requests_per_hour": profile.requests_per_hour,
        "basis": list(profile.basis),
    }


@dataclass(frozen=True)
class _ScreenRows:
    """The training rows a screen asks, in the session's order, their answers, the base
    sample's end and the check rows', and how a pass is scored."""

    rows: list[dict[str, Any]]
    answers: list[Any]
    base: int
    check: int
    score: Callable[[Sequence[Any], Sequence[Any]], float]
    sign: float


def _screen_rows(dataset: Any, metric: str) -> _ScreenRows:
    """The rows the session ranks and checks every prompt on: train.csv as the kernel
    reads it, in `slices.slice_order` on the run's metric."""
    from iterate.core import codegen, slices
    from iterate.core.prompt_runtime import scorer_for
    from iterate.core.scoring import direction, task_for_metric
    from iterate.targets.prompt import median_answer, sample_kind

    frame = codegen.kernel_train_frame(dataset)
    truth = frame[dataset.target].tolist()
    kind = sample_kind(dataset, metric)
    order = slices.slice_order(truth, kind=kind)
    base = slices.base_size(order, truth, kind=kind)
    check = slices.check_size(base, len(frame))
    rows = frame.drop(columns=[dataset.target]).iloc[order[:check]].to_dict(orient="records")
    task_kind = task_for_metric(metric)
    median = median_answer(dataset) if task_kind == "regression" else None
    return _ScreenRows(
        rows=rows,
        answers=[truth[i] for i in order[:check]],
        base=base,
        check=check,
        score=scorer_for(metric, task_kind, median=median),
        sign=1.0 if direction(metric) == "maximize" else -1.0,
    )


@dataclass
class _Searched:
    """One model as the settings search asks it: its name, how it is asked at the
    setting it starts at, its price, its cache scope, whether it has no API fees and
    whether the tuning budget pays for it, the starting setting's probe, its seconds a
    call at that setting, whether the model screen answered that setting, and whether
    it asked it the check rows too."""

    name: str
    asking: _Asking
    plan: _TuningPlan
    scope: str
    free: bool
    paid: bool
    probe: _Probe
    seconds: float | None = None
    from_screen: bool = False
    checked: bool = False
    # A call at its starting setting, where the screen asked it at another too; and the
    # settings the screen asked beside the starting one.
    call_usd: float | None = None
    screened: tuple[Any, ...] = ()
    # The provider's model card: memory files this model's history under the ID it gives.
    card: Mapping[str, Any] | None = None


def _searched_seat(
    seat: _Seat,
    standing: Any = None,
    *,
    call_usd: float | None = None,
    screened: tuple[Any, ...] = (),
) -> _Searched:
    from iterate.core.prompt_runtime import _DEFAULT_WORKERS

    assert seat.verdict is not None
    assert seat.verdict.probe is not None
    seconds = (
        standing.seconds / standing.calls
        if standing is not None and standing.calls and standing.seconds > 0
        else None
    )
    if standing is None and seat.probe_seconds and seat.verdict.probe.tokens is not None:
        # A pass asks its records at once on an API; a local server answers one at a time.
        seconds = seat.probe_seconds / (1 if seat.candidate.free else _DEFAULT_WORKERS)
    return _Searched(
        name=seat.name,
        asking=seat.asking,
        plan=seat.plan,
        scope=seat.scope,
        free=seat.candidate.free,
        paid=seat.candidate.paid,
        probe=seat.verdict.probe,
        seconds=seconds,
        from_screen=standing is not None,
        checked=standing is not None and standing.checked,
        call_usd=call_usd,
        screened=screened,
        card=seat.candidate.card,
    )


def _screened_of(seat: _Seat) -> tuple[Any, ...]:
    """What the model screen learned of a model's thinking entrant, for the settings
    search: its probe, price and passes where it was screened, else why it was left out.
    One the screen's fit left out is not carried: the search weighs it as its own."""
    from iterate.core import settings_search

    thinking = seat.thinking
    if thinking is None or thinking.fit_out:
        return ()
    found = thinking.setting
    settings = found.settings if found is not None else thinking.settings
    if thinking.left_out is not None or found is None or not thinking.entered:
        why = thinking.left_out or "the model screen did not ask it"
        return (settings_search.Screened(settings, left_out=f"in the model screen, {why}"),)
    return (
        settings_search.Screened(
            settings,
            probe=found.probe,
            call_usd=found.call_usd,
            seconds=found.seconds,
            checked=thinking.checked,
            serving_usd=found.serving_usd,
            serving_on=found.serving_on,
            raised=found.raised,
        ),
    )


def _search_model(searched: _Searched, ledger: SpendLedger) -> Any:
    from iterate.core import settings_search

    asking = searched.asking
    return settings_search.Model(
        name=searched.name,
        provider=asking.under_test.name,
        scope=searched.scope,
        rules=asking.rules,
        starting=asking.settings,
        asked=asking.asked,
        think_cap=asking.think_cap,
        free=not searched.paid,
        from_screen=searched.from_screen,
        call_usd=(
            searched.call_usd
            if searched.call_usd is not None
            else ledger.average_call_usd(searched.scope, asking.model)
        ),
        screened=searched.screened,
    )


def _model_rows(ledger: SpendLedger, scope: str, model: str) -> tuple[int, int, int, float | None]:
    """One model's calls, tokens in and out, and priced dollars so far."""
    row = next(
        (r for r in ledger.totals()["by_model"] if r["scope"] == scope and r["model"] == model),
        None,
    )
    if row is None:
        return 0, 0, 0, (0.0 if ledger._is_priced(scope, model) else None)
    return (
        int(row["requests"]),
        int(row["prompt_tokens"]),
        int(row["completion_tokens"]),
        row["usd"],
    )


def _pass_serving(
    wall: Wall, *, provider: str, model: str, prompt: Prompt, tokens_in: float, tokens_out: float
) -> tuple[Priced, str | None]:
    """What the starting prompt serves for a month at the tokens a first pass averaged a
    record, and why --serving-budget leaves it out, None where it holds it: the one price
    the model screen and the settings search read for every (model, setting)."""
    from iterate.core import serving
    from iterate.schemas.serving import money

    chars = len(prompt.system) + len(prompt.user_template)
    facts = serving.baseline_facts(
        "prompt",
        provider=provider,
        model=model,
        prompt_chars=chars,
        probe=serving.ProbeTokens(tokens_in=tokens_in, tokens_out=tokens_out, prompt_chars=chars),
    )
    priced = wall.price(facts)
    if wall.budget is None:
        return priced, None
    if priced.usd_per_month is None:
        return priced, (
            f"its serving cost cannot be priced ({priced.unpriced_because}), so "
            "--serving-budget cannot hold it"
        )
    if not priced.fits:
        return priced, (
            f"serves for about ${priced.usd_per_month:,.2f} a month at "
            f"{wall.requests_per_hour:,} requests an hour at the tokens its pass averaged a "
            f"record, above your --serving-budget of {money(wall.budget)}"
        )
    return priced, None


class _SearchHooks:
    """What the settings search needs of this run: the probe, the ask, the money and
    time rules, the serving wall and the spend, each at the setting asked."""

    def __init__(
        self,
        models: dict[str, _Searched],
        *,
        ledger: SpendLedger,
        sample: _Sample,
        cache_path: Path,
        run: str,
        records: _Records,
        wall: Wall,
        max_iterations: int,
        patience: int,
        rows: _ScreenRows,
    ) -> None:
        self.models = models
        self.ledger = ledger
        self.sample = sample
        self.cache_path = cache_path
        self.run = run
        self.records = records
        self.wall = wall
        self.max_iterations = max_iterations
        self.patience = patience
        self.rows = rows
        self.priced: dict[str, Any] = {}
        self._calls: dict[str, int] = {}

    def _model(self, setting: Any) -> _Searched:
        return self.models[setting.model.name]

    def _estimate(
        self,
        searched: _Searched,
        settings: CallSettings,
        answer: AnswerSize,
        in_factor: float,
        *,
        measured: float | None = None,
        spent: float = 0.0,
        cached_first: int = 0,
    ) -> TuningEstimate:
        return _sized(
            self.records,
            asking=dataclasses.replace(searched.asking, settings=settings),
            plan=searched.plan,
            sample=self.sample,
            loop=self.records.loop,
            rest=self.records.rest,
            answer=answer,
            in_factor=in_factor,
            cache_path=self.cache_path,
            max_iterations=self.max_iterations,
            patience=self.patience,
            spent=spent,
            measured=measured,
            cached_first=cached_first,
        )

    def probe(self, setting: Any) -> Any:
        from iterate.core import settings_search

        searched = self._model(setting)
        asking = dataclasses.replace(searched.asking, settings=setting.settings)
        model = asking.model
        before = _spend_of(self.ledger, searched.scope, model)[:2]
        began = time.monotonic()
        verdict = probe_candidate(
            asking,
            self.sample,
            cache_path=self.cache_path,
            run=self.run,
            ledger=self.ledger,
            who=setting.name,
            free=searched.free,
            named=True,
            settled=frozenset({"effort"}),
            before=before,
        )
        took = time.monotonic() - began
        if verdict.probe is None:
            why = None if verdict.cut else str(verdict.why)
            if verdict.refused is not None and not verdict.cut:
                why = (
                    f"{model} refuses the {verdict.refused} it sends (a 400, not billed): "
                    f"{verdict.why}"
                )
            return settings_search.Probed(
                setting.settings,
                0.0,
                1.0,
                took,
                verdict.calls,
                why=why,
                cut=verdict.cut,
                usd=verdict.usd,
            )
        found = verdict.probe
        # A refused probe's few tokens say nothing of an answer: it is sized by its level.
        call_usd = (
            self.ledger.call_usd_of(
                found.tokens[0],
                max(float(found.tokens[1]), found.answer.typical),
                scope=searched.scope,
                model=model,
            )
            if found.tokens is not None
            else verdict.usd / verdict.calls
            if verdict.usd is not None and verdict.calls
            else None
        )
        return settings_search.Probed(
            settings=found.settings or setting.settings,
            answer=found.answer.typical,
            in_factor=found.in_factor,
            seconds=took,
            calls=verdict.calls,
            call_usd=call_usd,
            tokens=found.tokens,
            probe=found,
            usd=verdict.usd,
        )

    def asker(self, setting: Any) -> Callable[..., list[str]]:
        from iterate.core.prompt_runtime import make_ask
        from iterate.llm.factory import NO_KEY

        asking = self._model(setting).asking
        return make_ask(
            columns=asking.columns,
            labels=asking.labels,
            numeric_range=asking.numeric,
            backend=asking.backend,
            model=asking.model,
            base_url=asking.under_test.base_url,
            api_key=asking.under_test.api_key or NO_KEY,
            cache_path=self.cache_path,
            scoped=True,
            run=self.run,
            settings=setting.settings.as_dict(),
        )

    def carried(self, setting: Any, probed: Any) -> str | None:
        from iterate.core.tuning import AnswerSize, budget_text, small_money

        searched = self._model(setting)
        budget = self.ledger.budget()
        if budget is None or not searched.paid:
            return None
        est = self._estimate(
            searched,
            probed.settings,
            AnswerSize(probed.answer, "its probe's reply"),
            probed.in_factor,
            measured=probed.call_usd,
            spent=self.ledger.spent(),
        )
        if not est.priced or est.run_fits(budget):
            return None
        return (
            f"were it chosen, what is left of your --tuning-budget of {budget_text(budget)} "
            "would not carry its baseline and first experiment at its own price: a "
            f"--tuning-budget of about {small_money(est.needed)} would"
        )

    def _experiment_calls(self, searched: _Searched) -> int:
        if searched.name not in self._calls:
            est = self._estimate(
                searched,
                searched.asking.settings,
                searched.probe.answer,
                searched.probe.in_factor,
            )
            self._calls[searched.name] = est.experiment_calls[1]
        return self._calls[searched.name]

    def too_slow(self, setting: Any, seconds_a_call: float, *, alone: bool) -> str | None:
        from iterate.core import codegen, tuning
        from iterate.core.prompt_runtime import _DEFAULT_WORKERS

        searched = self._model(setting)
        # A pass asks its records at once on an API; a local server answers one at a time.
        each = seconds_a_call / _DEFAULT_WORKERS if alone and not searched.free else seconds_a_call
        calls = self._experiment_calls(searched)
        wall = codegen.PROMPT_SESSION_SECONDS
        if tuning.fits_session(each, calls, wall):
            return None
        took = tuning.minutes((each * calls, each * calls))
        return (
            f"at about {each:,.1f} s a record, one experiment of about {calls:,} calls takes "
            f"{took}, past the {wall / 60:.0f} minutes of a session"
        )

    def serving(self, setting: Any, tokens_in: float, tokens_out: float) -> tuple[Any, str, Any]:
        searched = self._model(setting)
        priced, over = _pass_serving(
            self.wall,
            provider=searched.asking.under_test.name,
            model=searched.asking.model,
            prompt=searched.asking.prompt,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
        self.priced[setting.name] = priced
        return priced.usd_per_month, priced.host, over

    def spend(self, setting: Any) -> tuple[int, int, int, float | None]:
        searched = self._model(setting)
        return _model_rows(self.ledger, searched.scope, searched.asking.model)

    def share(self, setting: Any) -> Any:
        from iterate.core import call_settings, tuning

        searched = self._model(setting)
        if setting.kept:
            probe = searched.probe if setting.starting else setting.probe
            est = self._estimate(
                searched,
                setting.settings,
                probe.answer,
                probe.in_factor,
                measured=setting.model.call_usd if setting.starting else setting.call_usd,
            )
            share = tuning.share_of(est, name=setting.name, probe_sent=True, free=True)
            if not setting.from_screen:
                return share
            checked = searched.checked if setting.starting else setting.checked
            return dataclasses.replace(share, screen=0.0, check=0.0 if checked else share.check)
        level = call_settings.level_answer(setting.settings, searched.asking.rules)
        answer = (
            tuning.AnswerSize(level, "reckoned by its level")
            if level is not None
            else searched.probe.answer
        )
        est = self._estimate(searched, setting.settings, answer, searched.probe.in_factor)
        return tuning.share_of(est, name=setting.name, free=not searched.paid)

    def guess_seconds(self, setting: Any) -> Any:
        from iterate.core import call_settings, tuning

        searched = self._model(setting)
        each = searched.seconds
        if setting.screened and setting.seconds is not None:
            each = setting.seconds
        if each is None:
            return tuning.SettingTime(setting.name, 0.0, 0.0)
        level = call_settings.level_answer(setting.settings, searched.asking.rules)
        # A reply shorter than the lowest thinking answer is mostly the call's own
        # overhead, which a longer answer adds to rather than multiplies.
        start = max(searched.probe.answer.typical, call_settings.LOWEST_THINKING_ANSWER)
        if not setting.kept and level is not None:
            each *= max(level / start, 1.0)
        checked = searched.checked if setting.starting else setting.checked
        more = 0 if setting.from_screen and checked else self.rows.check - self.rows.base
        first = 0.0 if setting.from_screen else self.rows.base * each
        return tuning.SettingTime(setting.name, first, more * each)

    def say(self, line: str) -> None:
        _dim(line)


@dataclass(frozen=True)
class _Pair:
    """One (model, setting) the run may go on with: the model, the settings, the probe
    that sized them, a call's own price, and the base sample's answers the search left
    in the cache. ``setting`` is the search's own record of it, None for a model the
    search did not ask."""

    name: str
    model: _Searched
    settings: CallSettings
    probe: _Probe
    call_usd: float | None
    cached_first: int
    setting: Any = None


@dataclass
class _SearchRun:
    """A settings search that ran: what it found, the hooks that priced it, the models
    it searched, and the run's spend before and after it."""

    found: Any
    hooks: _SearchHooks
    models: dict[str, _Searched]
    before: dict[str, Any]
    after: dict[str, Any]
    metric: str
    pairs: list[_Pair]
    # Every setting it compared the model screen had answered, so it made no call.
    quiet: bool = False

    @property
    def stands(self) -> bool:
        """Every other setting was left out: the search chose nothing."""
        return bool(self.found.stands)

    def asked_beside(self, model: str) -> bool:
        """Whether the search asked ``model`` anything at a setting but its starting one: a
        probe, a probe asked again with more room, or a pass, whose calls the model's
        average and its dearest reply then hold. A setting the model screen answered is
        not the search's ask."""
        return any(
            s.calls or s.probe_calls
            for s in self.found.settings
            if s.model.name == model and not s.starting
        )


def _settings_search(
    models: list[_Searched],
    *,
    ledger: SpendLedger,
    dataset: Any,
    metric: str,
    sample: _Sample,
    cache_path: Path,
    run: str,
    records: _Records,
    wall: Wall,
    max_iterations: int,
    patience: int,
) -> _SearchRun | None:
    """The settings search on ``models``, in the screen's order, with its lines. The
    pairs come back ranked, each with the base sample's answers it left in the cache;
    None where the money leaves nothing to search. While it runs the run's cap holds back
    what the cheapest starting setting needs to go on, so the search never spends the
    money the run would go on with. KeyboardInterrupt is not caught."""
    from iterate.core import screen, settings_search, tuning
    from iterate.core.prompt_runtime import _DEFAULT_RETRIES, NO_REPLY

    rows = _screen_rows(dataset, metric)
    by_name = {m.name: m for m in models}
    hooks = _SearchHooks(
        by_name,
        ledger=ledger,
        sample=sample,
        cache_path=cache_path,
        run=run,
        records=records,
        wall=wall,
        max_iterations=max_iterations,
        patience=patience,
        rows=rows,
    )
    before = ledger.totals()
    more = rows.check - rows.base
    seen: dict[str, tuple[int, float]] = {}

    def money_of(setting: Any, calls: int, usd: float | None) -> str:
        if setting.model.free:
            word = "free"
        elif usd is None:
            word = "no live price"
        else:
            word = tuning.small_money(usd)
        return f"{calls:,} call{'' if calls == 1 else 's'}, {word}"

    def said(setting: Any, standing: Any, chunk: str) -> None:
        calls, usd = seen.get(setting.name, (0, 0.0))
        seen[setting.name] = (setting.calls, setting.usd or 0.0)
        made = setting.calls - calls
        if standing.left_out and not made and not setting.first_pass_in and not setting.from_screen:
            probed = (
                money_of(setting, setting.probe_calls, setting.probe_usd)
                if setting.probe_calls
                else "no call"
            )
            at = "before its pass" if setting.starting else "at its probe"
            _dim(f"settings search: {setting.name} left out {at} ({probed}): {standing.left_out}")
            return
        if setting.from_screen and not made:
            money = "answered by the model screen, no call"
        elif not made:
            money = "answered from the cache, no call"
        else:
            money = money_of(setting, made, None if setting.usd is None else setting.usd - usd)
        where = f"the first {rows.base:,} records" if chunk == "first" else f"{more:,} more records"
        tail = (f", {standing.unanswered:,} unanswered" if standing.unanswered else "") + (
            f"; left out: {standing.left_out}" if standing.left_out else ""
        )
        if chunk == "first" and setting.over is not None and not standing.left_out:
            kept = (
                "the setting its model starts at"
                if setting.starting
                else "a setting the model screen answered"
            )
            tail += f"; {setting.over}; it stays in as {kept}, ranked behind every setting under it"
        _dim(f"settings search of {setting.name} on {where}: {money}{tail}")

    paid = any(m.paid for m in models)
    to_search = [_search_model(m, ledger) for m in models]
    cap = ledger.cap()
    hold = _search_hold(hooks, to_search) if cap is not None else 0.0
    if cap is not None and hold > 0:
        ledger.set_cap(cap - hold, held_for="a starting setting's baseline and first experiment")
    try:
        found = settings_search.search(
            to_search,
            hooks,
            prompt=models[0].asking.prompt,
            rows=rows.rows,
            truth=rows.answers,
            base=rows.base,
            check=rows.check,
            score=rows.score,
            sign=rows.sign,
            budget=ledger.budget() if paid else None,
            spent=ledger.spent(),
            retried=1 + screen.UNANSWERED_SHARE * _DEFAULT_RETRIES,
            on_pass=said,
        )
    finally:
        # Also lifts a stop the search's money check left: the run's own test follows.
        if cap is not None:
            ledger.set_cap(cap)
    if found is None:
        return None
    if found.stands:
        return _SearchRun(found, hooks, by_name, before, ledger.totals(), metric, [])
    after = ledger.totals()
    if any(m.from_screen for m in models) and after["requests"] == before["requests"]:
        _dim(
            "settings search: the model screen had answered every setting not left out, so "
            "its choice stands"
        )
        return _SearchRun(found, hooks, by_name, before, after, metric, [], quiet=True)
    outcome = found.outcome
    ranked = outcome.ranked
    if ranked:
        line = "; ".join(
            f"{s.name} {_score(s.first)}" for s in sorted(ranked, key=lambda s: s.order)
        )
        _dim(
            f"settings search, {metric} on the {outcome.paired:,} records every setting "
            f"answered: {line}"
        )
    if _head_to_head(outcome):
        lead, other = ranked[:2]
        _dim("settings search " + _top2_line(outcome, metric, lead, other))
    pairs: list[_Pair] = []
    for setting in found.ranked:
        searched = by_name[setting.model.name]
        held = hooks.asker(setting)(searched.asking.prompt, rows.rows[: rows.base], cached_only=True)
        pairs.append(
            _Pair(
                name=setting.name,
                model=searched,
                settings=setting.settings,
                probe=setting.probe if setting.probe is not None else searched.probe,
                call_usd=setting.call_usd,
                cached_first=sum(a != NO_REPLY for a in held),
                setting=setting,
            )
        )
    return _SearchRun(found, hooks, by_name, before, ledger.totals(), metric, pairs)


def _search_hold(hooks: _SearchHooks, models: list[Any]) -> float:
    """What the settings search leaves for the run to go on with at a starting setting:
    the cheapest one's baseline and first experiment, less what its pass leaves in the
    cache; nothing where a model searched has no fees to count."""
    from iterate.core import settings_search

    if any(model.free for model in models):
        return 0.0
    rests = []
    for model in models:
        start = settings_search.Setting(
            model, model.starting, starting=True, call_usd=model.call_usd
        )
        share = hooks.share(start)
        rests.append(max(share.rest - share.cached, 0.0))
    return min(rests, default=0.0)


def _affordable_pair(
    pairs: list[_Pair],
    ledger: SpendLedger,
    *,
    sample: _Sample,
    records: _Records,
    cache_path: Path,
    rows: _ScreenRows,
    run: str,
    max_iterations: int,
    patience: int,
) -> tuple[_Pair | None, list[tuple[_Pair, float]]]:
    """The first pair, in the search's order, that what is left of the tuning budget
    carries through its baseline and first experiment at its own setting's price, sized
    from the answers and input its first pass averaged a record, and every better one
    passed over with the budget it would need. A free model always fits."""
    budget = ledger.budget()
    passed: list[tuple[_Pair, float]] = []
    for pair in pairs:
        if budget is None or not pair.model.paid:
            return pair, passed
        sized_by: _Probe | _PassSize = (
            _pass_size(pair.model.asking, pair.settings, rows, cache_path=cache_path, run=run)
            or pair.probe
        )
        est = _sized(
            records,
            asking=dataclasses.replace(pair.model.asking, settings=pair.settings),
            plan=pair.model.plan,
            sample=sample,
            loop=records.loop,
            rest=records.rest,
            answer=sized_by.answer,
            in_factor=sized_by.in_factor,
            cache_path=cache_path,
            max_iterations=max_iterations,
            patience=patience,
            spent=ledger.spent(),
            measured=pair.call_usd,
            cached_first=pair.cached_first,
        )
        if not est.priced or est.run_fits(budget):
            return pair, passed
        passed.append((pair, est.needed))
    return None, passed


class _SwitchHooks:
    """What the loop's switch needs of this run at each (model, setting) of its pool: the
    loop's target at that pair, with only that pair's provider key, what a pass there
    would cost, take and serve, the spend so far, and the ledger's mark where the run goes
    on. ``target`` is the loop's own target, at the chosen pair; ``dataset`` the whole
    holdout's, which the estimate is sized from."""

    def __init__(
        self,
        pool: Sequence[_Pair],
        *,
        chosen: str,
        target: Any,
        ledger: SpendLedger,
        wall: Wall,
        dataset: Any,
        metric: str,
        sample: _Sample,
        cache_path: Path,
        run: str,
        in_loop: int,
        max_iterations: int,
        patience: int,
    ) -> None:
        self._by_name = {pair.name: pair for pair in pool}
        at = self._by_name[chosen].model.asking
        self._chosen = (at.under_test.name, at.model)
        self._target = target
        self._ledger = ledger
        self._wall = wall
        self._dataset = dataset
        self._rows = _screen_rows(dataset, metric)
        self._sample = sample
        self._cache_path = cache_path
        self._run = run
        self._in_loop = in_loop
        self._max_iterations = max_iterations
        self._patience = patience
        self._targets: dict[tuple[str, str | None], Any] = {}
        self._passes: dict[str, _PassSize | None] = {}
        self._records: dict[str, _Records] = {}
        self.pairs = [self._pair(pair) for pair in pool]
        self.own = {pair.name: _own_tally(pair) for pair in pool}
        # Until a switch the run's average counts the chosen pair's calls after its mark,
        # or every call of its model with none: a switch that loses marks it there again.
        self.own[chosen] = ledger.counted(self._by_name[chosen].model.scope, at.model)

    def _pair(self, pair: _Pair) -> SwitchPair:
        from iterate.core import switch

        asking = pair.model.asking
        provider = asking.under_test.name
        same = (provider, asking.model) == self._chosen
        return switch.Pair(
            name=pair.name,
            provider=provider,
            model=asking.model,
            scope=pair.model.scope,
            settings=pair.settings,
            call_usd=pair.call_usd,
            free=pair.model.free,
            memory_name=(
                self._target.name if same else _memory_name(provider, asking.model, pair.model.card)
            ),
        )

    def pair(self, name: str) -> SwitchPair:
        return next(pair for pair in self.pairs if pair.name == name)

    def of(self, pair: SwitchPair) -> _Pair:
        """The run's own record of a pair: its model as asked, its probe and settings."""
        return self._by_name[pair.name]

    def key(self, pair: SwitchPair) -> str | None:
        """The key of the pair's own provider, and no other's."""
        key: str | None = self.of(pair).model.asking.under_test.api_key
        return key

    def target(self, pair: SwitchPair, *, opening: str | None = None) -> Any:
        """The loop's target at ``pair``: its calls, meta.json and cached answers there."""
        from iterate.llm.factory import NO_KEY

        if (pair.name, opening) not in self._targets:
            asking = self.of(pair).model.asking
            self._targets[pair.name, opening] = self._target.at(
                backend=asking.backend,
                model=asking.model,
                base_url=asking.under_test.base_url,
                api_key=asking.under_test.api_key or NO_KEY,
                settings=pair.settings,
                opening=opening,
            )
        return self._targets[pair.name, opening]

    def _pass(self, pair: SwitchPair) -> _PassSize | None:
        """The starting prompt's pass at ``pair``, read free from the cache."""
        if self._passes.get(pair.name) is None:
            asking = self.of(pair).model.asking
            self._passes[pair.name] = _pass_size(
                asking,
                self.of(pair).settings,
                self._rows,
                cache_path=self._cache_path,
                run=self._run,
            )
        return self._passes[pair.name]

    def _estimate(self, pair: SwitchPair, measured: float | None) -> TuningEstimate:
        own = self.of(pair)
        asking = dataclasses.replace(own.model.asking, settings=own.settings)
        if pair.name not in self._records:
            self._records[pair.name] = _Records.of(self._dataset, asking, self._in_loop)
        records = self._records[pair.name]
        sized_by: _Probe | _PassSize = self._pass(pair) or own.probe
        return _sized(
            records,
            asking=asking,
            plan=own.model.plan,
            sample=self._sample,
            loop=records.loop,
            rest=records.rest,
            answer=sized_by.answer,
            in_factor=sized_by.in_factor,
            cache_path=self._cache_path,
            max_iterations=self._max_iterations,
            patience=self._patience,
            measured=measured,
        )

    def holdout(
        self, pair: SwitchPair, prompt: Prompt, *, call_usd: float | None, experiment_id: str
    ) -> ExperimentResult:
        result: ExperimentResult = self.target(pair).switch_pass(
            prompt, call_usd=call_usd, experiment_id=experiment_id
        )
        return result

    def chunk(
        self,
        pair: SwitchPair,
        prompt: Prompt,
        rows: Sequence[Mapping[str, Any]],
        *,
        call_usd: float | None,
    ) -> list[str]:
        answers: list[str] = self.target(pair).chunk_answers(prompt, rows, call_usd=call_usd)
        return answers

    def uncached(
        self, pair: SwitchPair, prompt: Prompt, rows: Sequence[Mapping[str, Any]] | None
    ) -> int:
        return int(self.target(pair).uncached_for(prompt, rows))

    def spend(self, pair: SwitchPair) -> tuple[int, float]:
        calls, _, _, usd = _model_rows(self._ledger, pair.scope, pair.model)
        return calls, float(usd or 0.0)

    def left(self) -> float | None:
        budget = self._ledger.budget()
        if budget is None:
            return None
        cap = self._ledger.cap()
        return (cap if cap is not None else budget) - self._ledger.spent()

    def session_usd(self, pair: SwitchPair, call_usd: float | None) -> float | None:
        if not self.of(pair).model.paid:
            return 0.0
        est = self._estimate(pair, call_usd)
        if not est.priced:
            return None
        return float(est.experiment_calls[1] * max(est.call_typ, call_usd or 0.0))

    def pace(self, pair: SwitchPair) -> tuple[float, int] | None:
        own = self.of(pair)
        setting = own.setting
        each = setting.seconds if setting is not None and setting.seconds else own.model.seconds
        if not each:
            return None
        return float(each), int(self._estimate(pair, pair.call_usd).experiment_calls[1])

    def serving_budget(self) -> float | None:
        return self._wall.budget

    def pass_tokens(self, pair: SwitchPair) -> tuple[float, float] | None:
        size = self._pass(pair)
        if size is None or size.tokens_in is None:
            return None
        return float(size.tokens_in), float(size.answer.typical)

    def serving_usd(self, pair: SwitchPair, tokens_in: float, tokens_out: float) -> float | None:
        priced, _ = _pass_serving(
            self._wall,
            provider=pair.provider,
            model=pair.model,
            prompt=self.of(pair).model.asking.prompt,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
        return priced.usd_per_month

    def requests_left(self, pair: SwitchPair) -> int | None:
        """What the pair's key had left today at its probe, less every call to its model
        since: the provider's own figure is read at each reply, but only the probe's is
        kept."""
        probe = self.of(pair).probe
        if probe.requests_left is None:
            return None
        calls = _model_rows(self._ledger, pair.scope, pair.model)[0]
        since = calls - (probe.calls_at if probe.calls_at is not None else 1)
        return max(0, int(probe.requests_left) - max(0, since))

    def session_calls(self, pair: SwitchPair) -> int | None:
        return int(self._estimate(pair, pair.call_usd).experiment_calls[1])

    def moved(self, pair: SwitchPair, *, own: tuple[int, float], call_usd: float | None) -> None:
        size = self._pass(pair)
        self._ledger.switch_to(
            pair.scope,
            pair.model,
            own=own,
            call_usd=call_usd,
            max_tokens=pair.settings.max_tokens if pair.settings is not None else None,
            in_factor=size.in_factor if size is not None else self.of(pair).probe.in_factor,
        )

    def say(self, line: str) -> None:
        _dim(line)


def _own_tally(pair: _Pair) -> tuple[int, float]:
    """The calls and dollars a pair made before the loop: its probe and passes in the
    settings search; none for a model the search did not ask."""
    setting = pair.setting
    if setting is None or setting.usd is None:
        return 0, 0.0
    return (
        int(setting.calls + setting.probe_calls),
        float(setting.usd + (setting.probe_usd or 0.0)),
    )


@dataclass(frozen=True)
class _SettingsRow:
    """One setting on the settings leaderboard."""

    name: str
    provider: str
    model: str
    label: str
    settings: dict[str, Any]
    first: float | None
    both: float | None
    compared: int
    compared_both: int
    unanswered: int
    cut: int
    tokens_out_per_record: float | None
    calls: int
    tokens_in: int
    tokens_out: int
    usd: float | None
    serving_usd: float | None
    from_screen: bool
    free: bool
    chosen: bool


@dataclass(frozen=True)
class _LeftOutSetting:
    """One setting the settings search left out, why, and what asking it spent."""

    provider: str
    model: str
    label: str
    why: str
    calls: int
    tokens_in: int
    tokens_out: int
    usd: float | None
    free: bool


@dataclass(frozen=True)
class _SettingsBoard:
    """The settings search's leaderboard, for the end lines and prompts.yaml: every
    setting tried in its order, the ones left out and why, the pairs passed over for
    money, the chosen pair, whether it changed the screen's model, what the flags
    pinned, and the rows."""

    rows: list[_SettingsRow]
    left_out: list[_LeftOutSetting]
    passed_over: tuple[tuple[str, str, str, float], ...]
    searched: tuple[str, ...]
    metric: str
    chosen: str
    chosen_provider: str
    chosen_model: str
    chosen_label: str
    chosen_settings: dict[str, Any]
    model_changed: bool
    pinned: dict[str, Any]
    base_rows: int
    check_rows: int
    paired: int
    checked: bool
    head_to_head: bool
    requests_per_hour: int
    calls: int
    usd: float | None
    tie: str | None = None
    stopped: str | None = None
    # Every other setting was left out: the line that said so, and no setting was
    # chosen by the search.
    stands: str | None = None
    # The model screen had answered every setting compared: its choice stands.
    quiet: bool = False
    # What a search that chose nothing spent asking the settings the models start at.
    starting: tuple[_LeftOutSetting, ...] = ()


def _settings_board(
    search: _SearchRun,
    chosen: _Pair,
    passed: list[tuple[_Pair, float]],
    *,
    screen_chosen: str | None,
    requests_per_hour: int,
) -> _SettingsBoard:
    from iterate.core import call_settings

    found = search.found
    outcome = found.outcome
    standings = {s.name: s for s in outcome.standings}
    ledger = search.hooks.ledger

    def spent(setting: Any) -> tuple[int, int, int, float | None]:
        model = search.models[setting.model.name].asking.model
        priced = not setting.model.free and ledger._is_priced(setting.model.scope, model)
        return (
            setting.calls + setting.probe_calls,
            setting.tokens_in + setting.probe_tokens_in,
            setting.tokens_out + setting.probe_tokens_out,
            (setting.usd or 0.0) + (setting.probe_usd or 0.0) if priced else None,
        )

    rows: list[_SettingsRow] = []
    for setting in found.ranked:
        standing = standings.get(setting.name)
        served = standing.served if standing is not None else 0
        calls, tokens_in, tokens_out, usd = spent(setting)
        rows.append(
            _SettingsRow(
                name=setting.name,
                provider=setting.model.provider,
                model=search.models[setting.model.name].asking.model,
                label=setting.label,
                settings=setting.settings.as_dict(),
                first=standing.first if standing is not None else None,
                both=standing.both if standing is not None else None,
                compared=standing.compared if standing is not None else 0,
                compared_both=standing.compared_both if standing is not None else 0,
                unanswered=standing.unanswered if standing is not None else 0,
                cut=standing.cut if standing is not None else 0,
                tokens_out_per_record=(
                    standing.tokens_out / served if standing is not None and served else None
                ),
                calls=calls,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                usd=usd,
                serving_usd=setting.serving_usd,
                from_screen=setting.from_screen,
                free=search.models[setting.model.name].free,
                chosen=setting.name == chosen.name,
            )
        )
    by_name = found.by_name
    left = [
        _LeftOutSetting(
            by_name[name].model.provider,
            search.models[by_name[name].model.name].asking.model,
            by_name[name].label,
            why,
            *spent(by_name[name]),
            free=search.models[by_name[name].model.name].free,
        )
        for name, why in found.left_out.items()
        if name in by_name
    ]
    starting = tuple(
        _LeftOutSetting(
            setting.model.provider,
            search.models[setting.model.name].asking.model,
            setting.label,
            "",
            *spent(setting),
            free=search.models[setting.model.name].free,
        )
        for setting in found.settings
        if setting.starting and setting.calls
    )
    before, after = search.before, search.after
    usd = (
        None
        if after["usd"] is None
        else float(after["usd"]) - float(before["usd"] or 0.0)
    )
    head = chosen.model
    return _SettingsBoard(
        rows=rows,
        left_out=left,
        passed_over=tuple(
            (
                pair.model.asking.under_test.name,
                pair.model.asking.model,
                call_settings.label(pair.settings),
                needed,
            )
            for pair, needed in passed
        ),
        searched=found.searched,
        metric=search.metric,
        chosen=chosen.name,
        chosen_provider=head.asking.under_test.name,
        chosen_model=head.asking.model,
        chosen_label=call_settings.label(chosen.settings),
        chosen_settings=chosen.settings.as_dict(),
        model_changed=screen_chosen is not None and head.name != screen_chosen,
        pinned={
            "effort": head.asking.asked.effort,
            "max_tokens": head.asking.asked.max_tokens,
        },
        base_rows=outcome.base_rows,
        check_rows=outcome.check_rows,
        paired=outcome.paired,
        checked=bool(outcome.checked),
        head_to_head=_head_to_head(outcome),
        requests_per_hour=requests_per_hour,
        calls=int(after["requests"]) - int(before["requests"]),
        usd=usd,
        tie=outcome.tie,
        stopped=outcome.stopped,
        starting=starting,
    )


def _stands_board(
    search: _SearchRun, chosen: _Pair, *, requests_per_hour: int
) -> _SettingsBoard:
    """The settings leaderboard of a search that chose nothing: the settings it left out,
    each with why and what asking it spent, and the setting the run goes on with."""
    from iterate.core import settings_search

    board = _settings_board(
        search, chosen, [], screen_chosen=None, requests_per_hour=requests_per_hour
    )
    models = [_search_model(m, search.hooks.ledger) for m in search.models.values()]
    return dataclasses.replace(
        board, rows=[], model_changed=False, stands=settings_search.stands_line(models)
    )


def _settings_choice_lines(
    search: _SearchRun,
    chosen: _Pair,
    passed: list[tuple[_Pair, float]],
    *,
    screen_chosen: str | None,
    wall: Wall,
    ledger: SpendLedger,
) -> list[str]:
    """The search's choice: the pair chosen, its setting in words and its scores, the
    runner-up, the same-setting spread beside the win, what each costs to serve, the
    better pairs the tuning budget could not carry, a model the search changed, and a
    serving budget to pass when there is none."""
    from iterate.core import settings_search
    from iterate.core.tuning import budget_text, small_money

    outcome = search.found.outcome
    by_name = {s.name: s for s in outcome.standings}
    paired = _head_to_head(outcome)

    def scored(name: str) -> str:
        standing = by_name.get(name)
        if standing is None:
            return "not in the settings search"
        said = f"{_score(standing.first)} on the first {outcome.base_rows:,} records"
        if paired and standing.both is not None:
            said += (
                f" and {_score(standing.both)} over both chunks"
                if outcome.checked
                else f" and {_score(standing.both)} head to head on the "
                f"{standing.compared_both:,} records both answered"
            )
        return said

    lines: list[str] = []
    for better, usd in passed:
        lines.append(
            f"{better.name} scored better, but what is left of your --tuning-budget of "
            f"{budget_text(ledger.budget() or 0.0)} cannot carry it through its baseline and "
            f"first experiment at its own price: a --tuning-budget of about {small_money(usd)} "
            "would carry it"
        )
    ranked = [s.name for s in outcome.ranked]
    runner = next((name for name in ranked if name != chosen.name), None)
    head = (
        f"settings: chosen {chosen.name}, {chosen.settings.describe(names_tool=False)}: "
        f"{scored(chosen.name)}"
    )
    if runner is not None:
        above = any(better.name == runner for better, _ in passed)
        head += f"; {'above it' if above else 'runner-up'} {runner}, {scored(runner)}"
    if outcome.tie is not None:
        head += f"; {outcome.tie}"
    head += (
        f"; {settings_search.spread_words(chosen.model.asking.under_test.name, search.metric)}"
    )
    lines.append(head)
    priced = search.hooks.priced

    def serves(name: str) -> str:
        found = priced.get(name)
        if found is None or found.usd_per_month is None:
            return f"{name} not priced"
        return f"{name} about ${found.usd_per_month:,.2f}"

    shown = [chosen.name] + ([runner] if runner is not None else [])
    behind = (
        [s.name for s in search.found.ranked if s.over is not None]
        if chosen.setting is None or chosen.setting.over is None
        else []
    )
    if passed:
        why = "Chosen as the best score what is left of your --tuning-budget carries"
    elif outcome.stopped is not None:
        why = (
            "Chosen on score among the settings asked before the tuning budget ran out: cost "
            "only breaks a tie"
        )
    elif behind:
        why = (
            "Chosen on score among the settings under your --serving-budget: cost only breaks a tie"
        )
    else:
        why = "Chosen on score alone: cost only breaks a tie"
    if behind:
        one = len(behind) == 1
        why += (
            f". {' and '.join(behind)} serve{'s' if one else ''} above your --serving-budget at "
            f"{'its pass' if one else 'their passes'}, so {'it ranks' if one else 'they rank'} "
            "behind every setting under it"
        )
    lines.append(
        f"serving the starting prompt a month at {wall.requests_per_hour:,} requests an hour: "
        f"{', '.join(serves(name) for name in shown)}. {why}"
    )
    if screen_chosen is not None and chosen.model.name != screen_chosen:
        lines.append(
            f"the settings search chose {chosen.name} over the model screen's {screen_chosen}"
        )
    found = priced.get(chosen.name)
    if wall.budget is None and found is not None and found.usd_per_month is not None:
        lines.append(
            f"no --serving-budget: --serving-budget {_round_up(found.usd_per_month)} would hold "
            "every tuned prompt to about what this one costs to serve"
        )
    return lines


def _settings_board_lines(board: _SettingsBoard) -> list[str]:
    """The settings leaderboard in a few lines: each setting's score, what it spent, its
    tokens out a record and what its starting prompt costs to serve, then the settings
    left out and why."""
    from iterate.core.tuning import small_money

    both = board.head_to_head
    said = "both chunks" if board.checked else "head to head"
    passed = {f"{p} {m} ({label})": usd for p, m, label, usd in board.passed_over}
    lines = [
        f"{board.stands}:"
        if board.stands is not None
        else f"settings search, {board.metric} on the {board.paired:,} of the first "
        f"{board.base_rows:,} training records every setting answered"
        + (f", and for the top 2 {'over ' if board.checked else ''}{said}" if both else "")
        + ":"
    ]
    for row in board.rows:
        score = (
            _score(row.first)
            + (
                f", {_score(row.both)} {said} on {row.compared_both:,} records"
                if both and row.both is not None
                else ""
            )
            + (f", {row.unanswered:,} unanswered" if row.unanswered else "")
            + (f", {row.cut:,} cut at the cap" if row.cut else "")
        )
        if row.from_screen and not row.calls:
            money = "answered by the model screen"
        elif row.free:
            money = f"{row.calls:,} call{'' if row.calls == 1 else 's'}, free"
        elif row.usd is None:
            money = f"{row.calls:,} call{'' if row.calls == 1 else 's'}, no live price"
        else:
            money = f"{row.calls:,} call{'' if row.calls == 1 else 's'}, {small_money(row.usd)}"
        out = (
            f"; {row.tokens_out_per_record:,.0f} tokens out a record"
            if row.tokens_out_per_record is not None
            else ""
        )
        serves = (
            f"serves for about ${row.serving_usd:,.2f} a month"
            if row.serving_usd is not None
            else "serving not priced"
        )
        mark = "  (chosen)" if row.chosen else ""
        if row.name in passed:
            mark = (
                f"  (passed over: a --tuning-budget of about {small_money(passed[row.name])} "
                "would carry it)"
            )
        lines.append(f"  {row.name}: {score}; {money}{out}; {serves}{mark}")

    def made(spent: _LeftOutSetting) -> str:
        said = f"{spent.calls:,} call{'' if spent.calls == 1 else 's'}"
        if not spent.calls:
            return "no call"
        if spent.free:
            return said + ", free"
        if spent.usd is None:
            return said + ", no live price"
        return said + f", {small_money(spent.usd)}"

    for start in board.starting if board.stands is not None else ():
        lines.append(
            f"  {start.provider} {start.model} ({start.label}): {made(start)}, the setting it "
            "starts at"
        )
    for left in board.left_out:
        lines.append(
            f"  left out: {left.provider} {left.model} ({left.label}), {made(left)}: {left.why}"
        )
    return lines


def _settings_block(board: _SettingsBoard) -> dict[str, Any]:
    """The settings search as prompts.yaml keeps it."""
    from iterate.core import settings_search

    def dollars(usd: float | None) -> float | None:
        return round(float(usd), 6) if usd is not None else None

    left_out = [
        {
            "provider": left.provider,
            "model": left.model,
            "label": left.label,
            "why": left.why,
            "spent": {
                "calls": left.calls,
                "tokens_in": left.tokens_in,
                "tokens_out": left.tokens_out,
                "usd": dollars(left.usd),
            },
        }
        for left in board.left_out
    ]
    chosen = {
        "provider": board.chosen_provider,
        "model": board.chosen_model,
        "label": board.chosen_label,
        "settings": dict(board.chosen_settings),
    }
    if board.stands is not None:
        by_screen = board.stands.endswith("the model screen's choice stands")
        return {
            "rule": (
                f"Every setting of {' and '.join(board.searched)} but "
                + (
                    "the ones the model screen answered"
                    if by_screen
                    else "the one the model starts at"
                )
                + " was left out, each with why, before its probe, at it or in its pass, so "
                + ("the model screen's choice stands" if by_screen else "it goes on at that one")
                + ". No setting was chosen by the settings search."
            ),
            "metric": board.metric,
            "searched": list(board.searched),
            "pinned": dict(board.pinned),
            "chosen": chosen,
            "chosen_by": "the model screen" if by_screen else "the setting it starts at",
            "model_changed": False,
            "tried": [],
            **(
                {
                    "starting": [
                        {
                            "provider": start.provider,
                            "model": start.model,
                            "label": start.label,
                            "spent": {
                                "calls": start.calls,
                                "tokens_in": start.tokens_in,
                                "tokens_out": start.tokens_out,
                                "usd": dollars(start.usd),
                            },
                        }
                        for start in board.starting
                    ]
                }
                if board.starting
                else {}
            ),
            "left_out": left_out,
            "spent": {"calls": board.calls, "usd": dollars(board.usd)},
        }
    more = board.check_rows - board.base_rows
    if board.checked:
        top = f"; the top 2 were asked {more} more, and the higher score over both chunks was chosen"
    elif more > 0 and board.stopped is not None:
        top = (
            f"; the top 2 were to be asked {more} more, but the tuning budget ran out first, "
            "so the higher score head to head on the records both answered was chosen"
        )
    else:
        top = "; the higher score, the top 2 head to head on the records both answered, was chosen"
    rule = (
        f"Each setting of {' and '.join(board.searched)} was asked the starting prompt on "
        f"the same first {board.base_rows} training records unless it was left out first: each "
        "level up to high, then xhigh and max one at a time while the level below led its "
        "model, the settings the flags pinned left alone. The settings were compared on the "
        f"records every one answered usably{top}. An equal score goes to the cheaper to "
        "serve, then to the one ranked first. Cost is never a weight on the score. A setting "
        "was left out, each with why, where what was left of the tuning budget could not "
        "carry it at the size its level is reckoned at before its probe, or at its own probed "
        "price; where the model refused it; where its probe was cut at its room and again at "
        "four times it; where its first pass, at the tokens it averaged a record, serves "
        "above the serving budget; where it left more than 1 "
        "record in 5 unanswered, cuts included; or where its seconds a record would not fit "
        "one experiment in a session. The setting a model starts at is never left out by the "
        "serving budget: where its first pass serves above it, it ranks behind every setting "
        "under it."
        + (
            " A setting ranked higher that what was left of the tuning budget could not carry "
            "was passed over for the next one it carries."
            if board.passed_over
            else ""
        )
    )
    spread = settings_search.spread(board.chosen_provider, board.metric)
    block: dict[str, Any] = {
        "rule": rule,
        "metric": board.metric,
        "searched": list(board.searched),
        "pinned": dict(board.pinned),
        "base_records": board.base_rows,
        "check_records": board.check_rows,
        "paired_records": board.paired,
        "chosen": chosen,
        "model_changed": board.model_changed,
        "same_setting_spread": (
            {
                "provider": board.chosen_provider,
                "metric": spread.metric,
                "data": spread.data,
                "on_100_records": spread.on_100,
                "pairs_100": spread.pairs_100,
                "on_200_records": spread.on_200,
                "pairs_200": spread.pairs_200,
                "source": settings_search.SPREAD_SOURCE,
            }
            if spread is not None
            else {"provider": board.chosen_provider, "metric": board.metric, "measured": False}
        ),
    }
    if board.tie is not None:
        block["tie"] = board.tie
    if board.stopped is not None:
        block["stopped"] = (
            "the tuning budget ran out during the settings search, so the run chose among the "
            f"settings asked so far ({board.stopped})"
        )
    if board.quiet:
        block["chosen_by"] = "the model screen"
    block["requests_per_hour"] = board.requests_per_hour

    def chunks(row: _SettingsRow) -> dict[str, Any]:
        both = board.checked and row.both is not None
        said: dict[str, Any] = {
            "score_both_chunks": round(row.both, 4) if both and row.both is not None else None,
            "records_compared_both": row.compared_both if both else None,
        }
        if not board.checked and row.both is not None:
            said["score_head_to_head"] = round(row.both, 4)
            said["records_head_to_head"] = row.compared_both
        return said

    block["tried"] = [
        {
            "provider": row.provider,
            "model": row.model,
            "label": row.label,
            "settings": dict(row.settings),
            "score_first_chunk": round(row.first, 4) if row.first is not None else None,
            "records_compared": row.compared,
            **chunks(row),
            "unanswered": row.unanswered,
            "cut": row.cut,
            "tokens_out_per_record": (
                round(row.tokens_out_per_record, 1)
                if row.tokens_out_per_record is not None
                else None
            ),
            "spent": {
                "calls": row.calls,
                "tokens_in": row.tokens_in,
                "tokens_out": row.tokens_out,
                "usd": dollars(row.usd),
            },
            "serving_usd_per_month": (
                round(row.serving_usd, 2) if row.serving_usd is not None else None
            ),
            "from_screen": row.from_screen,
            "free": row.free,
        }
        for row in board.rows
    ]
    block["left_out"] = left_out
    if board.passed_over:
        block["passed_over"] = [
            {
                "provider": provider,
                "model": model,
                "label": label,
                "tuning_budget_needed_usd": dollars(usd),
            }
            for provider, model, label, usd in board.passed_over
        ]
    block["spent"] = {"calls": board.calls, "usd": dollars(board.usd)}
    return block


def _starting_pair(searched: _Searched, ledger: SpendLedger, cached_first: int = 0) -> _Pair:
    """A model at the setting it starts at, as the choice weighs it."""
    from iterate.core import call_settings

    asking = searched.asking
    return _Pair(
        name=f"{searched.name} ({call_settings.label(asking.settings)})",
        model=searched,
        settings=asking.settings,
        probe=searched.probe,
        call_usd=ledger.average_call_usd(searched.scope, asking.model),
        cached_first=cached_first,
    )


def _one_setting_line(models: list[_Searched]) -> str:
    """Why no settings search ran: no model in it takes a setting but its first."""
    if len(models) == 1:
        return (
            f"settings search: {models[0].name} takes no setting but the one it starts at, so "
            "there is none to search"
        )
    return (
        "settings search: neither of the top 2 takes a setting but the one it starts at, so "
        "there is none to search"
    )


def _search_screened(
    free: _FreeScreen,
    outcome: Any,
    ledger: SpendLedger,
    *,
    sample: _Sample,
    cache_path: Path,
    run: str,
    dataset: Any,
    metric: str,
    max_iterations: int,
    patience: int,
) -> _SearchRun | None:
    """The settings search on a run that picks its model: the screen's top 2 models, each
    with the settings the screen asked it, or the one model left after the probes. None
    where --target-effort pins the effort, or, with one line saying so, where the tuning
    budget ran out in the model screen or no model in it takes another setting."""
    from iterate.core import settings_search
    from iterate.core.prompt_runtime import TuningBudgetSpent

    top = free.seats[:2] if outcome is not None else free.seats[:1]
    if not top or top[0].asking.asked.effort is not None:
        return None
    stop = ledger.stopped()
    if (outcome is not None and outcome.stopped is not None) or (
        stop is not None and stop[0] == TuningBudgetSpent.code
    ):
        _dim("settings search: off, the tuning budget ran out during the model screen")
        return None
    standings = {s.name: s for s in outcome.standings} if outcome is not None else {}
    models = [
        _searched_seat(
            seat,
            standings.get(seat.start_entrant or seat.name),
            call_usd=_start_call_usd(seat, ledger) if seat.thinking is not None else None,
            screened=_screened_of(seat),
        )
        for seat in top
    ]
    if not settings_search.searchable([_search_model(m, ledger) for m in models]):
        _dim(_one_setting_line(models))
        return None
    return _settings_search(
        models,
        ledger=ledger,
        dataset=dataset,
        metric=metric,
        sample=sample,
        cache_path=cache_path,
        run=run,
        records=free.records,
        wall=free.wall,
        max_iterations=max_iterations,
        patience=patience,
    )


def _search_pinned(
    asking: _Asking,
    probe: _Probe,
    *,
    plan: _TuningPlan,
    ledger: SpendLedger,
    run: str,
    sample: _Sample,
    cache_path: Path,
    dataset: Any,
    metric: str,
    wall: Wall,
    in_loop: int,
    max_iterations: int,
    patience: int,
    seconds: float | None,
) -> tuple[_Asking, _Probe, int, _SettingsBoard, _PassSize | None, list[_Pair]] | None:
    """The settings search on the one model a run pins, after its probe and before its
    estimate: under --tuning-budget on a paid model, always on a free one; with the
    chosen setting's pass, which the estimate and the run's check of the serving budget
    are then sized from, and the settings the loop may switch between, the chosen first. None where the model takes one setting, where a paid model has
    no live price or no budget, or where --serving-budget cannot price the starting
    setting (one line says which), where the budget cannot carry even the starting
    setting, which the run's own refusal then says after its one call, or where the money
    leaves no other setting to try. Ctrl-C stops the run with nothing written."""
    from iterate.core import serving, settings_search
    from iterate.core.prompt_runtime import _DEFAULT_WORKERS
    from iterate.llm import factory

    searched = _Searched(
        name=f"{plan.provider} {plan.model}",
        asking=asking,
        plan=plan,
        scope=factory.cache_scope(asking.backend, asking.under_test.base_url),
        free=plan.free,
        paid=not plan.free,
        probe=probe,
        # A pass asks its records at once on an API; a local server answers one at a time.
        seconds=(
            None
            if seconds is None or seconds <= 0
            else seconds
            if plan.free
            else seconds / _DEFAULT_WORKERS
        ),
    )
    [(_, low, high)] = settings_search.asks([_search_model(searched, ledger)])
    if len(low) + len(high) <= 1:
        return None
    if searched.paid and plan.row is None:
        _dim(
            f"settings search: off. {plan.model} takes up to {len(low) + len(high)} settings, "
            "but with no live price the tuning spend cannot bound what a search spends"
        )
        return None
    if searched.paid and plan.budget is None:
        _dim(
            f"settings search: off. {plan.model} takes up to {len(low) + len(high)} settings; "
            "on a paid model the search runs only under --tuning-budget, which bounds what "
            "it spends, so pass one to search them"
        )
        return None
    records = _Records.of(dataset, asking, in_loop)
    if searched.paid and plan.budget is not None:
        est = _sized(
            records,
            asking=asking,
            plan=plan,
            sample=sample,
            loop=records.loop,
            rest=records.rest,
            answer=probe.answer,
            in_factor=probe.in_factor,
            cache_path=cache_path,
            max_iterations=max_iterations,
            patience=patience,
            spent=ledger.spent(),
            measured=ledger.average_call_usd(),
            dearest=ledger.dearest_reply_usd(),
        )
        if est.priced and not est.run_fits(plan.budget):
            return None
    if wall.budget is not None:
        prompt = asking.prompt
        priced = wall.price(
            serving.baseline_facts(
                "prompt",
                provider=plan.provider,
                model=plan.model,
                prompt_chars=len(prompt.system) + len(prompt.user_template),
                probe=_probed(probe, asking),
            )
        )
        if priced.usd_per_month is None:
            _dim(
                "settings search: off. --serving-budget cannot price the starting setting "
                f"({priced.unpriced_because}), so it cannot hold the others either"
            )
            return None
    try:
        search = _settings_search(
            [searched],
            ledger=ledger,
            dataset=dataset,
            metric=metric,
            sample=sample,
            cache_path=cache_path,
            run=run,
            records=records,
            wall=wall,
            max_iterations=max_iterations,
            patience=patience,
        )
    except KeyboardInterrupt:
        ledger.stop(_STOPPED_BY_HAND, _STOPPED_BY_HAND_WHY)
        ledger.close()
        console.print(
            "stopped by hand during the settings search; nothing was written. "
            + _spent_words(ledger, [], "The probe and the settings search"),
            markup=False,
            highlight=False,
        )
        raise typer.Exit(130) from None
    if search is None:
        return None
    rows = _screen_rows(dataset, metric)
    if search.stands:
        # No setting was chosen by the search: the run goes on at the one it starts at,
        # marked at that setting's own call only where the search asked another setting.
        if search.asked_beside(searched.name):
            ledger.mark(
                searched.scope,
                asking.model,
                call_usd=search.found.chosen.call_usd,
                max_tokens=asking.settings.max_tokens,
                in_factor=probe.in_factor,
            )
        board = _stands_board(
            search, _starting_pair(searched, ledger), requests_per_hour=wall.requests_per_hour
        )
        start = _cached_pass(asking, asking.settings, rows, cache_path=cache_path, run=run)
        cost = _spent_words(ledger, [], "The probe and the settings search")
        return (
            asking,
            dataclasses.replace(probe, cost=cost, served=_served(start.size, asking)),
            start.cached,
            board,
            start.size,
            [],
        )
    pair, passed = _affordable_pair(
        search.pairs,
        ledger,
        sample=sample,
        records=records,
        cache_path=cache_path,
        rows=rows,
        run=run,
        max_iterations=max_iterations,
        patience=patience,
    )
    if pair is None:
        # Not even the starting setting is carried now: the run's own refusal says so.
        pair = next(
            (p for p in search.pairs if p.setting is not None and p.setting.starting),
            _starting_pair(searched, ledger),
        )
    ledger.mark(
        searched.scope,
        asking.model,
        call_usd=pair.call_usd,
        max_tokens=pair.settings.max_tokens,
        in_factor=pair.probe.in_factor,
    )
    for line in _settings_choice_lines(
        search, pair, passed, screen_chosen=None, wall=wall, ledger=ledger
    ):
        _dim(line)
    board = _settings_board(
        search, pair, passed, screen_chosen=None, requests_per_hour=wall.requests_per_hour
    )
    cost = _spent_words(ledger, [], "The probe and the settings search")
    size = _pass_size(asking, pair.settings, rows, cache_path=cache_path, run=run)
    pool = _pool_of(search.pairs, ledger, passed=[p.name for p, _ in passed])
    return (
        dataclasses.replace(asking, settings=pair.settings),
        dataclasses.replace(pair.probe, cost=cost, served=_served(size, asking)),
        pair.cached_first,
        board,
        size,
        pool if pool and pool[0].name == pair.name else [],
    )


@dataclass(frozen=True)
class _PassSize:
    """What the chosen setting's pass measured a record over the base sample: its
    answer's tokens out, its input tokens over the guess at its characters, and its input
    tokens as counted, for its serving price. After a settings search the estimate and the
    ledger's first average are sized from it, not from one record's probe."""

    answer: AnswerSize
    in_factor: float
    tokens_in: float | None = None


@dataclass(frozen=True)
class _CachedPass:
    """A setting's answers to the base sample in the answer cache: how many, and what
    their replies measured."""

    cached: int
    size: _PassSize | None


def _cached_pass(
    asking: _Asking, settings: CallSettings, rows: _ScreenRows, *, cache_path: Path, run: str
) -> _CachedPass:
    """Reads one setting's base-sample answers from the cache alone, no call. Only the
    probe's record in it is no pass: nothing is measured."""
    from iterate.core import tuning
    from iterate.core.prompt_runtime import NO_REPLY, AskStats, make_ask
    from iterate.llm.factory import NO_KEY

    at = dataclasses.replace(asking, settings=settings)
    base = rows.rows[: rows.base]
    stats = AskStats()
    held = make_ask(
        columns=at.columns,
        labels=at.labels,
        numeric_range=at.numeric,
        backend=at.backend,
        model=at.model,
        base_url=at.under_test.base_url,
        api_key=at.under_test.api_key or NO_KEY,
        cache_path=cache_path,
        scoped=True,
        run=run,
        settings=settings.as_dict(),
    )(at.prompt, base, stats=stats, cached_only=True)
    cached = sum(a != NO_REPLY for a in held)
    n = stats.served_records
    if n <= 1 or not base:
        return _CachedPass(cached, None)
    chars = len(at.prompt.system) + sum(
        len(at.prompt.rendered_for(row, at.columns)) for row in base
    ) / len(base)
    return _CachedPass(
        cached,
        _PassSize(
            tuning.AnswerSize(
                stats.served_completion_tokens / n,
                f"the chosen setting's pass on {n:,} training record{'' if n == 1 else 's'}",
            ),
            tuning.in_factor_of(stats.served_prompt_tokens / n, chars, at.tool),
            stats.served_prompt_tokens / n,
        ),
    )


def _pass_size(
    asking: _Asking, settings: CallSettings, rows: _ScreenRows, *, cache_path: Path, run: str
) -> _PassSize | None:
    return _cached_pass(asking, settings, rows, cache_path=cache_path, run=run).size


def _probe_thinking(
    free: _FreeScreen,
    ledger: SpendLedger,
    *,
    sample: _Sample,
    cache_path: Path,
    run: str,
    dataset: Any,
    metric: str,
    max_iterations: int,
    patience: int,
) -> None:
    """Each thinking entrant still in probed once on the probes' record, held to the
    settings search's own rules for a setting: a probe cut at its room asked once more
    at four times it, a 400 for its effort, its seconds a record against one experiment
    in a session, and what is left of the tuning budget at its own probed price. Its
    passes in the screen go through the same ask, which holds its first to the serving
    budget at the tokens it averaged a record."""
    from iterate.core import settings_search

    seats = [seat for seat in free.seats if _thinking_in(seat)]
    if len(free.seats) < 2 or not seats:
        return
    models = {seat.name: _searched_seat(seat) for seat in free.seats}
    hooks = _SearchHooks(
        models,
        ledger=ledger,
        sample=sample,
        cache_path=cache_path,
        run=run,
        records=free.records,
        wall=free.wall,
        max_iterations=max_iterations,
        patience=patience,
        rows=_screen_rows(dataset, metric),
    )
    left: dict[str, str] = {}
    for seat in seats:
        thinking = seat.thinking
        assert thinking is not None
        setting = settings_search.Setting(
            _search_model(models[seat.name], ledger), thinking.settings
        )
        ask = settings_search.Ask(setting, hooks, left)
        why = ask.prepare()
        thinking.setting = setting
        if why is not None:
            thinking.left_out = why
            continue
        thinking.ask = ask


def _probe_seat(
    seat: _Seat, sample: _Sample, *, cache_path: Path, run: str, ledger: SpendLedger
) -> _Verdict:
    return probe_candidate(
        seat.asking,
        sample,
        cache_path=cache_path,
        run=run,
        ledger=ledger,
        who=seat.name,
        free=seat.candidate.free,
        named=True,
    )


def _open_screen_ledger(
    cache_path: Path, run: str, seats: list[_Seat], *, sample: _Sample, budget: float | None
) -> SpendLedger:
    """The run's spend ledger with one price row for every model it may call: its live
    price, or no API fees, and a Claude model's call sized from its free count where one
    was made. The run's own row holds no model until one is chosen."""
    from iterate.core import tuning
    from iterate.core.prompt_runtime import AnswerCache, TuningBudgetSpent
    from iterate.core.spend import PriceRow, SpendLedger

    def counted(seat: _Seat) -> float | None:
        if seat.counted_in is None:
            return None
        asking = seat.asking
        chars = len(asking.prompt.system) + len(
            asking.prompt.rendered_for(sample.first, asking.columns)
        )
        return tuning.in_factor_of(seat.counted_in, chars, asking.tool)

    rows = [
        PriceRow(
            scope=seat.scope,
            model=seat.candidate.model,
            provider=seat.candidate.provider,
            usd_per_1m_in=row.usd_per_1m_in if row is not None else None,
            usd_per_1m_out=row.usd_per_1m_out if row is not None else None,
            prices_read_on=row.read_on if row is not None else None,
            free=seat.candidate.free,
            max_tokens=seat.asking.settings.max_tokens,
            in_factor=counted(seat),
            fast_rate=seat.candidate.tiers.fast_rate,
            usd_per_1m_cache_write=seat.candidate.tiers.usd_per_1m_cache_write,
        )
        for seat in seats
        for row in [None if seat.candidate.free else seat.candidate.price]
    ]
    cap = budget if any(seat.candidate.paid for seat in seats) else None
    try:
        return SpendLedger.open(
            AnswerCache(cache_path),
            run,
            provider="",
            model="",
            usd_per_1m_in=None,
            usd_per_1m_out=None,
            prices_read_on=None,
            budget_usd=cap,
            cap_usd=cap,
            reserve_usd=0.0,
            call_usd=None,
            prices=rows,
        )
    except TuningBudgetSpent as exc:
        console.print(str(exc), markup=False, highlight=False)
        raise typer.Exit(1) from exc


def _screen_measured(free: _FreeScreen) -> None:
    """Each probed model's serving cost at the tokens its probe measured: the figure of a
    model no screen pass prices, the one left after the probes. The screen prices the
    rest from their first passes and holds the serving budget there, never at one
    record."""
    from iterate.core import serving

    for seat in free.seats:
        assert seat.verdict is not None
        assert seat.verdict.probe is not None
        prompt = seat.asking.prompt
        facts = serving.baseline_facts(
            "prompt",
            provider=seat.candidate.provider,
            model=seat.candidate.model,
            prompt_chars=len(prompt.system) + len(prompt.user_template),
            probe=_probed(seat.verdict.probe, seat.asking),
        )
        seat.serving = free.wall.price(facts)


def _measured_share(
    free: _FreeScreen,
    seat: _Seat,
    *,
    sample: _Sample,
    cache_path: Path,
    max_iterations: int,
    patience: int,
    thinking: bool = False,
) -> Any:
    """A candidate's share of the rest of the run, at the call its probe measured;
    ``thinking`` its thinking entrant's, at that entrant's own probe."""
    from iterate.core import tuning

    name, asking = seat.name, seat.asking
    assert seat.verdict is not None
    assert seat.verdict.probe is not None
    probe = seat.verdict.probe
    if thinking:
        assert seat.thinking is not None
        assert seat.thinking.setting is not None
        name, probe = seat.thinking.name, seat.thinking.setting.probe
        asking = dataclasses.replace(asking, settings=seat.thinking.setting.settings)
    if not seat.candidate.paid:
        return tuning.ScreenShare(name, 0.0, 0.0, 0.0, 0.0, free=True, group=seat.name)
    est = _sized(
        free.records,
        asking=asking,
        plan=seat.plan,
        sample=sample,
        loop=free.records.loop,
        rest=free.records.rest,
        answer=probe.answer,
        in_factor=probe.in_factor,
        cache_path=cache_path,
        max_iterations=max_iterations,
        patience=patience,
    )
    return tuning.share_of(est, name=name, probe_sent=True, group=seat.name)


def _memory_name(provider: str, model: str, card: Mapping[str, Any] | None) -> str:
    """What a prompt run's history is kept under: its provider and its model, one
    spelling per model."""
    from iterate.llm import factory

    return f"prompt {provider}/{factory.model_id(provider, model, card)}"


def _model_under_test(
    *,
    backend: str,
    model: str | None,
    base_url: str | None,
    target_backend: str | None,
    target_model: str | None,
    target_base_url: str | None,
    providers: str | None,
    compute: str,
    settings: Any,
    install: bool = False,
) -> UnderTest:
    """The model a prompt run tunes its prompt for: who serves it, where, and with
    whose key. Every refusal a prompt run's model settings can earn before its data is
    read is raised here, before anything is written."""
    from iterate.llm import factory

    if compute == "e2b":
        raise typer.BadParameter(
            "a prompt run cannot use --compute e2b: its cells call the model under test, "
            "and the sandbox is handed no key for it. Pass --compute local"
        )
    if target_backend is not None:
        target_backend = target_backend.strip().lower()
    # With no --target-backend the model under test runs on Ollama, whatever runs the
    # loop. It is the harness's own model only when the harness is on Ollama too, and
    # moved to another address it is no longer that.
    asked = target_backend or "ollama"
    harness_address = _harness_address(backend, base_url, settings)
    own = (
        target_backend is None
        and backend == "ollama"
        and (target_base_url is None or factory.same_place(target_base_url, harness_address))
    )
    # With --target-backend and no --target-model the run picks among that provider's
    # models, so a run here with no --target-model has no --target-backend.
    if target_model is None and asked != backend:
        raise typer.BadParameter(
            f"the model under test runs on Ollama unless --target-backend names another "
            f"provider, and the harness's model on {backend} means nothing to Ollama. "
            "Pass --target-model with an Ollama model, or --target-backend and "
            "--target-model for the provider your prompt is for"
        )
    address = target_base_url or (harness_address if own else None)
    given_as = (
        f"--target-base-url {factory.shown(target_base_url)}"
        if target_base_url
        else f"--base-url {factory.shown(base_url)}"
        if own and base_url
        else ""
    )
    try:
        flagged = _flagged_provider(
            asked=asked,
            target_backend=target_backend,
            address=address,
            given_as=given_as,
            backend=backend,
            base_url=base_url,
            target_base_url=target_base_url,
            providers=providers,
            settings=settings,
            fix_model=target_model or model or "<model>",
        )
        under_test, entries, allowed = flagged.provider, flagged.entries, flagged.allowed
        # By the name saved: a server saved at a company's address is still called
        # with the client its name says.
        saved_as = {
            n: factory.prompt_provider(n, saved=entries, settings=settings, environ={})
            for n in allowed or ()
            if n not in (asked, under_test.name)
        }
        others = list(saved_as.values())
    except (factory.ProviderError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    model_named = target_model or model or settings.iterate_model
    if (why := factory.not_callable(under_test, given_as=given_as, library=False)) is not None:
        raise typer.BadParameter(why)
    _refuse_waiting(saved_as, asked, library=False)
    # Installed only once every refusal that needs no library has passed.
    if any(factory.wire_of(n) == "anthropic" for n in (asked, *saved_as)):
        _ensure_anthropic(install)
    if (why := factory.not_callable(under_test, given_as=given_as)) is not None:
        raise typer.BadParameter(why)
    _refuse_waiting(saved_as, asked, library=True)
    checked = factory.check_key(under_test, model=model_named)
    if checked.refused is not None:
        raise typer.BadParameter(checked.refused)
    card = (
        _claude_card(under_test, model_named, checked)
        if factory.wire_of(under_test.name) == "anthropic"
        else None
    )
    if (
        under_test.name == "ollama"
        and (why := factory.ollama_refusal(under_test, model_named)) is not None
    ):
        raise typer.BadParameter(why)
    settled = factory.UnderTest(
        provider=under_test,
        model=model_named,
        backend=asked,
        allowed=(under_test, *others),
        listed=allowed,
        card=card,
        thinks=checked.thinks,
    )
    return settled


@dataclass(frozen=True)
class _Flagged:
    """The one provider a run's flags name, with what was saved for it and the list of
    allowed providers in force, None for none."""

    provider: Provider
    entries: dict[str, Any]
    allowed: tuple[str, ...] | None


def _flagged_provider(
    *,
    asked: str,
    target_backend: str | None,
    address: str | None,
    given_as: str,
    backend: str,
    base_url: str | None,
    target_base_url: str | None,
    providers: str | None,
    settings: Any,
    fix_model: str,
) -> _Flagged:
    """The provider the target flags name, held to the list in force, to the harness's
    address and to the client its address takes, before any key of another company is
    looked up. Its key is the exported target key, else the one saved for it, else its
    own variable. Raises factory.ProviderError."""
    from iterate.llm import factory

    if asked not in factory.known_providers():
        raise factory.ProviderError(factory.unknown(asked, flag="--target-backend"))
    listed = None
    if providers is not None:
        try:
            listed = factory.allowed_names(providers.split(","))
        except factory.ProviderError as exc:
            raise factory.ProviderError(f"--providers {exc}") from exc
    saved = userconfig.load_prompt_settings(listed)
    allowed = factory.allowed_names(saved.allowed) if saved.allowed is not None else None
    entries = saved.providers if allowed is not None else _saved_entries(asked, address)
    named = entries.get(asked)
    kept = named.base_url if named is not None else None
    if target_backend == backend and base_url and not (target_base_url or kept):
        raise factory.ProviderError(
            "named apart with --target-backend, the model under test does not take the "
            f"harness's address. Pass --target-base-url {factory.shown(base_url)}, or "
            "drop --target-backend"
        )
    company = factory.provider_name(asked, address or kept)
    if company != asked and factory.wire_of(company) != factory.wire_of(asked):
        called = (
            "not an Ollama server"
            if asked == "ollama"
            else f"and iterate calls {company} with its own client, not {asked}'s"
        )
        fix = f"--target-backend {company}"
        if target_backend is None:
            fix += f" --target-model {fix_model}"
        raise factory.ProviderError(
            f"{given_as or factory.shown(address or kept)} is {company}'s address, "
            f"{called}. Pass {fix}"
        )
    # A name on the list covers a company's address only when that address is the
    # one saved under the name. Settled before any key of the company is looked up.
    covered = asked in (allowed or ()) and (
        company == asked or factory.same_place(address or kept, kept)
    )
    if allowed is not None and company not in allowed and not covered:
        named_one = (
            ", or --target-backend and --target-model for one you allow"
            if target_backend is None
            else ""
        )
        raise factory.ProviderError(
            f"the model under test is served by {company}, which is not among "
            f"the prompt providers you allow ({', '.join(allowed) or 'none'}). Pass "
            f"--providers {company} for this run{named_one}, or allow it with "
            "`iterate setup`"
        )
    # The harness key is never handed on: the model under test runs where the
    # harness does only on Ollama, which takes none.
    under_test = factory.prompt_provider(asked, base_url=address, saved=entries, settings=settings)
    return _Flagged(under_test, dict(entries), allowed)


def _claude_card(under_test: Provider, model: str, checked: KeyCheck) -> Mapping[str, Any]:
    """The Models API record of the Claude model under test, which every rule of its
    request is read from: a run with none is refused, as a price with no live price is,
    and so is a model Anthropic has retired. One retiring within 30 days is named."""
    from iterate.core.call_settings import rules_for_run
    from iterate.llm import claude_models, factory

    card = checked.card
    if card is None:
        where = factory.shown(under_test.base_url) or "Anthropic"
        because = (
            f"it could not be read there ({checked.unread})"
            if checked.unread
            else f"{where} has no record of {model}"
        )
        public = factory.resolve_base_url(under_test.name, None)
        remedy = (
            "Run again when it answers"
            if factory.same_place(under_test.base_url or public, public)
            else (
                "A gateway in front of Claude has to pass the Models API through; run again "
                f"when it answers, or call Claude at {factory.shown(public)}"
            )
        )
        raise typer.BadParameter(
            f"iterate reads how to call {model} from Anthropic's Models API at {where}, and "
            f"{because}. {remedy}"
        )
    rules = rules_for_run("anthropic", model, card=card)
    if (gone := claude_models.retired(model, rules)) is not None:
        raise typer.BadParameter(gone)
    if (soon := claude_models.retiring(model, rules)) is not None:
        _dim(soon)
    return card


def _refuse_waiting(saved_as: dict[str, Any], asked: str, *, library: bool) -> None:
    from iterate.llm import factory

    if waiting := [
        f"{p.name} ({why})"
        for n, p in saved_as.items()
        if (why := factory.not_ready(p, wire=factory.wire_of(n), library=library))
    ]:
        raise typer.BadParameter(
            f"these allowed prompt providers are not ready: {', '.join(waiting)}. Save them "
            f"with `iterate setup`, or pass --providers {asked} to allow only the model "
            "under test"
        )


def _saved_entries(asked: str, address: str | None) -> dict[str, Any]:
    """With no list saved, a run is allowed the one provider it calls, Ollama unless
    --target-backend names another, and reads what was saved for that one: under the
    name given, and under the company's when the address is a company's."""
    from iterate.llm import factory

    first = userconfig.load_prompt_settings([asked]).providers
    named = first.get(asked)
    company = factory.provider_name(asked, address or (named.base_url if named else None))
    if company == asked:
        return dict(first)
    return dict(userconfig.load_prompt_settings([asked, company]).providers)


def _under_test_line(settled: UnderTest) -> str:
    """One line that says where the records of a prompt run are sent from here on, and
    with what key: a run that picked its model sent its probes' to every candidate."""
    from iterate.llm import factory

    under_test = settled.provider
    line = f"model under test: {under_test.name} {settled.model}"
    if under_test.base_url:
        line += f" at {factory.shown(under_test.base_url)}"
    if under_test.api_key:
        line += f", key from {under_test.key_from}"
    elif factory.takes_a_key(under_test.name):
        line += f", no key sent (export {factory.TARGET_KEY_ENV} if the server asks for one)"
    if settled.listed is not None:
        line += f"; prompt providers allowed: {', '.join(settled.listed)}"
    return line


def _settings_line(asking: _Asking) -> str:
    """How every record is asked: the answer tool, the thinking, the cap, and where the
    rules came from, e.g. 'claude-opus-5-5: tool auto (strict), thinks first at effort
    low, up to 512 tokens; rules from the Models API'."""
    from iterate.llm import factory

    # Named on the wires that take tool_choice: Claude's and OpenAI's Responses.
    names_tool = factory.wire_of(asking.under_test.name) == "anthropic" or (
        factory.responses_wire(asking.under_test.name, asking.settings)
    )
    line = f"{asking.model}: {asking.settings.describe(names_tool=names_tool)}"
    if asking.rules.source:
        line += f"; rules from {asking.rules.source}"
    return line


def _cap_line(asking: _Asking) -> str | None:
    """What a free-text answer may take, sized from the training answers, e.g. 'free-text
    answers capped at 86 tokens, sized from the longest training answer (25 characters)';
    None for a label or a number, or a room --target-max-tokens pins."""
    from iterate.core import call_settings

    sized, room = asking.sized, asking.settings.max_tokens
    if sized is None or asking.asked.max_tokens is not None:
        return None
    longest = f"the longest training answer ({sized.longest_chars:,} characters)"
    why = (
        f"the most a free-text answer gets, for {longest}"
        if sized.at_ceiling
        else f"sized from {longest}"
    )
    part = f"{sized.tokens:,}{',' if sized.at_ceiling else ''} {why}"
    if room <= sized.tokens:
        return f"free-text answers capped at {room:,} tokens, {why}"
    if call_settings.thinks(asking.settings) or asking.settings.tool == "auto":
        return (
            f"free-text answers capped at {room:,} tokens: {part} and {room - sized.tokens:,} "
            "to think or write first"
        )
    return (
        f"free-text answers allowed {room:,} tokens: the probe needed more than the "
        f"{sized.tokens:,} sized from {longest}"
    )


def _build_prompt_target(
    dataset: Any,
    *,
    metric: str,
    average: str | None,
    task: str,
    prompt_file: Path | None,
    backend: str,
    model: str | None,
    base_url: str | None,
    api_key: str | None = None,
    cache_path: Path,
    allow_free_text: bool = False,
    run: str | None,
    settings: CallSettings | None = None,
    settings_searched: bool = False,
    name: str = "prompt",
) -> Any:
    from iterate.targets.prompt import PromptTarget

    # Again here: a metric the Researcher picked is only known now.
    _refuse_prompt_answers(dataset, metric=metric, allow_free_text=allow_free_text)
    return PromptTarget(
        dataset,
        metric=metric,
        average=average,
        task=task,
        target_backend=backend,
        target_model=model or get_settings().iterate_model,
        target_base_url=base_url,
        target_api_key=api_key,
        cache_path=cache_path,
        run=run,
        starting_prompt=_read_starting_prompt(prompt_file) if prompt_file else None,
        settings=settings,
        settings_searched=settings_searched,
        name=name,
    )


def _refuse_prompt_answers(dataset: Any, *, metric: str | None, allow_free_text: bool) -> None:
    """The answer columns and metrics a prompt run cannot honestly score, refused before
    anything runs."""
    from iterate.core.scoring import requires_proba
    from iterate.core.setup import no_probabilities
    from iterate.targets.prompt import target_kind

    if target_kind(dataset) == "free_text" and not allow_free_text:
        # Refused BEFORE the run rather than scored afterwards. Exact-string
        # matching rates three genuinely correct summaries at 0.0000, so without
        # this a summarisation dataset gets a confident, meaningless zero — worse
        # than an error, because it looks like an answer.
        answers = dataset.train_target
        raise typer.BadParameter(
            f"the answer column has {answers.nunique():,} different answers in "
            f"{len(answers):,} training rows, which reads as free text. A prompt run scores one "
            "answer against a known set or a number; iterate has no metric for free-form "
            "text yet, and exact-string matching would score correct answers as "
            "wrong. Pass --allow-free-text to score on exact matches anyway."
        )

    if metric is not None and requires_proba(metric):
        # Checked before anything runs, in the same spirit as validating a metric
        # against the target column: a text model returns a label, not a calibrated
        # probability, so this run could never score and should not start.
        raise typer.BadParameter(no_probabilities(metric))


def _home_tilde(path: Path | None) -> str:
    home = str(Path.home())
    text = str(path)
    return "~" + text[len(home) :] if text == home or text.startswith(home + os.sep) else text


def _mask(secret: str) -> str:
    if len(secret) <= 8:
        return "****"
    return f"{secret[:2]}…{secret[-2:]}"


def _stdin_owns_tty() -> bool:
    """True only when stdin is a tty AND this process owns it (foreground job).

    `isatty()` alone is not enough: a backgrounded job still has a tty stdin,
    and reading it raises SIGTTIN, which by default STOPS the entire process —
    the run would silently freeze until foregrounded."""
    try:
        return sys.stdin.isatty() and os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except (OSError, ValueError, AttributeError):
        return False


def _not_a_short_retry(record: logging.LogRecord) -> bool:
    """False for the openai library's line about a call it asks again in under five
    seconds. The line stays after a timeout and before a longer wait: it is the only sign
    on screen that the provider keeps the run waiting."""
    if not str(record.msg).startswith("Retrying request"):
        return True
    # Logged inside the library's except block, so the failed call's error is at hand. Read
    # by name: a timeout is httpx's in 2.x and httpx2's in 3.x.
    if "Timeout" in type(sys.exc_info()[1]).__name__:
        return True
    # The seconds are the one float: 2.x logs the address before them, 3.x two counts after.
    seconds = [arg for arg in record.args or () if isinstance(arg, float)]
    return not seconds or seconds[0] >= 5


def _configure_logging(handler: logging.Handler | None = None) -> None:
    """Stream orchestrator INFO logs to the console via rich, once — or into
    ``handler`` (the TUI's log pane) when one is given."""
    root = logging.getLogger()
    if handler is not None:
        root.addHandler(handler)
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
    elif root.handlers:
        return  # something already configured (likely a test)
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(console=console, show_path=False, markup=False)],
        )
    # Third-party HTTP chatter (one line per LLM call, plus e2b keepalive/execute
    # pairs around every cell) drowns the run's own progress; keep it debug-only.
    # Newer openai and anthropic libraries log under the two names that end in 2.
    for name in ("httpx", "httpcore", "httpx2", "httpcore2", "e2b"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("openai._base_client").addFilter(_not_a_short_retry)


def _read_source(path: Path) -> str:
    """Read a source document as text; for `.ipynb`, walk cells."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() != ".ipynb":
        return raw
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"could not parse {path.name} as a notebook: {exc}") from exc
    parts: list[str] = []
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        text = "".join(src) if isinstance(src, list) else str(src)
        if not text.strip():
            continue
        if cell.get("cell_type") == "code":
            parts.append(f"```python\n{text}\n```")
        else:
            parts.append(text)
    return "\n\n".join(parts)


def _parse_duration(text: str) -> float:
    """Parse '30s' / '15m' / '2h' / '1h30m' to seconds."""
    text = text.strip().lower()
    total = 0.0
    number = ""
    for ch in text:
        if ch.isdigit() or ch == ".":
            number += ch
            continue
        if not number:
            raise typer.BadParameter(f"invalid duration {text!r}")
        value = float(number)
        if ch == "h":
            total += value * 3600
        elif ch == "m":
            total += value * 60
        elif ch == "s":
            total += value
        else:
            raise typer.BadParameter(f"invalid duration unit {ch!r} in {text!r}")
        number = ""
    if number:  # trailing bare number — assume seconds
        total += float(number)
    if total <= 0:
        raise typer.BadParameter(f"duration must be > 0 ({text!r} parsed as 0)")
    return total


def _archive_memory_db(path: Path) -> Path | None:
    """Rename an existing memory db to a timestamped `.bak`. Returns the new path. A
    write a dead run left half done is undone first, so the archive holds the db as it
    was last saved."""
    if not path.exists():
        return None
    # The journal that undoes a half-done write stays behind at the old name, so sqlite
    # has to undo it before the db moves.
    with contextlib.suppress(sqlite3.Error):
        conn = sqlite3.connect(path, timeout=5.0)
        try:
            conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
        finally:
            conn.close()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    archived = path.with_name(f"{path.stem}.{stamp}.bak{path.suffix}")
    path.rename(archived)
    return archived


def _resolved_api_key_from_env(settings: object, backend: str) -> str | None:
    """The harness's key from the environment: the backend's own variable, then the
    generic `ITERATE_BACKEND_API_KEY`. The model under test never comes through here:
    `factory.prompt_provider` looks its key up, and the generic slot is not its."""
    from iterate.llm.factory import api_key_for

    return api_key_for(backend, settings)


def _build_wall(
    *,
    family: str,
    budget: float | None,
    requests_per_hour: int,
    clouds: tuple[str, ...] | None,
    region: str | None,
    n_features: int,
    provider: str,
    model: str,
    prompt_chars: int,
    api_row: Host | None = None,
    more_rows: Sequence[Host] = (),
) -> Wall:
    """The one price table this run quotes from, its machine rows read again when a
    refresh lands, with the budget on it when one was given, and the reading of a
    finished experiment that the loop and the end of the run share. A prompt run's model
    is priced only by ``api_row``, read live from its provider, and each other model the
    loop may switch to by its own row in ``more_rows``."""
    from iterate.core import prices as prices_mod
    from iterate.core import serving

    prices = serving.load_prices(clouds, region)
    rows = [api_row] if api_row is not None else list(prices.api_models)
    for row in more_rows:
        if all((row.cloud, row.name) != (kept.cloud, kept.name) for kept in rows):
            rows.append(row)
    if api_row is not None or more_rows:
        prices = prices.model_copy(update={"api_models": rows})
    return serving.Wall(
        requests_per_hour=requests_per_hour,
        prices=prices,
        budget=budget,
        facts_of=_facts_of(
            family=family,
            n_features=n_features,
            provider=provider,
            model=model,
            prompt_chars=prompt_chars,
        ),
        reread=prices_mod.reread(clouds, region),
    )


def _facts_of(
    *,
    family: str,
    n_features: int,
    provider: str,
    model: str,
    prompt_chars: int,
    probe: ProbeTokens | None = None,
) -> Callable[[Experiment], ServingFacts]:
    """How the wall reads a finished experiment, and the end of the run its winner. A
    prompt that served no measured record is sized from ``probe``: the chosen setting's
    first pass where one was asked, else the probe's call."""
    from functools import partial

    from iterate.core import serving

    return partial(
        serving.experiment_facts,
        family=family,
        n_features=n_features,
        provider=provider,
        model=model,
        prompt_chars=prompt_chars,
        probe=probe,
    )


def _probed(probe: _Probe, asking: _Asking) -> ProbeTokens | None:
    """The probe's call as the serving price reads it: its input tokens, and the typical
    answer it measured, on the starting prompt's text. None when no tokens came back."""
    from iterate.core.serving import ProbeTokens

    if probe.tokens is None:
        return None
    return ProbeTokens(
        tokens_in=float(probe.tokens[0]),
        tokens_out=probe.answer.typical,
        prompt_chars=len(asking.prompt.system) + len(asking.prompt.user_template),
    )


def _served(measured: _PassSize | None, asking: _Asking) -> ProbeTokens | None:
    """A setting's pass as the serving price reads it, the tokens it averaged a record,
    as the serving wall priced it; None with no pass measured."""
    from iterate.core.serving import ProbeTokens

    if measured is None or measured.tokens_in is None:
        return None
    return ProbeTokens(
        tokens_in=measured.tokens_in,
        tokens_out=measured.answer.typical,
        prompt_chars=len(asking.prompt.system) + len(asking.prompt.user_template),
        source=measured.answer.basis,
    )


def _prompt_chars(task: str | None, prompt_file: Path | None) -> int:
    """The size of the starting prompt, for the estimate that prices it before it runs."""
    if task is None:
        return 0
    chars = len(task)
    if prompt_file is not None:
        with contextlib.suppress(OSError):
            size = len(prompt_file.read_text(encoding="utf-8"))
            prompt = _read_starting_prompt(prompt_file, say=False)
            # An earlier run's prompts.yaml holds every version, and only its best is asked.
            chars += min(size, len(prompt.system) + len(prompt.user_template))
    return chars


def _baseline_image_size() -> int:
    from iterate.targets.dl import BASELINE_SIZE

    return int(BASELINE_SIZE)


def _refuse_over_budget(
    wall: Wall,
    *,
    family: str,
    image_size: int | None,
    task_kind: str,
    n_features: int,
    provider: str,
    model: str,
    prompt_chars: int,
    probe: ProbeTokens | None = None,
) -> None:
    """The baseline itself is priced before a folder is made: when even that costs more
    than the budget, there is no use training anything, and the run is refused like a
    wrong metric is, with the price, the budget and the cheapest machine that could hold
    it. The same facts the wall reads after every experiment, so the two agree. A
    prompt's is priced from the chosen setting's first pass, as the wall priced it, where
    the model screen or the settings search asked one, else from the probe's call."""
    from iterate.core import serving
    from iterate.schemas.serving import money

    assert wall.budget is not None
    facts = serving.baseline_facts(
        family,
        image_size=image_size,
        n_features=n_features,
        task=task_kind,
        provider=provider,
        model=model,
        prompt_chars=prompt_chars,
        probe=probe,
    )
    priced = wall.price(facts)
    if priced.usd_per_month is None:
        console.print(
            f"the serving budget cannot be checked against the baseline: {priced.unpriced_because}",
            style="dim",
            markup=False,
            highlight=False,
        )
        return
    if priced.fits:
        return
    what = {
        "vision": f"the plain CNN at {image_size} px",
        "prompt": f"the starting prompt on {model or 'the model under test'}",
        "tabular": f"the default boosting pipeline on {n_features} features",
    }[family]
    raise typer.BadParameter(
        f"the baseline alone ({what}) costs about ${priced.usd_per_month:,.2f} a month at "
        f"{wall.requests_per_hour:,} requests an hour on {priced.host}, above your "
        f"--serving-budget of {money(wall.budget)}{_over_budget_tail(wall, facts)}"
    )


def _over_budget_tail(wall: Wall, facts: ServingFacts) -> str:
    """What a refusal over the serving budget says to do: raise the budget where even the
    cheapest machine that holds a local model costs more, else raise it or ask fewer
    requests an hour."""
    assert wall.budget is not None
    cheapest = wall.cheapest_machine(facts)
    if cheapest is not None and cheapest[1] > wall.budget:
        # Under the floor, no request rate helps: one box is the least anything costs.
        return (
            f"; the cheapest machine that could hold it is {cheapest[0]} at "
            f"${cheapest[1]:,.2f} a month, so no request rate fits this budget. Raise the budget"
        )
    return ". Raise the budget, or lower --requests-per-hour"


# Training rows the estimate sizes a tuned prompt's examples from.
_ESTIMATE_TRAIN_ROWS = 200
# The stop a hard quit writes to the run's spend: set_cap lifts only a tuning-budget stop.
_STOPPED_BY_HAND = "stopped_by_user"
_STOPPED_BY_HAND_WHY = "the run was stopped by hand"


@dataclass(frozen=True)
class _TuningPlan:
    """What a prompt run settles about its spend on the model under test before it
    starts: the model, what a call costs, and the budget there is to count against."""

    provider: str
    model: str
    # None when there are no dollars to count: no --tuning-budget, or no API fees.
    budget: float | None
    # No API fees: Ollama, or a server the user runs on this machine or a private network.
    free: bool
    row: Host | None = None
    estimate: TuningEstimate | None = None
    # What its replies cost off the standard row: a Fast rate, a cache-write price.
    tiers: Tiers | None = None


@dataclass(frozen=True)
class _TuningSpend:
    """What the run spent on the model under test, for the summary and prompts.yaml."""

    plan: _TuningPlan
    totals: dict[str, Any]
    # Read after the re-score, so a provider stop it met is shown.
    stop: tuple[str, str] | None = None
    # The budget the run ended with: the one typed on the command line, or a higher one
    # typed while it ran.
    budget: float | None = None
    # The chosen model's cache scope; None for a pinned run, whose every row is its own.
    scope: str | None = None
    # The other models were screened, not only probed.
    screened: bool = False
    search: _SettingsBoard | None = None
    # The loop asked another model than the one it ended at, in a switch or before one.
    switched: bool = False

    def own(self, row: dict[str, Any]) -> bool:
        """Whether a by-model row of ``totals`` is the model under test's."""
        return row["model"] == self.plan.model and self.scope in (None, row["scope"])


def _dim(line: str) -> None:
    console.print(line, style="dim", markup=False, highlight=False)


def _in_one_piece(line: str, style: str = "dim") -> None:
    """A line that ends in what to add to a command: a break in it would come along when pasted."""
    console.print(line, style=style, markup=False, highlight=False, soft_wrap=True)


def _live_price(
    under_test: Provider | None, model: str, *, task: str | None
) -> tuple[Host | None, NoLivePrice | None]:
    """The model under test's price, read now from its provider's own page, or why it
    could not be: on a prompt run with API fees only. The pages price the provider's
    public host; a regional one bills more, so it has no live price."""
    from iterate.core import api_prices
    from iterate.core.tuning import per_million
    from iterate.llm import factory

    if task is None or under_test is None or factory.has_no_api_fees(under_test):
        return None, None
    off_the_page = api_prices.unpriced_address(under_test.name, under_test.base_url)
    if off_the_page is not None:
        return None, api_prices.NoLivePrice(off_the_page)
    try:
        row = api_prices.read(under_test.name, model)
    except api_prices.NoLivePrice as exc:
        return None, exc
    _dim(
        f"price of {model} on {under_test.name}: {per_million(row.usd_per_1m_in)} in and "
        f"{per_million(row.usd_per_1m_out)} out per million tokens, read live from {row.source}"
    )
    return row, None


def _live_tiers(under_test: Provider | None, model: str, *, priced: bool) -> Tiers | None:
    """What the model under test's replies cost off its standard row, read from the same
    price page as its price: a Fast rate and a cache-write price. None with no price."""
    from iterate.core import api_prices

    if under_test is None or not priced:
        return None
    return api_prices.read_tiers(under_test.name, [model])[model]


def _pinned_thinks(
    settled: UnderTest, *, effort: str | None, named: bool = False
) -> tuple[Thinks | None, str | None]:
    """How the one model a run pins thinks, read free from its provider's own record,
    and why that record could not be read, where it could not: OpenAI's model page,
    Groq's and Together's reasoning pages, DeepSeek's model list as the key check read
    it. Ollama's /api/show is read for a --target-effort, and for a model the target
    flags name, whose settings are searched; the Ollama default, named by no flag, asks
    what it always asked."""
    from iterate.core import api_prices
    from iterate.llm import factory

    name, model = settled.provider.name, settled.model
    if name == "openai":
        page = api_prices.read_model_pages("openai", [model])[model]
        return page.thinks(), page.unread
    if name in api_prices.REASONING_PAGES:
        return api_prices.read_thinking(name).get(model), None
    if name == "deepseek":
        return settled.thinks, None
    if name == "ollama" and (effort not in (None, "none") or (effort is None and named)):
        return factory.ollama_thinks(settled.provider.base_url or "", model), None
    return None, None


def _no_price_remedy(why: NoLivePrice | None, flag: str) -> str:
    """What to do about a missing live price: a page that did not answer fails every
    model of its provider, so only waiting or dropping the flag helps."""
    from iterate.core.api_prices import PageUnreadable

    if isinstance(why, PageUnreadable):
        return f"Run again when the page answers, or drop {flag}"
    return f"Drop {flag}, or pick a model its provider's page lists"


def _premium_caveat(provider: str, model: str) -> str | None:
    """What a reply can be billed above the list price at, which nothing before the
    first reply says."""
    from iterate.llm.claude_models import us_only_premium

    counted = "the spend counts each reply at the rate it was billed"
    if provider == "anthropic" and us_only_premium(model):
        return f"  x1.1 where the Anthropic workspace serves in the US only; {counted}"
    if provider == "openai":
        return (
            "  every call asks OpenAI for its standard tier; a reply served at another is "
            "counted at that tier's rate"
        )
    return None


@dataclass(frozen=True)
class _Asking:
    """How a prompt run asks its model under test, settled before any call: the
    starting prompt, the answer tool's labels or range, and the request's settings."""

    under_test: Provider
    backend: str
    model: str
    prompt: Prompt
    columns: list[str]
    labels: list[str] | None
    numeric: tuple[float | None, float | None] | None
    settings: CallSettings
    # The cap the labels give: what Day 7 sent, and what a cache key leaves out.
    default_cap: int
    # What the model takes, which the settings were resolved against.
    rules: ModelRules
    # What the flags asked, and the room a shape with tool_choice auto gets: what the
    # settings are resolved from again when the probe finds the forced tool refused.
    asked: AskedSettings
    think_cap: int
    # Why the model's own page, which says how it thinks, could not be read.
    unread: str | None = None
    # A free-text run's answer cap, sized from its training answers.
    sized: FreeTextCap | None = None

    @property
    def tool(self) -> ToolSpec:
        from iterate.core.prompt_runtime import _tool_for

        return _tool_for(self.labels, self.numeric, strict=self.settings.strict)

    @property
    def answer_cap(self) -> int:
        """The room a forced answer gets: the sized cap of a free-text run, else the cap
        the labels give."""
        return self.sized.tokens if self.sized is not None else self.default_cap

    @property
    def saved(self) -> int:
        """The tokens the sized cap takes off the room a record had before it was sized."""
        return self.default_cap - self.answer_cap


@dataclass(frozen=True)
class _Sample:
    """The base sample every prompt of a prompt run is ranked on, as its session draws
    it, the rows best() checks the top 2 on, and its first record as the session renders
    it."""

    size: int
    check: int
    first: dict[str, Any]


@dataclass(frozen=True)
class _Probe:
    """What the probe measured, and what it spent, said for a refusal after it.
    ``settings`` are the ones the run goes on with, where the probe changed them: a
    model that refused the forced answer tool is asked with tool_choice auto and a
    strict tool. ``tokens`` are its call's (in, out), where the reply said. ``served`` is
    what the chosen setting's first pass averaged a record, where the model screen or the
    settings search asked one: the baseline's serving check reads it, not this probe.
    ``think_cap`` is the room a shape with tool_choice auto had at the probe: a free-text
    probe asked again after its sized cap cut it goes on with the room from before."""

    answer: AnswerSize
    in_factor: float
    cost: str
    settings: CallSettings | None = None
    tokens: tuple[int, int] | None = None
    # The requests the key has left today, where its provider says (Groq), and the
    # model's calls in the run when that figure was read.
    requests_left: int | None = None
    served: ProbeTokens | None = None
    calls_at: int | None = None
    think_cap: int | None = None


def _draw_sample(dataset: Any, *, metric: str | None) -> _Sample:
    """The sample every prompt of the run is ranked on: drawn from the training rows as
    the session reads them, in the session's seeded order, and checked against them.
    Free, no model call."""
    from iterate.core import codegen, slices
    from iterate.core.scoring import task_for_metric
    from iterate.targets.prompt import target_kind

    frame = codegen.kernel_train_frame(dataset)
    truth = frame[dataset.target].tolist()
    task = task_for_metric(metric) if metric is not None else dataset.task
    # As targets.prompt.sample_kind decides it for the session.
    free_text = task == "classification" and target_kind(dataset) == "free_text"
    kind = "free_text" if free_text else task
    order = slices.slice_order(truth, kind=kind)
    size = slices.base_size(order, truth, kind=kind)
    check = slices.check_sample(frame.iloc[order[:size]], frame, target=dataset.target, kind=kind)
    _dim(check.line)
    for warning in check.warnings:
        _dim(f"sample check warning: {warning}")
    if short := slices.short_labels(order, truth, size, kind=kind):
        named = ", ".join(short[:10]) + (" ..." if len(short) > 10 else "")
        _dim(
            f"sample check: {len(short)} labels have fewer than {slices.MIN_PER_LABEL} "
            f"records in the sample: {named}"
        )
    first = frame.drop(columns=[dataset.target]).iloc[order[:1]].to_dict(orient="records")
    if not first:
        raise typer.BadParameter("the training rows are empty, so no prompt can be ranked")
    return _Sample(size=size, check=slices.check_size(size, len(frame)), first=first[0])


def _settle_asking(
    dataset: Any,
    *,
    under_test: Provider,
    backend: str,
    model: str,
    task: str,
    prompt_file: Path | None,
    metric: str | None,
    max_tokens: int | None,
    effort: str | None,
    card: Mapping[str, Any] | None = None,
    thinks: Thinks | None = None,
) -> _Asking:
    """How the run asks its model under test: the starting prompt, the answer tool, and
    the settings the flags and the model's rules resolve to, a Claude model's read from
    its Models API ``card``, any other's from ``thinks``, what its provider's own record
    says of how it thinks. Free: a request the model cannot take is refused here."""
    from iterate.core import call_settings

    try:
        return _asking_for(
            dataset,
            under_test=under_test,
            backend=backend,
            model=model,
            task=task,
            prompt_file=prompt_file,
            metric=metric,
            max_tokens=max_tokens,
            effort=effort,
            card=card,
            thinks=thinks,
        )
    except call_settings.SettingsRefused as exc:
        raise typer.BadParameter(str(exc)) from exc


def _asking_for(
    dataset: Any,
    *,
    under_test: Provider,
    backend: str,
    model: str,
    task: str,
    prompt_file: Path | None,
    metric: str | None,
    max_tokens: int | None,
    effort: str | None,
    card: Mapping[str, Any] | None = None,
    thinks: Thinks | None = None,
    rules: ModelRules | None = None,
) -> _Asking:
    """`_settle_asking`'s, raising SettingsRefused for a request the model cannot take.
    ``rules`` already read, as a screen's candidates have them, are used as they are."""
    from iterate.core import call_settings
    from iterate.core.prompt_runtime import _answer_cap
    from iterate.core.prompting import baseline_prompt
    from iterate.core.scoring import task_for_metric
    from iterate.llm import factory
    from iterate.llm.openai_responses import MIN_OUTPUT_TOKENS
    from iterate.targets.prompt import free_text_cap, label_set, numeric_range

    kind = task_for_metric(metric) if metric is not None else dataset.task
    # The target that is built below says so when a label set is too large to send.
    labels = label_set(dataset, warn=False) if kind == "classification" else None
    numeric = numeric_range(dataset) if kind == "regression" else None
    default_cap = _answer_cap(labels, numeric)
    sized = None if labels or numeric else free_text_cap(dataset)
    answer_cap = sized.tokens if sized is not None else default_cap
    think_cap = (
        call_settings.THINK_CAP_FREE_TEXT - (default_cap - answer_cap)
        if sized is not None
        else call_settings.THINK_CAP
    )
    asked = call_settings.AskedSettings(max_tokens=max_tokens, effort=effort)
    provider = factory.provider_name(backend, under_test.base_url)
    if rules is None:
        rules = call_settings.rules_for_run(provider, model, card=card, thinks=thinks)
    settings = call_settings.resolve(asked, rules, default_cap=answer_cap, think_cap=think_cap)
    if factory.responses_wire(provider, settings) and settings.max_tokens < MIN_OUTPUT_TOKENS:
        raise call_settings.SettingsRefused(
            f"--target-max-tokens {settings.max_tokens}: OpenAI's Responses API takes "
            f"{MIN_OUTPUT_TOKENS} tokens or more"
        )
    prompt = (
        _read_starting_prompt(prompt_file, say=False)
        if prompt_file is not None
        else baseline_prompt(task, labels)
    )
    return _Asking(
        under_test=under_test,
        backend=backend,
        model=model,
        prompt=prompt,
        columns=list(dataset.features),
        labels=labels,
        numeric=numeric,
        settings=settings,
        default_cap=default_cap,
        rules=rules,
        asked=asked,
        think_cap=think_cap,
        sized=sized,
    )


def _tuning_price(
    under_test: Provider,
    *,
    model: str,
    prices: Prices,
    budget: float | None,
    no_live_price: NoLivePrice | None = None,
    tiers: Tiers | None = None,
) -> _TuningPlan:
    """The model under test's price for the tuning spend, and every refusal
    --tuning-budget can earn before a call is made. The price is the one read live from
    the provider's page; ``no_live_price`` says why there is none."""
    from iterate.llm import factory

    provider = under_test.name
    if factory.has_no_api_fees(under_test):
        if budget is not None:
            _dim(
                f"--tuning-budget: {model} on {provider} has no API fees here, so there is "
                "nothing to count"
            )
        return _TuningPlan(provider, model, budget=None, free=True)
    row = prices.api(provider, model)
    if row is None:
        # A server you run off this machine and its network may be a gateway that bills.
        own = factory.is_self_hosted(provider)
        where = f"{model} on {provider}"
        if own:
            where += f" at {factory.shown(under_test.base_url)}"
        why = str(no_live_price) if no_live_price else f"{provider} has no price page iterate reads"
        if budget is not None:
            raise typer.BadParameter(
                f"no live price for {where}: {why}. --tuning-budget cannot count dollars "
                "without one. "
                + (
                    "A server you run has no API fees only on this machine or a private network. "
                    if own
                    else ""
                )
                + _no_price_remedy(no_live_price, "--tuning-budget")
            )
        _dim(f"no live price for {where} ({why}): the tuning spend cannot be estimated")
        return _TuningPlan(provider, model, budget=None, free=False)
    return _TuningPlan(provider, model, budget=budget, free=False, row=row, tiers=tiers)


def _open_tuning_ledger(
    cache_path: Path, run: str, plan: _TuningPlan, *, max_tokens: int
) -> SpendLedger:
    """The run's spend ledger, in the answer cache where its kernel finds it, opened
    before the probe so the probe is counted. Until `_plan_tuning_ledger` its cap is the
    whole budget as typed."""
    from iterate.core.prompt_runtime import AnswerCache, TuningBudgetSpent
    from iterate.core.spend import SpendLedger

    row = plan.row
    try:
        return SpendLedger.open(
            AnswerCache(cache_path),
            run,
            provider=plan.provider,
            model=plan.model,
            usd_per_1m_in=row.usd_per_1m_in if row is not None else None,
            usd_per_1m_out=row.usd_per_1m_out if row is not None else None,
            prices_read_on=row.read_on if row is not None else None,
            budget_usd=plan.budget,
            cap_usd=plan.budget,
            reserve_usd=0.0,
            call_usd=None,
            max_tokens=max_tokens,
            fast_rate=plan.tiers.fast_rate if plan.tiers is not None else None,
            usd_per_1m_cache_write=(
                plan.tiers.usd_per_1m_cache_write if plan.tiers is not None else None
            ),
        )
    except TuningBudgetSpent as exc:
        console.print(str(exc), markup=False, highlight=False)
        raise typer.Exit(1) from exc


def _plan_tuning_ledger(
    ledger: SpendLedger,
    plan: _TuningPlan,
    *,
    loop_calls: int,
    in_factor: float,
    probe_cost: str,
) -> None:
    """The estimate's numbers into the run's ledger. The loop's cap is the budget less
    the re-score's share (none at the default whole holdout), held for the winner from
    the start, and the room for the calls in flight is the estimate's. The run started on
    what the probe spent and its measured call, which admission weighs the baseline pass
    with, so the pass is admitted by the test that let the run start. A refusal here says
    what the probe cost."""
    from iterate.core.prompt_runtime import TuningBudgetSpent

    est = plan.estimate
    try:
        ledger.plan(
            cap=est.loop_cap(plan.budget) if plan.budget is not None and est is not None else None,
            reserve=est.in_flight if est is not None else 0.0,
            call_usd=est.call_typ if est is not None else None,
            # Another experiment starts only when what is left pays for a whole one,
            # ranks, check and submit together, so pass admission rarely cuts a session:
            # the first at its own size, both of its top 2 checked fresh, and after it the
            # run's own average or its last, never under a typical one (`_experiment_stop`).
            # With no estimate, a pass over the slice.
            pass_calls=est.first_experiment_calls if est is not None else loop_calls,
            in_factor=in_factor,
        )
    except TuningBudgetSpent as exc:
        ledger.close()
        console.print(f"{exc}. {probe_cost}", markup=False, highlight=False)
        raise typer.Exit(1) from exc


class _ExperimentStop:
    """The loop's money check. `start`, once the baseline has scored, weighs the first
    experiment at the size the plan set. Called after each experiment, it weighs the next
    at the largest of a typical one's calls, what this run's experiments averaged (the
    ledger's requests since `start` over the experiments that made a call) and what the
    last of them made, so experiments that grow are not weighed behind."""

    def __init__(self, ledger: SpendLedger, typical: int | None) -> None:
        self.ledger = ledger
        self.typical = typical
        self._began: int | None = None
        self._seen = 0
        self._experiments = 0
        self._last = 0

    def _requests(self) -> int:
        return int(self.ledger.totals()["requests"])

    def start(self) -> str | None:
        self._began = self._seen = self._requests()
        return self.ledger.stop_reason()

    def leave_out(self) -> None:
        """The calls made since `start` are no experiment's."""
        self._began = self._seen = self._requests()

    def measured(self) -> int | None:
        """The calls this run's experiments averaged so far, or None before one made a
        call."""
        if self._began is None or not self._experiments:
            return None
        return round((self._seen - self._began) / self._experiments)

    def __call__(self) -> str | None:
        if self._began is not None and (now := self._requests()) > self._seen:
            self._last = now - self._seen
            self._seen = now
            self._experiments += 1
        if self.typical is not None:
            self.ledger.set_pass_size(max(self.typical, self.measured() or 0, self._last))
        return self.ledger.stop_reason()


def _experiment_stop(ledger: SpendLedger, plan: _TuningPlan | None) -> _ExperimentStop:
    est = plan.estimate if plan is not None else None
    return _ExperimentStop(ledger, est.experiment_calls[1] if est is not None else None)


def _refuse_after_probe(ledger: SpendLedger, message: str) -> NoReturn:
    """A refusal once the probe has run: the run's spend is closed first, holding what
    the probe cost."""
    ledger.close()
    raise typer.BadParameter(message)


# A 400 naming a request field the model does not take: OpenAI's reasoning models refuse
# max_tokens and a temperature of 0 this way.
_REFUSED_FIELD = re.compile(
    r"(?:Unsupported parameter|Unsupported value|Unrecognized request argument supplied):? "
    r"'?(max_tokens|temperature)\b"
)


def _not_called_yet(provider: str, why: str, unread: str | None = None) -> str:
    """A sentence for a probe the provider refused for a setting iterate sends, or "".
    ``unread`` is why the model's own page could not be read, which would have said how
    to call it."""
    found = _REFUSED_FIELD.search(why) if "Error code: 400 " in why else None
    if found is None:
        return ""
    said = (
        f" iterate does not call this model yet: it refuses the {found.group(1)} setting "
        "iterate sends."
    )
    if unread is not None:
        said += (
            f" Its page could not be read ({unread}), so iterate called it as a model that "
            "does not think; run again when the page answers."
        )
    return said


def _settled_refusal(asking: _Asking, setting: str) -> tuple[CallSettings, str]:
    """The settings one more probe call is sent with, for a model that refused one field
    of the first with a free 400, and the line that says so; SettingsRefused where no
    other value of the field is left to try."""
    from iterate.core.call_settings import SettingsRefused, resolve, tool_left_to_model

    settings, rules, model = asking.settings, asking.rules, asking.model
    level = "none" if settings.thinking == "disabled" else settings.effort or ""
    at = f" at effort {level}" if level else ""
    if setting == "tool" and settings.tool == "forced":
        auto = tool_left_to_model(settings, asking.asked, rules, think_cap=asking.think_cap)
        return auto, (
            f"probe: {model} does not take a forced answer tool (a 400, not billed), so the "
            "run asks it with tool_choice auto and a strict answer tool, up to "
            f"{auto.max_tokens:,} tokens"
        )
    if setting == "temperature" and settings.temperature is not None:
        return dataclasses.replace(settings, temperature=None), (
            f"probe: {model} does not take a temperature{at} (a 400, not billed); asked at its own"
        )
    if setting == "effort" and asking.asked.effort is None and level:
        taken = [
            e
            for e in rules.efforts
            if level == "none"
            or (level in rules.efforts and rules.efforts.index(e) > rules.efforts.index(level))
        ]
        if not taken:
            raise SettingsRefused(f"it takes no effort above {level}")
        higher = resolve(
            dataclasses.replace(asking.asked, effort=taken[0]),
            rules,
            default_cap=asking.answer_cap,
            think_cap=asking.think_cap,
        )
        if settings.temperature is None:
            # A temperature an earlier 400 left to the model stays left to it.
            higher = dataclasses.replace(higher, temperature=None)
        return higher, (
            f"probe: {model} does not take effort {level} (a 400, not billed); asked at "
            f"effort {taken[0]}, up to {higher.max_tokens:,} tokens"
        )
    if setting == "effort" and asking.asked.effort is not None:
        raise SettingsRefused(f"--target-effort {asking.asked.effort}: the model refuses it")
    raise SettingsRefused(f"it refuses the {setting} iterate sends")


def _probe_target(
    asking: _Asking,
    sample: _Sample,
    *,
    cache_path: Path,
    run: str,
    plan: _TuningPlan,
    ledger: SpendLedger,
) -> _Probe:
    """One call on the base sample's first record at the run's settings, filed where the
    session's first rank finds it and counted in the run's spend, on every provider. It
    shows the model can answer inside the cap, and measures the call the estimate is
    sized from. Refused, saying what it cost, when it got no usable answer or the
    answer took the whole cap, except that a free-text answer cut at the cap sized from
    the training answers is asked once more with the room it had before, and the run
    goes on with that room.

    A Claude model that answers a forced answer tool with Anthropic's free 400 is asked
    once more with tool_choice auto and a strict tool, and the run goes on with those
    settings, so no session sends the forced shape again. A refusal is reported and the
    run goes on, unless it is a reasoning_extraction refusal of the starting prompt."""
    verdict = probe_candidate(
        asking,
        sample,
        cache_path=cache_path,
        run=run,
        ledger=ledger,
        who=f"{plan.provider} {plan.model}",
        free=plan.free,
        pinned=True,
    )
    cut_at = _probed_at(asking, verdict)
    if (
        verdict.cut
        and asking.saved
        and asking.asked.max_tokens is None
        and (room := _room_after_cut(cut_at)) is not None
    ):
        _dim(
            f"probe: it wrote all {cut_at.settings.max_tokens:,} tokens a free-text answer is "
            f"allowed, so it is asked again with room for {room:,}"
        )
        verdict = probe_candidate(
            _widened(cut_at, room),
            sample,
            cache_path=cache_path,
            run=run,
            ledger=ledger,
            who=f"{plan.provider} {plan.model}",
            free=plan.free,
            pinned=True,
        )
    if verdict.probe is None:
        _refuse_after_probe(ledger, f"{verdict.why} {verdict.cost}")
    return verdict.probe


def _probed_at(asking: _Asking, verdict: _Verdict) -> _Asking:
    """``asking`` at the settings its probe was last asked at, which a free 400 the probe
    settled moves off the ones it started at."""
    if verdict.settings is None:
        return asking
    return dataclasses.replace(asking, settings=verdict.settings)


def _room_after_cut(asking: _Asking) -> int | None:
    """The room a probe its cap cut is asked again with: 512 for a cap under it, else
    the room a free-text record had before its answer cap was sized from the training
    answers. Either is never past what the model writes, and None where that is no more
    room."""
    from iterate.core import call_settings

    cap = asking.settings.max_tokens
    room = call_settings.THINK_CAP if cap < call_settings.THINK_CAP else cap + asking.saved
    if asking.rules.max_output is not None:
        room = min(room, asking.rules.max_output)
    return room if room > cap else None


def _widened(asking: _Asking, room: int) -> _Asking:
    """``asking`` sent with ``room``, and with the room a shape with tool_choice auto had
    before a free-text answer cap was sized, so a forced tool the model refuses moves to
    tool auto with that room too."""
    return dataclasses.replace(
        asking,
        settings=dataclasses.replace(asking.settings, max_tokens=room),
        think_cap=asking.think_cap + asking.saved,
    )


@dataclass(frozen=True)
class _Verdict:
    """What one model's probe found: the probe where it answered, else why it cannot be
    asked, without what it cost; ``cost`` is that, as a sentence. ``cut`` when the answer
    took the whole cap; ``refused`` the field a 400 named that was not settled.
    ``settings`` are the ones it was last asked at: a forced tool, a temperature or an
    effort refused with a free 400 moves them off the ones it started at."""

    probe: _Probe | None
    why: str | None
    cost: str
    word: str
    calls: int
    usd: float | None
    cut: bool = False
    refused: str | None = None
    settings: CallSettings | None = None


def _spend_of(ledger: SpendLedger, scope: str, model: str) -> tuple[int, float | None, bool]:
    """One model's calls and priced dollars so far, and whether its dollars are counted."""
    row = next(
        (r for r in ledger.totals()["by_model"] if r["scope"] == scope and r["model"] == model),
        None,
    )
    if row is None:
        priced = ledger._is_priced(scope, model)
        return 0, (0.0 if priced else None), priced
    return int(row["requests"]), row["usd"], row["usd"] is not None


def _probe_words(calls: int, usd: float | None, *, free: bool) -> tuple[str, str]:
    """What a probe spent: a word for its line, and a sentence for a refusal after it."""
    from iterate.core.tuning import small_money

    if not calls:
        return "nothing spent", "The probe spent nothing."
    made = f"The probe made {calls} call{'' if calls == 1 else 's'}"
    if free:
        return "free", f"{made}, with no API fees."
    if usd is None:
        return "no live price", f"{made}, with no live price to count it."
    money = small_money(float(usd))
    return money, f"{made}, {money} counted in this run's tuning spend."


def probe_candidate(
    asking: _Asking,
    sample: _Sample,
    *,
    cache_path: Path,
    run: str,
    ledger: SpendLedger,
    who: str,
    free: bool,
    named: bool = False,
    settled: frozenset[str] = frozenset(),
    before: tuple[int, float | None] = (0, None),
    pinned: bool = False,
) -> _Verdict:
    """The probe of one model, as `_probe_target` makes it, with its verdict and its own
    cost: a model it rules out is left out by the caller, the run's other models asked
    as before. ``named`` names the model on its line. ``before`` is what the model's
    calls and dollars stood at before the probe, for one probed after others at another
    setting. ``pinned`` on the pinned path, where a run that pins its effort sizes an
    answer as it did before the settings search.

    A free 400 that names a field iterate sent (a forced answer tool, a temperature, an
    effort iterate chose) is settled in one more call, with the field changed, and the
    run goes on with what it learned; ``settled`` are the fields already changed, so a
    second 400 for one is reported with the provider's own words. An effort moves one
    level up each time."""
    from iterate.core import call_settings, tuning
    from iterate.core.call_settings import SettingsRefused, lower_effort_taken
    from iterate.core.prompt_runtime import (
        NO_REPLY,
        UNPARSEABLE,
        AskStats,
        TuningBudgetSpent,
        make_ask,
    )
    from iterate.llm import claude_models, factory
    from iterate.llm.factory import NO_KEY

    settings = asking.settings
    cap = settings.max_tokens
    scope = factory.cache_scope(asking.backend, asking.under_test.base_url)
    provider = asking.under_test.name

    def verdict(
        why: str | None,
        probe: _Probe | None = None,
        *,
        cut: bool = False,
        refused: str | None = None,
    ) -> _Verdict:
        calls, usd, _ = _spend_of(ledger, scope, asking.model)
        calls -= before[0]
        if usd is not None:
            usd -= before[1] or 0.0
        word, cost = _probe_words(calls, usd, free=free)
        return _Verdict(probe, why, cost, word, calls, usd, cut, refused, settings)

    ask = make_ask(
        columns=asking.columns,
        labels=asking.labels,
        numeric_range=asking.numeric,
        backend=asking.backend,
        model=asking.model,
        base_url=asking.under_test.base_url,
        api_key=asking.under_test.api_key or NO_KEY,
        cache_path=cache_path,
        max_workers=1,
        scoped=True,
        run=run,
        settings=settings.as_dict(),
    )
    stats = AskStats()
    try:
        answer = ask(asking.prompt, [sample.first], stats=stats, strict=False)[0]
    except TuningBudgetSpent as exc:
        return verdict(f"the probe, one call to {who} on a training record, was not sent: {exc}.")
    except Exception as exc:
        why = f"{type(exc).__name__}: {exc}"
        return verdict(
            f"the probe could not ask {who}: {why}.{_not_called_yet(provider, why, asking.unread)}"
        )
    refused_setting = stats.refused_field
    # Claude is sent no temperature, and its levels come from its own card: only its
    # forced tool is settled, as since Day 8b.
    claude = factory.wire_of(provider) == "anthropic"
    settles = ("tool",) if claude else ("tool", "temperature", "effort")
    if (
        answer == UNPARSEABLE
        and refused_setting is not None
        and refused_setting in settles
        and refused_setting not in settled
    ):
        try:
            again, line = _settled_refusal(asking, refused_setting)
        except SettingsRefused as exc:
            what = {"tool": "a forced answer tool", "temperature": "the temperature"}.get(
                refused_setting, "the effort"
            )
            return verdict(f"probe: {asking.model} does not take {what}, and {exc}.")
        _dim(line)
        return probe_candidate(
            dataclasses.replace(asking, settings=again),
            sample,
            cache_path=cache_path,
            run=run,
            ledger=ledger,
            who=who,
            free=free,
            named=named,
            settled=settled | ({refused_setting} - {"effort"}),
            before=before,
            pinned=pinned,
        )
    if answer == NO_REPLY:
        why = stats.errors[0] if stats.errors else "no reply"
        return verdict(
            f"probe: {who} did not answer one training record, asked twice ({why})."
            f"{_not_called_yet(provider, why, asking.unread)}"
        )
    measured = stats.served_records > 0
    tokens_in, tokens_out = stats.served_prompt_tokens, stats.served_completion_tokens
    if (measured and tokens_out >= cap) or stats.cut:
        effort = (
            ", or a lower --target-effort" if lower_effort_taken(settings, asking.rules) else ""
        )
        return verdict(
            f"probe: {who} wrote all {cap} tokens an answer is allowed on one training "
            "record, so its answers would be cut. Pass a larger --target-max-tokens, such as "
            f"{cap * 8}{effort}.",
            cut=True,
        )
    refused = next(iter(stats.refusals), None)
    if refused == claude_models.REASONING_EXTRACTION:
        return verdict(
            f"probe: Claude refused the starting prompt on one training record "
            f"({refused}): the prompt reads as asking the model to write out its reasoning. "
            "Reword --task or the prompt file to ask for the answer alone."
        )
    if refused is not None:
        refuser = "Claude" if factory.wire_of(provider) == "anthropic" else asking.model
        _dim(
            f"probe: {refuser} refused one training record ({refused}); the run goes on, and a "
            "refused record is scored as a wrong answer and named in each pass's line"
        )
    elif answer == UNPARSEABLE:
        why = stats.errors[-1] if stats.errors else "its answer cached at these settings"
        within = (
            f", in {tokens_out} of the {cap} tokens --target-max-tokens allows, so no cap cut it"
            if measured
            else ""
        )
        return verdict(
            f"probe: {who} gave no usable answer on one training record ({why}){within}."
            f"{_not_called_yet(provider, why, asking.unread)}",
            refused=refused_setting,
        )
    text = len(asking.prompt.system) + len(asking.prompt.rendered_for(sample.first, asking.columns))
    # A run that pins its model and its effort sizes as it did before the search; every
    # other thinking setting is reckoned by its level.
    as_before = pinned and asking.asked.effort is not None
    level = None if as_before else call_settings.level_answer(settings, asking.rules)
    assumed = (
        tuning.AnswerSize(level, "reckoned by its level")
        if level is not None
        else tuning.ASSUMED_ANSWER_AUTO
        if settings.thinking == "adaptive" or settings.tool == "auto"
        else tuning.ASSUMED_ANSWER
    )
    if measured:
        # A refusal is short, and says nothing of how long an answer runs.
        size = (
            (tuning.ASSUMED_ANSWER if claude and as_before else assumed)
            if refused is not None
            else tuning.AnswerSize(float(tokens_out), "the probe's reply")
        )
        in_factor = tuning.in_factor_of(tokens_in, text, asking.tool)
        said = f"{tokens_out:,} tokens out of {cap:,}"
    else:
        size = assumed
        in_factor = 1.0
        said = (
            f"no token counts with it, so an answer is taken as {size.typical:.0f} tokens "
            f"out of {cap:,}"
        )
    found = verdict(None)
    calls = found.calls
    head = (
        "probe: answered from the cache at these settings"
        if not stats.calls
        else f"probe: {calls} call{'' if calls == 1 else 's'} on a training record"
    )
    if named:
        head = head.replace("probe: ", f"probe of {who}: ", 1)
    _dim(f"{head}, {said}, {found.word}")
    return dataclasses.replace(
        found,
        probe=_Probe(
            answer=size,
            in_factor=in_factor,
            cost=found.cost,
            settings=settings,
            tokens=(tokens_in, tokens_out) if measured else None,
            requests_left=stats.requests_left,
            calls_at=_spend_of(ledger, scope, asking.model)[0],
            think_cap=asking.think_cap,
        ),
    )


@dataclass(frozen=True)
class _Records:
    """The rendered records an estimate is sized from: the holdout the loop judges on,
    the rest of the holdout, and training rows a tuned prompt's examples come from."""

    loop: list[str]
    rest: list[str]
    train: list[str]

    @classmethod
    def of(cls, dataset: Any, asking: _Asking, in_loop: int) -> _Records:
        prompt, columns = asking.prompt, asking.columns
        holdout = dataset.test_features

        def rendered(frame: Any) -> list[str]:
            return [prompt.rendered_for(r, columns) for r in frame.to_dict(orient="records")]

        return cls(
            loop=rendered(holdout.head(in_loop)),
            rest=rendered(holdout.iloc[in_loop:]),
            train=rendered(dataset.train_features.head(_ESTIMATE_TRAIN_ROWS)),
        )


def _sized(
    records: _Records,
    *,
    asking: _Asking,
    plan: _TuningPlan,
    sample: _Sample,
    loop: list[str],
    rest: list[str],
    answer: AnswerSize,
    in_factor: float,
    cache_path: Path,
    max_iterations: int,
    patience: int,
    spent: float = 0.0,
    measured: float | None = None,
    dearest: float = 0.0,
    cached_first: int = 0,
) -> TuningEstimate:
    """One model's estimate, at its own price, settings and measured call.
    ``cached_first`` is how many of the first experiment's calls the screen cached."""
    from iterate.core import tuning
    from iterate.core.prompt_runtime import _DEFAULT_WORKERS
    from iterate.llm import factory
    from iterate.targets.prompt import answer_keys

    keys = answer_keys(
        asking.prompt,
        loop,
        backend=asking.backend,
        model=asking.model,
        base_url=asking.under_test.base_url,
        settings=asking.settings,
        default_cap=asking.default_cap,
    )
    return tuning.estimate(
        provider=plan.provider,
        model=plan.model,
        row=plan.row,
        unpriced_because=None,
        system=asking.prompt.system,
        loop_records=loop,
        rest_records=rest,
        train_records=records.train,
        tool=asking.tool,
        answer_cap=asking.settings.max_tokens,
        cached_loop=tuning.cached_count(cache_path, keys),
        max_iterations=max_iterations,
        patience=patience,
        workers=_DEFAULT_WORKERS,
        sample_records=sample.size,
        check_records=sample.check,
        answer=answer,
        in_factor=in_factor,
        spent=spent,
        measured_call=measured,
        dearest_reply=dearest,
        api_fees=not plan.free and not factory.is_self_hosted(plan.provider),
        cached_first=cached_first,
    )


def _tuning_estimate(
    dataset: Any,
    *,
    plan: _TuningPlan,
    asking: _Asking,
    sample: _Sample,
    probe: _Probe,
    in_loop: int,
    cache_path: Path,
    max_iterations: int,
    patience: int,
    ledger: SpendLedger,
    cached_first: int = 0,
    measured: _PassSize | None = None,
    switches: tuple[int, int] | None = None,
    paid_pool: bool = False,
) -> _TuningPlan:
    """What a priced prompt run is likely to spend on the model under test, sized from
    the probe's call and printed, and the refusal of a --tuning-budget that cannot pay
    for the baseline and the first experiment after it, which says what the probe
    cost. A run with no price has no estimate. ``cached_first`` is how many of the first
    experiment's calls the screen of a run that picked its model cached. ``measured`` is
    the chosen setting's pass once a settings search ran: the estimate is sized from it,
    not from the probe's one record. ``switches`` is the pairs the loop may switch
    between and the most calls one switch makes, for a run with more than one;
    ``paid_pool`` when one of them has API fees, which a run with no price of its own
    still says."""
    from iterate.core import tuning

    row, budget = plan.row, plan.budget
    if row is None:
        if switches is not None and paid_pool:
            _dim(_switch_clause(*switches))
        return plan
    records = _Records.of(dataset, asking, in_loop)
    loop_records, rest_records = records.loop, records.rest
    spent, average, dearest = (
        ledger.spent(),
        ledger.average_call_usd(),
        ledger.dearest_reply_usd(),
    )
    sized_by: _Probe | _PassSize = measured if measured is not None else probe

    def sized(loop: list[str], rest: list[str]) -> TuningEstimate:
        return _sized(
            records,
            asking=asking,
            plan=plan,
            sample=sample,
            loop=loop,
            rest=rest,
            answer=sized_by.answer,
            in_factor=sized_by.in_factor,
            cache_path=cache_path,
            max_iterations=max_iterations,
            patience=patience,
            spent=spent,
            measured=average,
            dearest=dearest,
            cached_first=cached_first,
        )

    est = sized(loop_records, rest_records)
    for line in tuning.render(est, budget):
        _dim(line)
    if switches is not None:
        _dim(_switch_clause(*switches))
    if (caveat := _premium_caveat(plan.provider, plan.model)) is not None:
        _dim(caveat)
    if (left := _requests_left_line(plan, est, probe)) is not None:
        _dim(left)
    if budget is not None and not est.run_fits(budget):
        # A budget that pays for the baseline and not one experiment after it would buy a
        # score and stop before anything could beat it.
        fixed = (
            "the baseline pass, the first experiment, room for the calls in flight and the "
            "winner's re-score come"
            if rest_records
            else "the baseline pass, the first experiment and room for the calls in flight come"
        )
        advice = "Raise it"
        if rest_records:
            # Of every --loop-holdout, only the whole holdout drops the re-score's share,
            # though its experiments submit over more records.
            whole = sized(loop_records + rest_records, [])
            if whole.run_fits(budget):
                advice += (
                    ", or leave out --loop-holdout: every candidate is then judged on all "
                    f"{whole.baseline_calls:,} holdout records, about "
                    f"{tuning.small_money(whole.needed)} for the baseline, the first "
                    "experiment and room for the calls in flight, and there is no re-score "
                    "to hold"
                )
        _refuse_after_probe(
            ledger,
            f"{fixed} to about {tuning.small_money(est.needed)}, above your --tuning-budget of "
            f"{tuning.budget_text(budget)}. {advice}. {probe.cost}",
        )
    return dataclasses.replace(plan, estimate=est)


def _switch_clause(pairs: int, calls: int) -> str:
    """The estimate's line for a run with a pool: what one switch may spend."""
    return (
        f"a switch, in place of an experiment: the best prompt asked at another of the "
        f"{pairs} (model, setting) pairs the run may go on at, up to {calls:,} calls: the "
        "holdout and a training chunk at that pair's own price, and the chunk again at the "
        "pair the run is at, under the same --tuning-budget"
    )


def _target_at(model_target: Any, switcher: Switcher | None, hooks: _SwitchHooks | None) -> Any:
    """The loop's target at the pair the run ended at, the winner's: the chosen one's own
    target until a switch moved the run."""
    if switcher is None or hooks is None or switcher.opening() is None:
        return model_target
    return hooks.target(switcher.at)


def _plan_at(
    plan: _TuningPlan, switcher: Switcher | None, hooks: _SwitchHooks | None
) -> _TuningPlan:
    """The run's spend plan, its model and price row those of the pair the run ended at."""
    if switcher is None or hooks is None:
        return plan
    there = hooks.of(switcher.at).model.plan
    if (there.provider, there.model) == (plan.provider, plan.model):
        return plan
    return dataclasses.replace(
        plan,
        provider=there.provider,
        model=there.model,
        free=there.free,
        row=there.row,
        tiers=there.tiers,
    )


def _switched_away(switcher: Switcher | None) -> bool:
    """Whether the loop asked a model other than the one the run ended at."""
    if switcher is None:
        return False
    model = (switcher.at.provider, switcher.at.model)
    return any(
        (pair.provider, pair.model) != model
        for row in switcher.rows
        for pair in (row.came_from, row.to)
    )


def _inputs_at(
    inputs: dict[str, bytes] | None, experiment: Experiment, hooks: _SwitchHooks | None
) -> dict[str, bytes] | None:
    """The files a delivered notebook re-reads, its meta.json the one of the pair the
    experiment ran at."""
    from iterate.core import codegen

    pair = experiment.candidate.changes.get("pair")
    if inputs is None or hooks is None or not isinstance(pair, dict):
        return inputs
    found = next((p for p in hooks.pairs if p.name == pair.get("name")), None)
    if found is None:
        return inputs
    return {**inputs, codegen.META_JSON: hooks.target(found).meta_json()}


def _switch_rule(switcher: Switcher) -> str:
    after = switcher.after_no_gain
    no_gain = (
        f", and after {after} experiment{'' if after == 1 else 's'} in a row with no gain at the "
        "next pair down not yet asked with the best prompt"
        if after > 0
        else ""
    )
    return (
        "A switch asks the best prompt so far, unchanged, at another (model, setting) the run "
        "may go on at, in place of an experiment: after a new best prompt at the first pair "
        f"not yet asked with it{no_gain}. It wins only when it scores higher on the holdout, on "
        "the records both pairs answered, then higher alone on a fresh chunk of training rows "
        "neither pair was picked on (or, with none left, the rows the session ranked and "
        "checked), and serves under --serving-budget. An equal score goes to the cheaper to "
        "serve, and at an equal price the run stays. Once, a tuned prompt the wall stamped over "
        "--serving-budget that out-scored the best is asked in place of the best prompt, at "
        "the first pair estimated to serve it under the budget, under the same bar. A switch "
        "counts as an experiment."
    )


def _switches_block(switcher: Switcher) -> dict[str, Any]:
    """Every switch the loop tried and every pair it passed over before a call, as
    prompts.yaml keeps them; the rows add up to what the switches spent."""
    from iterate.core import switch

    tried = []
    for row in switcher.rows:
        kept = row.as_dict()
        kept["usd"] = round(row.usd, 6)
        if row.serving_usd is not None:
            kept["serving_usd"] = round(row.serving_usd, 2)
        tried.append(kept)
    return {
        "rule": _switch_rule(switcher),
        "same_pair_rate": switch.same_pair_rate(),
        "same_pair_basis": switch.SAME_PAIR_SOURCE,
        "pool": [pair.name for pair in switcher.pool],
        "ended_at": switcher.at.name,
        "tried": tried,
        "not_asked": [
            {"iteration": s.iteration, "pair": s.pair, "why": s.why} for s in switcher.skipped
        ],
        "spent": {
            "calls": sum(row.calls for row in switcher.rows),
            "usd": round(sum(row.usd for row in switcher.rows), 6),
        },
    }


def _switch_lines(switcher: Switcher | None, metric: str) -> list[str]:
    """The end lines' switch table: every switch tried with both scores on each pass it
    made, what it spent and served for, each pair passed over, and where the run ended."""
    from iterate.core import switch
    from iterate.core.tuning import small_money

    if switcher is None or not (switcher.rows or switcher.skipped):
        return []
    lines = [
        f"switches, {metric} on the holdout, then alone on a training chunk (in recorded runs "
        f"replayed free, one pair asked against itself switched in {switch.same_pair_rate()} "
        "of tries):"
    ]
    after = {
        "new_best": "after a new best prompt",
        "no_gain": "after experiments with no gain",
        "over_budget": "the prompt serves over the budget where it was tuned",
    }
    for row in switcher.rows:
        line = (
            f"  iteration {row.iteration}, {after[row.trigger]}: {row.came_from.name} to "
            f"{row.to.name}"
        )
        if row.holdout is not None:
            line += f": {row.holdout[0]:.4f} against {row.holdout[1]:.4f} on the holdout"
        if row.chunk is not None:
            where = switch.where_read(row.rows)
            line += f", {row.chunk[0]:.4f} against {row.chunk[1]:.4f} on {where}"
        line += "; switched" if row.won else f"; stayed: {row.why}"
        money = "free" if row.to.free and row.came_from.free else small_money(row.usd)
        line += f"; {row.calls:,} call{'' if row.calls == 1 else 's'}, {money}"
        if row.serving_usd is not None:
            line += f"; serves for about ${row.serving_usd:,.2f} a month there"
        lines.append(line)
    for skipped in switcher.skipped:
        lines.append(f"  iteration {skipped.iteration}: {skipped.pair} not asked: {skipped.why}")
    lines.append(f"the run ended at {switcher.at.name}")
    return lines


def _switch_calls(dataset: Any, *, metric: str, in_loop: int) -> int:
    """The most calls one switch makes: the holdout the loop judges on at the new pair,
    then a training chunk at both pairs, a fresh one the base sample's size where the
    training rows hold one, else the rows the session ranks and checks."""
    rows = _screen_rows(dataset, metric)
    return in_loop + 2 * _switch_chunk(rows.base, rows.check, dataset.n_train)


def _switch_chunk(base: int, check: int, n_train: int) -> int:
    """The training rows one switch asks at each pair: a fresh chunk the base sample's
    size where the training rows hold one, else the rows the session ranks and checks."""
    return base if check + base <= n_train else check


def _requests_left_line(plan: _TuningPlan, est: TuningEstimate, probe: _Probe) -> str | None:
    """A line for a run whose estimated calls pass the requests its key has left today,
    where the probe's reply said (Groq's daily limit): past them the provider refuses
    every call until the limit resets, and the run stops on what it has."""
    left = probe.requests_left
    if left is None or est.calls[1] <= left:
        return None
    low, high = est.calls
    passes = "pass" if low > left else "may pass"
    return (
        f"{plan.provider} says this key has {left:,} requests left today: the run's "
        f"estimated {low:,} to {high:,} calls {passes} them, and past them every call is "
        "refused until the limit resets"
    )


def _tuning_spend(
    ledger: SpendLedger | None,
    plan: _TuningPlan | None,
    *,
    screened: bool = False,
    search: _SettingsBoard | None = None,
    switched: bool = False,
) -> _TuningSpend | None:
    if ledger is None or plan is None:
        return None
    return _TuningSpend(
        plan=plan,
        totals=ledger.totals(),
        stop=ledger.stopped(),
        budget=ledger.budget(),
        scope=ledger.chosen[0],
        screened=screened,
        search=search,
        switched=switched,
    )


def _tuning_top_up(ledger: SpendLedger | None) -> TuningTopUp | None:
    """How a typed "tuning $N" raises the tuning budget while the run runs, and what an
    interactive run says when the budget runs out and it waits for one. None when the
    run has no tuning budget to raise."""
    from iterate.core.agent_loop import TuningTopUp
    from iterate.core.tuning import budget_text, small_money

    if ledger is None:
        return None
    if ledger.budget() is None:

        def nothing_to_raise(_: float) -> tuple[bool, str]:
            return False, (
                "this run has no tuning budget to raise: it was started without "
                "--tuning-budget, or its model has no API fees"
            )

        return TuningTopUp(raise_to=nothing_to_raise, ask=lambda: "")
    counted = ledger

    def raise_to(budget: float) -> tuple[bool, str]:
        current = counted.budget() or 0.0
        if budget <= current:
            return False, (
                f"the tuning budget is {budget_text(current)} and can only go up while the run "
                f'runs; type a higher one, e.g. "tuning {budget_text(current * 2)}"'
            )
        if (failed := counted.raise_budget(budget)) is not None:
            return False, (
                f"the raise was not saved (the answer cache {failed}); the tuning budget is "
                f"still {budget_text(current)}. Type it again"
            )
        return True, (
            f"tuning budget is now {budget_text(budget)} ({small_money(counted.spent())} spent "
            "so far); it holds from the session's next cell on"
        )

    def ask() -> str:
        stop = counted.stopped()
        why = (
            stop[1]
            if stop is not None
            else f"the tuning budget of {budget_text(counted.budget() or 0.0)} is spent"
        )
        return (
            f'{why}. Type "tuning $N" to raise it and go on from here, or "stop" to end the '
            "run with its best so far; the clocks are suspended while this waits."
        )

    return TuningTopUp(raise_to=raise_to, ask=ask, short=counted.stop_reason)


def _count(n: int) -> str:
    """A token count at a glance: 950, 61k, 2.6M."""
    value, unit = float(n), ""
    for bigger in ("k", "M", "B"):
        if round(value, 1 if value < 10 else 0) < 1000:
            break
        value, unit = value / 1000, bigger
    if not unit:
        return f"{n:,}"
    text = f"{value:.1f}" if value < 10 else f"{value:.0f}"
    return text.removesuffix(".0") + unit


def _tuning_lines(
    spend: _TuningSpend, stopped_because: str, *, baseline_scored: bool = True
) -> list[str]:
    """Why the spend stopped the run, when it did, and what the run spent on the model
    under test, then on probing the models it did not choose, with the run's total. A
    run whose baseline was never scored kept no best."""
    from iterate.core.prompt_runtime import ProviderSpendLimit, TuningBudgetSpent
    from iterate.core.tuning import budget_text, small_money

    plan, totals, budget = spend.plan, spend.totals, spend.budget
    usd = totals["usd"]
    lines: list[str] = []
    if stopped_because == TuningBudgetSpent.code and budget is not None:
        if not baseline_scored:
            lines.append(
                f"the tuning budget of {budget_text(budget)} cannot pay for the baseline pass "
                f"({small_money(usd or 0.0)} spent). Run again with a higher --tuning-budget."
            )
        else:
            why = (
                spend.stop[1]
                if spend.stop is not None and spend.stop[0] == TuningBudgetSpent.code
                else f"the tuning budget of {budget_text(budget)} cannot pay for another "
                f"experiment ({small_money(usd or 0.0)} spent)"
            )
            lines.append(
                f"{why}; the run kept its best so far. A new run with a higher "
                "--tuning-budget starts again from your starting prompt; answers already "
                "cached cost it nothing."
            )
    if ProviderSpendLimit.code in (stopped_because, spend.stop[0] if spend.stop else None):
        why = spend.stop[1] if spend.stop else "its spend limit"
        kept = " The run kept its best so far." if baseline_scored else ""
        lines.append(f"the provider stopped the calls: {why}.{kept}")
    if totals["requests"]:
        what = f"{plan.provider} {plan.model}"
        of = f" of {budget_text(budget)}" if budget is not None else ""
        others = [row for row in totals["by_model"] if not spend.own(row)]
        mine = [row for row in totals["by_model"] if spend.own(row)] if others else [totals]
        priced = [row["usd"] for row in mine if row["usd"] is not None]
        if not mine and not plan.free and plan.row is not None:
            priced = [0.0]
        if priced:
            head = f"{small_money(sum(priced))}{'' if others else of} on {what}"
        else:
            head = f"{'no API fees' if plan.free else 'no live price'} on {what}"
        calls = sum(int(row["requests"]) for row in mine)
        tokens_in = sum(int(row["prompt_tokens"]) for row in mine)
        tokens_out = sum(int(row["completion_tokens"]) for row in mine)
        lines.append(
            f"tuning spend: {head}, {calls:,} call{'' if calls == 1 else 's'}, "
            f"{_count(tokens_in)} tokens in and {_count(tokens_out)} out, calls to the model "
            f"under test{'' if others else ' only'}"
        )
        if others:
            asked = sum(int(row["requests"]) for row in others)
            spent = [row["usd"] for row in others if row["usd"] is not None]
            money = f", {small_money(sum(spent))}," if spent else ""
            whole = f"; {small_money(usd)}{of} in all" if usd is not None else ""
            searched = spend.search is not None and any(
                name.split(" ", 1)[-1] == row["model"]
                for name in spend.search.searched
                for row in others
            )
            if searched:
                how = "probe, screen and search" if spend.screened else "probe and search"
            else:
                how = "probe and screen" if spend.screened else "probe"
            when = (
                ", and in the loop at a pair it switched from or tried"
                if spend.switched
                else " before this one was chosen"
            )
            lines.append(
                f"  and {asked:,} call{'' if asked == 1 else 's'}{money} to {how} "
                f"{len(others)} other model"
                f"{'' if len(others) == 1 else 's'}{when}{whole}"
            )
        if spend.search is not None:
            made = spend.search.calls
            money = f", {small_money(spend.search.usd)}," if spend.search.usd is not None else ""
            said = (
                f"made {made:,} of these call{'' if made == 1 else 's'}{money}"
                if made
                else "made no call"
            )
            if spend.search.stands is not None:
                why = " and chose no setting: every other one was left out"
            elif spend.search.quiet:
                why = " and chose no setting: the model screen had answered every one compared"
            else:
                why = " before the setting was chosen"
            lines.append(f"  the settings search {said}{why}")
    return lines


def _tuning_block(spend: _TuningSpend) -> dict[str, Any]:
    """The run's spend on the model under test, as prompts.yaml keeps it."""
    plan, totals = spend.plan, spend.totals

    def dollars(usd: float | None) -> float | None:
        return round(float(usd), 6) if usd is not None else None

    block: dict[str, Any] = {
        "spent_usd": dollars(totals["usd"]),
        "budget_usd": spend.budget,
        "calls": totals["requests"],
        "tokens_in": totals["prompt_tokens"],
        "tokens_out": totals["completion_tokens"],
        "prices_read_on": plan.row.read_on if plan.row is not None else None,
        "counts": (
            "calls to the model under test, and the probes "
            + ("and the screen " if spend.screened else "")
            + "of the other models before it was chosen"
            + (", and the loop's at a pair it switched from or tried" if spend.switched else "")
            if any(not spend.own(row) for row in totals["by_model"])
            else "calls to the model under test only"
        )
        + (", the settings search among them" if spend.search is not None else ""),
    }
    if totals["usd"] is None:
        block["unpriced"] = (
            "no API fees" if plan.free else f"no live price for {plan.model} on {plan.provider}"
        )
    block["by_model"] = [
        {
            "scope": row["scope"],
            "model": row["model"],
            "calls": row["requests"],
            "tokens_in": row["prompt_tokens"],
            "tokens_out": row["completion_tokens"],
            "spent_usd": dollars(row["usd"]),
        }
        for row in totals["by_model"]
    ]
    return block


def _serving_profile(
    result: RunResult,
    wall: Wall,
    *,
    clouds: tuple[str, ...] | None = None,
    region: str | None = None,
    region_saved: bool = False,
) -> ServingProfile | None:
    """What the winner costs to serve, read from the finished experiment the way the loop
    read it, against the wall's budget and the table the wall held it against, so the
    line never says other than the wall decided; a winner the wall never held, as on a
    run with no budget, prices on the table as the cache holds it now. Every price the
    end of the run makes after this one reads the same table. None when there is no
    winner. A pricing failure never costs the run its deliverables: it prints one line
    and the profile is left out. A region setup saved is said to have no price list only
    where it matters: a machine priced, and shipped rows of another region in its place."""
    from iterate.core import serving

    best = result.best
    if best is None or best.result is None or wall.facts_of is None:
        return None
    try:
        facts = wall.facts_of(best)
        prices = wall.held_on.get(best.id)
        if prices is None:
            prices = wall.prices_now()
        wall.prices, wall.reread = prices, None
        priced = serving.profile(facts, wall.requests_per_hour, prices, budget=wall.budget)
        on_a_machine = priced.chosen is not None and priced.chosen.host.kind != "api"
        if region is not None and (on_a_machine or not region_saved):
            for cloud in clouds or ():
                source = prices.sources.get(cloud)
                if (
                    source is not None
                    and source.kind == "shipped"
                    and not (region_saved and source.region == region)
                ):
                    console.print(
                        f"no price list cached for {cloud} {region}: the shipped "
                        f"{source.region} rows stand in; run `iterate prices refresh "
                        f"--cloud {cloud} --region {region}` for that region's prices",
                        style="dim",
                        markup=False,
                        highlight=False,
                    )
        return priced
    except Exception as exc:
        console.print(
            f"serving price not computed: {type(exc).__name__}: {exc}",
            style="dim",
            markup=False,
            highlight=False,
        )
        return None


def _candidate_model(candidate: Candidate) -> str:
    """A display string for a candidate's approach: the estimator name (spec path)
    or the description (code path, where there is no single estimator name)."""
    model = candidate.changes.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return candidate.description or "generated code"


def _trained(exp: Experiment) -> str:
    """The network an image try's submitted recipe trained, to print beside a title that
    can name another one; "" for a table or prompt try."""
    from iterate.core import vision_levers as vl

    recipe = vl.recipe_of(exp)
    if not (name := vl.model_name(recipe)):
        return ""
    size = recipe.get("image_size")
    return f" (trained: {name} at {size} px)" if size else f" (trained: {name})"


def _photos_folder(given: Sequence[Path]) -> str:
    """The name of the folder a photo run was given, or that its file is in, and never the path
    to it. Of a train/ folder that says nothing: the name of the one around it."""
    from iterate.adapters.data.images import SPLIT_FOLDERS

    first = Path(os.path.abspath(given[0]))
    folder = first if first.is_dir() else first.parent
    if any(folder.name.lower() in pair for pair in SPLIT_FOLDERS) and folder.parent.name:
        folder = folder.parent
    # A home folder is called by the name of its owner.
    return "photos" if folder == Path.home() else folder.name or "photos"

def _by_the_harness(exp: Experiment) -> str:
    """Beside the title of a try whose session handed in nothing, since the title names what was
    ordered; "" for any other. A prompt's fallback has a mark of its own."""
    from iterate.core import dossier
    from iterate.core.supervisor import prompt_floor

    fallback = dossier.build(exp).fallback and not prompt_floor(exp)
    return ", answered by the harness's own fallback" if fallback else ""


# ─── What a run predicts and what it leaves out ─────────────────────────────

# What --drop takes where the user wants every column kept, and --split-by for no such column.
_NO_COLUMN, _SINGLE_ROWS = "none", "rows"
# A single word that ends like this is meant as a file, there or not.
_DATA_FILES = {
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".xls",
    ".zip",
    ".gz",
    ".parquet",
    ".json",
    ".jsonl",
}
_YES = ("yes", "y", "ok", "okay", "start")
_NO = ("no", "n", "nope", "stop", "quit", "exit")
# How many columns a script is given a command for.
_COMMANDS = 4


@dataclass(frozen=True)
class _Columns:
    """What the run predicts and leaves out, as the user is asked about it."""

    choice: Choice
    # Why no run can have such a choice, "" where one can.
    cannot: Callable[[Choice], str] = lambda _: ""
    # Whether the user typed or confirmed all of it already.
    settled: bool = True
    # Whether they said yes to it at the question in front.
    confirmed: bool = False
    # What the model under test read in the earlier prompt run whose answers are kept, None
    # where there are none.
    answered: Collection[str] | None = None
    # What the question showed before the user corrected it.
    before: tuple[_Columns, _Kept | None] | None = None
    # What the first screen says beside a choice.
    notes: Callable[[Choice], list[str]] = lambda _: []
    # What becomes of a column that gives the answer away: propose to leave it out, or tell of it
    # where --drop named the ones to leave out or nobody is asked. "" with --drop none.
    gives_away: str = ""
    # What an earlier run predicted after a yes, and what it kept although it knew why not: that is
    # not brought up again.
    kept_for: str = ""
    kept_then: tuple[str, ...] = ()
    # Whether these rows were not looked at yet for what gives the answer away: they can be others
    # than the last run's, and the target can be read another way.
    anew: bool = True
    # What code noticed on the rows of this pass.
    noticed: tuple[str, ...] = ()
    # As it was before a line that only said what is so already, for an undo, with how many changes
    # of the evals came before that line.
    as_it_was: tuple[_Columns, int] | None = None

    def untold(self) -> list[str]:
        """The columns in the run that give the answer away and that nobody said to keep."""
        beside = (*self.choice.drop, *self.choice.kept)
        return [name for name, _ in self.choice.away or () if name not in beside]

    def refuses(self, name: str) -> str:
        """Why the run cannot predict this column, "" where it can."""
        drop = tuple(x for x in self.choice.drop if x != name)
        return self.cannot(dataclasses.replace(self.choice, target=name, drop=drop, labels_as=None))

    def to_remember(self, *, shown: bool) -> tuple[tuple[str, str], ...]:
        """What gives the answer away, with why, for the next run on the file, where a question
        has ``shown`` it. What the user left out is not among them, so it stays out however that
        run is split. What they kept is, with no reason where this run found none, so it is not
        proposed again."""
        choice = self.choice
        found = choice.away or () if shown else ()
        its = {name: why for name, why in found if name not in choice.out}
        its |= {name: "" for name in choice.kept if name not in (*its, *choice.drop)}
        return tuple(its.items())

    def told(self, said: str, answer: str | None, changes: int = 0) -> _Columns:
        """With what a line says to keep and to leave out where it is so already. ``answer``: what
        was said back. ``changes``: how often the evals were changed until then."""
        choice = _so_already(self.choice, said, answer)
        if choice is self.choice:
            return self
        return dataclasses.replace(self, choice=choice, as_it_was=(self, changes))

    def to_read(self) -> Choice:
        """The choice for the reader of a typed line, which offers no column that is refused."""
        other = self.choice.another(self.refuses)
        return dataclasses.replace(self.choice, others=(other,) if other else ())

    def lines(self, look: Look) -> list[tuple[str, list[str]]]:
        """The two parts of the screen above a question."""
        from iterate.core import columns

        choice, sent = self.choice, look.asked is not None
        if look.free_text:
            # A label is then an answer of the sealed holdout, which no line may name.
            choice = _without_examples(choice)
        rows = columns.lines(
            choice, asks=True, sent=sent, task=look.dataset.task, cannot=self.refuses
        )
        inputs = {*choice.names} - {choice.target, *choice.unseen}
        if sent and self.answered not in (None, inputs):
            rows[1][1].append(
                "Answers kept from a run with other columns do not count here, so the model is "
                "asked again."
            )
        elif not sent and look.photos is None and (text := _only_texts(choice)):
            rows[1][1].append(text)
        rows[1][1].extend([*self.notes(choice), *self.noticed])
        return rows


class _Kept(NamedTuple):
    """The evals of a question that a run starts over from."""

    now: _Shown
    fresh: _Shown | None
    cells: Cells | None
    # The screens that undo goes back to.
    before: tuple[_Shown, ...] = ()

    def without(self, gone: Collection[str], look: Look) -> _Kept:
        """The evals for a run that leaves these columns out: nothing the Eval Builder wrote or
        ran about one goes along, and no earlier screen, for an undo there goes back over this
        change first. ``look``: the one that still has them."""
        from iterate.core import evals as ev

        def less(shown: _Shown) -> _Shown:
            return shown._replace(evals=ev.without_columns(shown.evals, look, gone))

        def names_one(cell: Any) -> bool:
            shown = json.dumps(cell.outputs, ensure_ascii=False, default=str)
            held = f"{cell.code} {shown}".lower()
            return any(json.dumps(x, ensure_ascii=False)[1:-1].lower() in held for x in gone)

        if not gone:
            return self._replace(before=())
        cells = self.cells
        if cells is not None:
            cells = copy.copy(cells)
            cells.ran = [cell for cell in cells.ran if not names_one(cell)]
        return _Kept(less(self.now), None if self.fresh is None else less(self.fresh), cells)


def _the_line(
    words: list[str] | None, data: Path | Link | None, *, own_split: bool
) -> tuple[str, Path | None, Link | None]:
    """The user's sentence behind `run`, and the data, a file or a link: a word that is one is it
    where no flag names any. A second one, or a file that is not there, would else be read as the
    sentence."""
    words = [word for word in words or [] if word.strip()]
    given = data is not None or own_split
    files = [word for word in words if os.path.isfile(word)]
    each = [_without_links(word) for word in words if word not in files]
    links = [link for _, found, _ in each for link in found]
    words = [word for word, _, _ in each if word]
    if not (files or given):
        # Beside a link `predict tenure` is no folder, and `./photos` is.
        files = [word for word in words if os.path.isdir(word) and (not links or os.sep in word)]
    both = [*files, *(link.address for link in links)]
    if len(both) > (0 if given else 1):
        way = "" if links else ". For a split of your own pass --train and --holdout"
        raise typer.BadParameter(f"a run takes one file or link, and {both[-1]!r} is one more{way}")
    # Any other address is a word like the rest, and only where nothing else is, it is the data.
    other = {} if both or given else {word: why for word, _, why in each if why}
    for word in words:
        # With the data at hand, a word with a space in it is the sentence.
        a_file = Path(word).suffix.lower() in _DATA_FILES and not (" " in word and (both or given))
        if word not in files and word not in other and a_file:
            last, way = word.split()[-1], ""
            if last != word and os.path.isfile(last):
                way = f'. Put {last} on its own, as in: iterate run "predict churn" {last}'
            raise typer.BadParameter(f"there is no file {word!r} here{way}")
    for why in other.values():
        raise typer.BadParameter(why)
    said = " ".join(" ".join(word for word in words if word not in files).split())
    named = Path(files[0]) if files else links[0] if links else data
    return (said, named, None) if named is None or isinstance(named, Path) else (said, None, named)


def _without_links(said: str) -> tuple[str, list[Link], str]:
    """What the user typed without the links to data in it, those links, and why another web
    address in it is none, "" where it has no other."""
    from iterate.adapters.data import kaggle

    links: list[Link] = []
    rest, other = [], ""
    for part in said.split():
        link = None
        try:
            if not os.path.exists(part):
                # As it stands in a sentence: in brackets, or with the end of it behind.
                link = kaggle.link_of(part.strip("()[]<>\"'.,;:!?"))
        except kaggle.KaggleError as why:
            other = other or str(why)
        if link is None:
            rest.append(part)
        else:
            links.append(link)
    return " ".join(rest) if links else said, links, other


# To lay out more photos than these takes some seconds, and a line says what is going on.
MANY_FILES = 5_000


def _from_kaggle(
    ctx: typer.Context,
    link: Link,
    said: str,
    *,
    labels: Path | None,
    key: str | None,
    target: str | None,
    asks: bool,
    spec: bool,
    takes: Callable[[bool], None],
) -> Picked:
    """The table that a link leads to, or the train and the test file, or the folder where it is
    photos, downloaded where they are not here. What the names of the files rule out is refused
    before that. ``spec``: a --spec run, which takes no split of two files. ``takes``: refuses what
    a run does not take, told whether it is one on photos."""
    from iterate.adapters.data import kaggle, unpacked
    from iterate.adapters.data.laid_out import files_in, lay_out
    from iterate.core.scoring import known_as

    def which(several: Several) -> DataTable | None:
        if target is not None:
            every = dict.fromkeys(name for one in several.tables for name in one.columns)
            _a_column("--target", target, [*every], f"any of its tables{several.left_out}")
        if not asks:
            _stop_with_tables(ctx, link, said, several)
        return _which_table(link, several)

    def as_photos(names: Sequence[str], home: Path | None = None) -> None:
        """Say what a run on photos does not take, and how to get a table among them instead."""
        try:
            takes(True)
        except typer.BadParameter:
            _say_how_to_a_table(link, names, home)
            raise
        if said:
            _in_one_piece("the labels of photos are found for you, so your line is not read")
            _say_how_to_a_table(link, names, home)

    def beside_photos(names: Sequence[str]) -> bool:
        """Say that there are photos too, where the link names a table among them."""
        if there := unpacked.are_photos(names):
            _in_one_piece(
                f"your link names {link.file}, so the run goes by that table alone. For a run on all "
                "of its photos take the link without ?select="
            )
        return there

    try:
        ask = functools.partial(_ask_kaggle_key, link) if asks else None
        found = kaggle.look(link, ask=ask, say=_in_one_piece)
        names = [name for name, _ in found.files]
        if found.cut:  # what a Mac adds can come first, and stands for a file further down
            names = [re.sub(r"(^|/)\._", r"\1", one.replace("__MACOSX/", "")) for one in names]
        photos = unpacked.are_photos(names, file=link.file)
        warned = not photos and beside_photos(names)
        if photos:
            as_photos(names)
            # The run copies them into its own folder, and again under names made of their bytes.
            found = dataclasses.replace(found, copies=2)
        elif not found.cut:
            unpacked.expect_a_table(names, file=link.file)
            if not any(name.lower().endswith(".zip") for name in names):
                takes(False)
        elif not link.file and unpacked.to_pick(names):
            _say_how_to_a_table(link, names)
            raise unpacked.NoTable(
                f"it holds more than {len(names):,} files. Name the table you need in the link, or "
                "the folder with the photos"
            )
        elif not link.file:
            first = f"its first {len(names):,} files hold no table and too few photos for a run"
            _in_one_piece(f"{first}. The others are seen once all of it is here")
        home = kaggle.fetch(found, say=_in_one_piece)
        names = [*files_in(home)]
        if not photos:
            # A .zip in it can hold them, and so can the end of a very long list.
            if photos := unpacked.are_photos(names, file=link.file):
                as_photos(names, home)
            else:
                if not warned:
                    beside_photos(names)
                takes(False)
        if photos:
            if len(names) > MANY_FILES:
                _in_one_piece(f"looking for the labels in its {len(names):,} files")
            try:
                laid = lay_out(home, labels=labels, key=key, target=target)
            except unpacked.NoTable:
                _say_where_it_lies(link, home, names)
                raise
            except OSError as why:
                no = f"its photos cannot be laid out beside it: {why.strerror or why}"
                raise unpacked.NoTable(no) from None
            picked: Picked | None = unpacked.Picked(
                laid.folder, None, None, laid.told, labels=laid.labels
            )
            if link.file and (home / link.file).is_dir():
                _in_one_piece(
                    f"your link names the folder {link.file}, and the run takes the whole dataset"
                )
        else:
            picked = unpacked.choose(home, file=link.file, target=target or "", ask=which)
    except kaggle.KaggleError as why:
        # A box around it would break an address in two, and it could not be opened.
        typer.secho(harmless(f"{why}."), fg="red", err=True)
        raise typer.Exit(code=2) from None
    except unpacked.NoTable as why:
        raise typer.BadParameter(f"{link.slug}: {why}") from None
    if picked is None:
        raise typer.Exit(code=1)
    train, holdout = picked.train, picked.holdout
    if spec and train is not None and holdout is not None:
        one = dataclasses.replace(link, file=train.relative_to(home).as_posix())
        _stop_and_say_what_to_type(
            ctx,
            f"{link.slug} comes with a split of its own, {train.name} and {holdout.name}, and "
            f"--spec takes one table, so no run was started. To split {train.name} here, type:",
            [_typed_again(ctx, one.address, said=said)],
        )
    _say(picked.told)
    if link.kind == "competitions":
        _in_one_piece(f"its files lie in {kaggle.short(home)}")
    return dataclasses.replace(picked, judged=(found.score, known_as(found.score)))


def _say_where_it_lies(link: Link, home: Path, names: Iterable[str]) -> None:
    """In front of a refusal, whose box would break the path in two."""
    from iterate.adapters.data.kaggle import short

    _in_one_piece(
        f"the dataset lies in {short(home)}. A folder of it can go behind --data, and the table with "
        "the labels behind --labels"
    )
    _say_how_to_a_table(link, names, home)


def _say_how_to_a_table(link: Link, names: Iterable[str], home: Path | None = None) -> None:
    """How a link starts a run on a table that lies among photos, where there is one. ``home``: the
    dataset, where it is here already."""
    from iterate.adapters.data.unpacked import to_pick

    if table := to_pick(names, home):
        address = dataclasses.replace(link, file=table).address
        _in_one_piece(f"for a run on a table in it: iterate run {for_a_shell(address)}")


def _ask_kaggle_key(link: Link, why: str) -> str:
    """The key that a competition opens with, pasted by the user. ``why``: what is wrong with the
    one there is."""
    from iterate.adapters.data.kaggle import KEYS

    console.print()
    needs = f"{link.slug} is a competition. Kaggle gives its files only to people who joined it"
    _say(f"{why or f'{needs}, with a key'}.")
    _in_one_piece(f"  1. Join it and accept its rules: {link.page}/rules", "")
    _in_one_piece(f'  2. Make a key, "Generate New Token": {KEYS}', "")
    # What was typed before it does not count: a hidden question throws that away by itself.
    kept = "it stays hidden, and is saved once Kaggle takes it"
    if not (token := _ask_secret(f"Paste the key ({kept}), or Enter to stop").strip()):
        raise typer.Exit(code=1)
    return token


def _on_kaggle(judged: tuple[str, str], evals: Evals, look: Look, *, asks: bool) -> list[str]:
    """How Kaggle judges the competition that the data comes from, and how to have the tries judged
    so, [] for other data. ``judged``: Kaggle's words for the score, and its name here or ""."""
    from iterate.adapters.data.tabular import describe_target
    from iterate.core import evals as ev
    from iterate.core.scoring import known_as, requires_proba, task_for_metric

    words, name = judged
    if not words:
        return []
    said, flag = f"Kaggle's score for this competition is called {words}", f"add: --metric {name}"
    whole = "integer" in describe_target(look.dataset.train_target)
    if look.asked is not None and name and requires_proba(name):
        whole = False  # no reading of the column helps a prompt run
    try:
        if not name:
            said += ", and iterate does not know which of its own that is"
        elif whole and task_for_metric(name) != look.dataset.task:
            # Whole numbers can be read both ways, and the score says which way Kaggle reads them.
            way = f"as {'labels' if look.numbers else 'numbers'}"
            typed = asks and look.photos is None  # what photos are learned as is settled by then
            said += f", which takes {look.target} {way}. For that, {f'type: {way}' if typed else flag}"
        elif ev.main_score(name, look)[0] in (evals.main, known_as(evals.main)):
            said += ", and this run goes by it too"
        else:
            said += f". To judge the tries by it, {f'type: main is {name}' if asks else flag}"
    except ValueError as no:
        said += f", and this run cannot go by it: {str(no).rstrip('.')}"
    own = f"A score here is on {look.rows} that this run holds back, not your score on Kaggle"
    return [said, own]


# How many tables of a dataset the question lists, and a script gets a command for.
_TABLES = 30


def _which_table(link: Link, several: Several) -> DataTable | None:
    """The table of a dataset that the user picks by its number or its name, None for stop."""
    from rich.table import Table

    tables = several.tables
    last = min(len(tables), _TABLES)
    shown = Table.grid(padding=(0, 2))
    shown.add_column(justify="right", width=4)
    shown.add_column(overflow="fold")
    for number, one in enumerate(tables[:last], 1):
        shown.add_row(str(number), Text(f"{_unbroken(one.name)}: {one.size}"))
        shown.add_row("", Text(_listed(one.columns, most=6), "dim"))
    console.print()
    _say(f"{link.slug}: {several}.")
    console.print(shown)
    if last < len(tables):
        _say(f"and {len(tables) - last} more, each to be picked by its name")
    _forget_typed_ahead()
    one_alone = len(tables) == 1
    while True:
        its = "yes to use it" if one_alone else "the number or the name of the one to use"
        said = _a_line(f"Type {its}, or no to stop")
        bare = said.strip(" .!\"'").lower()
        if bare in _NO:
            return None
        if one_alone and bare in _YES:
            return tables[0]
        if bare.isdecimal() and 0 < int(bare) <= last:
            return tables[int(bare) - 1]
        names = [Path(one.name) for one in tables]
        for each in (map(str, names), (x.name for x in names), (x.stem for x in names)):
            same = [one for one, name in zip(tables, each, strict=True) if name.lower() == bare]
            if len(same) == 1:
                return same[0]
        ways = "yes" if one_alone else f"its number, 1 to {last}"
        _say(f"I cannot tell which one {said!r} is. Type {ways}, or no to stop")
        _forget_typed_ahead()


def _stop_with_tables(ctx: typer.Context, link: Link, said: str, several: Several) -> NoReturn:
    """End a run that has nobody to ask which table of a dataset it should take."""
    each = [dataclasses.replace(link, file=one.name).address for one in several.tables[:_TABLES]]
    _stop_and_say_what_to_type(
        ctx,
        f"{link.slug}: {several}. No run was started. Type the one you mean:",
        [_typed_again(ctx, address, said=said) for address in each],
        *["or the same with another file behind ?select="][len(each) == len(several.tables) :],
    )


def _settle_columns(
    ctx: typer.Context,
    files: Sequence[Path],
    *,
    target: str | None,
    drop: list[str] | None,
    labels_as: str | None,
    split_by: str | None,
    said: str,
    task: str | None,
    prompt_file: Path | None,
    asks: bool,
    data: Path | None,
    link: Link | None,
    brought: Picked | None,
    memory: Path | None,
    answers: Path,
    photos: bool,
    install: bool,
    numbers: bool,
    cannot: Callable[[Choice], str],
    picks: Callable[[Sequence[Column]], tuple[str, str] | None],
) -> _Columns:
    """What the run predicts and which columns it leaves out: as the command says, as the line
    the user ``said`` says, as an earlier run on these files had it where there is no line, or as
    code and then the Eval Builder guess. A guess is asked about here, before anything slow. With
    nobody to ask, a run whose target nobody named stops with the commands to type, and one that
    starts leaves out only what --drop names. Whole ones of a column are held back where
    --split-by says so and, where the user is asked, as in their last run. Without a look at the
    columns nothing is proposed or asked. ``link``: the one that the user typed, and ``brought``
    what it led to. ``numbers``: whether the score that was typed takes numbers alone."""
    from iterate.adapters.data.images import photo_column
    from iterate.adapters.data.tabular import ExcelFileError, read_table, words_for_numbers
    from iterate.core import columns
    from iterate.core.memory import saved_columns, saved_split

    file, frames = files[0], []
    for one in files:
        try:
            frames.append(read_table(one))
        except ValueError as exc:
            if target is None:
                excel = isinstance(exc, ExcelFileError)
                why = str(exc) if excel else f"{one.name} cannot be read as a CSV: {exc}"
                raise typer.BadParameter(why) from None
            # The loader reads it again, and has the words.
            by = "" if split_by in (None, _SINGLE_ROWS) else str(split_by)
            unread = columns.Choice((), target, drop=tuple(drop or ()), by="command", split_by=by)
            return _Columns(unread, cannot)
    held = [[str(name) for name in frame.columns] for frame in frames]
    every = list(dict.fromkeys(name for names in held for name in names))
    where = " and ".join(one.name for one in files)
    typed, by = _typed_drop(drop, every, where), ""
    if typed and target in typed:
        raise typer.BadParameter(f"--target and --drop both name {target!r}")
    if split_by not in (None, _SINGLE_ROWS):
        if split_by not in every:
            _one_split(columns.named(str(split_by), every), target, task, None if data else file)
        by = _a_column("--split-by", str(split_by), every, where)
        if by == target:
            raise typer.BadParameter(f"--target and --split-by both name {target!r}")
    if target is not None:
        _a_column("--target", target, every, where)
    _refuse_a_stray_name(said, every, target, typed)
    if said and " " not in said and not columns.nearest(said, held[0]):
        raise typer.BadParameter(
            f"{said!r} is no column of {file.name}, and one word says no more. Put what you want "
            'to know in quotes: iterate run "which customers will leave" --data churn.csv'
        )
    line = task or said
    missing, because = ((), "") if brought is None else (brought.missing, brought.because)
    try:
        seen = columns.beside_a_test_file(columns.look(frames[0]), missing)
        could = [column for column in seen if column.name not in (*(typed or ()), by)]
        choice = columns.choose(could, line, missing=missing, because=because)
    except Exception:
        if target is None:
            raise
        logging.getLogger(__name__).debug("the columns", exc_info=True)
        unseen = columns.Choice(
            (), target, drop=typed or (), by="command", labels_as=labels_as, split_by=by
        )
        return _Columns(unseen, cannot)
    differ = [
        n for n in every if n not in (target, *(typed or ())) and any(n not in x for x in held)
    ]
    if {*differ} - {*(columns.proposed(seen) if asks and typed is None else ())}:
        lacks = [
            f"{one.name} has no column {_listed([n for n in differ if n not in has])}"
            for one, has in zip(files, held, strict=True)
            if {*differ} - {*has}
        ]
        way = "To run without"
        if (target or choice.target) in differ:
            way = f"The run needs the one to predict in both. If that is not {choice.target}"
        raise typer.BadParameter(
            f"{', and '.join(lacks)}, and both files need the same columns. {way}, add: "
            f"{_flags(differ)}"
        )
    in_vain = {c.name for c in seen if (numbers and not c.number) or (task is None and c.refused)}
    if task is None and len(frames) > 1:
        # The one column that such a word does not refuse is the one that has it.
        in_vain.update(words_for_numbers(frames[0], frames[1]))
    others = tuple(name for name in choice.others if name not in in_vain)
    to_keep = tuple(columns.to_keep(said, every))
    choice = dataclasses.replace(choice, others=others, labels_as=labels_as, kept=to_keep)
    kept = None if memory is None else saved_columns(memory, _file_names(files), every)
    was = ""
    if memory is not None and task is None and data is not None:
        was = saved_split(memory, _file_names(files), every)
    if kept is not None and kept.split_by != (was if split_by is None else by):
        kept = kept.on_other_rows()
    last = kept[1] if kept is not None and kept[1] not in (typed or ()) else ""
    day = "" if kept is None else f"{kept[0].astimezone():%b} {kept[0].astimezone().day}"
    if target is not None:
        choice = columns.settled(choice, target, "", "command")
    elif last and not line:
        choice = columns.settled(choice, last, f"your run of {day} predicted it", "run")
    elif last not in ("", choice.target) and choice.by != "line":
        choice = dataclasses.replace(choice, sure=False)
    if not choice.target:
        raise typer.BadParameter(
            f"no column of {file.name} could be the one to predict. Name it with --target"
        )
    if split := by or (was if asks and split_by is None else ""):
        single = dataclasses.replace(choice, drop=typed or ())
        choice = dataclasses.replace(choice, split_by=split, last=() if by else (was,))
        # Of a target that cannot be predicted either way more is said below.
        why = cannot(dataclasses.replace(single, split_by=split))
        if why and not cannot(single):
            if by:
                raise typer.BadParameter(f"--split-by: {why}")
            _dim(f"your last run was split by {was}, which cannot be done here: {why}")
            choice = dataclasses.replace(choice, split_by="", last=())
    guessed = asks and not choice.sure
    # What a test file lacks tells more than the names that the model goes by.
    if guessed and choice.by != "file" and (picked := picks(could)) is not None:
        choice = columns.settled(choice, *picked, "model")
    if last not in ("", choice.target) and target is None:
        others = tuple(name for name in choice.others if name != last)
        choice = dataclasses.replace(choice, others=(last, *others))

    def leaves_out(choice: Choice) -> tuple[str, ...]:
        out = columns.proposed(choice.columns, choice.target)
        if kept is not None and kept[1] == choice.target:
            out = kept[2]
        stay = {name for name in out if name in to_keep or _named_in(prompt_file, [name])}
        return tuple(name for name in out if name not in stay)

    stays = {} if kept is None else {n: why for n, why in kept[3] or () if n not in kept[2]}
    stay, stay_so = tuple(stays), tuple(name for name, why in stays.items() if why)
    kept_for = "" if kept is None or typed is not None else kept[1]

    def as_last(choice: Choice) -> Choice:
        """With what the last run on these columns left out and kept, and why."""
        if kept is None or typed is not None or kept[1] != choice.target:
            return choice
        last = (*choice.last, *kept[2])
        return dataclasses.replace(choice, away=kept[3], kept=(*choice.kept, *stay), last=last)

    listed = _photos_alone(frames[0], file, seen, choice.target) if photos else None
    no_torch = listed is not None and not (install or _torch_is_in())
    choice = dataclasses.replace(choice, columns=seen if no_torch else listed or seen)
    out = leaves_out(choice)
    choice = dataclasses.replace(choice, drop=out if asks and typed is None else typed or ())
    choice = as_last(choice)
    gives_away = "propose" if asks and typed is None else "" if typed == () else "tell"

    def no_split() -> str:
        """Why no column at all can split this run, "" where one can."""
        alone = photos and len(seen) < 3 and photo_column(frames[0], file) is not None
        try:
            _refuse_whole_ones(
                own_split=None if data else file, photos=alone or (bool(listed) and not no_torch)
            )
        except typer.BadParameter as refused:
            return refused.message
        return ""

    def note(choice: Choice) -> str:
        whose = "line" if task is None else "task"
        return _nothing_done(line, choice, cannot, whose=whose, asks=asks, no_split=no_split)

    if not asks:
        out = tuple(name for name in out if name != by)
        # No second --drop goes with --drop none.
        known = out if typed is None else typed or every
        said_of = dataclasses.replace(choice, drop=tuple(known))
        if choice.by not in ("line", "command"):
            more = functools.partial(note, said_of)
            now = _Columns(choice, cannot)
            again = was if split_by is None else ""
            typed_data = data if link is None else link.address
            _stop_with_commands(ctx, now, out, typed, kept, more, data=typed_data, split_by=again)
        if choice.by == "line":
            _dim(f"the run predicts {_its(choice)}, because {choice.why}")
        apart = (choice.target, *choice.drop)
        beside = [c.name for c in listed or () if c.why and c.name not in apart]
        named = columns.beside(line, said_of)[0] if task is not None else []
        # What gives the answer away has a line of its own.
        away = dict(choice.away or ())
        mine = [name for name in out if typed is None and name not in away]
        if beside:
            flags = f"{'--install ' if no_torch else ''}{_flags(beside)}"
            _in_one_piece(f"{columns.NO_PHOTO} For a photo run add: {flags}")
        elif named or mine:
            each, how = _to_leave_out(choice, mine, named)
            _in_one_piece(f"still in the run: {each}. {how}")
        elif not task and (text := _only_texts(choice)):
            _dim(text)
        if task is None and (text := note(said_of)):
            _in_one_piece(text)
        if was and split_by is None and not cannot(dataclasses.replace(choice, split_by=was)):
            _in_one_piece(
                f"your last run was split by {was}, and this one by single rows. To hold whole ones "
                f"back again, add: --split-by {for_a_shell(was)}"
            )
        return _Columns(
            choice, cannot, gives_away=gives_away, kept_for=kept_for, kept_then=stay_so
        )

    found = _Columns(choice, cannot, gives_away=gives_away, kept_for=kept_for, kept_then=stay_so)
    if task is not None and answers.exists():
        read = (choice.target,) if kept is None else (kept[1], *kept[2])
        found = dataclasses.replace(found, answered={*every} - {*read})
    if guessed:
        if (why := cannot(choice)) and (other := choice.another(found.refuses)):
            _say(f"{choice.target} cannot be predicted: {why}")
            choice = columns.settled(choice, other, "it is the likeliest one that can be", "rules")
        offer = ""
        if last not in ("", choice.target) and not found.refuses(last):
            offer = f"Your run of {day} predicted {last}. For that one, type: predict {last}"
        choice = _ask_which(choice, cannot, offer)
        if choice.target == last != found.choice.target and typed is None:
            typed_here = (name for name in choice.drop if name not in out)
            choice = dataclasses.replace(choice, drop=(*leaves_out(choice), *typed_here))
            choice = as_last(choice)
        choice = _on_other_rows(choice, found.choice.split_by)
    elif choice.by != "command":
        left = f" It would leave out {_listed(choice.drop)}." if choice.drop else ""
        _dim(
            f"the run predicts {_its(choice)}, because {choice.why}.{left} Wrong? Say so at the "
            "question, or press Ctrl-C and add --target NAME"
        )
    now_so = choice.drop, choice.labels_as, choice.split_by
    as_typed = now_so == (typed or (), labels_as, by)
    settled = as_typed and (guessed or choice.by == "command")
    found = dataclasses.replace(found, choice=choice, settled=settled, confirmed=guessed)

    def notes(choice: Choice) -> list[str]:
        said = [note(choice)] if line else []
        if no_torch:
            said.append(f"{columns.NO_PHOTO} For a photo run start again with --install")
        return [*filter(None, said)]

    return dataclasses.replace(found, notes=notes)


def _on_other_rows(choice: Choice, split_by: str) -> Choice:
    """The choice with what gave the answer away on rows that were split by ``split_by``, where
    they are split another way now. It is looked for anew: an age tells which patient a row is
    about, and gives nothing away of a new one. What the user left out stays out."""
    if choice.split_by == split_by:
        return choice
    gone = {name for name, _ in choice.away or ()} - {*choice.out}
    drop = tuple(name for name in choice.drop if name not in gone)
    return dataclasses.replace(choice, drop=drop)


def _without_the_answer(
    now: _Columns,
    loaded: _Loaded,
    load: Callable[..., _Loaded],
    *,
    prompt_file: Path | None,
    asks: bool,
) -> tuple[_Columns, _Loaded]:
    """The columns and the rows of the run without those that give the answer away, by its
    training rows, where the question can propose that. Anywhere else one line names them and
    the run is as it was. The split stays: no column that is left out has a say in it."""
    from iterate.core import columns, giveaway

    choice, anew = now.choice, now.anew or now.choice.away is None
    known = now.kept_then if choice.target == now.kept_for else ()
    now = dataclasses.replace(now, noticed=(), anew=False)
    if not now.gives_away or loaded.found is not None:
        return now, loaded
    names, stay = dict(choice.away or ()), (*choice.drop, *choice.kept)
    # Why the split column is out has a word of its own.
    names.pop(choice.split_by, None)
    found = names
    if anew:
        found = {one.column: one.why for one in giveaway.find(loaded.dataset)}
        # One of the last run that is in these rows and was not found again is none any more, and
        # what the user left out needs no other reason.
        names = {x: why for x, why in names.items() if x in stay and x not in choice.out} | found
        last = tuple(name for name in choice.last if name not in found)
        choice = dataclasses.replace(choice, away=tuple(names.items()), last=last)
    # One that the user said to keep stays, and so does one that their own prompt needs.
    out = [name for name in names if name not in stay and not _named_in(prompt_file, [name])]
    if anew and out and now.gives_away == "propose":
        less = dataclasses.replace(choice, drop=(*choice.drop, *out))
        # Refused where no column is left.
        with contextlib.suppress(typer.BadParameter):
            rows = load(
                target=less.target,
                drop=less.drop,
                labels_as=less.labels_as,
                split_by=less.split_by,
            )
            # A column of photos that is left alone would make another kind of run.
            if rows.found is None:
                choice, loaded = less, rows
                now = dataclasses.replace(now, settled=False)
    now = dataclasses.replace(now, choice=choice)
    told = known if anew else choice.kept
    left = [name for name in names if name in found and name not in (*choice.drop, *told)]
    if left and (anew or now.gives_away == "tell"):
        line = columns.still_in(choice, left, asks=asks)
        if asks:
            now = dataclasses.replace(now, noticed=(line,))
        else:
            _in_one_piece(line, "yellow")
    return now, loaded


def _nothing_done(
    line: str,
    choice: Choice,
    cannot: Callable[[Choice], str],
    *,
    whose: str,
    asks: bool,
    no_split: Callable[[], str],
) -> str:
    """One line on what the user's first line says beside the column to predict, "" for nothing.
    ``no_split``: why no column at all can split this run."""
    from iterate.core import columns

    names, kind, more = columns.beside(line, choice)
    does, says, ways = "type" if asks else "add", list[str](), list[str]()
    if names:
        says.append(f"names {' and '.join(names)}")
        way = f"leave out {', '.join(names)}" if asks else _flags(names)
        ways.append(f"to leave {'it' if len(names) == 1 else 'them'} out, {does}: {way}")
    if kind and not cannot(dataclasses.replace(choice, labels_as=kind)):
        how = "numbers" if kind == "numbers" else "labels"
        says.append(f"says how to read {choice.target}")
        ways.append(f"for {how}, {does}: {f'as {how}' if asks else f'--labels-as {kind}'}")
    many = columns.splits(line, choice) if whose == "line" else []
    many = [name for name in many if name != choice.split_by]
    if len(many) > 1:
        says.append(f"speaks of a split by {' and '.join(many)}")
        each = [f"split by {x}" if asks else f"--split-by {for_a_shell(x)}" for x in many]
        one = f"{columns.ONE_SPLIT[0].lower()}{columns.ONE_SPLIT[1:]}"
        way = f"{one}, {does}: {'   or: '.join(each)}"
        ways.append(f"the split cannot be: {why}" if (why := no_split()) else way)
    elif split := columns.split_in(line, choice) if whose == "line" and len(many) < 2 else "":
        says.append(f"speaks of a split by {split}")
        by = "" if split == columns.ROWS else split
        way = f"split by {split}" if asks else f"--split-by {for_a_shell(split)}"
        why = cannot(dataclasses.replace(choice, drop=(), split_by=by))
        ways.append(f"the split cannot be: {why}" if why else f"for the split, {does}: {way}")
    elif whose == "line" and columns.split_by_nothing(line, choice):
        says.append("speaks of a split")
        way = f"for one by a column, {does}: {'split by' if asks else '--split-by'} NAME"
        ways.append(f"the split cannot be: {why}" if (why := no_split()) else way)
    if says:
        return (
            f"Your {whose} also {' and '.join(says)}. Nothing was done with that; {'; '.join(ways)}"
        )
    if more and whose == "line":
        way = "leave out NAME" if asks else "--drop NAME"
        return (
            "Your line only helps to find the column to predict. Nothing else was done with it; to "
            f"leave a column out, {does}: {way}"
        )
    return ""


def _flags(names: Sequence[str]) -> str:
    return " ".join(f"--drop {for_a_shell(name)}" for name in names)


def _one_split(
    names: Sequence[str], target: str | None, task: str | None, own_split: Path | None = None
) -> str:
    """The one column that --split-by names, refused where it names more."""
    from iterate.core import columns

    each = [*dict.fromkeys(names)]
    if len(each) > 1:
        _refuse_whole_ones(task=task, own_split=own_split)
        ways = " or ".join(f"--split-by {for_a_shell(x)}" for x in each if x != target)
        raise typer.BadParameter(f"--split-by: {columns.ONE_SPLIT}: {ways}")
    return "".join(each)


def _typed_drop(drop: list[str] | None, names: Sequence[str], where: str) -> tuple[str, ...] | None:
    """The columns that --drop names, None without the flag. ``where``: the files."""
    if drop is None:
        return None
    if drop == [_NO_COLUMN] and _NO_COLUMN not in names:
        return ()
    return tuple(dict.fromkeys(_a_column("--drop", one, names, where) for one in drop))


def _a_column(flag: str, name: str, names: Sequence[str], where: str) -> str:
    """The column that a flag names, refused where the files have none of that name."""
    from iterate.core import columns

    if name in names:
        return name
    found = columns.nearest(name, names)
    if not found:  # a slip of the fingers
        each = {one.lower(): one for one in names}
        found = [each[one] for one in difflib.get_close_matches(name.lower(), each)]
    near = " or ".join(map(for_a_shell, found[:3]))
    meant = f"Did you mean {near}?" if near else f"The columns: {_listed(names)}"
    raise typer.BadParameter(f"{flag}: there is no column {name!r} in {where}. {meant}")


def _refuse_a_stray_name(
    said: str, names: Sequence[str], target: str | None, drop: tuple[str, ...] | None
) -> None:
    """Refuse a line of nothing but names of columns beside --drop or --target: the shell hands
    over `--drop a b` as --drop a and a line that says b."""
    from iterate.core import columns

    if not said or (drop is None and target is None):
        return
    whole = columns.nearest(said, names, whole=True)
    part = columns.nearest(said, names) if drop is not None and " " not in said else []
    if part and not whole:
        meant = " or ".join(_flags([name]) for name in part[:3])
        raise typer.BadParameter(f"{said!r} stands there without a flag. Did you mean {meant}?")
    each = [whole] if whole else [columns.nearest(x, names, whole=True) for x in said.split()]
    named = [found[0] for found in each if found and found[0] != target]
    if not all(each) or not named:
        return
    if drop is None:
        raise typer.BadParameter(
            f"--target names the column to predict already, so {said!r} is one too many. To leave "
            f"it out, add: {_flags(named)}"
        )
    or_that = "" if target else f". To predict it, type: --target {for_a_shell(named[0])}"
    raise typer.BadParameter(
        f"{said!r} stands there without a flag. --drop takes one column each: "
        f"{_flags(list(dict.fromkeys([*drop, *named])))}{or_that}"
    )


def _photos_alone(
    frame: Any, file: Path, seen: Sequence[Column], target: str
) -> tuple[Column, ...] | None:
    """The columns of a list of photos where something stands beside the photos, None for any
    other file. Two columns of measurements make it a table that has a photo in it."""
    from iterate.adapters.data.images import photo_column
    from iterate.core import columns

    beside = [column for column in seen if column.name != target]
    measured = sum(column.kind in ("number", "numbers as text") for column in beside)
    if len(beside) < 2 or measured > 1:
        return None
    name = photo_column(frame, file)
    return None if name in (None, target) else columns.beside_photos(seen, str(name))


def _torch_is_in() -> bool:
    from iterate.adapters.compute import deps

    return set(deps.installed()) >= deps.FROZEN


def _listed(names: Sequence[str], most: int = 12) -> str:
    more = [f"{len(names) - most} more"] if len(names) > most else []
    return ", ".join([*map(_unbroken, names[:most]), *more])


def _without_examples(choice: Choice) -> Choice:
    """The choice with no label of a column with many of them."""
    seen = (dataclasses.replace(c, holds=c.holds.split(", such as ")[0]) for c in choice.columns)
    return dataclasses.replace(choice, columns=tuple(seen))


def _its(choice: Choice) -> str:
    holds = _without_examples(choice).of(choice.target).holds
    return _unbroken(f"{choice.target} ({holds})")


def _only_texts(choice: Choice) -> str:
    """What to say of a run on a table that has nothing but texts to learn from, else ""."""
    used = [c for c in choice.columns if c.name not in (choice.target, *choice.unseen)]
    if not used or any(column.kind != "long text" for column in used):
        return ""
    hold = "holds" if len(used) == 1 else "hold"
    return (
        f"{_listed([c.name for c in used])} {hold} long texts, and this run builds a model for "
        "tables. For a prompt that reads them, add --task and one line on the job."
    )


def _to_leave_out(choice: Choice, out: Sequence[str], named: Sequence[str] = ()) -> tuple[str, str]:
    """The columns a run would propose to leave out, with their reasons, and what to add to the
    command for it. ``named``: more of them, which stand in the task."""
    why = {name: choice.of(name).why or "left out in your last run" for name in out}
    why |= dict.fromkeys(named, "your task names it")
    it = "it" if len(why) == 1 else "them"
    return _listed([f"{x} ({why[x]})" for x in why]), f"To leave {it} out, add: {_flags([*why])}"


def _typed_change(
    now: _Columns, said: str, watched: Mapping[str, int], task: str
) -> _Columns | str | None:
    """The columns with what a typed line asks for, a line to say back, or None for a line about
    the evals. ``task``: how the rows are read."""
    from iterate.core import columns

    new = columns.read(said, now.to_read(), watched, task=task)
    if not isinstance(new, columns.Correction):
        return new
    was, choice = now.choice, _as_asked(now.choice, new, said)
    if now.gives_away == "propose":
        choice = _on_other_rows(choice, was.split_by)
    if why := now.cannot(choice):
        what = _wished(was, choice) or "do that"
        return f"I cannot {what}: {why.rstrip('.')}. Nothing changed."
    anew = (choice.labels_as, choice.split_by) != (was.labels_as, was.split_by)
    return dataclasses.replace(
        now, choice=choice, settled=False, notes=lambda _: [], anew=anew, as_it_was=None
    )


def _wished(old: Choice, new: Choice) -> str:
    """What the new choice asks for in front of anything else, "" for less than that."""
    if new.target != old.target:
        return f"predict {new.target}"
    return f"split by {new.split_by}" if new.split_by not in ("", old.split_by) else ""


def _as_asked(choice: Choice, new: Correction | None, said: str) -> Choice:
    """The choice with what ``said`` asks for. What it keeps stays kept for another target too, and
    what it leaves out stays out for another split. ``new``: None where nothing comes of the
    line, for a column can be kept or out already."""
    from iterate.core import columns

    if new is None:
        new = columns.Correction(choice.target, choice.drop, choice.labels_as, choice.split_by)
    out = [name for name in choice.out if name in new.drop]
    its = columns.to_leave_out(said, choice.names)
    could = (*new.drop, new.split_by, choice.split_by)
    out += [name for name in its if name in could and name not in out]
    kept = [*choice.kept, *columns.to_keep(said, choice.names)]
    if columns.keeps_all(said):
        # What is found later was not shown yet, and is kept too.
        kept += choice.names
    if new.target != choice.target:
        choice = columns.settled(choice, new.target, "", "you")
    else:
        kept += [name for name in choice.drop if name not in new.drop]
    kept = [name for name in dict.fromkeys(kept) if name not in (*new.drop, *out)]
    return dataclasses.replace(
        choice,
        drop=tuple(dict.fromkeys((*new.drop, *out))),
        labels_as=new.labels_as,
        split_by=new.split_by,
        kept=tuple(kept),
        out=tuple(out),
    )


def _so_already(choice: Choice, said: str, answer: str | None) -> Choice:
    """The choice with what a line says to keep and to leave out where that is so already, the
    very same one for any other line. ``answer``: what was said back to it."""
    if answer is None or not answer.endswith(" already."):
        return choice
    now = _as_asked(choice, None, said)
    same = {*now.kept} == {*choice.kept} and {*now.out} == {*choice.out}
    return choice if same else now


def _ask_which(choice: Choice, cannot: Callable[[Choice], str], offer: str) -> Choice:
    """The question in front, about a column that code is not sure of. A yes or the name of
    another column ends it, and a line about the others has it asked again. ``offer``: a line
    on what an earlier run predicted."""
    from iterate.core import columns

    asked: Choice | None = None
    before: list[Choice] = []
    while True:
        if asked != choice:
            why = f"{choice.target}: {choice.why}" if choice.why else choice.target
            console.print()
            _say(f"I would predict {why}{'' if why.endswith('.') else '.'}")
            _say(offer)
            asked = choice
            _forget_typed_ahead()
        said = _a_line("Enter for yes, no to stop, or type another column", empty=True)
        word = re.sub(r"[\s,]+please$", "", said.strip(" .!").lower())
        if word in _NO:
            raise typer.Exit(code=1)
        if _is_undo(said):
            was = before.pop() if before else None
            back = "" if was is None else _changed(choice, was)
            none = "There is nothing to undo." if was is None else _TAKEN_BACK
            _say(f"Noted: {back}." if back else none)
            _forget_typed_ahead()
            choice = was or choice
            continue
        said = "" if word in _YES else said
        new = columns.pick(said, _Columns(choice, cannot).to_read() if said else choice)
        if isinstance(new, str):
            _say(new)
            _forget_typed_ahead()
            now = _so_already(choice, said, new)
            if now is not choice:
                before.append(choice)
            choice = now
            continue
        now = _as_asked(choice, new, said)
        if why := cannot(now):
            what = _wished(choice, now) or f"predict {now.target}"
            _say(f"I cannot {what}: {why.rstrip('.')}. Type another column, or no to stop.")
            _forget_typed_ahead()
            continue
        unread = _not_read(said, choice)
        if now == choice or now.target != choice.target:
            _say(unread.removeprefix(". "))
            return now
        _say(f"Noted: {_changed(choice, now)}{unread or '.'}")
        before.append(choice)
        choice = now


def _yes_to_columns(now: _Columns, task: str, kept: _Kept | None = None) -> _Columns:
    """The question where the usual one does not come, or comes too late: nothing that the run
    proposed starts or installs anything without a yes. ``kept``: the evals it goes with. The
    columns come back with what was typed before the yes."""
    from iterate.core import columns

    rows = columns.lines(now.choice, asks=True, task=task, cannot=now.refuses)
    rows[1][1].extend([*now.notes(now.choice), *now.noticed])
    _show_screen("What this run predicts", rows)
    console.print()
    _forget_typed_ahead()
    while True:
        said = _a_line("yes to start, no to stop, or type a change of the columns")
        word = said.strip(" .!").lower()
        if word in _YES:
            return now
        if word in _NO:
            raise typer.Exit(code=1)
        if now.as_it_was is not None and _is_undo(said):
            now = now.as_it_was[0]
            _say(_TAKEN_BACK)
            _forget_typed_ahead()
            continue
        if now.before is not None and _is_undo(said):
            _dim(_starting_over(now.choice, now.before[0].choice))
            raise _Anew(*now.before)
        new = _typed_change(now, said, {}, task)
        if isinstance(new, _Columns):
            _dim(f"{_starting_over(now.choice, new.choice)}{_not_read(said, now.choice)}")
            raise _Anew(dataclasses.replace(new, before=(now, kept)))
        other = now.choice.another(now.refuses)
        ways = f"yes, no or: predict {other}" if other else "yes or no"
        _say(new or f"I could not read that. Type {ways}")
        _forget_typed_ahead()
        now = now.told(said, new)


def _changed(old: Choice, new: Choice) -> str:
    """What is other in the new choice."""
    split, anew = "", dict[str, str]()
    if new.split_by != old.split_by:
        # Those that gave the answer away are looked for again, and mostly found.
        split, anew = f"split by {_unbroken(new.split_by) or _SINGLE_ROWS}", dict(old.away or ())
    out = [name for name in new.drop if name not in old.unseen]
    back = [name for name in old.drop if name not in (*new.unseen, *anew)]
    each = [f"without {_listed(out)}" if out else "", f"with {_listed(back)}" if back else ""]
    if new.target != old.target:
        each = [f"the run predicts {new.target} now"]
    elif new.labels_as != old.labels_as:
        how = "numbers" if new.labels_as == "numbers" else "labels"
        each = [f"{new.target} is read as {how}"]
    return " and ".join(filter(None, [split, *each]))


def _starting_over(old: Choice, new: Choice, *, gone: str = "") -> str:
    """The line before a run starts over. ``gone``: what becomes of its evals."""
    return f"starting over: {_changed(old, new)}{gone}"


def _not_read(said: str, choice: Choice) -> str:
    """What to say of the words behind a change of the columns that pass for its reason."""
    from iterate.core import columns

    why = columns.reason(said, choice.names)
    way = "If it is about how tries are judged, type it alone"
    return f". The rest of your line was not read: {why}. {way}" if why else ""


def _stop_with_commands(
    ctx: typer.Context,
    now: _Columns,
    out: Sequence[str],
    typed: tuple[str, ...] | None,
    kept: LastRun | None,
    note: Callable[[], str],
    *,
    data: Path | str | None,
    split_by: str,
) -> NoReturn:
    """End a run that has nobody to ask which column it should predict. ``out``: what it would
    propose to leave out. ``typed``: what --drop named. ``kept``: what an earlier run predicted
    and left out, after a yes. ``note``: what else the line says. ``split_by``: the column that
    earlier run was split by, "" where the command says how."""
    from iterate.core import columns

    choice = now.choice
    commands: dict[str, str] = {}
    others = [name for name in choice.others if name not in (typed or ())]
    each = [choice.target, *others[: columns.TRIED]]
    for one in each:
        new = dataclasses.replace(choice, target=one, drop=typed or ())
        if typed is None and kept is not None and kept[1] == one:
            as_then = dataclasses.replace(new, drop=kept[2])
            new = new if now.cannot(as_then) else as_then
        if now.cannot(new):
            continue
        flags: dict[str, Any] = {"drop": [_NO_COLUMN] if typed == () else new.drop}
        if split_by and not now.cannot(dataclasses.replace(new, split_by=split_by)):
            flags["split_by"] = split_by
        commands[one] = _typed_again(ctx, data, target=one, **flags)
        if len(commands) == _COMMANDS:
            break
    more = len(others) > columns.TRIED
    if not commands:
        way = ". Another one can still be named with --target" if more else ""
        why = f"{choice.target} cannot be predicted: {now.cannot(choice)}"
        raise typer.BadParameter(f"no --target was given, and {why}{way}")
    lines = []
    if more or len(each) > len(commands) == _COMMANDS:
        lines.append("or the same with another column behind --target")
    if choice.target not in commands:
        lines.append(f"{choice.target} cannot be predicted: {now.cannot(choice)}")
    elif out and typed is None and (kept is None or kept[1] != choice.target):
        said, how = _to_leave_out(choice, out)
        lines.append(f"For --target {for_a_shell(choice.target)}, better left out: {said}. {how}")
    head = "No --target was given, so no run was started. Type the one you mean:"
    _stop_and_say_what_to_type(ctx, head, [*commands.values()], *lines, note())


def _stop_and_say_what_to_type(
    ctx: typer.Context, head: str, commands: Sequence[str], *lines: str
) -> NoReturn:
    """End a run that cannot start as it was typed, with the commands that can."""
    console.print()
    _say(head)
    for command in commands:
        console.print(f"  {command}", soft_wrap=True, highlight=False, markup=False)
    for line in lines:
        _say(line)
    if hidden := [flag for flag, is_one in _hidden(ctx) if is_one]:
        _say(f"Not shown above, so type it again: {', '.join(hidden)}")
    raise typer.Exit(code=2)


def _hidden(ctx: typer.Context) -> Iterator[tuple[str, bool]]:
    """The flags whose value is a secret, and whether this command has it."""
    from iterate.llm import factory

    yield "--api-key", bool(ctx.params.get("api_key"))
    for name in ("base_url", "target_base_url"):
        url = str(ctx.params.get(name) or "")
        yield f"--{name.replace('_', '-')}", factory.shown(url).rstrip("/") != url.rstrip("/")


def _typed_again(ctx: typer.Context, data: Path | str | None, *, said: str = "", **new: Any) -> str:
    """The command as it was typed, with these flags in the place of the sentence, or with the
    sentence where that is ``said``."""
    hidden = {flag for flag, value in _hidden(ctx) if value}
    words = ["iterate", "run", *filter(None, [said])]
    if data is not None:
        words += ["--data", str(data)]
    for param in ctx.command.params:
        name = str(param.name)
        value = ctx.params.get(name)
        typed = getattr(ctx.get_parameter_source(name), "name", "") == "COMMANDLINE"
        if not typed or value is None or name in (*new, "words", "data") or param.opts[0] in hidden:
            continue
        if isinstance(value, bool):
            words.append((param.opts if value else param.secondary_opts)[0])
            continue
        for one in value if isinstance(value, (list, tuple)) else [value]:
            words += [param.opts[0], str(one)]
    for name, value in new.items():
        for one in [value] if isinstance(value, str) else value:
            words += [f"--{name.replace('_', '-')}", str(one)]
    return " ".join(map(for_a_shell, words))


@contextlib.contextmanager
def _no_run_is_said(passes: _Passes) -> Iterator[None]:
    """Where a question ends in no run: what the Eval Builder's calls came to."""
    try:
        yield
    except (typer.Exit, typer.Abort, KeyboardInterrupt):
        # A key held down sends more of them, which would cut the way out.
        with contextlib.suppress(ValueError):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        if passes.builder is not None:
            passes.builder.no_run()
        raise


# How long the look at the data may take before a line says what the run is doing.
_SLOW_LOOK = 3.0
_NO_RUN = "no run started"


def _settle_evals(
    dataset: Any,
    *,
    metric: str | None,
    average: str | None,
    yes: bool,
    memory: Path | None,
    builder: _Builder | None = None,
    task: str | None = None,
    photos: str | None = None,
    columns: _Columns | None = None,
    files: Sequence[Path] = (),
    kaggle: tuple[str, str] = ("", ""),
    kept: _Kept | None = None,
    agreed: Callable[[_Columns], None] = lambda _: None,
) -> Judge | None:
    """How every try will be judged, settled before the first one. On a terminal the user says
    yes, no or a change, as often as they like; a script reads the same screen and starts.
    ``memory``: where an earlier run on the same rows left its evals, None for a fresh start.
    ``task``: what a prompt run asks for each row. ``photos``: the name of a photo run's folder.
    ``columns``: what it predicts and leaves out, None on a folder. ``files``: the user's own.
    ``kaggle``: how the competition that they come from is judged, as ``_on_kaggle`` takes it.
    ``kept``: the evals of the question that a run started over from. ``agreed``: gets the columns
    with all that was typed about them before the yes.
    None where they cannot be worked out: the run then goes on by its main score alone."""
    from iterate.core import noticed
    from iterate.core import setup as run_setup_mod
    from iterate.core.columns import still_in

    terminal = _stdin_owns_tty() and sys.stdout.isatty()
    try:
        pause = _first_evals(
            dataset,
            metric=metric,
            average=average,
            memory=memory,
            builder=builder,
            task=task,
            photos=photos,
            kept=kept,
        )
        asks = terminal and not yes
        if columns is not None:
            choice, cannot = columns.choice, columns.cannot
            told = {*dict(choice.away or ()), *choice.kept} if columns.gives_away else None
            its = noticed.lines(
                pause.judge.look,
                files,
                pause.now.evals.main,
                asks=asks,
                told=told,
                can_split=lambda name: not cannot(dataclasses.replace(choice, split_by=name)),
            )
            columns = dataclasses.replace(columns, noticed=(*columns.noticed, *its))
            for line in () if asks else its:
                _in_one_piece(line)
        pause.columns, pause.kaggle = columns, kaggle
        pause.show(asks=asks, typing=terminal, yes=yes)
    except typer.BadParameter:
        raise
    except Exception as exc:
        logging.getLogger(__name__).debug("evals", exc_info=True)
        _dim(
            f"the evals could not be worked out ({type(exc).__name__}: {exc}), so only the main "
            "score decides in this run"
        )
        if task is None and photos is None:
            try:
                run_setup_mod.check_label(metric, dataset, average=average, table=True)
            except ValueError as refused:
                raise typer.BadParameter(f"--metric: {refused}") from None
        if columns is not None and terminal and not yes:
            if not columns.settled:
                agreed(_yes_to_columns(columns, dataset.task))
            elif left := columns.untold():
                # No question comes, so there is nobody to type to.
                _in_one_piece(still_in(columns.choice, left, asks=False), "yellow")
        return None
    # Outside the guard above: once the question is on the screen, only a yes starts the run.
    if terminal and not yes:
        pause.ask()
        if pause.columns is not None:
            agreed(pause.columns)
    return pause.judge


def _first_evals(
    dataset: Any,
    *,
    metric: str | None,
    average: str | None,
    memory: Path | None,
    builder: _Builder | None,
    task: str | None = None,
    photos: str | None = None,
    kept: _Kept | None = None,
) -> _Pause:
    """What the first screen shows: the evals of the question a run started over from, those of
    an earlier run on these rows, else the Eval Builder's, else code's."""
    from iterate.adapters.data.tabular import train_fingerprint
    from iterate.core import evals as ev
    from iterate.core.memory import saved_evals

    rows = len(dataset.train_target)
    what = f"{rows:,} training {'rows' if photos is None else 'photos'}"
    whose = "your" if photos is None else "the labels of your"
    _dim(f"looking at {whose} {what} to work out how every try will be judged")
    slow = threading.Timer(_SLOW_LOOK, _dim, ("a big file can take a few minutes",))
    slow.daemon = True
    slow.start()
    began = time.monotonic()
    try:
        if task is None and photos is None:
            look = ev.look_at(dataset, average)
        else:
            look = ev.look_by_names(dataset, average, asked=task, photos=photos)
    finally:
        slow.cancel()
        slow.join()
    took = time.monotonic() - began
    asked = len(look.first.rows) if look.first is not None else rows
    some = f"a random {asked:,} of " if asked < rows else ""
    if look.by_names:
        some = "the labels of " if task is None else "your task and "
    by_code = f"worked out by code in {max(1, took):.0f} s from {some}{what}"
    code = _Shown(ev.by_code(look, metric), by_code, by_code)
    # A table, a photo run and each task of a prompt run have evals of their own on the same rows.
    kind = ["photos"] if photos is not None else []
    kind += [] if task is None else ["prompt", str(look.asked)]
    kept_for = " | ".join(
        (train_fingerprint(dataset), look.target, dataset.task, metric or "", average or "", *kind)
    )
    if kept is not None:
        try:
            mine = _relaid(kept.now, code, look)
            first = None if kept.fresh is None else _relaid(kept.fresh, code, look)
            back = [_relaid(shown, code, look) for shown in kept.before]
        except Exception:
            logging.getLogger(__name__).debug("the evals of the question before", exc_info=True)
            _dim("the evals could not be taken along, so they are worked out anew")
        else:
            if builder is not None:
                builder.cells = kept.cells
                builder = builder if builder.can_read(look) else None
            judge = ev.Judge(mine.evals, look, kept_for=kept_for)
            return _Pause(judge, mine, first, code, builder, back)
    saved: Evals | None = None
    now: _Shown | None = None
    day = ""
    if memory is not None and (earlier := saved_evals(memory, kept_for)) is not None:
        when = earlier[0].astimezone()
        day = f"{when:%b} {when.day}"
        try:
            saved = ev.without_kinds(ev.Evals.read(earlier[1]), look)
            now = _came_back(saved, code, look, day)
        except Exception as exc:
            saved = now = None
            _dim(f"the evals of your last run here could not be read ({exc}), so these are new")
    asks = builder is not None and builder.can_ask(look, code.evals)
    if builder is not None and now is None and (why := builder.too_many_labels(look)):
        _dim(why)
    if builder is not None and not builder.can_read(look):
        builder = None
    fresh: _Shown | None = code
    if saved is not None and saved.writer:
        fresh = None
    elif builder is not None and asks:
        fresh = wrote = builder.write(look, code.evals, None if saved is None else saved.notes)
        if wrote is not None:
            now = None
            if saved is not None and (yours := ev.again(saved, wrote.evals, look)) != wrote.evals:
                now = _Shown(yours, wrote.head, f"{wrote.head}, with your changes of {day}")
    now = now or fresh or code
    return _Pause(ev.Judge(now.evals, look, kept_for=kept_for), now, fresh, code, builder)


def _relaid(shown: _Shown, code: _Shown, look: Look) -> _Shown:
    """The evals of a screen for the same question on other columns. Those that code wrote are
    what it writes now."""
    from iterate.core import evals as ev

    if shown.evals.by == "code":
        return code
    evals = ev.again(shown.evals, code.evals, look)
    ev.lines(evals, look)
    return shown._replace(evals=evals)


def _came_back(saved: Evals, code: _Shown, look: Look, day: str) -> _Shown | None:
    """The evals of an earlier run on these rows, None where they are what code wrote then and
    would write otherwise now."""
    from iterate.core import evals as ev

    evals = ev.again(saved, code.evals, look)
    if saved.by == "code" and saved != code.evals:
        return None
    head = first = f"as in your run of {day}"
    if saved.writer:
        name, yours = f"by the Eval Builder ({saved.writer})", " with your changes"
        head = f"{name}{yours if saved.by == 'you' else ''}, {first}"
        first = f"{name}, {first}"
    elif [group.on for group in evals.groups] != [group.on for group in saved.groups]:
        head, first = f"worked out by code, with your changes of {day}", code.head
    return _Shown(evals, first, head)


class _Shown(NamedTuple):
    """Evals on the screen, the head they have without a change of the user's, and the head the
    screen has."""

    evals: Evals
    first: str
    head: str


@dataclass
class _Pause:
    """The question before the first try. What the user types there changes the evals of
    ``judge``, until they say yes."""

    judge: Judge
    now: _Shown
    # What a start over brings back. None where the Eval Builder is asked for it: it wrote these
    # in an earlier run, or had no answer in this one.
    fresh: _Shown | None
    code: _Shown
    builder: _Builder | None = None
    before: list[_Shown] = field(default_factory=list)
    # What a label means, typed while the agent weighed another one. It is read next.
    ahead: list[str] = field(default_factory=list)
    # None on a folder, whose labels were found by the link.
    columns: _Columns | None = None
    kaggle: tuple[str, str] = ("", "")

    def show(self, *, asks: bool, typing: bool, yes: bool) -> None:
        """The first screen. ``asks``: a question follows. ``typing``: a line can be typed
        while the run goes. ``yes``: the yes came with the command."""
        from iterate.core import evals as ev

        evals, look = self.now.evals, self.judge.look
        if asks:
            if self.columns is not None and self.columns.choice.columns:
                _show_screen("What this run predicts", self.columns.lines(look))
            _show_evals(self.now.head, self._rows(evals))
            return
        _show_evals(self.now.head, ev.lines_unasked(evals, look, typing=typing))
        says = "Nobody can be asked here, so the run starts. At a terminal it waits for your yes."
        if yes:
            says = "--yes starts the run as it stands. At a terminal, leave it out to change that."
        console.print()
        for line in _on_kaggle(self.kaggle, evals, look, asks=False):
            _in_one_piece(line)
        _dim(says)

    def _rows(self, evals: Evals) -> _Rows:
        """The screen above the question."""
        from iterate.core import evals as ev

        look = self.judge.look
        told = [f"{line}." for line in _on_kaggle(self.kaggle, evals, look, asks=True)]
        return [*ev.lines(evals, look), *([("kaggle", told)] if told else [])]

    def ask(self) -> None:
        """Ask until the user says yes. A line that cannot be read, or whose screen cannot be
        drawn, changes nothing and is asked for again."""
        console.print()
        _forget_typed_ahead()
        while True:
            try:
                if self.ahead:
                    _say(f"Typed before: {self.ahead[0]}")
                    said = self.ahead.pop(0)
                else:
                    said = _a_line("yes to start, no to stop, or type a change (--yes skips this)")
            except UnicodeError as exc:
                _not_done(exc)
                continue
            try:
                answer = self._answer(said)
            except typer.BadParameter:
                raise  # no model is left to run the loop
            except Exception as exc:
                _not_done(exc)
                continue
            # Behind the guard, which would take it for something that broke.
            if isinstance(answer, _Anew):
                raise answer
            if answer is False:
                raise typer.Exit(code=1)
            if answer is True:
                return

    def _answer(self, said: str) -> bool | _Anew | None:
        """True to start, False to stop, None after any other line. A line about the columns has
        the run start over."""
        from iterate.core import evals as ev

        last, look = self.before[-1] if self.before else None, self.judge.look
        if self.columns is not None and self.columns.choice.columns:
            as_it_was, changes = self.columns.as_it_was or (None, 0)
            if as_it_was is not None and changes == len(self.before) and _is_undo(said):
                self.columns = as_it_was
                _say(_TAKEN_BACK)
                return None
            if last is None and self.columns.before is not None and _is_undo(said):
                old, kept = self.columns.before
                _dim(_starting_over(self.columns.choice, old.choice))
                return _Anew(old, kept)
            new = _typed_change(self.columns, said, self._watched(), look.dataset.task)
            if isinstance(new, str):
                _say(new)
                _forget_typed_ahead()
                self.columns = self.columns.told(said, new, len(self.before))
                return None
            if new is not None:
                return self._anew(new, _not_read(said, self.columns.choice))
        answer = ev.read_reply(
            said,
            self.now.evals,
            look,
            fresh=None if self.fresh is None else self.fresh.evals,
            before=None if last is None else last.evals,
            undo=self._undoes_columns(),
        )
        if isinstance(answer, bool):
            return answer
        # A start over can give the very evals an undo would.
        if last is not None and _is_undo(said):
            self._show(last)
            del self.before[-2:]
            return None
        if self.fresh is not None and answer is self.fresh.evals:
            self._show(self.fresh)
            return None
        told, by_a_model = "", answer is None or isinstance(answer, ev.Ask)
        if isinstance(answer, ev.Ask) and answer.kind == "afresh":
            if self.builder is not None and self._can_ask():
                self.fresh = self.builder.write(look, self.code.evals)
                _forget_typed_ahead()
            self._show(self.fresh or self.code)
            return None
        if isinstance(answer, ev.Ask):
            answer = self._weighed(self.now.evals, answer.words)
        elif answer is None:
            answer, told = self._own_words(said)
        if (
            isinstance(answer, ev.Evals)
            # Of several typed in a row the last one has them all weighed.
            and not self.ahead
            and ev.meaning_typed(self.now.evals, answer, look)
            and (look.pair is not None or self._can_ask())
        ):
            again = self._weighed(answer)
            if isinstance(again, ev.Evals):
                answer, by_a_model = again, True
            else:
                told = again
        if answer == self.now.evals and not by_a_model:
            answer = ev.CHANGES_NOTHING
        if isinstance(answer, ev.Evals):
            if by_a_model:
                _say(ev.read_back(self.now.evals, answer, look))
            _say(told)
            first = self.now.first
            self._show(_Shown(answer, first, f"{first}, with your changes"))
        else:
            _say(answer)
            _say(self._of_the_columns(said, listed="I can read: " in str(answer)))
            # A yes pasted behind a line that changed nothing was typed for the change.
            _forget_typed_ahead()
        return None

    def _undoes_columns(self) -> bool:
        return self.columns is not None and self.columns.before is not None

    def _anew(self, new: _Columns, unread: str) -> _Anew:
        """The run with these columns. The evals stay where they are about the same labels on the
        same rows and no rule stands on a column that goes. ``unread``: words of the line that
        count for nothing."""
        assert self.columns is not None
        was, now = self.columns.choice, new.choice
        cells = None if self.builder is None else self.builder.cells
        kept = _Kept(self.now, self.fresh, cells, tuple(self.before))
        lost = sorted({*now.drop} & {*self._watched()})
        gone = ""
        before, after = ((x.target, x.labels_as, x.split_by) for x in (was, now))
        if before != after:
            gone = ", so how every try is judged is worked out anew"
        elif lost:
            gone = f". A group or a bar stands on {lost[0]}, so how every try is judged is worked out anew"
        if gone and self.now.evals.by == "you":
            gone += ", without what you typed about it"
        along = None if gone else kept.without({*now.drop} - {*was.drop}, self.judge.look)
        _dim(f"{_starting_over(was, now, gone=gone)}{unread}")
        return _Anew(dataclasses.replace(new, before=(self.columns, kept)), along)

    def _of_the_columns(self, said: str, *, listed: bool) -> str:
        """What to type about the columns, behind an answer that changed nothing: where the line
        names one, and where the answer lists the lines that can be read."""
        from iterate.core import columns

        if self.columns is None:
            return ""
        choice = self.columns.choice
        used = [name for name in choice.names if name not in (choice.target, *choice.unseen)]
        if listed:
            other = choice.another(self.columns.refuses)
            each = [("predict", other), ("leave out", used[0] if len(used) > 1 else "")]
            back = [name for name in choice.drop if name != choice.split_by]
            each.append(("keep", back[0] if back else ""))
            each.append(("split by", _SINGLE_ROWS if choice.split_by else ""))
            can = ", ".join(f"{verb} {name}" for verb, name in each if name)
            return f"Of the columns: {can}." if can else ""
        if not (names := columns.mentioned(said, used)):
            return ""
        name = names[0]
        predict = "" if self.columns.refuses(name) else f"   to predict it: predict {name}"
        return f"To leave a column out of the run, type: leave out {name}{predict}"

    def _watched(self) -> dict[str, int]:
        """The columns that a group or a bar stands on, each with the number of the group."""
        evals = self.now.evals
        found: dict[str, int] = {}
        for on in (*(group.on for group in evals.groups), *(bar.on for bar in evals.bars)):
            for column in self.judge.look.columns(on[0]):
                found.setdefault(column, evals.number(on))
        return found

    def _show(self, new: _Shown) -> None:
        _show_evals(new.head, self._rows(new.evals))
        console.print()
        self.before.append(self.now)
        self.now, self.judge.evals = new, new.evals

    def _can_ask(self) -> bool:
        return self.builder is not None and self.builder.can_ask(self.judge.look, self.code.evals)

    def _weighed(self, evals: Evals, use: str = "") -> Evals | str:
        """The evals with the worse mistake, or the label that must not be missed, weighed again,
        by what the user said they use the answers for or by what a label means, or the line that
        says why it was not."""
        from iterate.core import evals as ev

        if self.builder is None:
            return ev.unasked(self.judge.look) if use else ""
        try:
            return self.builder.weigh(evals, self.judge.look, use)
        except Exception as exc:
            why = _stopped(exc)
            stays = "The bars stay." if self.judge.look.pair is None else "The main score stays."
            return ev.unasked(self.judge.look, why) if use else f"{why} {stays}"
        finally:
            self.ahead += _forget_typed_ahead(self._is_a_meaning)

    def _is_a_meaning(self, said: str) -> bool:
        from iterate.core import evals as ev

        now, look = self.now.evals, self.judge.look
        with contextlib.suppress(Exception):
            answer = ev.read_reply(said, now, look)
            return isinstance(answer, ev.Evals) and ev.meaning_typed(now, answer, look)
        return False

    def _own_words(self, said: str) -> tuple[Evals | str, str]:
        """What the Eval Builder reads in words code cannot read, with what it says to them."""
        from iterate.core import evals as ev

        why = ""
        if self.builder is not None:
            try:
                reading = self.builder.read(said, self.now.evals, self.judge.look, quiet=False)
            except Exception as exc:
                why = _stopped(exc)
            else:
                if reading.evals is not None:
                    return reading.evals, reading.said
                if reading.read:
                    way = ""
                    if reading.on_a_mistake:
                        way = ev.of_the_mistakes(self.now.evals, self.judge.look)
                    return f"{reading.said} {way}".strip(), ""
                why = reading.said
            finally:
                _forget_typed_ahead()
        undo = bool(self.before) or self._undoes_columns()
        return ev.can_read(self.now.evals, self.judge.look, said, undo=undo, why=why), ""


_TAKEN_BACK = "Noted: your last line does not count."


def _is_undo(said: str) -> bool:
    return " ".join(said.split()).strip(" .!").lower() == "undo"


def _a_line(question: str, *, empty: bool = False) -> str:
    """What is typed behind a question. On a terminal its line editor is told the whole of it:
    an edit would land on a question it does not know of. ``empty``: whether Enter alone is an
    answer."""
    keyboard = sys.__stdin__
    real = keyboard is not None and keyboard is sys.stdin and keyboard.isatty()
    if not (real and sys.stdout.isatty()):
        nothing: dict[str, Any] = {"default": "", "show_default": False} if empty else {}
        return str(typer.prompt(question, prompt_suffix=": ", **nothing))
    # Without it an arrow key is typed into the answer, and a Mac takes no line of more than
    # 1,023 letters.
    with contextlib.suppress(ImportError):
        import readline  # noqa: F401
    try:
        while not (said := input(f"{question}: ")) and not empty:
            pass
    except (KeyboardInterrupt, EOFError):
        raise typer.Abort from None
    return said


def _say(line: str) -> None:
    if line:
        console.print(_unbroken(line), highlight=False, markup=False)


def _unbroken(line: str) -> str:
    """The line with no break, no tab and no other sign in it that a terminal obeys: a column's
    name can hold one."""
    return harmless(re.sub(r"\s*[\r\n\t\v\f]\s*", " ", line))


def _stopped(exc: Exception) -> str:
    """Why the Eval Builder has no answer, as a sentence."""
    from iterate.core.eval_builder import Stopped

    logging.getLogger(__name__).debug("eval builder", exc_info=True)
    why = str(exc) if isinstance(exc, Stopped) else f"{type(exc).__name__}: {exc}"
    return f"The Eval Builder stopped ({why})."


def _forget_typed_ahead(counts: Callable[[str], bool] = lambda _: False) -> list[str]:
    """Drop what was typed before the question was there: an early yes answers nothing. A line
    that was finished is named, or given back where it ``counts`` all the same."""
    kept: list[str] = []
    with contextlib.suppress(Exception):
        import select
        import termios

        typed, waits = b"", sys.stdin.fileno()
        # A terminal hands over finished lines only, so no read waits for the end of one.
        while os.isatty(waits) and select.select([waits], [], [], 0)[0]:
            if not (more := os.read(waits, 4096)):
                break
            typed += more
        termios.tcflush(waits, termios.TCIFLUSH)
        for line in typed.decode(errors="replace").splitlines():
            if not (early := "".join(filter(str.isprintable, line)).strip()):
                continue
            if counts(early):
                kept.append(early)
            else:
                # A key of Kaggle that was pasted twice.
                what = "" if "KGAT_" in early else f": {early}"
                _say(f"Typed too early, so it does not count{what}")
    return kept


class _Builder:
    """The Eval Builder of one run: the model it asks, the Python it may run, and a line on
    the screen for each thing it does."""

    def __init__(
        self, client: Any, tally: OperatingTally, kernel: Callable[[], StatefulKernel] | None
    ) -> None:
        self._client, self._tally, self._kernel = client, tally, kernel
        # One for each job.
        self._agents: list[EvalBuilder] = []
        self.name = f"the Eval Builder ({client.model})"
        # What its Python ran, where its evals stand.
        self.cells: Cells | None = None

    def goes_on_from(self, before: _Builder) -> None:
        """Count on where the builder of this run's earlier questions stopped."""
        self._agents = before._agents

    def pick(self, line: str, columns: Sequence[Column]) -> tuple[str, str] | None:
        """The column it would predict and why, None where it cannot say."""
        _dim(f"asking {self.name} which column to predict")
        agent = self._agent()
        found = agent.pick_target(line, columns)
        if found is None:
            self._refuse_a_silent_model(agent)
        return found

    def _refuse_a_silent_model(self, agent: EvalBuilder, why: str = "") -> None:
        """End the run where the model that runs the loop answers nothing at all."""
        from iterate.core.operating import silent

        if self._tally.never_answered():
            agent.calls += 1
        if silent(self._client, self._tally):
            raise typer.BadParameter(
                f"{self._client.model} runs the loop and gave no answer, asked twice{why}. "
                "No run started. Name another model with --model, or put that right and start "
                "again"
            ) from None

    def can_ask(self, look: Look, code: Evals) -> bool:
        from iterate.core import eval_builder

        return eval_builder.can_ask(look, code)

    def can_read(self, look: Look) -> bool:
        from iterate.core import eval_builder

        return eval_builder.can_read(look)

    def too_many_labels(self, look: Look) -> str:
        """Why it is not asked about a run by names with this many labels, "" where they are not
        too many."""
        from iterate.core import eval_builder

        if not (look.by_names and eval_builder.too_many_labels(look)):
            return ""
        most = f"{self.name} is asked about {eval_builder.MOST_ASKED} at most"
        return f"there are {len(look.labels):,} labels, and {most}: these evals are code's"

    def write(self, look: Look, code: Evals, told: Notes | None = None) -> _Shown | None:
        """Its evals and the head over them, or None after a line on why code's stand."""
        from iterate.core import eval_builder
        from iterate.core import evals as ev
        from iterate.core.eval_cells import Cells

        _dim(f"asking {self.name} how every try should be judged. This can take 3 minutes.")
        cells = None if self._kernel is None else Cells(look, self._kernel)
        agent = self._agent(python=cells, say=lambda line: _dim(f"  {line}"))
        before = self._usd() or 0.0

        def cost() -> str:
            now = self._usd()
            return self._money(None if now is None else now - before)

        try:
            evals = agent.write(look, code, told)
            # A screen that cannot be drawn is no answer either.
            ev.lines(evals, look)
        except Exception as exc:
            logging.getLogger(__name__).debug("eval builder", exc_info=True)
            why = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, eval_builder.Stopped):
                why = str(exc)
            self._refuse_a_silent_model(agent, f" ({why})")
            _dim(
                f"the Eval Builder stopped after {agent.seconds:.0f} s, {_cost_calls(agent.calls)}, "
                f"{cost()} ({why}): these evals are code's"
            )
            return None
        finally:
            if cells is not None:
                cells.close()
        self.cells = cells
        took = f"{max(1, agent.seconds):.0f} s, {_cost_calls(agent.calls)}"
        head = f"by {self.name} in {took}, {cost()}"
        return _Shown(evals, head, head)

    def weigh(self, evals: Evals, look: Look, use: str) -> Evals:
        """The evals with the worse mistake weighed again."""
        _dim(f"{self.name} weighs that")
        return self._agent().decide(evals, look, use)

    def read(self, typed: str, evals: Evals, look: Look, *, quiet: bool = True) -> Reading:
        """What a line in the user's own words asks for. ``quiet``: while a run goes the screen
        is not ours."""
        if not quiet:
            _dim(f"{self.name} reads that")
        return self._agent().read(typed, evals, look)

    def _agent(self, **given: Any) -> EvalBuilder:
        from iterate.core.eval_builder import EvalBuilder

        self._agents.append(EvalBuilder(self._client, **given))
        return self._agents[-1]

    def reader(self, judge: Judge | None) -> Callable[[str, Evals, Look], Reading] | None:
        """What reads the user's own words while the run goes. It says why where it cannot."""
        from iterate.core.eval_words import Reading

        def read(typed: str, evals: Evals, look: Look) -> Reading:
            try:
                return self.read(typed, evals, look)
            except Exception as exc:
                return Reading(said=_stopped(exc), read=False)

        return read if judge is not None and self.can_read(judge.look) else None

    def looker(self, judge: Judge | None) -> Callable[[str, Evals, Look], str] | None:
        """What answers the Supervisor about the data while the run goes, "" where it cannot.
        None where the table has too few rows to test a group on."""
        from iterate.core import eval_builder

        say, before = logging.getLogger("iterate.core.eval_builder").info, list[str]()

        def look_again(question: str, evals: Evals, look: Look) -> str:
            say("%s looks at the data again. This can take 3 minutes.", self.name)
            try:
                agent = self._agent(say=lambda line: say("the Eval Builder %s", line))
                measured = agent.look_again(question, evals, look, before=before)
            except Exception as exc:
                say("%s", _stopped(exc))
                return ""
            before.extend(agent.tested)
            return measured

        return look_again if judge is not None and eval_builder.can_look(judge.look) else None

    def no_run(self) -> None:
        """What its calls came to, where no run starts that would keep the count. One that was
        cut off is counted too, for a provider may charge for it."""
        if not (sent := sum(agent.calls for agent in self._agents)):
            _dim(_NO_RUN)
            return
        counts = self._counts()
        lost = sent - (0 if counts is None else counts.calls)
        made, usd = f"The Eval Builder made {_cost_calls(sent)}", self._usd()
        cost = f", {self._money(usd)}"
        if lost > 0:
            made += ", with no answer" if lost == sent else f", {lost} of them with no answer"
            # Nobody tells what a call that was cut off came to.
            if self._tally.harness.price.state == "priced":
                cost = f", at least {self._money(usd)}" if usd else ""
        _dim(f"{_NO_RUN}. {made}{cost}")

    def _counts(self) -> CallCounts | None:
        from iterate.core.operating import EVAL_BUILDER

        return self._tally.by_role().get(EVAL_BUILDER)

    def _usd(self) -> float | None:
        counts = self._counts()
        return 0.0 if counts is None else counts.usd

    def _money(self, usd: float | None) -> str:
        return _cost_money(usd, self._tally.harness.price.state)


def _eval_builder(
    client: Any, tally: OperatingTally, *, protected: tuple[Path, ...] | None
) -> _Builder | None:
    """The agent that writes the evals of a run. ``protected``: what its Python may not open,
    None for no Python."""
    from iterate.adapters.compute.confine import Confinement
    from iterate.adapters.compute.kernel import LocalKernel
    from iterate.core import operating

    counted = operating.RoleClient(client, operating.EVAL_BUILDER, tally)
    if protected is None:
        return _Builder(counted, tally, None)
    return _Builder(
        counted, tally, lambda: LocalKernel(confinement=Confinement(protected=protected))
    )


def _study_told(look: Look) -> str:
    """What code's study of the training rows adds to the data summary of the agents."""
    from iterate.core.eval_builder import study_told

    try:
        return study_told(look)
    except Exception:  # the summary stands without it
        logging.getLogger(__name__).debug("the study is not told", exc_info=True)
        return ""


def _say_what_cells_open(*, cache: bool = False, images: Path | None = None) -> None:
    from iterate.adapters.compute import confine

    if confine.sandbox_available():
        console.print(
            "[dim]cells are confined: they open their own folder, "
            + ("the answer cache, " if cache else "")
            + (
                f"this run's images under {escape(_home_tilde(images))}, "
                if images is not None
                else ""
            )
            + f"and model weights under {escape(_home_tilde(confine.weights_dir()))}, "
            "nothing else of yours[/dim]"
        )
    else:
        console.print(
            "[dim]cells are NOT confined on this machine (no sandbox here yet): a "
            "cell can read any file you can. --compute e2b runs them isolated[/dim]"
        )


def _not_done(exc: Exception) -> None:
    """The answer to a line typed at the pause that something broke on."""
    logging.getLogger(__name__).debug("evals: a typed line", exc_info=True)
    console.print(
        f"I could not do that ({type(exc).__name__}: {exc}). Nothing changed.",
        highlight=False,
        markup=False,
    )


# The columns that the margin and the scroll bar of the full screen's log take.
_AROUND_THE_LOG = 4


def _show_evals(head: str, rows: _Rows) -> None:
    _show_screen(f"How every try will be judged      {head}", rows)


def _show_screen(title: str, rows: _Rows) -> None:
    console.print()
    console.print(title, style="bold", highlight=False, markup=False)
    console.print()
    for part in _screen_parts(rows, console.width):
        console.print(part)


def _screen_parts(rows: _Rows, width: int) -> Iterator[Table]:
    """Each line of a screen, beside its head where it is the first one under it."""
    from rich.cells import cell_len
    from rich.table import Table

    from iterate.core.evals import SEAMS, Row

    def fits(line: str) -> str:
        if cell_len(line) > width - 12:
            for seam in SEAMS:
                line = line.replace(seam, f"\n{seam.lstrip()}")
        return line

    for name, said in rows:
        lines = [
            Row(*map(_unbroken, x)) if isinstance(x, Row) else fits(_unbroken(x)) for x in said
        ]
        groups = [line for line in lines if isinstance(line, Row)]
        words = max((cell_len(group.words) for group in groups), default=0)
        # A column takes one place even where nothing stands in it.
        beside = max((cell_len(x.number) + (cell_len(x.counts) or 1) for x in groups), default=0)
        words = min(words, max(width - 12 - beside, 12))
        for number, line in enumerate(lines):
            table = Table.grid(padding=0)
            table.add_column(width=12)
            if isinstance(line, Row):
                table.add_column()
                table.add_column(width=words, overflow="fold")
                table.add_column(overflow="fold")
            else:
                table.add_column(ratio=1, overflow="fold")
            cells = line if isinstance(line, Row) else (line,)
            table.add_row(name if not number else "", *map(Text, cells))
            yield table


def _ask_the_start(
    judge: Judge,
    target: PromptTarget,
    dataset: Any,
    *,
    ledger: SpendLedger,
    plan: _TuningPlan,
    typing: bool,
    show: Callable[[str, _Rows], None],
) -> None:
    """Ask the starting prompt about the training records that every try ranks its prompts on,
    before the first of them, show what it gets wrong, and watch the kinds of text it fails on.
    Nobody is asked anything. A failure costs the run nothing but the line that says so."""
    from iterate.core import kinds
    from iterate.core.prompt_runtime import TuningBudgetSpent

    say = logging.getLogger(__name__).info
    try:
        chunks = target.training_chunks()
        # Of free text every answer is a label of its own, and there is nothing to count by.
        if judge.look.free_text or chunks.check < kinds.LEAST:
            return
        if (said := _answers_of_the_start(target, chunks, ledger, plan)) is None:
            return
        # The look has no row without a label.
        known = dataset.train_target.notna().to_numpy()
        before = known.cumsum() - 1
        places = [int(before[at]) if known[at] else -1 for at in chunks.places[: len(said)]]
        look = kinds.answered(judge.look, places, said)
        evals = kinds.watched(judge.evals, look)
        rows = kinds.lines(evals, look, typing=typing)
    except Exception as exc:
        # A stop that still stands here ends the run: the user's own, or the provider's.
        if (stop := ledger.stopped()) is not None and stop[0] == _STOPPED_BY_HAND:
            return
        logging.getLogger(__name__).debug("the starting prompt", exc_info=True)
        told = isinstance(exc, ValueError | TuningBudgetSpent)
        why = str(exc) if told else f"{type(exc).__name__}: {exc}"
        goes_on = ". The run goes on" if stop is None else ""
        say("evals: what the starting prompt gets wrong is not known (%s)%s", why, goes_on)
        return
    judge.look, judge.evals = look, evals
    many = len(look.first.rows) if look.first is not None else 0
    head = f"{target.model_under_test}, {many:,} training records"
    try:
        show(f"What the starting prompt gets wrong      {head}", rows)
    except Exception:  # a screen that cannot be drawn must not cost the run
        logging.getLogger(__name__).debug("the starting prompt", exc_info=True)


def _answers_of_the_start(
    target: PromptTarget, chunks: Chunks, ledger: SpendLedger, plan: _TuningPlan
) -> list[str] | None:
    """The starting prompt's answers on the base sample and the check rows, on the base sample
    alone where --tuning-budget does not carry both beside the first try, None where it carries
    neither. An answer the cache holds is free, and what is paid for here the tries find there."""
    from iterate.core.prompt_runtime import PassTooBig
    from iterate.core.tuning import pass_fits, small_money

    say = logging.getLogger(__name__).info
    prompt, cap = target.baseline_prompt, ledger.cap()
    each = ledger.average_call_usd()
    # The first try asks the base sample too, so that part is only asked earlier.
    first = plan.estimate.first_experiment_calls if plan.estimate is not None else 0
    first -= target.uncached_for(prompt, chunks.rows[: chunks.base])
    hold = max(first, 0) * (each or 0.0)
    for size in dict.fromkeys((chunks.check, chunks.base)):
        rows = chunks.rows[:size]
        calls = target.uncached_for(prompt, rows)
        room = ledger.reserve()
        if (
            calls
            and cap is not None
            and not pass_fits(ledger.spent(), room, calls, each or 0.0, cap - hold)
        ):
            continue
        if calls:
            money = f"about {small_money(calls * each)}" if each is not None else "no live price"
            left = chunks.check - size
            say(
                "evals: asking %s the starting prompt on %s training records, to see what it gets "
                "wrong: %s call%s, %s%s",
                *(target.model_under_test, f"{size:,}", f"{calls:,}", "" if calls == 1 else "s"),
                "no API fees" if plan.free else money,
                f". The tuning budget does not carry the next {left:,}" if left else "",
            )
        try:
            if cap is not None:
                ledger.set_cap(cap - hold, held_for="the first experiment")
            return target.chunk_answers(prompt, rows)
        except PassTooBig:
            continue
        finally:
            # Also lifts a stop that this pass alone met.
            if cap is not None:
                ledger.set_cap(cap)
    say(
        "evals: the tuning budget does not carry %s more training records beside the first try, so "
        "what the starting prompt gets wrong is not known",
        f"{chunks.base:,}",
    )
    return None


def _resolve_setup(
    *,
    dataset: Any,
    explicit: str | None,
    data_summary: str,
    client: Any,
    enabled: bool,
    family: str = "tabular",
    prompt: bool = False,
    average: str | None = None,
    settled: str | None = None,
) -> Any:
    """Decide the run's metric + starting model. Never raises: every failure path
    lands on the deterministic default, so the dial can only upgrade a working run.
    A prompt run is offered label metrics only, since it answers with no probabilities.
    With a ``settled`` metric the agent picks the starting model alone."""
    from iterate.core import setup as run_setup_mod
    from iterate.core.scoring import (
        CLASSIFICATION_METRICS,
        PROBA_METRICS,
        REGRESSION_METRICS,
        full_name,
        split_name,
    )
    from iterate.core.scoring import direction as metric_direction

    truth = dataset.test_target.astype(str) if prompt else dataset.test_target
    free_text = run_setup_mod.is_free_text(dataset)

    def named(resolved: Any) -> Any:
        name = full_name(resolved.metric, truth, average, free_text=free_text)
        return dataclasses.replace(resolved, metric=name)

    if explicit or not enabled:
        return named(run_setup_mod.resolve(dataset, explicit=explicit))

    from iterate.core.researcher import Researcher

    images = family == "vision"
    task = run_setup_mod.target_task(dataset)
    allowed = (
        run_setup_mod.offered_for_images(dataset)
        if images
        else sorted(
            (CLASSIFICATION_METRICS if task == "classification" else REGRESSION_METRICS)
            - (PROBA_METRICS if prompt else frozenset())
        )
    )
    towards = ""
    if settled is not None:
        allowed, towards = [split_name(settled)[0]], metric_direction(settled)
    try:
        findings = Researcher(
            client, metric=settled or "", direction=towards, family=family
        ).research(
            profile=data_summary,
            choose_setup=True,
            allowed_metrics=allowed,
            # The loop's own Researcher suggests techniques; this pass only picks a ruler.
            suggest=not images,
            allow_without_papers=images,
        )
        proposed = findings.setup
    except Exception:  # a specialist must never stop a run from starting
        proposed = None
    if settled is not None:
        return run_setup_mod.starting_from(dataset, settled, proposed)
    resolved = run_setup_mod.resolve(
        dataset, proposed=proposed, offered=allowed if images or prompt else None
    )
    if proposed is not None and not resolved.chosen_by_agent and resolved.why:
        logging.getLogger(__name__).info("setup: %s", resolved.why)
    return named(resolved)


def _default_baseline_model(metric: str) -> str:
    """Factory default per task. Mirrors the private mapping in adapters.models.registry."""
    from iterate.core.scoring import task_for_metric

    if task_for_metric(metric) == "classification":
        return "sklearn.ensemble.HistGradientBoostingClassifier"
    return "sklearn.ensemble.HistGradientBoostingRegressor"


def _prior_best(memory: Memory, target_name: str, task: str) -> Experiment | None:
    """The best estimator of the latest earlier run on this target that ran ``task`` and
    scored one, by that run's own metric, or None: a starting point this run re-measures
    on its own data. Only a spec try names an estimator; a run recorded before records
    were kept ran the task its best's metric scores. Runs are never weighed against each
    other, since each scored its own data."""
    from iterate.core.scoring import task_for_metric
    from iterate.core.supervisor import best_of_run

    for run in memory.earlier_runs(target_name):
        specs = [e for e in run.experiments if isinstance(e.candidate.changes.get("model"), str)]
        if (best := best_of_run(specs)) is None:
            continue
        assert best.result is not None
        assert best.result.metrics is not None
        if run.record is not None:
            ran = run.record.task
        else:
            try:
                ran = task_for_metric(best.result.metrics.primary)
            except ValueError:
                continue
        if ran == task:
            return best
    return None


def _file_names(given: Sequence[Path]) -> str:
    """The files of a run as the user named them, for memory."""
    return " + ".join(p.name for p in given)


def _run_record(
    given: Sequence[Path],
    dataset: Any,
    *,
    target: str,
    metric: str,
    direction: str,
    dropped: tuple[str, ...] | None = None,
    away: tuple[tuple[str, str], ...] | None = None,
    split_by: str | None = None,
) -> RunRecord:
    """What this run ran on, for memory: the files as the user named them, the training
    rows' fingerprint, the columns and the target, the task, the metric, the row counts, and
    the columns the user left out, those that give the answer away and the one the rows are
    split by, None where nobody was asked."""
    from iterate.adapters.data.kaggle import source_of
    from iterate.adapters.data.tabular import train_fingerprint
    from iterate.core.memory import RunRecord

    return RunRecord(
        data_file=_file_names(given),
        fingerprint=train_fingerprint(dataset),
        columns=tuple(str(c) for c in dataset.features),
        target=target,
        task=dataset.task,
        metric=metric,
        direction=direction,
        rows=dataset.n_train,
        holdout_rows=dataset.n_test,
        dropped=dropped,
        away=away,
        split_by=split_by,
        link=source_of(*given),
    )


def _check_baseline_divergence(
    *, reported: float, measured: float, threshold: float = 0.10
) -> None:
    if reported == 0:
        return
    divergence = abs(measured - reported) / abs(reported)
    if divergence > threshold:
        console.print(
            f"\n[yellow]warning:[/yellow] your reported baseline {reported:.4f} "
            f"differs from our re-measurement {measured:.4f} ({divergence:.1%} divergence). "
            f"Likely a feature/eval mismatch."
        )


def _save_best_model(
    target: ModelTarget,
    result: RunResult,
    metric: str,
    path: Path,
    *,
    leaders: Leaderboard | None = None,
    network: Path | None = None,
    serving: ServingProfile | None = None,
    int8: Int8Step | None = None,
    lost: list[str] | None = None,
    notebook: bool = True,
    dropped: Mapping[str, str] | None = None,
    split_by: str = "",
) -> Int8Outcome | None:
    """Persist the winning approach + a sidecar best.json.

    Spec winner → refit and pickle the fitted pipeline (joblib). Code winner →
    save the `train_and_predict` source (a code-gen winner returns predictions, not
    a pickled model — by design; see LIMITATIONS.md). The notebook deliverable
    (Day 6) turns that source into a runnable artifact. An image run passes `network`,
    where the loop left the winner's file, and it is moved to `path`; an int8 copy an
    earlier run left beside `path` goes first, unless it was made from another file still
    there. `serving` is the winner's serving profile, written into the sidecar beside the
    score. `int8` is the image run's int8 step, run
    once the network is delivered and best.json written, which the step then writes
    again with its block. A kill signal the step held back is sent again after that.
    A file that cannot be written is named in ``lost``, and the others still are.
    ``notebook`` is whether the run writes best.ipynb, which best.json stands in for.
    ``dropped``: the networks that could not be kept while the run went, and why.
    ``split_by``: the column whose rows were held back whole.
    Returns the step's outcome for the summary, or None when the step never ran.
    """
    from iterate.core.prices import _write_atomic

    best = result.best
    assert best is not None
    best_result = best.result
    assert best_result is not None
    spec = best.candidate.changes
    score = best_result.metrics.primary_value if best_result.metrics else None
    lost = [] if lost is None else lost
    sidecar = path.with_name("best.json")
    holds_code = "best.ipynb" if notebook else str(sidecar)

    model, params = spec.get("model"), spec.get("params", {})
    recipe: dict[str, Any] = {}
    submitted: dict[str, Any] = {}
    removed: list[str] = []
    load_hint = code_hint = ""
    if network is not None:
        from iterate.core import vision_levers as vl
        from iterate.deliver import int8 as int8_module
        from iterate.targets.dl import Recipe

        recipe = {"recipe": spec.get("recipe")}
        submitted = vl.recipe_of(best)
        settings = (
            {f.name for f in dataclasses.fields(Recipe)}
            | {k for keys in vl.MODEL_FIELDS.values() for k in keys}
        ) - {"backbone"}
        model = vl.model_name(submitted) or None
        params = {k: v for k, v in submitted.items() if k in settings}
        artifact = _written(
            lost,
            "the network was",
            saved_model.deliver,
            network,
            path,
            sha256=_recorded_network(best_result),
            before=lambda: removed.extend(
                int8_module.clear_stale(int8_module.copy_path(path), writing=path)
            ),
        )
        if "the network was" in lost:
            _dim(f"it is still at {network}")
        elif artifact is not None:
            load_hint = (
                f"load it: from iterate.vision import load; "
                f"load({str(path)!r}).predict([...image paths...])"
            )
        else:
            own = isinstance(spec.get("recipe"), dict) and spec["recipe"].get("model")
            why = (dropped or {}).get(_recorded_network(best_result) or "")
            load_hint = "no network was saved: " + (
                "the winner is the agent's own network, which this version does not save"
                if own
                else f"the winning try's could not be kept ({why})"
                if why
                else "the winning try left no network file"
            )
            code_hint = f"; {holds_code} holds the code that built it"
    elif spec.get("code"):
        # Code winner: the runnable artifact is best.ipynb (written by _write_notebooks);
        # a code-gen winner returns predictions, not a pickle — by design.
        artifact = None
        code_hint = f"the winning approach is in {holds_code}{' (runnable)' if notebook else ''}"
    else:
        artifact = _written(lost, "the model was", target.save_model, spec, path)
        load_hint = f"load it: joblib.load({str(path)!r}).predict(X)" if artifact else ""

    payload = {
        "run_id": result.run_id,
        "model": model,
        "params": params,
        **recipe,
        "code": spec.get("code"),
        "description": best.candidate.description + _by_the_harness(best),
        "rationale": best.candidate.rationale,
        "metric": metric,
        "score": score,
        **({"split_by": split_by} if split_by else {}),
        **(leaders.saved() if leaders is not None else {}),
        "artifact_path": str(artifact) if artifact else None,
        "serving": serving.model_dump() if serving is not None else None,
    }
    _written(lost, "best.json was", _write_atomic, sidecar, json.dumps(payload, indent=2))
    if not notebook and "best.json was" in lost:
        code_hint = ""
    if artifact is not None:
        console.print(f"\n[bold]saved best model[/bold] → {artifact}\n[dim]{load_hint}[/dim]")
    elif hint := load_hint + code_hint:
        console.print()
        _dim(hint)
    if network is None or artifact is None:
        return None

    if int8 is None:
        outcome = int8_module.off(tuple(removed))
    else:
        outcome = int8_module.make(
            artifact,
            submitted,
            step=int8,
            metric=metric,
            recorded=score,
            say=lambda line: console.print(line, style="dim", markup=False, highlight=False),
            removed=tuple(removed),
            record=lambda block: _written(
                lost,
                "best.json was",
                _write_atomic,
                sidecar,
                json.dumps({**payload, "int8": block}, indent=2),
            ),
        )
    if outcome.killed_by is not None:
        int8_module.resend(outcome.killed_by)
    return outcome


def _recorded_network(result: ExperimentResult) -> str | None:
    """The network digest in the try's recipe.json, `""` when it names none, and None
    when the try carries no recipe.json to check a file against."""
    from iterate.core import codegen

    recorded = result.artifacts.get(codegen.RECIPE_JSON)
    if recorded is None:
        return None
    try:
        return str(json.loads(recorded).get("model_sha256") or "")
    except (ValueError, AttributeError):
        return ""


def _can_win(experiment: Experiment) -> float | None:
    """The main score of a try that a typed line can still make the best, the higher the better.
    None for one no line lets win: with a leak, over the serving budget or without a score."""
    from iterate.core.critic import REJECTED

    if {REJECTED, "over_budget"} & {*experiment.candidate.changes}:
        return None
    return _scored(experiment.result)


def _bring_back(
    networks: saved_model.Networks | None, best: Experiment | None, run_dir: Path
) -> None:
    """The best's own network at best_model.pt, where the best has moved: a typed line can make
    an earlier try the best, or none. A line where it is not there any more."""
    if networks is None:
        return
    result = best.result if best is not None else None
    digest = (_recorded_network(result) if result is not None else "") or ""
    said = logging.getLogger(__name__).warning
    kept = run_dir / saved_model.BEST_MODEL
    try:
        there = networks.bring_back(kept, digest)
    except OSError as exc:
        said("the network of the best try did not reach %s: %s", kept, exc)
        return
    if best is not None and not there and (why := networks.dropped.get(digest)):
        line = "the network of try %d could not be kept (%s): only its code is left"
        said(line, best.iteration, why)


def _ignore_run_folder(runs_dir: Path) -> None:
    """Keep a run out of the user's git history. A run folder holds a copy of their
    train.csv, and the notebook needs it there; committing it is the user's call, not
    a side effect of running the agent.

    Written when iterate makes the folder, or into a `.iterate/` an earlier version
    left: a folder that is someone else's is never marked however many runs have
    happened, and a `.gitignore` already there is never rewritten, because a user who
    edits it means it."""
    folder = runs_dir.parent
    with contextlib.suppress(OSError):
        # Ownership is decided before the mkdir, so it cannot be read off a folder
        # this call just made; the name check is the upgrade case, a `.iterate/` from
        # a version that did not write the marker.
        ours = not folder.exists() or folder.name == ".iterate"
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / ".gitignore"
        if ours and not marker.exists():
            marker.write_text("*\n", encoding="utf-8")


def _absolute(path: Path | None) -> str:
    """A delivered notebook is opened from the run folder, not from the folder the run
    was started in, so the data path written into it has to read the same anywhere."""
    return str(path.resolve()) if path is not None else ""


def _came_from(*files: str | None) -> str:
    """The link that brought the data of a run, "" for the user's own. The rows of photos lie in a
    folder of the run, and its plan says where the photos were."""
    from iterate.adapters.data.kaggle import source_of
    from iterate.adapters.data.workspace import PLAN_JSON

    paths = [Path(one) for one in files if one]
    if paths and (plan := paths[0].with_name(PLAN_JSON)).is_file():
        # A file of that name can also be another program's.
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            paths = [Path(one) for one in json.loads(plan.read_text(encoding="utf-8"))["sources"]]
    return source_of(*paths)


def _render_experiment(
    exp: Experiment,
    *,
    is_best: bool,
    with_setup: bool = False,
    baseline_score: float | None,
    metric: str,
    data_path: str,
    holdout_path: str | None = None,
    target: str,
    leaderboard: list[Experiment] | None = None,
    data_task: str | None = None,
    drop: Sequence[str] = (),
    split: tuple[str, str] = ("", ""),
) -> Any:
    """Render ONE experiment to a notebook node — shared by the incremental
    per-iteration save and the end-of-run write, so both produce identical files.
    Cell-by-cell experiments carry their session ("cells"); render the real
    session. Spec / one-shot experiments render through the contract.

    `with_setup` is the notebook that gets the input files beside it, which is the
    only one meant to be run: the setup cell clears the folder it is run in, and a
    journey notebook under `notebooks/` would clear the run folder instead. It is
    not `is_best`, because the winner also gets a journey copy under `notebooks/`.

    `split` is the column whose rows were held back whole, and what a screen calls that."""
    from iterate.core import codegen
    from iterate.deliver.notebook import build_notebook, build_session_notebook

    cells = exp.candidate.changes.get("cells")
    pair = exp.candidate.changes.get("pair")
    switch = exp.candidate.changes.get("switch")
    switched: str | None = None
    if isinstance(switch, dict) and isinstance(prompt := exp.candidate.changes.get("prompt"), dict):
        # A switch ran no session: its notebook asks its prompt at its pair, whose answers
        # the switch left in the cache, so Run All beside its meta.json makes no call.
        cells = [
            _host_cell(codegen.prompt_session_preamble(_pair_line(pair, switch)), "preamble"),
            *(_host_cell(code, "agent") for code in codegen.switch_cells(prompt)),
        ]
        switched = _switch_words(switch)
    if isinstance(cells, list):
        score = exp.result.metrics.primary_value if exp.result and exp.result.metrics else None
        title = ("best: " if is_best else "") + exp.candidate.description
        if exp.candidate.changes.get("duplicate_submission"):
            note = (
                "this submission is byte-identical to an earlier experiment's — "
                "the score adds no new information beyond it"
            )
        elif exp.candidate.changes.get("lever_unmeasured"):
            note = (
                "the briefed change was not seen in the cells that ran, "
                "so the score may say nothing of the briefed idea"
            )
        else:
            note = None
        if told := exp.candidate.changes.get("failed_eval"):
            out = f"thrown out, so it could not win: it {told}"
            note = f"{out}; {note}" if note else out
        started_from = exp.candidate.changes.get("started_from")
        notebook = build_session_notebook(
            cells,
            title=title,
            metric=metric,
            score=score,
            baseline_score=baseline_score,
            hypothesis=exp.hypothesis,
            findings=exp.digest,
            honesty_note=note,
            # Image sessions only: the one family whose kernel keeps state of its own
            # between cells and between Run Alls.
            setup=(
                codegen.vision_notebook_setup(started_from)
                if with_setup and isinstance(started_from, dict)
                else None
            ),
            pair=str(pair.get("name") or "") if isinstance(pair, dict) else None,
            switch=switched,
            owner=split[1],
        )
    else:
        notebook = build_notebook(
            exp,
            data_path=data_path,
            holdout_path=holdout_path,
            target=target,
            metric=metric,
            baseline_score=baseline_score,
            is_best=is_best,
            leaderboard=leaderboard,
            task=data_task,
            drop=drop,
            split_by=split[0],
            owner=split[1],
        )
    if came_from := _came_from(data_path, holdout_path):
        notebook.cells[0].source += f"\n\n**Data:** <{came_from}>"
    return notebook


def _host_cell(code: str, source: str) -> dict[str, Any]:
    return {
        "code": code,
        "stdout": "",
        "error": None,
        "source": source,
        "outputs": [],
        "thinking": None,
    }


def _pair_line(pair: Any, switch: Mapping[str, Any]) -> str:
    """A switch notebook's opening line: the model, its settings, and the switch."""
    from iterate.core.call_settings import CallSettings

    found = pair if isinstance(pair, dict) else {}
    raw = found.get("settings")
    settings = (
        CallSettings.from_dict(raw).describe(names_tool=False)
        if isinstance(raw, dict)
        else "as the provider sets them"
    )
    return (
        f"model: {found.get('provider', '')} {found.get('model', '')}; settings: {settings} "
        f"(the loop asked the best prompt here at iteration {switch.get('iteration')})"
    )


def _switch_words(switch: Mapping[str, Any]) -> str:
    """A switch's scores, where its prompt was tuned, and its outcome, in words."""
    from iterate.core.switch import where_read

    came = (switch.get("from") or {}).get("name", "")
    found = switch.get("prompt_from")
    whence = f"the prompt tuned at iteration {found}" if found else "the starting prompt"
    said = [f"The loop asked {whence}, unchanged, here in place of {came}."]
    if (holdout := switch.get("holdout")) is not None:
        said.append(f"On the holdout: {holdout[0]:.4f} here against {holdout[1]:.4f} there.")
    if (chunk := switch.get("chunk")) is not None:
        where = where_read(str(switch.get("rows") or "the training rows"))
        said.append(f"On {where}: {chunk[0]:.4f} here against {chunk[1]:.4f} there.")
    outcome = (
        f"The run went on here: {switch.get('why')}."
        if switch.get("outcome") == "switched"
        else f"The run stayed: {switch.get('why')}."
    )
    said.append(outcome)
    said.append(
        "In recorded runs replayed free, one pair asked against itself switched in "
        f"{switch.get('same_pair_rate')} of tries."
    )
    return " ".join(said)


def _write_experiment_notebook(
    exp: Experiment,
    *,
    baseline: ExperimentResult,
    is_best: bool,
    run_dir: Path,
    mode: str,
    data_path: str,
    holdout_path: str | None = None,
    target: str,
    metric: str,
    inputs: dict[str, bytes] | None = None,
    data_task: str | None = None,
    drop: Sequence[str] = (),
    split: tuple[str, str] = ("", ""),
) -> None:
    """Save one finished iteration's notebook the moment it completes (and keep
    best.ipynb pointing at the best-so-far), so a crash or Ctrl-C mid-run still
    leaves every finished deliverable on disk. The end-of-run `_write_notebooks`
    rewrite is idempotent on top of these."""
    from iterate.deliver.notebook import save_inputs, save_notebook, slug

    baseline_score = baseline.metrics.primary_value if baseline.metrics is not None else None
    if mode == "all":
        name = f"iter_{exp.iteration:02d}_{slug(exp.candidate.description)}.ipynb"
        save_notebook(
            _render_experiment(
                exp,
                is_best=False,
                baseline_score=baseline_score,
                metric=metric,
                data_path=data_path,
                holdout_path=holdout_path,
                target=target,
                data_task=data_task,
                drop=drop,
                split=split,
            ),
            run_dir / "notebooks" / name,
        )
    if is_best and exp.result is not None and exp.result.succeeded:
        save_notebook(
            _render_experiment(
                exp,
                is_best=True,
                with_setup=True,
                baseline_score=baseline_score,
                metric=metric,
                data_path=data_path,
                holdout_path=holdout_path,
                target=target,
                data_task=data_task,
                drop=drop,
                split=split,
            ),
            run_dir / "best.ipynb",
        )
        if inputs is not None:
            save_inputs(run_dir, inputs)


THROWN_OUT = "thrown-out.ipynb"


def _save_thrown_out(
    exp: Experiment, path: Path, *, inputs: dict[str, bytes] | None, **of: Any
) -> Path:
    """The try's notebook, with the files it reads beside it."""
    from iterate.deliver.notebook import save_inputs, save_notebook

    save_notebook(_render_experiment(exp, is_best=False, with_setup=True, **of), path)
    if inputs is not None:
        save_inputs(path.parent, inputs)
    return path


def _write_notebooks(
    result: RunResult,
    *,
    mode: str,
    run_dir: Path,
    data_path: str,
    holdout_path: str | None = None,
    target: str,
    metric: str,
    inputs: dict[str, bytes] | None = None,
    data_task: str | None = None,
    drop: Sequence[str] = (),
    split: tuple[str, str] = ("", ""),
) -> None:
    """Render the run as runnable notebooks: the winner (`best`) or one per
    experiment (`all`). The full record is already in Memory; this just renders it.

    A session notebook reads its inputs from its own folder, so the bytes the kernel
    was given are written beside the winner. The per-iteration notebooks under
    `notebooks/` stay a record of the run and are not re-runnable."""
    from iterate.deliver.notebook import save_inputs, save_notebook, slug

    baseline_score = (
        result.baseline.metrics.primary_value if result.baseline.metrics is not None else None
    )

    written: list[Path] = []
    if mode == "all":
        for exp in result.history:
            is_best = result.best is not None and exp.id == result.best.id
            name = f"iter_{exp.iteration:02d}_{slug(exp.candidate.description)}.ipynb"
            written.append(
                save_notebook(
                    _render_experiment(
                        exp,
                        is_best=is_best,
                        baseline_score=baseline_score,
                        metric=metric,
                        data_path=data_path,
                        holdout_path=holdout_path,
                        target=target,
                        data_task=data_task,
                        drop=drop,
                        split=split,
                    ),
                    run_dir / "notebooks" / name,
                )
            )

    if result.best is not None:
        written.append(
            save_notebook(
                _render_experiment(
                    result.best,
                    is_best=True,
                    with_setup=True,
                    baseline_score=baseline_score,
                    metric=metric,
                    data_path=data_path,
                    holdout_path=holdout_path,
                    target=target,
                    leaderboard=result.history,
                    data_task=data_task,
                    drop=drop,
                    split=split,
                ),
                run_dir / "best.ipynb",
            )
        )
        if inputs is not None:
            save_inputs(run_dir, inputs)

    if not written:
        return
    if mode == "all":
        n_journey = len([p for p in written if p.parent.name == "notebooks"])
        console.print(f"\n[bold]notebooks[/bold] → {run_dir / 'notebooks'}/ ({n_journey} files)")
    if result.best is not None:
        console.print(f"[bold]best notebook[/bold] → {run_dir / 'best.ipynb'}")


def _tried(exp: Experiment, best: Experiment | None) -> tuple[str, str]:
    """A try's title and its mark, as the summary words them."""
    from iterate.core.supervisor import prompt_floor
    from iterate.deliver import leaderboard

    title = _candidate_model(exp.candidate) + _trained(exp) + _by_the_harness(exp)
    if best is not None and exp.id == best.id:
        return title, leaderboard.BEST
    marks = []
    if over := exp.candidate.changes.get("over_budget"):
        marks.append(f"over the serving budget: ${float(over):,.0f} a month")
    if isinstance(switch := exp.candidate.changes.get("switch"), dict):
        marks.append(str(switch.get("outcome") or "stayed"))
    if exp.candidate.changes.get("critic_rejected"):
        marks.append("not kept: the Critic found a leak")
    elif exp.candidate.changes.get("failed_eval"):
        marks.append("thrown out")
    if prompt_floor(exp):
        marks.append("fallback: no prompt was submitted")
    elif exp.candidate.changes.get("duplicate_submission"):
        marks.append("an earlier try's answers again")
    return title, ", ".join(marks)


def _board_of(result: RunResult, dataset: Any, metric: str, *, prompt: bool) -> Leaderboard:
    """The run's board. Where the labels' scores cannot be worked out it holds the stored
    scores alone: a finished run is never lost to its own table."""
    from iterate.deliver import leaderboard

    tried = [_tried(exp, result.best) for exp in result.history]
    try:
        return leaderboard.build(result, dataset, metric, prompt=prompt, tried=tried)
    except Exception as exc:
        logging.getLogger(__name__).debug("leaderboard: no label scores", exc_info=True)
        board = leaderboard.build(result, None, metric, tried=tried)
        board.no_labels = f"the scores of the labels could not be worked out: {exc}"
        return board


def _write_leaderboard(
    board: Leaderboard, run_dir: Path, judge: Judge | None = None, cells: Cells | None = None
) -> None:
    from iterate.deliver import cases, leaderboard, notebook

    def tables() -> list[Path]:
        run_dir.mkdir(parents=True, exist_ok=True)
        return leaderboard.write(board, run_dir)

    board.files = _written([], "the leaderboard files were", tables) or []
    groups = board.cases
    if groups is not None and (
        file := _written([], f"{cases.GROUPS_CSV} was", cases.write, groups, run_dir)
    ):
        board.files.append(file)
    if judge is not None and (kept := _written([], "evals.json was", judge.evals.write, run_dir)):
        board.files.append(kept)
    if cells is not None and (
        ran := _written(
            [], f"{notebook.EVAL_BUILDER} was", notebook.save_eval_builder, run_dir, cells
        )
    ):
        board.files.append(ran)


def _leaderboard(
    result: RunResult,
    dataset: Any,
    metric: str,
    run_dir: Path,
    *,
    prompt: bool,
    judge: Judge | None = None,
    cells: Cells | None = None,
) -> Leaderboard:
    """Every score of every try, worked out from the kept answers and written beside the
    run's other files."""
    from iterate.deliver import leaderboard

    board = _board_of(result, dataset, metric, prompt=prompt)
    if judge is not None:
        try:
            leaderboard.add_evals(board, result, judge)
        except Exception as exc:
            logging.getLogger(__name__).debug("leaderboard: no groups", exc_info=True)
            _dim(f"how each try did on the groups could not be worked out: {exc}")
    if result.run_id:
        _write_leaderboard(board, run_dir, judge, cells)
    return board


def _whole_holdout_scores(
    final: ExperimentResult, dataset: Any, leaders: Leaderboard, run_dir: Path
) -> dict[str, Any]:
    """The winner's scores on the whole holdout, as prompts.yaml holds them, and as the row
    ``final`` of the csv files."""
    from iterate.core.orchestrator import RunResult

    alone = RunResult(baseline=final, history=[], best=None, stopped_because="", run_id="")
    board = _board_of(alone, dataset, leaders.metric, prompt=True)
    leaders.final = dataclasses.replace(
        board.rows[0], iter="final", tried="the best prompt on the whole holdout"
    )
    _write_leaderboard(leaders, run_dir)
    return board.saved_row(leaders.final)


class _Replies:
    """The answers to typed lines. While a run writes its last lines they wait, and come right
    behind them."""

    def __init__(self) -> None:
        # Never held while a line is printed: a second Ctrl-C has the run write its last lines
        # from the middle of any line, one of these too.
        self._lock = threading.RLock()
        self.waiting: list[str] | None = None

    def say(self, text: str) -> None:
        with self._lock:
            if self.waiting is not None:
                self.waiting.append(text)
                return
        self._print(text)

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        with self._lock:
            self.waiting = self.waiting or []
        try:
            yield
        finally:
            while (text := self._next()) is not None:
                self._print(text)

    def _next(self) -> str | None:
        """The answer that has waited longest. With none left, the next one is printed at once."""
        with self._lock:
            if self.waiting:
                return self.waiting.pop(0)
            self.waiting = None
            return None

    @staticmethod
    def _print(text: str) -> None:
        # It carries the user's or a model's text with brackets (code, lists), which rich markup
        # would eat ("df[cols]") or stumble over (a stray closing tag).
        console.print(f">> {text}", style="cyan", markup=False)


_REPLIES = _Replies()


@_REPLIES.held()
def _render_summary(
    result: RunResult,
    metric: str,
    *,
    leaders: Leaderboard | None = None,
    judge: Judge | None = None,
    thrown_out: Path | None = None,
    serving: ServingProfile | None = None,
    wall: Wall | None = None,
    tuning: _TuningSpend | None = None,
    board: _Board | None = None,
    settings_board: _SettingsBoard | None = None,
    switches: Switcher | None = None,
    compared: bool = False,
    operating: OperatingTally | None = None,
    int8: Int8Outcome | None = None,
) -> None:
    """``compared`` is a run with no cloud saved or passed, whose machine price compared
    AWS and GCP. ``operating`` holds the run's harness calls as they stand, never read
    back from the db, so a stop typed mid-run prints them too. ``int8`` is what the image
    run's int8 step left, said after the serving lines. ``thrown_out`` is the notebook of
    the highest try a bar kept from winning."""
    from iterate.core.supervisor import COMPARED_ON_COMMON

    baseline_score = (
        result.baseline.metrics.primary_value if result.baseline.metrics is not None else None
    )
    from iterate.core.scoring import equals
    from iterate.deliver import leaderboard

    if leaders is None:
        leaders = _board_of(result, None, metric, prompt=False)
    console.print()
    try:
        parts = leaderboard.render(leaders, console.width)
    except Exception as exc:
        logging.getLogger(__name__).debug("leaderboard: no table", exc_info=True)
        parts = [Text(f"the table of the tries could not be shown: {exc}", "dim")]
    for part in parts:
        try:
            console.print(part, soft_wrap=isinstance(part, Text) and part.no_wrap)
        except Exception as exc:
            logging.getLogger(__name__).debug("leaderboard: a part of it", exc_info=True)
            _dim(f"a part of the table could not be shown: {exc}")
    if judge is not None and (changes := judge.said_of_changes):
        _dim(changes)
    if any(COMPARED_ON_COMMON in exp.candidate.changes for exp in result.history):
        console.print(
            "[dim]a pass the provider left records out of is scored on the records it got; "
            "the loop weighed it against the best so far on the records both got answers "
            "for[/dim]"
        )
        for exp in result.history:
            if (paired := exp.candidate.changes.get(COMPARED_ON_COMMON)) is not None:
                _dim(f"{exp.iteration}: {paired[0]:.4f} against {paired[1]:.4f} on those records")
    console.print(f"\n[bold]stopped:[/bold] {result.stopped_because}")
    if result.stopped_because == "over_budget":
        console.print(_over_budget_stop(wall), markup=False, highlight=False)
    for line in (
        _tuning_lines(tuning, result.stopped_because, baseline_scored=baseline_score is not None)
        if tuning is not None
        else ()
    ):
        console.print(line, markup=False, highlight=False)
    if (said := _operating_line(operating)) is not None:
        # soft_wrap: rich must not break the command the line ends with.
        console.print(said, markup=False, highlight=False, soft_wrap=True)
    for line in _board_lines(board) if board is not None else ():
        console.print(line, markup=False, highlight=False)
    for line in _settings_board_lines(settings_board) if settings_board is not None else ():
        console.print(line, markup=False, highlight=False)
    for line in _switch_lines(switches, metric):
        console.print(line, markup=False, highlight=False)
    # Whether the price can be what kept the tries from winning.
    priced = wall is not None
    try:
        beat = _thrown_out(result, judge) if judge is not None else []
        passed = _why_not_the_highest(result, judge, beat, thrown_out)
        within = (e for e in result.history if "over_budget" not in e.candidate.changes)
        priced = priced and not any(_higher(result, exp) for exp in within)
    except Exception as exc:
        logging.getLogger(__name__).debug("why the highest try did not win", exc_info=True)
        priced, what = False, "whether a better try broke a bar"
        if result.best is None:
            what = "no try was kept, and why"
        passed = [f"{what} could not be worked out: {exc}"]
    if unchecked := _unchecked(result, judge):
        passed = [unchecked, *passed]
    if result.best is not None and result.best.result and result.best.result.metrics:
        improvement = (
            result.best.result.metrics.primary_value - baseline_score
            if baseline_score is not None
            else 0.0
        )
        title = result.best.candidate.description
        title += _trained(result.best) + _by_the_harness(result.best)
        console.print(
            f"[bold]best:[/bold] {escape(title)} "
            f"({escape(equals(metric, result.best.result.metrics.primary_value))}, "
            f"{improvement:+.4f} vs baseline)"
        )
        if (whole := leaders.final) is not None and metric in whole.values:
            console.print(
                f"on the whole holdout, {whole.records:,} records answered: "
                f"{escape(equals(metric, whole.values[metric]))}, the number to quote"
            )
        for line in passed:
            # soft_wrap: rich must not break the path, or the words to type at the next run.
            console.print(line, style="dim", markup=False, highlight=False, soft_wrap=True)
        if serving is not None:
            for line in serving.render():
                console.print(line, markup=False, highlight=False)
            if compared and serving.chosen is not None and serving.chosen.host.kind != "api":
                console.print(_CLOUD_NUDGE, markup=False, highlight=False)
    else:
        for line in passed:
            console.print(line, style="dim", markup=False, highlight=False, soft_wrap=True)
        if priced and _over_budget_beat(result):
            console.print(
                "[dim]no candidate within the serving budget beat the baseline; the ones that "
                "beat it could not be served for the money.[/dim]"
            )
        elif priced and wall is not None and _held_back_untried(result, wall):
            console.print(
                "[dim]no candidate within the serving budget beat the baseline; what the wall "
                "held back was never tried.[/dim]"
            )
        elif not passed and not _spend_stopped_the_baseline(result, tuning):
            if not result.history and result.stopped_because in (
                "tuning_budget",
                "provider_spend_limit",
            ):
                console.print(
                    "[dim]no candidate was tried: the spend stopped the run after the "
                    "baseline.[/dim]"
                )
            else:
                for line in _no_winner(result):
                    console.print(line, style="dim", markup=False, highlight=False, soft_wrap=True)
    for line in int8.lines if int8 is not None else ():
        console.print(line, style="dim", markup=False, highlight=False)
    if int8 is not None and int8.path is not None:
        console.print(f"[bold]saved int8 copy[/bold] → {escape(str(int8.path))}")
    if wall is not None and wall.refused:
        # What the wall turned away, by how far each got, priced at the budget of the
        # moment, so a run that found nothing says why and one that did says what it
        # passed over. Printed whatever the budget is now, since a lifted wall does not
        # unmake the refusals it made.
        from iterate.schemas.serving import money

        kinds = (
            ("off the line", "taken off the line before a brief"),
            ("brief refused", "briefed anyway and refused"),
            ("trained", "trained, over the budget, never the winner"),
        )
        for kind, said in kinds:
            rows = [r for r in wall.refused if r.kind == kind]
            if not rows:
                continue
            named = ", ".join(
                f"{r.what} (${r.usd_per_month:,.0f} against {money(r.budget)})"
                if r.usd_per_month is not None
                else f"{r.what} (not priced, under {money(r.budget)})"
                for r in rows[:6]
            )
            more = f", and {len(rows) - 6} more" if len(rows) > 6 else ""
            console.print(
                f"over the serving budget this run, {said}: {named}{more}",
                style="dim",
                markup=False,
                highlight=False,
            )


def _end_stopped_run(tally: OperatingTally) -> None:
    """A hard stop quits before the loop records the run's end, so it is recorded here:
    the run then reads as stopped by the user in `iterate cost`, not as still going.
    Never raises; a db that refuses leaves the run with no end."""
    from iterate.core.memory import record_stop

    run_id, where = tally.run_id, tally.memory_path
    if run_id is not None and where is not None:
        with contextlib.suppress(Exception):
            record_stop(where, run_id, "stopped-by-user")


def _operating_line(tally: OperatingTally | None) -> str | None:
    """What the harness's own calls cost the run, in one line: dollars at the price read
    when it started, no API fees with the time the calls took, or no live price. It ends
    with the command that reads them by role and experiment, which names the db with
    --memory unless the run wrote the built-in default and nothing names another for
    `iterate cost` to read. None with no tally, and before the run had an id."""
    if tally is None or (run_id := tally.run_id) is None:
        return None
    from iterate.core.tuning import small_money

    command = f"iterate cost {run_id[:8]}"
    where = tally.memory_path
    if where is not None:
        settings = get_settings()
        # A variable set for this run alone is gone when the command is typed, so the
        # db it names is named here too.
        read_by_default = {
            os.path.abspath(settings.iterate_memory_db),
            os.path.abspath(type(settings).model_fields["iterate_memory_db"].default),
        }
        if read_by_default != {os.path.abspath(where)}:
            command += f" --memory {shlex.quote(str(where))}"
    harness, total = tally.harness, tally.totals()
    who = f"{harness.provider} {harness.model}"
    tail = f"{_count(total.tokens_in)} tokens in and {_count(total.tokens_out)} out"
    if harness.price.state == "free":
        head = f"no API fees on {who}"
        tail += f", {_cost_took(total.seconds)} in calls"
    elif harness.price.state == "priced" and total.usd is not None:
        # A reply with no token counts adds no dollars, so the sum is then a floor.
        head = f"{'at least ' if total.no_usage else ''}{small_money(total.usd)} on {who}"
    else:
        head = f"no live price for {harness.model} on {harness.provider}"
    calls = f"{total.calls:,} harness call{'' if total.calls == 1 else 's'}"
    return f"operating: {head}, {calls}, {tail}; by role and experiment: {command}"


def _spend_stopped_the_baseline(result: RunResult, tuning: _TuningSpend | None) -> bool:
    """Whether the tuning spend stopped a baseline that was never scored, which the
    summary's spend lines then say: there was nothing for a candidate to beat."""
    from iterate.core.prompt_runtime import ProviderSpendLimit, TuningBudgetSpent

    return (
        tuning is not None
        and result.baseline.metrics is None
        and result.stopped_because in (TuningBudgetSpent.code, ProviderSpendLimit.code)
    )


def _thrown_out(result: RunResult, judge: Judge) -> list[Experiment]:
    """The tries a bar kept from winning, the highest first. Not among them is one with a leak
    or over the serving budget, which no bar let go would make win."""
    from iterate.core.critic import REJECTED

    def won(exp: Experiment) -> bool:
        return _higher(result, exp) or (result.best is None and _reached(judge, exp))

    broke = [e for e in result.history if e.id in judge.broken and _scored(e.result) is not None]
    out = [e for e in broke if won(e) and not {REJECTED, "over_budget"} & {*e.candidate.changes}]
    return sorted(out, key=lambda e: _scored(e.result) or 0.0, reverse=True)


def _reached(judge: Judge, exp: Experiment) -> bool:
    """Whether the try finds what the user typed a number for and the base does not, whatever
    else kept it from winning."""
    from iterate.core.evals import REACHED

    asked, broke = judge.missed_by_the_base(), judge.broken.get(exp.id)
    if broke is None:
        return REACHED in exp.candidate.changes
    return bool(asked) and not any(verdict.bar in asked for verdict in broke)


def _scored(result: ExperimentResult | None) -> float | None:
    """The main score, the higher the better."""
    if result is None or result.metrics is None:
        return None
    sign = -1.0 if result.metrics.direction == "minimize" else 1.0
    return sign * result.metrics.primary_value


def _higher(result: RunResult, exp: Experiment) -> bool:
    """Whether the try scored higher than what the run kept."""
    kept = _scored(result.best.result if result.best is not None else result.baseline)
    here = _scored(exp.result)
    return kept is not None and here is not None and here > kept


def _would_win(result: RunResult, judge: Judge, exp: Experiment) -> bool:
    """Whether the try would win without the bars it broke: it beats the base, or it still
    finds what the user typed a number for and the base does not."""
    base, here = _scored(result.baseline), _scored(exp.result)
    if base is not None and here is not None and here > base:
        return True
    broke = [verdict.bar for verdict in judge.broken[exp.id]]
    return any(bar not in broke for bar in judge.missed_by_the_base())


def _why_not_the_highest(
    result: RunResult, judge: Judge | None, beat: Sequence[Experiment], notebook: Path | None
) -> list[str]:
    """What kept ``beat``, the tries that scored higher than the winner and broke a bar, from
    winning, where the highest one's code is, and what to type so that it can. With no winner,
    why none was kept."""
    from iterate.core.critic import REJECTED
    from iterate.core.evals import REACHED

    def its(exp: Experiment) -> str:
        assert exp.result is not None
        assert exp.result.metrics is not None
        return f"{exp.result.metrics.primary_value:.4f}"

    best, of, lines = result.best, result.baseline.metrics, []
    higher, highest = "higher", "The highest"
    if of is not None and of.direction == "minimize":
        higher, highest = "better", "The best of them"
    if best is not None and (reached := best.candidate.changes.get(REACHED)):
        here, base = _scored(best.result), _scored(result.baseline)
        if here is not None and base is not None and here <= base:
            lines.append(f"It is kept because it {reached}.")
    if judge is not None and beat:
        top, many = beat[0], sum(_higher(result, exp) for exp in beat)
        broke, bars = top.candidate.changes["failed_eval"], len(judge.broken[top.id])
        head = "" if best is not None else "no try was kept. "
        over = f"scored {higher}"
        if best is None:
            over = f"beat {judge.base} on {judge.evals.main}"
        if many > 1:
            said = f"{many} tries {over} and broke a bar. {highest}, try {top.iteration}"
            said += f" ({its(top)}), {broke}."
        elif many:
            a_bar = "a bar" if bars == 1 else f"{bars} bars"
            said = f"Try {top.iteration} {over} ({its(top)}) and broke {a_bar}: it {broke}."
        else:
            finds = judge.asked_for(judge.missed_by_the_base())
            another = "another bar" if bars == 1 else f"{bars} other bars"
            said = f"Try {top.iteration} finds {finds}, and broke {another}: it {broke}."
        where = f" Its notebook: {notebook}." if notebook is not None else ""
        drop = ""
        if _would_win(result, judge, top):
            drop = f" To let it win, at your next run type: {judge.to_drop(top.id)}"
        lines.append(f"{head}{said}{where}{drop}")
        return lines
    if best is not None:
        return lines

    def leaks(exp: Experiment) -> bool:
        return bool(exp.candidate.changes.get(REJECTED))

    if above := [e for e in result.history if leaks(e) and _higher(result, e)]:
        top = max(above, key=lambda e: _scored(e.result) or 0.0)
        start = judge.base if judge is not None else "the baseline"
        lines.append(
            f"no try was kept. Try {top.iteration} scored {higher} than {start} ({its(top)}) and"
            " the Critic found a leak in it."
        )
    if judge is None or not result.history or not (asked := judge.missed_by_the_base()):
        return lines
    finds, last = judge.asked_for(asked), result.history[-1]
    weighed = _kept_out(last) or "switch" in last.candidate.changes
    if not weighed and _reached(judge, last):
        return lines  # a stop came before anybody checked it, which _unchecked says
    if found := [e for e in result.history if e not in above and _reached(judge, e)]:
        # One that is only too dear is a real result, and a leak is none.
        top = max(found, key=lambda e: (not leaks(e), _scored(e.result) or 0.0))
        but = "it costs more to serve than your budget"
        if leaks(top):
            but = "the Critic found a leak in it"
        elif switch := top.candidate.changes.get("switch"):
            but = f"the switch did not stay: {switch.get('why') or 'it did not beat the best'}"
        head = "" if above else "no try was kept. "
        lines.append(f"{head}Try {top.iteration} finds {finds}, but {but}.")
    elif not above:
        lines.append(f"no try was kept: none finds {finds}, and neither does {judge.base}.")
    return lines


def _kept_out(exp: Experiment) -> bool:
    """Whether a leak, a bar or the serving budget keeps a try from winning whatever it scored."""
    from iterate.core.critic import REJECTED
    from iterate.core.evals import STAMP

    return any(map(exp.candidate.changes.get, (REJECTED, STAMP, "over_budget")))


def _unchecked(result: RunResult, judge: Judge | None = None) -> str | None:
    """The line for a last try that would have won, and that nobody checked before the run was
    stopped: it scored higher than what the run ends with, or is the first to reach a number
    the user typed. None for any other end."""
    from iterate.core.supervisor import COMPARED_ON_COMMON, prompt_floor

    if result.stopped_because not in ("interrupted", "stopped-by-user") or not result.history:
        return None
    last, kept = result.history[-1], result.best.result if result.best else result.baseline
    # What a try is given where it is weighed against the best.
    weighed = {"switch", COMPARED_ON_COMMON} & {*last.candidate.changes}
    if _kept_out(last) or prompt_floor(last) or weighed:
        return None
    got = last.result.metrics if last.result is not None else None
    of = kept.metrics if kept is not None else None
    if got is None or of is None:
        return None
    here, there = got.primary_value, of.primary_value
    said = f"the run was stopped before try {last.iteration} was checked, so it was not kept. "
    if here < there if of.direction == "minimize" else here > there:
        whose = "the best's" if result.best else "the baseline's"
        return f"{said}It got {here:.4f} against {whose} {there:.4f}."
    if judge is not None and result.best is None and _reached(judge, last):
        return f"{said}It finds {judge.asked_for(judge.missed_by_the_base())}."
    return None


def _no_winner(result: RunResult) -> list[str]:
    """How a run ends that kept its baseline: whether anything was tried, and how close the
    best of the tries came that nothing else kept from winning. A prompt run's fallback is the
    baseline's own answers, so it is no try that came close."""
    from iterate.core import dossier
    from iterate.core.orchestrator import NO_ANSWER
    from iterate.core.supervisor import COMPARED_ON_COMMON, prompt_floor

    of = result.baseline.metrics
    if of is None:
        return ["the baseline has no score, so nothing was tried."]
    if result.stopped_because == NO_ANSWER:
        return [
            "the model that runs the loop never answered, so nothing was tried. Name another "
            "model with --model, or put that right and start again."
        ]
    if not result.history:
        return ["no try was finished, so the baseline stays."]
    lines, many = ["no candidate beat the baseline."], len(result.history)
    scored = [(e, m) for e in result.history if e.result and (m := e.result.metrics) is not None]
    if not scored:
        none = f"None of the {many} tries has a" if many > 1 else "The only try has no"
        return [*lines, f"{none} score."]
    fair = {}
    for exp, metrics in scored:
        if _kept_out(exp) or prompt_floor(exp):
            continue
        # The two scores the loop held against each other, where a provider left records out.
        pair = exp.candidate.changes.get(COMPARED_ON_COMMON)
        here, base = pair or (metrics.primary_value, of.primary_value)
        gap = base - here if of.direction == "minimize" else here - base
        if gap > 0 and isinstance(exp.candidate.changes.get("switch"), dict):
            continue  # its second pass kept it from winning
        whose = ", answered by the harness's own fallback," if dossier.build(exp).fallback else ""
        fair[exp.iteration] = (gap, f"{here:.4f}", f"{base:.4f}", pair, whose)
    if not fair:
        return lines
    top = max(fair, key=lambda number: fair[number][0])
    _, got, against, pair, whose = fair[top]
    which = f"Try {top}"
    if many > 1:
        which = f"The closest of {many} tries, try {top},"
    if len(fair) < len(scored):
        those = "The only try" if len(fair) == 1 else f"The closest of the {len(fair)} tries"
        which = f"{those} that nothing else kept from winning, try {top},"
    which = which.removesuffix(",") + whose if whose else which
    said = "the same score" if got == against else f"{got} against {against}"
    return [*lines, f"{which} got {said}{' on the records both got' if pair else ''}."]


def _over_budget_beat(result: RunResult) -> bool:
    """Whether an experiment stamped over the budget beat the baseline."""
    base = result.baseline.metrics
    if base is None:
        return False
    for exp in result.history:
        metrics = exp.result.metrics if exp.result is not None else None
        if metrics is None or exp.candidate.changes.get("over_budget") is None:
            continue
        better = (
            metrics.primary_value > base.primary_value
            if base.direction == "maximize"
            else metrics.primary_value < base.primary_value
        )
        if better:
            return True
    return False


def _held_back_untried(result: RunResult, wall: Wall) -> bool:
    """Whether the wall held networks back that no experiment of this run then trained,
    as it can after the user raised the budget and a refused network ran."""
    from iterate.core import vision_levers as vl

    trained = {vl.recipe_network(vl.recipe_of(exp)) for exp in result.history}
    # A refusal that names no network (a stack built from zero) cannot be matched, so it
    # counts as held back.
    return any(
        not r.network or r.network not in trained for r in wall.refused if r.kind != "trained"
    )


def _over_budget_stop(wall: Wall | None) -> str:
    """Why a run the wall emptied stopped, and the three ways to open it."""
    from iterate.schemas.serving import money

    fits = "fits the serving budget"
    if wall is not None and wall.budget is not None:
        fits += f", {money(wall.budget)} a month at {wall.requests_per_hour:,} requests an hour"
    return (
        f"nothing the run could try next {fits}. To open it, raise --serving-budget, lower "
        '--requests-per-hour, or run it on a terminal and type "budget $N" when it asks.'
    )


if __name__ == "__main__":
    app()
